import math
import time
from typing import Literal

import orjson
from pydantic import BaseModel, Field

from uni_agent.async_logging import get_logger
from uni_agent.skills.manager import SkillsManager
from uni_agent.tracing import (
    register_langfuse_op,
    rollout_trace_event,
    rollout_trace_op,
    rollout_trace_set_attr,
)
from uni_agent.utils import auto_await, simple_timer

from .condenser import AbstractCondenser, CondensationFailed
from .env import (
    ActionIncorrectSyntaxError,
    ActionTimeoutError,
    AgentEnv,
    TerminalNotAliveError,
    clip_output,
)
from .model import AgentChatModel, GenerationTimeoutError, MaxTokenExceededError
from .tool_parser import FunctionCallFormatError
from .tool_schemas import OpenAIFunctionToolCall
from .tools_manager import GIT_REFUSAL_PREFIX, ToolsManager, destructive_git_subcommand

# "yielded": the command hit its timeout but is still running and still reachable, so it
# is normal operation, not a failure. Only "timeout" (the kill) spends the budget.
ToolStatus = Literal["ok", "yielded", "timeout", "syntax_error", "skipped"]

# Heuristic budget for reactive condensation: how many characters to free when the
# context overflows, escalated per retry (~chars_per_token x tokens_over + margin).
CONDENSE_CHARS_PER_TOKEN = 4
CONDENSE_MARGIN_TOKENS = 1024
CONDENSE_MIN_CHARS = 2000


def _clip(text: str, limit: int = 80) -> str:
    """Command echo for protocol messages: repeated full echoes bloat the context."""
    return text if len(text) <= limit else text[:limit] + "..."


class ToolResult(BaseModel):
    """Per-tool-call result inside a single step. ``observation`` is the
    string sent back to the model as the ``role="tool"`` content (error
    text included).
    """

    tool_call_id: str
    name: str
    action: str = ""
    observation: str = ""
    status: ToolStatus
    execution_time: float | None = None


class StepOutput(BaseModel):
    step_idx: int

    response: str = ""
    thought: str = ""
    tool_results: list[ToolResult] = Field(default_factory=list)
    done: bool = False
    exit_reason: str = ""
    format_error: str = ""


def fast_deepcopy(obj):
    return orjson.loads(orjson.dumps(obj))


def _should_break(name: str) -> bool:
    try:
        from verl.utils.debug_breakpoints import should_break
    except ImportError:
        return False
    return should_break(name)


def _step_span_update(result):
    """Compact span output for a step: outcome only (messages/tools are their own observations)."""
    if not hasattr(result, "model_dump"):
        return {"output": result}
    dumped = result.model_dump()
    tool_results = dumped.get("tool_results") or []
    output = {
        "exit_reason": dumped.get("exit_reason"),
        "done": dumped.get("done"),
        "n_tools": len(tool_results),
        "tools": [t.get("name") for t in tool_results],
        "response_chars": len(dumped.get("response") or ""),
    }
    return {"output": output}


def _tool_span_update(result):
    """Span rendering for one executed tool call (errors surface as ERROR level)."""
    update = {
        "input": result.action,
        "output": result.observation,
        "metadata": {"status": result.status, "execution_time": result.execution_time},
    }
    if result.status != "ok":
        update["level"] = "ERROR"
        update["status_message"] = str(result.status)
    return update


register_langfuse_op("AgentInteraction.step", as_type="chain", name="step", update_fn=_step_span_update)
register_langfuse_op(
    "AgentInteraction._execute_tool_call",
    as_type="tool",
    name_fn=lambda inputs: f"tool:{inputs['tool_call'].function.name}",
    update_fn=_tool_span_update,
)


class AgentInteraction:
    def __init__(
        self,
        run_id: str,
        env: AgentEnv,
        model: AgentChatModel,
        tools_manager: ToolsManager,
        messages: list[dict[str, str]],
        action_timeout: int = 60,
        yield_timeout: int = 5,
        attached_kill_timeout: float = 45.0,
        timeout_budget: int = 3,
        max_turns: int = 50,
        episode_timeout: float | None = None,
        skills_manager: SkillsManager | None = None,
        chat_mode: bool = False,
        stuck_threshold: int = 0,
        condenser: AbstractCondenser | None = None,
        condense_max_retries: int = 5,
        condense_chars_per_token: int = CONDENSE_CHARS_PER_TOKEN,
        condense_margin_tokens: int = CONDENSE_MARGIN_TOKENS,
        condense_min_chars: int = CONDENSE_MIN_CHARS,
        observation_role: str = "tool",
        observation_template: str = "EXECUTION RESULT of [{name}]:\n{observation}",
        max_observation_length: int = 100_000,
    ):
        """:param chat_mode: how to treat an assistant message with no
        tool calls. ``False`` (default, training / code-eval) raises
        ``format_error`` so the loop continues. ``True`` (long-running
        chat) marks the step ``turn_done`` so the caller can wait for
        the next user message.
        :param stuck_threshold: abort the rollout once this many consecutive
        assistant responses are identical (a stuck loop). ``0`` disables the
        check. The aborted trajectory exits with ``exit_reason="stuck"`` and is
        scored normally (masked only if ``mask_abnormal_exit_traj`` is set).
        :param condenser: optional context condenser. When set, a context overflow
        is handled reactively: the current token buffer is materialized as a
        trajectory *segment*, the message history is condensed, the buffer is
        re-seated from it, and generation retries. ``None`` keeps the legacy
        behavior (overflow ends the rollout with ``token_limit``).
        :param episode_timeout: seconds the whole turn loop may take; past it the rollout ships a
        masked row with ``exit_reason="episode_timeout"``. ``None`` derives the bound from the
        per-call limits (every turn at its generate, action and kill-wall bounds).
        :param condense_max_retries: max condense+retry attempts per overflow.
        :param max_observation_length: chars kept of one tool observation, split head and tail.
        :param observation_role: role carrying tool output. ``"tool"`` (default) is
        what our own rollouts emit. ``"user"`` renders observations as user turns via
        ``observation_template``, which is the OpenHands-style scaffold some distilled
        checkpoints were trained on; replaying them any other way is off-distribution.
        """
        self.env = env
        self.model = model
        self.tools_manager = tools_manager
        self.skills_manager = skills_manager
        self.messages = messages
        self.action_timeout = action_timeout
        self.yield_timeout = yield_timeout
        self.attached_kill_timeout = attached_kill_timeout
        self.timeout_budget = timeout_budget
        self.max_turns = max_turns
        if episode_timeout is not None and (
            isinstance(episode_timeout, bool) or not isinstance(episode_timeout, (int, float)) or episode_timeout <= 0
        ):
            raise ValueError(
                f"interaction.episode_timeout must be a positive number of seconds, got {episode_timeout!r}"
            )
        self.episode_timeout = episode_timeout
        self.chat_mode = chat_mode
        self.stuck_threshold = stuck_threshold
        self.condenser = condenser
        self.condense_max_retries = condense_max_retries
        self.condense_chars_per_token = condense_chars_per_token
        self.condense_margin_tokens = condense_margin_tokens
        self.condense_min_chars = condense_min_chars
        self.observation_role = observation_role
        self.observation_template = observation_template
        self.max_observation_length = max_observation_length
        self.logger = get_logger("interaction", run_id)

    def _observation_message(self, name: str, tool_call_id: str | None, observation: str) -> dict:
        """Shape one tool result the way this scaffold's training data did."""
        if self.observation_role != "tool":
            return {
                "role": self.observation_role,
                "content": self.observation_template.format(name=name or "", observation=observation),
            }
        msg: dict = {"role": "tool", "name": name, "content": observation}
        if tool_call_id is not None:
            msg["tool_call_id"] = tool_call_id
        return msg

    def inject_skills_manifest(self) -> None:
        """Append the skills manifest to the first system message.

        The manifest lists each discovered skill (name + description +
        path to its SKILL.md) so the model knows what is available and
        how to load it on demand. Skill *bodies* are not in the prompt --
        they live as real files on disk (read lazily, progressive
        disclosure).

        Call this exactly once, after ``AgentEnv.install_skills`` has
        populated ``runtime_paths``. The method is **not** idempotent --
        calling it twice will append the manifest twice. The single
        in-tree caller (``UniAgentLoop.run``) already enforces this.
        """
        if self.skills_manager is None:
            return
        manifest = self.skills_manager.build_manifest()
        if not manifest:
            return

        block = "\n\n" + manifest
        for msg in self.messages:
            if msg.get("role") == "system":
                content = msg.get("content") or ""
                msg["content"] = content + block
                return
        self.messages.insert(0, {"role": "system", "content": manifest})

    @rollout_trace_op
    async def step(self, step_idx: int):
        """Run one model-call + tool-execution cycle.

        Outcome is reported at two levels:

        * **Tool**: per-call :class:`ToolResult` on ``step_output.tool_results``
          with ``status`` in ``{ok, timeout, syntax_error, skipped}``.
        * **Step**: ``step_output.exit_reason`` + ``done``:

          - terminal (``done=True``): ``finished``, ``turn_done``,
            ``token_limit``, ``terminal_dead``, ``timeout_budget_exhausted``,
            ``generation_timeout``.
          - non-terminal (``done=False``): ``completed``,
            ``completed_with_tool_errors``, ``format_error``.
          - set by :meth:`run`: ``max_step_limit``, ``stuck``, ``unknown_error``.

        ``terminal_dead`` is where a lost sandbox lands: the env layer raises
        :class:`TerminalNotAliveError` for it, which leaves ``unknown_error`` as the residual
        for what only a harness bug can produce.

        ``turn_done`` is gated on ``self.chat_mode`` (see ``__init__``).
        """
        # step index start from 1
        step_output = StepOutput(step_idx=step_idx)
        self.logger.info(f"{'=' * 25} STEP {step_idx} {'=' * 25}")

        # step 1: prepare template
        self.logger.info(f"🤖 MODEL INPUT\n{self.messages[-1]['content']}")

        # step 2: generate response and update rollout cache. On context overflow,
        # either condense + re-seat + retry (if a condenser is configured) or end.
        model_output = tool_calls = rollout_cache = generation_info = None
        for attempt in range(self.condense_max_retries + 1):
            try:
                model_output, tool_calls, rollout_cache, generation_info = await self.model.query(
                    messages=self.messages,
                    rollout_cache=self.rollout_cache,
                )
                break
            except GenerationTimeoutError as e:
                # the engine, not the policy, ended the turn: nothing was appended, so the buffer stays consistent
                self.logger.error(f"[step{step_idx}] {e}")
                step_output.exit_reason = "generation_timeout"
                step_output.done = True
                return step_output
            except MaxTokenExceededError as e:
                _msg = (
                    f"[step{step_idx}] MaxTokenExceededError: "
                    f"response_mask_len_before={len(self.rollout_cache.get('response_mask', []))} "
                    f"prompt_ids_len={len(self.rollout_cache.get('prompt_ids', []))} "
                    f"detail: {str(e)}"
                )
                if self.condenser is None or attempt == self.condense_max_retries:
                    self.logger.error("{}", _msg)
                    step_output.exit_reason = "token_limit"
                    step_output.done = True
                    return step_output
                self.logger.warning("{}", _msg)
                try:
                    with simple_timer("condense", self.rollout_cache["metrics"]):
                        await self._condense_and_reseat(attempt)
                    self.logger.info(f"Condensed context (attempt {attempt + 1}); retrying generation.")
                except CondensationFailed as ce:
                    self.logger.error(f"Condensation failed: {ce}")
                    step_output.exit_reason = "token_limit"
                    step_output.done = True
                    return step_output

        step_output.response = model_output
        # turn table: this step's response span within the active segment buffer
        span_end = len(rollout_cache["response_mask"])
        rollout_cache.setdefault("turn_spans", []).append(
            [step_idx, span_end - generation_info["completion_tokens"], span_end]
        )
        self.logger.info(
            f"Prompt Tokens: {generation_info['prompt_tokens']}, "
            f"Completion Tokens: {generation_info['completion_tokens']}"
        )
        self.logger.debug(f"Model Output:\n{model_output}")

        # step 3: parse model response to actions
        self.rollout_cache = rollout_cache

        # Persist the assistant message in api-shape (with tool_calls)
        # so replay preserves the assistant<->tool linkage.
        # the decoded output carries the sampler's eos; the template appends its own on re-render
        eos_token = getattr(getattr(self.model, "tokenizer", None), "eos_token", None)
        stored_output = model_output.removesuffix(eos_token) if eos_token else model_output
        assistant_msg: dict[str, object] = {"role": "assistant", "content": stored_output}
        if tool_calls:
            assistant_msg["tool_calls"] = tool_calls
        self.messages.append(assistant_msg)

        try:
            if generation_info and generation_info.get("capped") and not self.chat_mode:
                # whatever a cut response parses to, it is not the action the model meant
                raise FunctionCallFormatError("Response cut at the per-turn output limit.")
            if tool_calls:
                content, tool_calls = await self.tools_manager.parse_structured_action(
                    content=model_output,
                    tool_calls_data=tool_calls,
                )
            else:
                with simple_timer("parse_action", self.rollout_cache["metrics"]):
                    content, tool_calls = await self.tools_manager.parse_action(model_output=model_output)
            if not tool_calls and not self.chat_mode:
                raise FunctionCallFormatError("No function call found in the response.")
        except FunctionCallFormatError as e:
            error_text = str(e)
            if generation_info and generation_info.get("capped"):
                # without this the model misattributes the cut ("the file content was
                # truncated") and walks into the same runaway generation again
                cap = getattr(self.model, "max_completion_tokens", None)
                error_text = (
                    f"Your response was cut off at the per-turn output limit"
                    f"{f' of {cap} tokens' if cap else ''} before the tool call was closed, "
                    "so it was not executed. Produce a shorter response this turn: make "
                    "smaller edits (str_replace on a narrow block, or write the file in "
                    "parts) and do not repeat content."
                )
            if tool_calls:
                error_msgs: list[dict[str, object]] = [
                    self._observation_message(tc["function"]["name"], tc["id"], error_text)
                    for tc in tool_calls
                ]
            else:
                error_msgs = [self._observation_message("", None, error_text)]
            self.messages.extend(error_msgs)
            with simple_timer("tokenize_observations", self.rollout_cache["metrics"]):
                self.rollout_cache = await self.model.append_messages_to_rollout_cache(
                    error_msgs, self.rollout_cache
                )
            step_output.exit_reason = "format_error"
            step_output.format_error = error_text
            model_output_preview = "\n".join(model_output.splitlines()[:20])
            _msg = (
                f"Fail to parse thought and action from model output.\n"
                f"Error Message: {str(e)}\n"
                f"Model Output (first 20 lines): {model_output_preview}"
            )
            self.logger.error("{}", _msg)
            return step_output

        step_output.thought = content
        self.logger.info(f"💭 THOUGHT:\n{content}")

        # step 4: chat_mode-only end-of-turn (single-shot already raised above).
        if not tool_calls:
            step_output.done = True
            step_output.exit_reason = "turn_done"
            self.logger.info(f"💬 TURN DONE (no tool call): {model_output}")
            return step_output

        # step 5: run each tool call sequentially in the shared bash session
        tool_results: list[ToolResult] = []
        tool_messages: list[dict[str, object]] = []
        saw_finish = False
        terminal_dead = False

        with simple_timer("tool_calls", self.rollout_cache["metrics"]):
            for idx, tool_call in enumerate(tool_calls):
                tool_call: OpenAIFunctionToolCall  # type: ignore[no-redef]
                result = await self._execute_tool_call(tool_call)
                if result.status == "ok" and result.name in ("finish", "submit"):
                    saw_finish = True
                elif result.status == "skipped":
                    terminal_dead = True

                tool_results.append(result)
                tool_messages.append(
                    self._observation_message(result.name, result.tool_call_id, result.observation)
                )

                # On hard failure (dead session / budget out), synthesize
                # `skipped` results for remaining tool calls to keep the
                # assistant<->tool N:N invariant, then break.
                budget_exhausted = self.timeout_budget < 0
                if terminal_dead or budget_exhausted:
                    skipped_reason = (
                        "Skipped: the bash session died mid-step; no further tool calls ran."
                        if terminal_dead
                        else "Skipped: timeout budget exhausted mid-step; no further tool calls ran."
                    )
                    for remaining in tool_calls[idx + 1 :]:
                        tool_results.append(
                            ToolResult(
                                tool_call_id=remaining.id,
                                name=remaining.function.name,
                                action="",
                                observation=skipped_reason,
                                status="skipped",
                                execution_time=None,
                            )
                        )
                        tool_messages.append(
                            self._observation_message(
                                remaining.function.name, remaining.id, skipped_reason
                            )
                        )
                    break

        # step 6: commit collected tool messages
        self.messages.extend(tool_messages)
        with simple_timer("tokenize_observations", self.rollout_cache["metrics"]):
            self.rollout_cache = await self.model.append_messages_to_rollout_cache(tool_messages, self.rollout_cache)
        step_output.tool_results = tool_results

        # step 7: step-level exit_reason (precedence: terminal_dead >
        # timeout_budget_exhausted > finished > completed_with_tool_errors > completed)
        if terminal_dead:
            step_output.done = True
            step_output.exit_reason = "terminal_dead"
            return step_output
        if self.timeout_budget < 0:
            step_output.done = True
            step_output.exit_reason = "timeout_budget_exhausted"
            self.logger.info("Exit step: timeout budget exhausted.")
            return step_output
        if saw_finish:
            step_output.done = True
            step_output.exit_reason = "finished"
            return step_output
        if any(tr.status in ("timeout", "syntax_error") for tr in tool_results):
            step_output.done = False
            step_output.exit_reason = "completed_with_tool_errors"
            return step_output
        step_output.done = False
        step_output.exit_reason = "completed"
        return step_output

    def check_stuck(self) -> bool:
        """Return True when the last ``stuck_threshold`` assistant responses are
        all identical (a degenerate repeat loop). Disabled when threshold <= 0.

        Scans the trajectory tail and short-circuits: stops at the first response
        that differs (not stuck) or once ``stuck_threshold`` identical ones are
        seen (stuck), so it never materializes the full history.
        """
        if not self.stuck_threshold or self.stuck_threshold <= 0:
            return False
        last = None
        count = 0
        for step in reversed(self.trajectory):
            response = step.response
            if not response:
                continue
            if last is None:
                last = response
            elif response != last:
                return False
            count += 1
            if count >= self.stuck_threshold:
                return True
        return False

    def _materialize_segment(self) -> None:
        """Freeze the current token buffer as a finished trajectory segment, paired
        with the message context that formed its prompt (used downstream for
        per-segment teacher reconstruction)."""
        self.segments.append(
            {"rollout_cache": self.rollout_cache, "prompt_messages": self.segment_start_messages}
        )

    def _condense_budget(self, attempt: int) -> int:
        over_tokens = max(0, len(self.rollout_cache.get("prompt_ids", [])) - self.model.max_model_len)
        tokens_to_free = (over_tokens + self.condense_margin_tokens) * (attempt + 1)
        return max(self.condense_min_chars, tokens_to_free * self.condense_chars_per_token)

    @rollout_trace_op
    async def _execute_tool_call(self, tool_call: OpenAIFunctionToolCall) -> ToolResult:
        """Run one tool call in the env; errors become the observation (status marks the kind)."""
        action = self.tools_manager.get_tool_action(tool_call)
        self.logger.info(f"🎬 ACTION ({tool_call.function.name}):\n{action.command}")
        # only a shell command runs git; an editor call's text is file content, comments included
        shell = tool_call.function.name == "execute_bash" and not action.is_input
        refused = destructive_git_subcommand(action.command) if shell else None
        if refused:
            observation = (
                f"{GIT_REFUSAL_PREFIX}{refused}` is not available here. Everything "
                "you change is collected from the working tree, so a command that commits it or "
                "throws it away loses the fix along with it. To put one file back the way it was, "
                "run `git show HEAD:path/to/file.py > path/to/file.py` from the repository root. "
                "Reading still works: `git diff`, `git status`, `git log`, `git show`, "
                "`git stash list`."
            )
            self.logger.error(observation)
            # a refused call, like the two below: "skipped" would trip the terminal_dead abort
            return ToolResult(
                tool_call_id=tool_call.id, name=tool_call.function.name, action=action.command,
                observation=observation, status="syntax_error", execution_time=0.0,
            )
        # unasked, a command gets the short yield timeout: it is not killed when that
        # expires, so the cost of guessing low is one polling turn. A model that knows
        # its command is slow may ask for more, up to the ceiling, but never past it.
        requested = action.timeout if action.timeout and action.timeout > 0 else self.yield_timeout
        action_timeout = max(1, min(requested, self.action_timeout))
        # the kill wall bounds total run time, so no single action may outlive what is
        # left of it: checking only afterwards let a 30s request served on 1s of budget
        # run the full 30s before anything cancelled it. One second is the floor, so the
        # wall may be overrun by that much rather than leaving an unusable sliver.
        left = self.attached_kill_timeout - getattr(self.env, "attached_seconds", 0.0)
        action_timeout = max(1, min(action_timeout, math.ceil(left)))

        attached = getattr(self.env, "attached_command", None)
        if attached is not None and not action.is_input:
            cancel_example = self.tools_manager.format_args_example({"command": "C-c", "is_input": True})
            observation = (
                f'Your command "{_clip(action.command)}" is NOT executed. The previous command '
                f'"{_clip(attached)}" is still running, so you cannot start a new one. To cancel it, '
                f"call this tool again with exactly these arguments: {cancel_example} -- is_input "
                'must be a tool argument, not part of the command text. Send input the same way, '
                'or "C-d" for EOF.'
            )
            self.logger.error(observation)
            # a protocol correction, not a dead session: "skipped" would trip the
            # terminal_dead abort and end the trajectory on a recoverable mistake
            return ToolResult(
                tool_call_id=tool_call.id, name=tool_call.function.name, action=action.command,
                observation=observation, status="syntax_error", execution_time=0.0,
            )
        if action.is_input and attached is None:
            rerun_example = self.tools_manager.format_args_example(
                {"command": action.command, "is_input": False}
            )
            observation = (
                "A command was expected but is_input was set. Nothing is currently running in the "
                "session, so there is nothing to send input to. To run it as a command, resend "
                f"exactly these arguments: {rerun_example}"
            )
            self.logger.error(observation)
            return ToolResult(
                tool_call_id=tool_call.id, name=tool_call.function.name, action=action.command,
                observation=observation, status="syntax_error", execution_time=0.0,
            )

        tool_t0 = time.perf_counter()
        status: ToolStatus
        try:
            if _should_break("tool"):
                breakpoint()
            if action.is_input:
                observation = await self.env.send_input(
                    action.command, action_timeout=action_timeout, max_observation_length=self.max_observation_length
                )
            else:
                observation = await self.env.run_action(
                    action.command, action_timeout=action_timeout, max_observation_length=self.max_observation_length
                )
            status = "ok"
        except ActionTimeoutError as e:
            observation = str(e)
            status = "yielded"
            self.logger.info(observation)
        except ActionIncorrectSyntaxError as e:
            observation = str(e)
            status = "syntax_error"
            self.logger.error(observation)
        except TerminalNotAliveError as e:
            observation = str(e)
            status = "skipped"
            self.logger.error(observation)
        elapsed = time.perf_counter() - tool_t0
        if getattr(self.env, "attached_command", None) is not None:
            self.env.attached_seconds += elapsed
            if self.env.attached_seconds >= self.attached_kill_timeout:
                observation, status = await self._kill_attached(observation)
            elif status == "yielded":
                # one note, built here because this is where the balance is known: the
                # model cannot judge whether to keep waiting on a wall it is not told about
                cancel_example = self.tools_manager.format_args_example({"command": "C-c", "is_input": True})
                observation += (
                    f"\n<NOTE>Still running: {self.env.attached_seconds:.2f}s of "
                    f"{self.attached_kill_timeout:g}s used before it is cancelled, and no new command "
                    "can run until then. Send it input with is_input=true -- to cancel, resend exactly "
                    f'these arguments: {cancel_example} -- "C-d" for EOF, or "" to wait.</NOTE>'
                )
        return ToolResult(
            tool_call_id=tool_call.id,
            name=tool_call.function.name,
            action=action.command,
            observation=observation,
            status=status,
            execution_time=elapsed,
        )

    async def _kill_attached(self, observation: str) -> tuple[str, ToolStatus]:
        """Cancel a command that has held the session past its limit."""
        killed, spent = self.env.attached_command, self.env.attached_seconds
        # everything the program printed since the last read, so as uncapped as the program
        last_words = clip_output(await self.env.kill_attached(), self.max_observation_length)
        self.timeout_budget -= 1
        self.logger.error(
            f"Killed attached command {killed!r} after {spent:.1f}s of run time "
            f"(timeout_budget left: {self.timeout_budget})"
        )
        if last_words:
            observation += f"\n{last_words}"
        # the step ends once the budget goes below zero, so this many cancellations remain
        left = self.timeout_budget + 1
        if left <= 0:
            consequence = "That was the last one allowed, so the episode ends here."
        elif left == 1:
            consequence = "One more cancellation ends the episode."
        else:
            consequence = f"{left} more cancellations end the episode."
        return (
            observation
            + f"\n<NOTE>'{killed}' was cancelled: it held the session for {spent:.2f}s of run time, "
            f"past the {self.attached_kill_timeout:g}s limit. The session is free again. "
            f"{consequence}</NOTE>",
            "timeout",
        )

    async def _condense_and_reseat(self, attempt: int) -> None:
        """Materialize the overflowing buffer as a segment (when it produced tokens),
        condense the history, and re-seat a fresh buffer from the condensed messages so
        the next generation continues into a new segment."""
        if _should_break("condense"):
            breakpoint()
        if len(self.rollout_cache.get("response_mask", [])) > 0:
            self._materialize_segment()
        budget = self._condense_budget(attempt)
        n_messages_before = len(self.messages)
        n_tokens_before = len(self.rollout_cache.get("prompt_ids", []))
        self.messages = self.condenser.condense(
            self.messages, budget, arg_masker=self.tools_manager.mask_tool_args
        )
        carried_metrics = self.rollout_cache.get("metrics", {})
        self.rollout_cache = await self.model.prepare_rollout_cache(self.messages)
        # the fresh buffer starts with empty metrics: carry the dict so timings stay
        # per-trajectory (and so timers holding the old reference keep writing somewhere live)
        self.rollout_cache["metrics"] = carried_metrics
        self.segment_start_messages = list(self.messages)
        # mark the condensation boundary; later op spans carry the new segment index
        seg_idx = len(self.segments)
        rollout_trace_set_attr("segment_index", seg_idx)
        n_after = len(self.rollout_cache.get("prompt_ids", []))
        rollout_trace_event(
            "condensation",
            metadata={"segment_index": seg_idx, "attempt": attempt, "budget": budget},
            input=f"context overflow on attempt {attempt} at {n_messages_before} messages / "
            f"{n_tokens_before} prompt tokens; freeing ~{budget} chars",
            output=f"re-seated to {len(self.messages)} messages / {n_after} prompt tokens (segment {seg_idx})",
        )

    @auto_await
    async def run(self):
        self.trajectory: list[StepOutput] = []

        self.logger.info("Inital Prompt:")
        for message in self.messages:
            self.logger.info(f"{message['role'].upper()} PROMPT:\n{message['content']}")

        rollout_cache = await self.model.prepare_rollout_cache(self.messages)
        self.rollout_cache: dict[str, str] = rollout_cache
        # Trajectory segments: a new one starts after each condensation. With no
        # condensation this stays a single segment == the whole rollout.
        self.segments: list[dict] = []
        self.segment_start_messages: list[dict] = list(self.messages)

        done = False
        step_idx = 0
        execution_time = time.perf_counter()
        while not done:
            # we start from 1
            step_idx += 1
            try:
                step_output = await self.step(step_idx=step_idx)
                self.trajectory.append(step_output)
                done = step_output.done
                if done:
                    break
                if self.check_stuck():
                    self.logger.error(f"Exit due to stuck loop: {self.stuck_threshold} identical responses")
                    rollout_trace_event(
                        "stuck_abort",
                        metadata={"threshold": self.stuck_threshold, "step_idx": step_idx},
                        input=f"{self.stuck_threshold} consecutive identical responses",
                        output=(step_output.response or "")[:500],
                    )
                    step_output = StepOutput(step_idx=step_idx, exit_reason="stuck")
                    self.trajectory.append(step_output)
                    break
                if step_idx >= self.max_turns:
                    self.logger.error(f"Exit due to max step limit: {self.max_turns}")
                    step_output = StepOutput(step_idx=step_idx, exit_reason="max_step_limit")
                    self.trajectory.append(step_output)
                    break
            except Exception as e:
                # the residual: environment loss has its own reason, so what is left is a bug
                _msg = (
                    f"[step{step_idx}] unknown_error: {type(e).__name__}: {e} "
                    f"response_mask_len_before={len(self.rollout_cache.get('response_mask', []))} "
                    f"prompt_ids_len={len(self.rollout_cache.get('prompt_ids', []))}"
                )
                self.logger.opt(exception=True).critical("{}", _msg)
                step_output = StepOutput(step_idx=step_idx, exit_reason="unknown_error")
                self.trajectory.append(step_output)
                break

        # Freeze the final buffer as the last segment, unless it was already materialized
        # (on CondensationFailed the buffer isn't re-seated, so it would be duplicated).
        if not self.segments or self.segments[-1]["rollout_cache"] is not self.rollout_cache:
            self._materialize_segment()

        execution_time = time.perf_counter() - execution_time
        result = {
            "trajectory": self.trajectory,
            "rollout_cache": self.rollout_cache,  # final buffer (kept for save/back-compat)
            "segments": self.segments,
            "execution_time": execution_time,
            "messages": self.messages,
        }
        return result
