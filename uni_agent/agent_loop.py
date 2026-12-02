import asyncio
import difflib
import gzip
import json
import pickle
import re
import string
import time
import uuid
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from uni_agent.async_logging import add_file_handler, cleanup_handlers, get_logger
from uni_agent.interaction import (
    AgentChatModel,
    AgentEnv,
    AgentEnvConfig,
    AgentInteraction,
    ToolsManager,
    ToolsManagerConfig,
)
from uni_agent.interaction.behaviour import behaviour_metrics
from uni_agent.interaction.model import generation_timeout
from uni_agent.reflection import build_reflection_config, load_reflector
from uni_agent.reflection.api import MAX_DIGEST_SUCCESSES
from uni_agent.reflection.facts import closest_success
from uni_agent.reflection.group import TaskGroup
from uni_agent.reward import load_reward_spec
from uni_agent.skills import SkillsManager, SkillsManagerConfig
from uni_agent.tracing import (
    TRACE_PATCH_CHARS,
    register_langfuse_op,
    rollout_trace_op,
    rollout_trace_score,
    rollout_trace_span,
    rollout_trace_update_span,
    rollout_trace_update_trace,
    trace_clip,
)
from verl.experimental.agent_loop.agent_loop import AgentLoopBase, AgentLoopOutput
from verl.experimental.agent_loop.utils import resolve_config_path

#: a backstop only: every attempt writes its outcome however it ends, and a sibling may still be queued for a slot
GROUP_WAIT_S = 3 * 3600.0
#: how long a failure waits for the digest another attempt is writing: that call's wall budget and a margin
DIGEST_WAIT_S = 2400.0

#: Metrics under this prefix are reported per step by the trainer, which never reads their names.
#: The prefix is the whole contract, so a new one needs no change on the training side.
AGENT_METRIC_PREFIX = "agent/"

#: Every top-level key the agent yaml may carry: what ``UniAgentLoop`` reads, plus ``name``
#: and ``_target_``, which verl's registry and hydra need to instantiate it. Unlisted keys are
#: rejected so a typo cannot silently leave the loop on a code default.
AGENT_CONFIG_KEYS = frozenset(
    {
        "_target_",
        "name",
        "chat_template_kwargs",
        "concurrency",
        "condense",
        "context_budget",
        "declare_tools",
        "env",
        "interaction",
        "log_dir",
        "mask_abnormal_exit_traj",
        "max_completion_tokens",
        "prompts",
        "reflection",
        "reward",
        "setup_retries",
        "setup_timeout",
        "skills",
        "tool_parser",
        "tools",
        "validation_overrides",
    }
)

#: What a saved segment grid keeps: enough to locate a turn's tokens and rebuild the training
#: row for it. `response_logprobs` is the sampler's own log-prob per token, which the SDPO loss
#: uses as `old_log_probs` for its IS ratio, so it cannot be recomputed after the fact.
SEGMENT_GRID_FIELDS = ("prompt_ids", "response_mask", "response_logprobs", "turn_spans")

#: Token counts the chat model sums per trajectory; they ship as their own extra fields, not as timings.
TOKEN_COUNTERS = frozenset({"num_cached_tokens", "num_prompt_tokens"})

#: Exits where the engine, not the policy, ended the trajectory: kept and scored, but masked.
ENGINE_EXITS = frozenset({"generation_timeout"})

#: A checkpoint's weights, under .../global_step_<N>/.
CKPT_STEP = re.compile(r"(?:^|/)global_step_(\d+)(?=/|$)")


class EpisodeTimeoutError(Exception):
    """The turn loop outlived the episode's wall-clock backstop."""


def model_identity(path) -> dict:
    """The served model as a trajectory records it: a checkpoint by its step and any other local model by its folder's
    name, a path being one user's own disk; a hub id as given."""
    steps = CKPT_STEP.findall(str(path))
    if steps:
        return {"ckpt_step": int(steps[-1])}
    return {"model": Path(str(path)).name if str(path).startswith("/") else path}


def opening_messages(prompts: dict | None, raw_prompt, extra_info: dict | None) -> list[dict[str, str]]:
    """What the rollout opens with: composed from the config's ``prompts`` block when there is
    one, else the row's baked ``raw_prompt``. Never a merge of the two, so a run can always say
    which prompt it ran on.

    A configured block with no ``prompt_values`` on the row is a data and config pair that do not
    agree, which has to raise: a template carrying no fields would otherwise compose the same
    constant prompt for every task and nothing would notice.
    """
    if prompts is None:
        return list(raw_prompt)
    extra_info = extra_info or {}
    if "prompt_values" not in extra_info:
        raise KeyError(
            "the agent config carries a prompts block, so the row must carry "
            f"extra_info.prompt_values; this row has {sorted(extra_info)}"
        )
    return compose_messages(prompts, extra_info["prompt_values"] or {})


def compose_messages(prompts: dict, values: dict) -> list[dict[str, str]]:
    """The two opening messages, from the config's ``prompts`` block and the row's values.

    ``system`` is used verbatim; ``task`` is formatted. The fields are checked before formatting
    so the error names every one the row is missing, rather than the first one and nothing about
    which template wanted it. Either way it raises: a prompt shipping a literal
    ``{problem_statement}`` would corrupt every rollout of the run in silence.
    """
    missing = sorted(_template_fields(prompts["task"]) - set(values))
    if missing:
        raise KeyError(
            f"prompts.task needs {missing}, which this row's extra_info.prompt_values does not "
            f"carry (it has {sorted(values)})"
        )
    return [
        {"role": "system", "content": prompts["system"]},
        {"role": "user", "content": prompts["task"].format(**values)},
    ]


def _template_fields(template: str) -> set[str]:
    """Every name ``str.format`` will look up in ``template``, ``{a.b}`` and ``{a[0]}`` included."""
    return {
        field.split(".")[0].split("[")[0]
        for _, field, _, _ in string.Formatter().parse(template)
        if field
    }


def turn_entropy_records(segments: list[dict], trajectory: list) -> list[dict]:
    """Per generating turn: the mean surprisal of the tokens the model produced, and what it called.

    ``-log p(sampled)`` is an unbiased single-sample estimate of the entropy of the distribution
    the token was drawn from, so a mean over a run's turns costs no extra forward pass. It
    measures the distribution as sampled, at the run's own temperature.

    Only the turn's own generated span counts. The observation tokens appended after it carry a
    padded log-prob of 0.0, which reads as a perfectly predicted token, and including them would
    pull each turn's mean toward zero in proportion to how much output its tools produced, which
    is exactly the quantity that varies along a trajectory.

    Empty unless the rollout asked for log-probs: requesting them is the switch.
    """
    tools: dict[int, list[str]] = {}
    for step in trajectory:
        if step.tool_results:
            tools.setdefault(step.step_idx, [call.name for call in step.tool_results])
    records = []
    for segment in segments:
        cache = segment["rollout_cache"]
        logprobs = cache.get("response_logprobs") or []
        mask = cache.get("response_mask") or []
        if not logprobs:
            continue
        for turn, start, end in cache.get("turn_spans") or []:
            # the span alone is the generated run; the mask is the second reading of the same fact
            surprisal = [-lp for lp, m in zip(logprobs[start:end], mask[start:end], strict=False) if m]
            if not surprisal:
                continue
            records.append({
                "turn": int(turn),
                "entropy": sum(surprisal) / len(surprisal),
                "tokens": len(surprisal),
                "tools": tools.get(int(turn), []),
            })
    for record in records:
        record["turns"] = len(records)
    return records


def reward_metrics(reward_result: dict, source_edited: float) -> dict[str, float]:
    """The reward's own health flags, per trajectory.

    ``empty_patch`` and ``empty_patch_after_source_edit`` are absent when the reward did not report the flag:
    defaulting it to False would read a prediction that was never extracted as an agent that
    changed nothing, and the step metrics take an absent key as never measured.
    """
    out = {
        "eval_completed": float(bool(reward_result.get("eval_completed", True))),
        "patch_apply_failed": float(bool(reward_result.get("patch_apply_failed", False))),
    }
    for flag in ("eval_timed_out", "repo_missing"):
        if flag in reward_result:
            out[AGENT_METRIC_PREFIX + flag] = float(bool(reward_result[flag]))
    if "empty_patch" in reward_result:
        out["empty_patch"] = float(bool(reward_result["empty_patch"]))
        # source was edited and none of it reached the graded patch: scored as an ordinary
        # wrong answer, so it biases every number the run reports
        out["empty_patch_after_source_edit"] = float(out["empty_patch"] > 0 and source_edited > 0)
    if "feedback_render_failed" in reward_result:
        out["feedback_render_failed"] = float(bool(reward_result["feedback_render_failed"]))
    return out


def setup_metrics(attempts: int) -> dict[str, float]:
    """Per-trajectory setup counters, reported like the behaviour ones: never conditional, so a
    pooled retry rate is the ratio of two step means. A run where every rollout needed a second
    sandbox is otherwise indistinguishable from a healthy one."""
    return {
        f"{AGENT_METRIC_PREFIX}setup_attempts": float(attempts),
        f"{AGENT_METRIC_PREFIX}setup_retried": float(attempts > 1),
    }


def derived_episode_timeout(
    max_turns: int, max_tokens: int, action_timeout: float, attached_kill_timeout: float
) -> float:
    """The backstop when ``interaction.episode_timeout`` is unset: every turn at the bounds its own
    calls already have, a generate of ``max_tokens`` and a command held to the kill wall."""
    return max_turns * (generation_timeout(max_tokens) + action_timeout + attached_kill_timeout)


def row_config(base_config: dict, tools_kwargs: dict | None, validate: bool = False) -> dict:
    """One row's effective config, before the model block: the row's ``tools_kwargs`` deep-merged
    over the agent yaml, then ``validation_overrides`` over both on a validation rollout."""
    tools_kwargs = tools_kwargs or {}
    if "model" in tools_kwargs:
        raise ValueError(
            "tools_kwargs.model is reserved; the model config is always "
            "derived from the rollout config and cannot be overridden "
            "per-sample. Remove `model` from your dataset's tools_kwargs."
        )
    config_dict = _deep_merge(base_config, tools_kwargs)
    # Validation rollouts deep-merge `validation_overrides` (from the agent YAML)
    # over the effective config: val limits live explicitly next to the train
    # knobs instead of silently sharing them. Applied after the per-sample merge
    # so a dataset row can never lose its env/reward identity to an override.
    if validate and isinstance(config_dict.get("validation_overrides"), dict):
        config_dict = _deep_merge(config_dict, config_dict["validation_overrides"])

    unknown = sorted(set(config_dict) - AGENT_CONFIG_KEYS)
    if unknown:
        hints = [
            f"{key} (did you mean {m[0]}?)" if (m := difflib.get_close_matches(key, AGENT_CONFIG_KEYS, 1)) else key
            for key in unknown
        ]
        raise ValueError(
            f"Unknown top-level agent config key(s): {', '.join(hints)}. "
            f"Known keys: {', '.join(sorted(AGENT_CONFIG_KEYS))}"
        )
    return config_dict


def _deep_merge(base: dict, overrides: dict) -> dict:
    """Recursively merge ``overrides`` on top of ``base``, returning a new dict.

    - Nested dicts are merged key-wise (``overrides`` wins on conflicts).
    - Lists and all non-dict types are replaced wholesale (no element-wise merge).
    - An empty dict in ``overrides`` is a no-op for that key (use ``None`` to clear).
    - ``base`` is never mutated.
    """
    if not isinstance(base, dict) or not isinstance(overrides, dict):
        return overrides
    result = dict(base)
    for k, v in overrides.items():
        if isinstance(v, dict) and isinstance(result.get(k), dict):
            result[k] = _deep_merge(result[k], v)
        else:
            result[k] = v
    return result


# trace root; token-id I/O omitted (huge payloads)
register_langfuse_op("UniAgentLoop.run", no_io=True, as_type="agent", root=True, name="agent_loop")


def _dummy_token_id(tokenizer) -> int:
    token_id = getattr(tokenizer, "pad_token_id", None)
    if token_id is None:
        token_id = getattr(tokenizer, "eos_token_id", None)
    if isinstance(token_id, list):
        token_id = token_id[0] if token_id else 0
    return 0 if token_id is None else token_id


def _turn_table(interaction_result: dict) -> tuple[list[dict], str, int]:
    """The reflector's view of a trajectory, one entry per turn in step order, with its termination and step count.
    The cap and stuck exits append a sentinel under the last real step's index, and a turn lives in exactly one
    segment's spans, so the union ordered by step is the full table."""
    trajectory = interaction_result.get("trajectory") or []
    steps = {}
    for step in trajectory:
        steps.setdefault(step.step_idx, step)
    segments = interaction_result.get("segments") or [{"rollout_cache": interaction_result["rollout_cache"]}]
    turns = sorted(
        (
            {
                "step": step_idx,
                "tokens": end - start,
                "response": steps[step_idx].response,
                "tools": [
                    {"name": r.name, "action": r.action, "observation": r.observation}
                    for r in steps[step_idx].tool_results
                ],
                "format_error": steps[step_idx].format_error,
            }
            for segment in segments
            for step_idx, start, end in segment["rollout_cache"].get("turn_spans") or []
            if step_idx in steps
        ),
        key=lambda turn: turn["step"],
    )
    return turns, _termination(trajectory), len(steps)


def _termination(trajectory) -> str:
    """Terminal status of a trajectory: the last step's abnormal exit_reason, else finished/max_turns."""
    last = trajectory[-1] if trajectory else None
    return (
        last.exit_reason
        if last is not None and last.exit_reason not in ("", "turn_done")
        else ("finished" if last is not None and last.done else "max_turns")
    )


class UniAgentLoop(AgentLoopBase):
    _semaphore: asyncio.Semaphore | None = None
    # Cached (num_hidden_layers, num_experts_per_tok) of the rollout model. Used to
    # synthesize a zero ``routed_experts`` for failed/empty trajectories when router
    # replay (R3) is enabled. ``None`` after resolution means no replay tensor is needed
    # (replay disabled or the model is dense / not MoE).
    _routing_replay_shape: tuple[int, int] | None = None
    _routing_replay_resolved: bool = False

    @rollout_trace_op
    async def run(self, sampling_params: dict[str, Any], **kwargs) -> list[AgentLoopOutput]:
        from verl.utils.debug_breakpoints import should_break

        if should_break("agent_run"):
            breakpoint()

        self.run_id = str(uuid.uuid4())
        self.logger = get_logger("agent-loop", run_id=self.run_id)
        self.setup_attempts = 0
        self.group = None
        self._group_published = False
        self.global_steps = kwargs.get("global_steps")
        try:
            config_dict = self._init_rollout(sampling_params, **kwargs)
            self.group = self._task_group(config_dict, kwargs)
        except Exception as e:
            # no sandbox exists yet, so a bad row costs its own masked row, not the step
            return [await self._failed_output("agent_loop_failed", e)]

        validate = bool(kwargs.get("validate"))
        deferred = None
        async with self._semaphore:
            setup_done = False
            try:
                add_file_handler(self.output_dir / "run.log", self.run_id)

                self.logger.info(f"model name: {self.config.actor_rollout_ref.model.path}")
                self.logger.info(f"sampling_params: {sampling_params}")
                self.logger.info(f"environment config: {config_dict['env']}")
                self.logger.info(f"tools config: {config_dict['tools']}")
                self.logger.info(f"interaction config: {config_dict['interaction']}")
                self.logger.info(f"mask_abnormal_exit_traj: {self.mask_abnormal_exit_traj}")
                self.logger.info(f"output_dir: {self.output_dir}")
                # cap the setup phase: one wedged env.start would stall the whole gathered step
                setup_timeout = config_dict.get("setup_timeout", 300)
                setup_retries = config_dict.get("setup_retries", 2)
                with rollout_trace_span("rollout", as_type="chain") as rollout_span:
                    env_setup_t0 = time.perf_counter()
                    with rollout_trace_span(
                        "env_setup", metadata={"image": self.identity["image"], "timeout_s": setup_timeout}
                    ) as env_span:
                        await self._start_env(config_dict, setup_timeout, setup_retries)
                        if env_span is not None:
                            env_span.update(
                                output={"status": "ready", "attempts": self.setup_attempts,
                                        "tools_installed": len(self.tools_manager.tools)},
                                metadata={"retried": self.setup_attempts > 1},
                            )

                    setup_done = True
                    env_setup_s = time.perf_counter() - env_setup_t0
                    interaction_result = await self._run_interaction()
                    interaction_result["metrics"] = dict(
                        interaction_result.get("rollout_cache", {}).get("metrics", {})
                    )
                    # env setup and reward run outside the turn loop, so they are invisible in
                    # execution_time; without them a trajectory's wall clock cannot be accounted for
                    interaction_result["metrics"]["env_setup"] = env_setup_s
                    interaction_result["metrics"]["loop_wall"] = interaction_result.get("execution_time", 0.0)
                    behaviour = behaviour_metrics(interaction_result["trajectory"])
                    interaction_result["metrics"].update({
                        AGENT_METRIC_PREFIX + name: value for name, value in behaviour.items()
                    })
                    interaction_result["metrics"].update(setup_metrics(self.setup_attempts))
                    if rollout_span is not None:
                        trajectory = interaction_result.get("trajectory") or []
                        rollout_span.update(
                            output={"turns": len(trajectory), "termination": _termination(trajectory)}
                        )

                # a command the agent left attached would swallow reward-side session
                # commands until their timeout; free the session before reward runs
                if setup_done:
                    try:
                        await self.env.clear_attached()
                    except Exception as e:
                        self.logger.warning(f"Failed to clear attached command at loop end: {e}")

                # interaction environment should be visible to the reward spec
                if self.reward_spec is not None:
                    if should_break("reward"):
                        breakpoint()
                    reward_t0 = time.perf_counter()
                    with rollout_trace_span("reward", as_type="evaluator") as reward_span:
                        reward_score, reward_result = await self.reward_spec.compute_reward(
                            interaction_result=interaction_result,
                            env_config=config_dict["env"],
                        )
                        if reward_span is not None:
                            reward_span.update(
                                output={
                                    "reward_score": reward_score,
                                    "resolved": (reward_result or {}).get("resolved")
                                    if isinstance(reward_result, dict)
                                    else None,
                                }
                            )
                    interaction_result["metrics"]["reward_eval"] = time.perf_counter() - reward_t0
                    if isinstance(reward_result, dict):
                        # reward_eval covers the sibling container end to end; this is the
                        # test run alone, so the difference is what its setup cost
                        if reward_result.get("eval_execution_time") is not None:
                            interaction_result["metrics"]["eval_execution"] = float(
                                reward_result["eval_execution_time"]
                            )
                        interaction_result["metrics"].update(
                            reward_metrics(reward_result, behaviour["source_edited"])
                        )
                    interaction_result["reward_score"] = reward_score
                    rollout_trace_score("reward", float(reward_score), data_type="NUMERIC")
                    if isinstance(reward_result, dict):
                        interaction_result["reward_extra_info"] = reward_result.get("reward_extra_info", {})
                        if "resolved" in reward_result:
                            interaction_result["resolved"] = bool(reward_result["resolved"])
                            rollout_trace_score(
                                "resolved", int(interaction_result["resolved"]), data_type="BOOLEAN"
                            )
                        # trace-only: the feedback text rides its own feedback_render span
                        interaction_result["graded_patch"] = reward_result.get("patch")
                else:
                    self.logger.warning("No reward spec is provided, reward score will be set to -100")
                    interaction_result["reward_score"] = -100

                if self.group is None:
                    output = await self._finish(interaction_result, config_dict, validate)
                else:
                    # a failure waits for its task's other attempts, which may still need this slot
                    deferred = interaction_result
            except Exception as e:
                if isinstance(e, EpisodeTimeoutError):
                    exit_reason = "episode_timeout"
                elif not setup_done and isinstance(e, TimeoutError):
                    exit_reason = "setup_timeout"
                else:
                    exit_reason = "agent_loop_failed"
                output = [await self._failed_output(exit_reason, e)]
                await self._publish_lost()
            finally:
                try:
                    await self.env.close()
                finally:
                    # off the event loop: removing the sink blocks until its writer thread drains into run.log
                    try:
                        await asyncio.to_thread(cleanup_handlers, self.run_id)
                    except Exception as e:
                        self.logger.warning(f"could not remove the run log sink: {e!r}")
        if deferred is not None:
            try:
                add_file_handler(self.output_dir / "run.log", self.run_id)
                output = await self._finish(deferred, config_dict, validate)
            except Exception as e:
                output = [await self._failed_output("agent_loop_failed", e)]
            finally:
                await self._publish_lost()
                try:
                    await asyncio.to_thread(cleanup_handlers, self.run_id)
                except Exception as e:
                    self.logger.warning(f"could not remove the run log sink: {e!r}")
        return output

    async def _finish(self, interaction_result: dict, config_dict: dict, validate: bool) -> list[AgentLoopOutput]:
        """The graded trajectory's hints, trace outcome, dump and training rows."""
        reflect_t0 = time.perf_counter()
        interaction_result["turn_hints"] = await self._maybe_reflect(interaction_result, config_dict, validate=validate)
        interaction_result["metrics"]["reflect"] = time.perf_counter() - reflect_t0
        self._record_trace_outcome(interaction_result)
        await self._dump_interaction_result(interaction_result)
        return await self.convert_to_agent_output(interaction_result)

    def _task_group(self, config_dict: dict, kwargs: dict) -> TaskGroup | None:
        """The meeting point of this attempt's task when its reflector writes a digest, reads a successful sibling or
        reflects all-fail tasks only; None otherwise."""
        block = config_dict.get("reflection")
        if not block or kwargs.get("validate"):
            return None
        config = build_reflection_config(block)
        if not config.enabled or (getattr(config, "digest_call", None) is None and not config.all_fail_only
                                  and not getattr(config, "reads_successes", False)):
            return None
        size = int(self.config.actor_rollout_ref.rollout.n)
        if size < 2 or not kwargs.get("uid"):
            raise ValueError(
                f"a digest call, a success_hints call or all_fail_only reads a task's other attempts: rollout.n is "
                f"{size}, uid {kwargs.get('uid')!r}"
            )
        return TaskGroup(Path(config_dict["log_dir"]) / "groups" / str(kwargs["uid"]), size, self.run_id)

    async def _run_interaction(self) -> dict:
        """The turn loop under the episode's wall-clock backstop."""
        interaction, model = self.interaction, self.chat_model
        budget = interaction.episode_timeout or derived_episode_timeout(
            interaction.max_turns,
            model.max_completion_tokens or model.max_model_len,
            interaction.action_timeout,
            interaction.attached_kill_timeout,
        )
        try:
            async with asyncio.timeout(budget) as deadline:
                return await interaction.run()
        except TimeoutError as e:
            if not deadline.expired():
                raise
            raise EpisodeTimeoutError(f"the turn loop outlived its {budget:.0f}s backstop") from e

    def _init_rollout(self, sampling_params: dict[str, Any], **kwargs) -> dict:
        """Everything a rollout builds from its row before it holds a slot; returns the effective config."""
        config_dict = self._init_config(sampling_params, **kwargs)
        self.mask_abnormal_exit_traj = config_dict.get("mask_abnormal_exit_traj", False)
        # When the reward spec emits feedback, keep a consistent ``reward_extra_info``
        # column (with a ``feedback`` key) on every output so downstream batching
        # sees uniform keys.
        self.emit_feedback = bool(((config_dict.get("reward") or {}).get("feedback") or {}).get("enabled", False))
        global_concurrent = config_dict.get("concurrency", 512)
        num_workers = self.config.actor_rollout_ref.rollout.agent.num_workers
        worker_concurrent = max(global_concurrent // num_workers, 1)
        if UniAgentLoop._semaphore is None:
            UniAgentLoop._semaphore = asyncio.Semaphore(worker_concurrent)

        # init chat model, tools manager and environment
        self.chat_model = self._init_chat_model(config_dict["model"])
        self.tools_manager = self._init_tools_manager(
            tools_config_list=config_dict["tools"],
            parser=config_dict.get("tool_parser", "qwen3_coder"),
        )
        self.skills_manager = self._init_skills_manager(config_dict.get("skills"))
        self.condenser, condense_policy = self._init_condense(config_dict.get("condense"))
        self.env = self._init_env(config_dict["env"])
        self.output_dir = Path(config_dict["log_dir"]) / self.run_id
        messages = opening_messages(
            config_dict.get("prompts"), kwargs.get("raw_prompt"), kwargs.get("extra_info")
        )
        self.opening_messages = messages
        self.interaction = AgentInteraction(
            run_id=self.run_id,
            env=self.env,
            model=self.chat_model,
            tools_manager=self.tools_manager,
            messages=messages,
            skills_manager=self.skills_manager,
            condenser=self.condenser,
            **condense_policy,
            **config_dict["interaction"],
        )
        if config_dict["reward"] is not None:
            reward_config = {
                **config_dict["reward"],
                "run_id": self.run_id,
                "env": self.env,
            }
            self.reward_spec = load_reward_spec(reward_config)
        else:
            self.reward_spec = None

        # trace identity up front: survives even if the final outcome update is lost on kill
        task_text = next((m.get("content", "") for m in messages if m.get("role") == "user"), "")
        reward_meta = (config_dict.get("reward") or {}).get("metadata") or {}
        image = ((config_dict.get("env") or {}).get("deployment") or {}).get("image")
        identity = {
            "run_id": self.run_id,
            "uid": kwargs.get("uid"),
            "data_source": kwargs.get("data_source"),
            "instance_id": reward_meta.get("instance_id"),
            "image": image,
            **model_identity(self.config.actor_rollout_ref.model.path),
            "global_steps": None if self.global_steps is None else int(self.global_steps),
            # the rollout's index among its task's attempts
            "attempt": None if kwargs.get("session_id") is None else int(kwargs["session_id"]),
        }
        self.identity = identity
        rollout_trace_update_trace(
            input=task_text or None, metadata={k: v for k, v in identity.items() if v is not None}
        )
        rollout_trace_update_span(
            input={
                "model": self.config.actor_rollout_ref.model.path,
                "image": image,
                "max_turns": (config_dict.get("interaction") or {}).get("max_turns"),
                "tools": [t.get("name") for t in config_dict.get("tools") or [] if isinstance(t, dict)],
            }
        )
        return config_dict

    async def _start_env(self, config_dict: dict, setup_timeout: float, setup_retries: int) -> None:
        """Start the sandbox and install the tools, rebuilding the sandbox after a failed attempt.

        Setup is idempotent (each attempt builds a fresh sandbox), so a transient infrastructure
        stall must not cost the rollout: one node-wide ~2min freeze killed 7 in-flight rollouts at
        the same instant, each scored 0 for something the agent never saw. ``self.setup_attempts``
        counts the attempts so far, which a setup that gives up still reports.
        """
        for attempt in range(setup_retries + 1):
            self.setup_attempts = attempt + 1
            try:
                async with asyncio.timeout(setup_timeout):
                    await self.env.start(network_jail=self.env.network_jail)

                    # tools schemas should be visible to the model
                    # to generate correct tool call format in response.
                    # declare_tools=false suppresses the template's tool
                    # block for scaffolds whose system prompt documents
                    # the tools inline; declaring them twice would also
                    # advertise a call format the model was not trained on.
                    self.chat_model.set_tools_schemas(
                        self.tools_manager.tools_schemas
                        if config_dict.get("declare_tools", True)
                        else None
                    )
                    await self.env.install_tools(self.tools_manager.tools)
                    if self.skills_manager is not None:
                        await self.env.install_skills(self.skills_manager)
                        self.interaction.inject_skills_manifest()
                self.env.guard_memory()
                return
            except Exception as e:
                if attempt == setup_retries:
                    raise
                self.logger.error(
                    f"env setup failed ({type(e).__name__}: {e}); rebuilding the "
                    f"sandbox, attempt {attempt + 2}/{setup_retries + 1}"
                )
                try:
                    # bounded: a stalled node can hang teardown too, and that
                    # time is outside the per-attempt budget
                    async with asyncio.timeout(30):
                        await self.env.close()
                except Exception as close_err:
                    self.logger.warning(f"could not close the broken sandbox: {close_err}")
                self.env = self._init_env(config_dict["env"])
                self.interaction.env = self.env
                if self.reward_spec is not None:
                    self.reward_spec.env = self.env

    async def _failed_output(self, exit_reason: str, error: Exception | None = None) -> AgentLoopOutput:
        """The dummy row of a trajectory that produced no result; a sandbox that never came up
        still counts in the setup retry rate.

        Building that row renders the conversation, so it can fail too: a 1-token masked row
        (``build_failed``) is the floor, since an exception here would cost the whole step.
        """
        if error is not None:
            self.logger.critical(f"Agent loop failed before producing interaction result [{exit_reason}]: {error!r}")
            outcome = {"termination": exit_reason}
            rollout_trace_update_trace(output=outcome, metadata={"outcome": outcome})
        metrics = setup_metrics(self.setup_attempts) if self.setup_attempts else {}
        try:
            return await self._build_empty_agent_output(exit_reason=exit_reason, metrics=metrics)
        except Exception as e:
            self.logger.critical(f"Could not build the dummy row for {exit_reason}; shipping build_failed: {e!r}")
            cause = {"failed_exit_reason": exit_reason, "failure": repr(error) if error is not None else None}
            outcome = {"termination": "build_failed", **cause}
            rollout_trace_update_trace(output=outcome, metadata={"outcome": outcome})
            return self._minimal_failed_output(metrics, cause)

    def _minimal_failed_output(self, metrics: dict, cause: dict | None = None) -> AgentLoopOutput:
        """One masked dummy token for prompt and response, built from nothing a rollout sets.

        ``cause`` is why the rollout failed in the first place, which ``build_failed`` would
        otherwise overwrite everywhere but the worker log.
        """
        token_id = _dummy_token_id(self.tokenizer)
        extra_fields = {
            **(cause or {}),
            "traj_exit_reason": "build_failed",
            "timings": dict(metrics),
            "turn_spans": [],
            "turn_hints": [],
            "global_steps": 0,
            "min_global_steps": 0,
            "max_global_steps": 0,
        }
        if getattr(self, "emit_feedback", False):
            extra_fields["reward_extra_info"] = {"feedback": None}
        return AgentLoopOutput(
            prompt_ids=[token_id],
            response_ids=[token_id],
            response_mask=[0],
            response_logprobs=[0.0],
            multi_modal_data={},
            reward_score=0,
            num_turns=0,
            metrics={},
            extra_fields=extra_fields,
        )

    def _store_reflection_request(self, reflection: dict, request: dict) -> str:
        """A deferred failure's reflector call, made by the trainer once the step's rollouts are done: its inputs, the
        reflector config and the record the call appends to, beside the rollout's own result."""
        path = self.output_dir / "reflection_request.json.gz"
        body = {"reflection": reflection, "request": request, "identity": self.identity, "run_id": self.run_id,
                "record_path": str(self.output_dir / "reflection.jsonl.gz")}
        tmp = path.with_name(path.name + ".tmp")
        with gzip.open(tmp, "wt", encoding="utf-8") as fh:
            json.dump(body, fh, ensure_ascii=False, default=str)
        tmp.replace(path)
        return str(path)

    async def _maybe_reflect(self, interaction_result: dict, config_dict: dict, validate: bool) -> dict[int, str]:
        """Run whole-trajectory hindsight reflection when enabled; returns {step_idx: hint}."""
        reflector = None
        try:
            if not config_dict.get("reflection"):
                return {}
            config = build_reflection_config(config_dict["reflection"])
            if not config.enabled or validate:
                return {}
            # before the group's bookkeeping: every attempt of a task shares the step, so none waits on a sibling
            step = getattr(self, "global_steps", None)
            if config.last_step is not None and step is not None and int(step) > config.last_step:
                return {}
            group = getattr(self, "group", None)
            if group is not None:
                await self._publish_attempt(group, interaction_result)
            if config.failed_only and interaction_result.get("reward_score"):
                return {}
            # hinting a trajectory whose eval never ran would teach against an unknown label
            if (interaction_result.get("metrics") or {}).get("eval_completed", 1.0) < 1.0:
                return {}
            # SWE-smith's dataset `patch` is the diff that *introduced* the bug, so the env
            # captures the real fix at setup; benchmarks whose `patch` is already the solution
            # (SWE-bench) leave privileged_setup_cmd unset and fall through to it.
            gold = getattr(self.env, "privileged_context", "") or (
                ((config_dict.get("reward") or {}).get("metadata") or {}).get("patch") or ""
            )
            feedback = (interaction_result.get("reward_extra_info") or {}).get("feedback") or ""
            task = next(
                (m.get("content", "") for m in interaction_result.get("messages") or [] if m.get("role") == "user"),
                "",
            )
            turns, termination, n_steps = _turn_table(interaction_result)
            # the row is masked, and the reflector would wait on the same engine
            if termination in config.skip_exit_reasons or termination in ENGINE_EXITS:
                return {}
            resolved = bool(interaction_result.get("resolved"))
            outcome = (
                f"resolved: {resolved} | reward: {interaction_result.get('reward_score')} | "
                f"termination: {termination} | turns: {n_steps}"
            )
            if not turns:
                return {}
            from verl.utils.debug_breakpoints import should_break

            if should_break("reflection"):
                breakpoint()
            metrics = interaction_result.setdefault("metrics", {})
            successes = None
            if group is not None:
                successes = await self._group_wait(group, metrics)
                if config.all_fail_only:
                    metrics[AGENT_METRIC_PREFIX + "reflect_skipped"] = float(bool(successes))
                    if successes:
                        return {}
            if getattr(config, "deferred", False):
                request = {"task": task, "turns": turns, "gold": gold, "feedback": feedback, "outcome": outcome,
                           "agent_patch": (interaction_result.get("reward_extra_info") or {}).get("agent_patch") or ""}
                if group is not None and config.reads_successes:
                    request["success"] = (closest_success(request["agent_patch"], turns, await group.attempts(successes))
                                          if successes else None)
                interaction_result["reflection_request"] = await asyncio.to_thread(
                    self._store_reflection_request, config_dict["reflection"], request)
                metrics[AGENT_METRIC_PREFIX + "reflect_deferred"] = 1.0
                return {}
            # the health fractions average only over rows that carry a key, so the 0 is written too
            metrics["reflect_failed"] = 0.0
            reflector = load_reflector(
                self.chat_model, config, run_id=self.run_id,
                record_path=self.output_dir / "reflection.jsonl.gz", identity=self.identity)
            extra = {}
            if group is not None and getattr(config, "digest_call", None) is not None:
                extra["digest"] = await self._group_digest(group, reflector, task, gold, successes, metrics)
            if group is not None and getattr(config, "reads_successes", False):
                patch = (interaction_result.get("reward_extra_info") or {}).get("agent_patch") or ""
                extra["success"] = closest_success(patch, turns, await group.attempts(successes)) if successes else None
                metrics[AGENT_METRIC_PREFIX + "reflect_success"] = float(extra["success"] is not None)
            hints = await reflector.reflect_trajectory(
                task=task,
                turns=turns,
                gold=gold,
                feedback=feedback,
                outcome=outcome,
                agent_patch=(interaction_result.get("reward_extra_info") or {}).get("agent_patch") or "",
                **extra,
            )
            metrics.update({AGENT_METRIC_PREFIX + k: v for k, v in reflector.call_metrics().items()})
            metrics["reflect_empty"] = float(not hints)
            return hints
        except Exception as e:  # hints are optional supervision; never kill the rollout over them
            self.logger.critical(f"Reflection failed; continuing without hints: {e!r}")
            # hinted, empty and failed are exclusive and cover every reflected trajectory
            metrics = interaction_result.setdefault("metrics", {})
            metrics["reflect_failed"], metrics["reflect_empty"] = 1.0, 0.0
            if reflector is not None:
                metrics.update({AGENT_METRIC_PREFIX + k: v for k, v in reflector.call_metrics().items()})
            return {}

    async def _publish_attempt(self, group: TaskGroup, interaction_result: dict) -> None:
        """This attempt's outcome to its task's group, a success's turn table and patch with it; a sibling would
        otherwise wait for it until the backstop, so a failed write is logged, never raised."""
        self._group_published = True
        try:
            turns, termination, _ = _turn_table(interaction_result)
            eval_completed = (interaction_result.get("metrics") or {}).get("eval_completed", 1.0) >= 1.0
            success = (bool(interaction_result.get("reward_score")) and eval_completed
                       and termination not in ENGINE_EXITS and bool(turns))
            patch = (interaction_result.get("reward_extra_info") or {}).get("agent_patch") or ""
            await group.publish(success, {"turns": turns, "agent_patch": patch} if success else None)
        except Exception as e:
            self.logger.critical(f"Could not publish the attempt to its task group: {e!r}")
            try:
                await group.publish(success=False)
            except Exception:
                pass

    async def _publish_lost(self) -> None:
        """An attempt that ends before publishing its outcome counts as no success, so its siblings stop waiting."""
        if self.group is None or self._group_published:
            return
        self._group_published = True
        try:
            await self.group.publish(success=False)
        except Exception as e:
            self.logger.critical(f"Could not publish the lost attempt to its task group: {e!r}")

    async def _group_wait(self, group: TaskGroup, metrics: dict) -> list:
        """This failure's task's successes once every attempt has written its outcome, or at the backstop."""
        wait_t0 = time.perf_counter()
        successes, written, complete = await group.wait(GROUP_WAIT_S)
        metrics[AGENT_METRIC_PREFIX + "reflect_group_wait"] = time.perf_counter() - wait_t0
        metrics[AGENT_METRIC_PREFIX + "reflect_group_complete"] = float(complete)
        metrics[AGENT_METRIC_PREFIX + "reflect_group_successes"] = float(len(successes))
        if not complete:
            self.logger.warning(f"Task group incomplete after {GROUP_WAIT_S:.0f} s: {written} of {group.size} attempts")
        return successes

    async def _group_digest(
        self, group: TaskGroup, reflector, task: str, gold: str, successes: list, metrics: dict
    ) -> str | None:
        """The digest of this failure's task, written by the first failure to claim it; None when no attempt
        succeeded or the digest could not be had."""
        digest = None
        if successes:
            async def write() -> str:
                attempts = await group.attempts(successes[:MAX_DIGEST_SUCCESSES])
                return await reflector.write_digest(task=task, gold=gold, successes=attempts)

            digest, error, wrote = await group.digest(write, DIGEST_WAIT_S)
            if error:
                self.logger.warning(f"Task digest {'not written' if wrote else 'not read'}: {error}")
        metrics[AGENT_METRIC_PREFIX + "reflect_digest"] = float(bool(digest))
        return digest

    async def _build_empty_agent_output(self, exit_reason: str, metrics: dict | None = None) -> AgentLoopOutput:
        self.chat_model.set_tools_schemas(self.tools_manager.tools_schemas)
        rollout_cache = await self.chat_model.prepare_rollout_cache(self.interaction.messages)
        prompt_ids = rollout_cache["prompt_ids"]
        max_prompt_length = self.config.actor_rollout_ref.rollout.prompt_length
        if len(prompt_ids) > max_prompt_length:
            prompt_ids = prompt_ids[:max_prompt_length]

        dummy_token_id = _dummy_token_id(self.tokenizer)

        max_response_length = self.config.actor_rollout_ref.rollout.response_length
        dummy_response_length = min(512, max_response_length)

        extra_fields = dict(rollout_cache.get("extra_fields") or {})
        extra_fields["traj_exit_reason"] = exit_reason
        extra_fields["raw_prompt"] = self.opening_messages
        extra_fields["timings"] = {k: float(v) for k, v in (metrics or {}).items() if isinstance(v, (int, float))}
        if getattr(self, "emit_feedback", False):
            extra_fields["reward_extra_info"] = {"feedback": None}
        extra_fields["turn_spans"] = []
        extra_fields["turn_hints"] = []
        extra_fields["global_steps"] = 0
        extra_fields["min_global_steps"] = 0
        extra_fields["max_global_steps"] = 0

        return AgentLoopOutput(
            prompt_ids=prompt_ids,
            response_ids=[dummy_token_id] * dummy_response_length,
            response_mask=[0] * dummy_response_length,
            response_logprobs=[0.0] * dummy_response_length,
            routed_experts=self._synth_failed_routed_experts(dummy_response_length),
            multi_modal_data={},
            reward_score=0,
            num_turns=0,
            metrics={},
            extra_fields=extra_fields,
        )

    def _synth_failed_routed_experts(self, length: int) -> np.ndarray | None:
        """Synthesize a zero ``routed_experts`` of shape ``(length, num_layers, top_k)``."""
        shape = self._get_routing_replay_shape()
        if shape is None:
            return None
        num_layers, top_k = shape
        return np.zeros((length, num_layers, top_k), dtype=np.int64)

    def _get_routing_replay_shape(self) -> tuple[int, int] | None:
        """Resolve and cache ``(num_hidden_layers, num_experts_per_tok)`` for the rollout
        model. Returns ``None`` if rollout routing replay is off or the model has no
        experts. The HF config is loaded at most once per worker process."""
        rollout_cfg = self.config.actor_rollout_ref.rollout
        if not bool(getattr(rollout_cfg, "enable_rollout_routing_replay", False)):
            return None
        cls = UniAgentLoop
        if not cls._routing_replay_resolved:
            from transformers import AutoConfig

            model_path = self.config.actor_rollout_ref.model.path
            model_cfg = AutoConfig.from_pretrained(model_path, trust_remote_code=True)
            # Newer Qwen3 nests MoE fields under ``text_config``; older configs keep them
            # at the top level. ``... or 0`` guards against fields explicitly set to None.
            text_cfg = getattr(model_cfg, "text_config", None) or model_cfg
            num_layers = int(getattr(text_cfg, "num_hidden_layers", 0) or 0) or int(
                getattr(model_cfg, "num_hidden_layers", 0) or 0
            )
            top_k = int(getattr(text_cfg, "num_experts_per_tok", 0) or 0) or int(
                getattr(model_cfg, "num_experts_per_tok", 0) or 0
            )
            cls._routing_replay_shape = (num_layers, top_k) if num_layers > 0 and top_k > 0 else None
            cls._routing_replay_resolved = True
            self.logger.info(f"routed_experts replay shape resolved: {cls._routing_replay_shape}")
        return cls._routing_replay_shape

    def _record_trace_outcome(self, interaction_result: dict) -> None:
        """Publish the loop outcome as the trace output (+ filterable metadata)."""
        trajectory = interaction_result.get("trajectory") or []
        segments = interaction_result.get("segments")
        outcome = {
            "reward_score": interaction_result.get("reward_score"),
            "resolved": bool(interaction_result.get("resolved")),
            "termination": _termination(trajectory),
            "turns": len(trajectory),
            "condensations": max(len(segments) - 1, 0) if segments else 0,
            "hinted_turns": len(interaction_result.get("turn_hints") or {}),
        }
        patch = interaction_result.get("graded_patch")
        # the diff goes in the output only: metadata stays scalar so it remains filterable
        output = dict(outcome, patch=trace_clip(patch, TRACE_PATCH_CHARS)) if patch else outcome
        rollout_trace_update_trace(output=output, metadata={"outcome": outcome})

    async def _dump_interaction_result(self, interaction_result: dict) -> None:
        """Best effort, off the event loop: a slow or failing write on the shared filesystem
        must neither stall the other rollouts nor turn a scored one into a failed row."""
        try:
            await asyncio.to_thread(self._save_interaction_result, interaction_result)
        except Exception as e:
            self.logger.error(f"Rollout dump not written to {self.output_dir}: {e!r}")

    def _save_interaction_result(self, interaction_result: dict):
        self.output_dir.mkdir(parents=True, exist_ok=True)
        # rollout_cache: binary pickle for fast I/O (no readability needed)
        with (self.output_dir / "rollout_cache.pkl").open("wb") as f:
            pickle.dump(interaction_result["rollout_cache"], f, protocol=pickle.HIGHEST_PROTOCOL)
        # A condensation starts a new segment, and each segment becomes its own training row, so a
        # turn's tokens live in exactly one grid. rollout_cache above is only the final buffer;
        # without the rest, offline scoring of a hint on an earlier turn has nothing to score against.
        segments = interaction_result.get("segments") or []
        segments = [seg for seg in segments if len(seg["rollout_cache"].get("response_mask", [])) > 0]
        if len(segments) > 1:
            grids = [{f: seg["rollout_cache"].get(f) for f in SEGMENT_GRID_FIELDS} for seg in segments]
            with (self.output_dir / "segment_grids.pkl").open("wb") as f:
                pickle.dump(grids, f, protocol=pickle.HIGHEST_PROTOCOL)
        # rest: readable JSON
        save_content = {
            "trajectory": [s.model_dump() for s in interaction_result["trajectory"]],
            "execution_time": interaction_result["execution_time"],
            "messages": interaction_result["messages"],
            "metrics": interaction_result.get("metrics", {}),
            "reward_score": interaction_result.get("reward_score", None),
            "resolved": interaction_result.get("resolved"),
            # Everything downstream analysis needs, so a rollout log is self-describing and
            # offline tooling never has to reconstruct it from a trace backend that may have
            # dropped events. Written on the training filesystem, never in the agent's sandbox.
            "identity": getattr(self, "identity", {}),
            "reward_extra_info": interaction_result.get("reward_extra_info") or {},
            # the reflector's reference fix, by the same fallback
            "gold_patch": getattr(self.env, "privileged_context", "")
            or (getattr(getattr(self, "reward_spec", None), "metadata", None) or {}).get("patch")
            or "",
            "turn_hints": interaction_result.get("turn_hints") or {},
        }
        # absent, not empty, on a run that did not ask for log-probs: there is nothing to say
        if records := turn_entropy_records(segments, interaction_result["trajectory"]):
            save_content["turn_entropy"] = records
        (self.output_dir / "interaction_result.json").write_text(
            json.dumps(save_content, ensure_ascii=False, indent=2, default=str),
            encoding="utf-8",
            errors="backslashreplace",
        )

    def _init_config(self, sampling_params: dict[str, Any], **kwargs):
        """Assemble the effective per-run config.

        The config is built from two sources, in priority order (later wins):

        1. **YAML defaults** at ``rollout.agent.agent_loop_config_path``.
           Provides global fields like ``_target_``, ``name``, ``log_dir``,
           ``concurrency``, and any default values for ``env`` / ``tools`` /
           ``interaction`` / ``reward``.
        2. **Per-sample overrides** in ``kwargs["tools_kwargs"]`` (carried in
           the dataset's ``extra_info.tools_kwargs``). Any top-level field is
           overridable here *except* ``model`` (which is always synthesized
           from rollout/server state below). Dicts are deep-merged, so a
           partial override like ``{"env": {"deployment": {"image": "..."}}}``
           leaves everything else in the YAML's ``env`` untouched.

        This supports two usage styles cleanly:

        - **Partial init config** (existing behavior): YAML carries most of
          the config; per-sample ``tools_kwargs`` patches in a few task-
          specific bits (image, reward metadata, etc.).
        - **Full config in the dataset**: the preprocessing script emits a
          fully-specified ``tools_kwargs`` (env + reward + interaction +
          tools + ...); the YAML is then only a thin shell carrying
          ``_target_`` / ``name`` / global knobs.
        """
        agent_loop_config_path = self.config.actor_rollout_ref.rollout.agent.agent_loop_config_path
        assert agent_loop_config_path is not None, "agent_loop_config_path is None"
        resolved_path = resolve_config_path(agent_loop_config_path)
        base_config = yaml.safe_load(Path(resolved_path).read_text())[0]
        config_dict = row_config(base_config, kwargs.get("tools_kwargs"), validate=bool(kwargs.get("validate")))

        rollout_config = self.config.actor_rollout_ref.rollout
        engine_len = (
            rollout_config.max_model_len
            if rollout_config.max_model_len is not None
            else rollout_config.prompt_length + rollout_config.response_length
        )
        # The engine's ceiling and the agent's context budget stop being the same number once a
        # caller needs more room than the agent does. `context_budget` is what the loop and the
        # condenser live within; the engine is served wider so the reflector can use it.
        max_model_len = min(int(config_dict.get("context_budget") or engine_len), engine_len)
        config_dict["model"] = {
            "client": self.server_manager,
            "tokenizer": self.tokenizer,
            "max_model_len": max_model_len,
            "sampling_params": sampling_params,
            "max_completion_tokens": config_dict.get("max_completion_tokens"),
            "chat_template_kwargs": config_dict.get("chat_template_kwargs"),
        }

        if not config_dict.get("reward"):
            config_dict["reward"] = None

        return config_dict

    def _init_chat_model(self, config_dict: dict) -> AgentChatModel:
        chat_model = AgentChatModel(**config_dict)
        return chat_model

    def _init_tools_manager(self, tools_config_list: list[dict], parser: str = "qwen3_coder") -> ToolsManager:
        tools_manager_config = ToolsManagerConfig(tools=tools_config_list, parser=parser)
        return ToolsManager(tools_manager_config=tools_manager_config)

    def _init_skills_manager(self, skills_config: dict | None) -> SkillsManager | None:
        """Build a SkillsManager from per-run config.

        - ``skills_config is None`` or missing: skills system disabled (no
          manifest injection, no container push). Backward-compatible default.
        - ``skills_config`` provided: build a ``SkillsManagerConfig`` and
          scan its ``skills_dir`` for ``<name>/SKILL.md`` subdirectories.
        """
        if not skills_config:
            return None
        cfg = SkillsManagerConfig(**skills_config)
        return SkillsManager.from_config(cfg)

    def _init_condense(self, condense_config: dict | None) -> tuple:
        """Split the per-run ``condense`` config into ``(condenser, policy_kwargs)``.

        Algorithm keys (``name`` + condenser params) build the condenser via the
        registry; budget/retry policy keys (``max_retries`` / ``chars_per_token`` /
        ``margin_tokens`` / ``min_chars``) are routed to ``AgentInteraction``. Absent or
        empty config disables condensation (overflow ends the rollout, as before).
        """
        from uni_agent.interaction.condenser import load_condenser

        cfg = dict(condense_config or {})
        policy_map = {
            "max_retries": "condense_max_retries",
            "chars_per_token": "condense_chars_per_token",
            "margin_tokens": "condense_margin_tokens",
            "min_chars": "condense_min_chars",
        }
        policy = {param: cfg.pop(key) for key, param in policy_map.items() if key in cfg}
        return load_condenser(cfg), policy

    def _init_env(self, config_dict: dict) -> AgentEnv:
        env_config = AgentEnvConfig(**config_dict)
        return AgentEnv(run_id=self.run_id, env_config=env_config)

    async def convert_to_agent_output(self, interaction_result: dict) -> list[AgentLoopOutput]:
        """Convert the interaction result into one AgentLoopOutput per trajectory
        segment. With no condensation there is a single segment == the whole rollout
        (identical to the legacy single-output behavior). All segments share the
        rollout's reward and per-rollout extra fields; each also carries its
        ``segment_index`` / ``num_segments`` and prompt context.
        """
        reward_score = interaction_result.get("reward_score", None)
        trajectory = interaction_result.get("trajectory", [])
        # the cap and stuck sentinels share the last real step's index
        num_turns = len({step.step_idx for step in trajectory})
        traj_exit_reason = trajectory[-1].exit_reason if trajectory else "unknown"
        metrics = interaction_result.get("metrics", {})
        # an eval that never ran scores resolved=False, which is indistinguishable from a real failure
        eval_incomplete = metrics.get("eval_completed", 1.0) < 1.0
        should_mask_traj = eval_incomplete or traj_exit_reason in ENGINE_EXITS or (
            self.mask_abnormal_exit_traj and traj_exit_reason != "finished"
        )

        shared_extra: dict[str, Any] = {
            "traj_exit_reason": traj_exit_reason,
            # what the rollout actually opened with, which is not the dataset column once the
            # config composes it; every offline reconstruction reads this
            "raw_prompt": self.opening_messages,
            # the declarations the student's prompt was rendered with, which a reprompting teacher renders with too
            "tools_schemas": self.chat_model.tools_schemas,
            # AgentLoopMetrics is a fixed schema the sync trainer never surfaces, so the
            # per-trajectory timings ride along here instead
            "timings": {
                k: float(v) for k, v in metrics.items() if isinstance(v, (int, float)) and k not in TOKEN_COUNTERS
            },
            # summed by the chat model over the rollout's own generate calls; -1 is not reported
            "num_cached_tokens": int(metrics.get("num_cached_tokens", -1)),
            "num_prompt_tokens": int(metrics.get("num_prompt_tokens", 0)),
        }
        if self.emit_feedback:
            reward_extra_info = interaction_result.get("reward_extra_info") or {}
            shared_extra["reward_extra_info"] = {"feedback": reward_extra_info.get("feedback")}
        # the trainer's reflection phase writes this trajectory's hints from it
        if interaction_result.get("reflection_request"):
            shared_extra["reflection_request"] = interaction_result["reflection_request"]

        # Fall back to the single final buffer when no segments were recorded; keep only
        # segments that actually produced tokens.
        segments = interaction_result.get("segments")
        if not segments:
            segments = [{"rollout_cache": interaction_result["rollout_cache"], "prompt_messages": None}]
        segments = [seg for seg in segments if len(seg["rollout_cache"].get("response_mask", [])) > 0]
        if not segments:
            return [await self._build_empty_agent_output(exit_reason="no_response", metrics=metrics)]

        # the whole rollout's surprisal over every segment, so a row can be read without its siblings;
        # absent, like the per-turn records, on a run that did not ask for log-probs
        if records := turn_entropy_records(segments, trajectory):
            shared_extra["sampled_neg_logprob_sum"] = float(sum(r["entropy"] * r["tokens"] for r in records))
            shared_extra["sampled_token_count"] = int(sum(r["tokens"] for r in records))

        num_segments = len(segments)
        self.logger.info(f"num_segments: {num_segments}, num_turns: {num_turns}, reward_score: {reward_score}")
        turn_hints = interaction_result.get("turn_hints") or {}
        # segments are post-hoc views of work already traced live (segment_index rides on those spans)
        return [
            self._segment_to_output(
                seg,
                reward_score=reward_score,
                num_turns=num_turns,
                should_mask_traj=should_mask_traj,
                metrics=metrics,
                shared_extra=shared_extra,
                seg_idx=seg_idx,
                num_segments=num_segments,
                turn_hints=turn_hints,
            )
            for seg_idx, seg in enumerate(segments)
        ]

    def _segment_to_output(
        self,
        segment: dict,
        *,
        reward_score: float | None,
        num_turns: int,
        should_mask_traj: bool,
        metrics: dict,
        shared_extra: dict,
        seg_idx: int,
        num_segments: int,
        turn_hints: dict[int, str] | None = None,
    ) -> AgentLoopOutput:
        """Build one AgentLoopOutput from a single trajectory segment's token buffer."""
        rollout_cache = segment["rollout_cache"]
        prompt_ids = list(rollout_cache["prompt_ids"])
        raw_mask = rollout_cache["response_mask"]
        response_mask = [0] * len(raw_mask) if should_mask_traj else list(raw_mask)
        response_logprobs = list(rollout_cache.get("response_logprobs") or [])
        routed_experts = rollout_cache.get("routed_experts")

        response_ids = prompt_ids[-len(response_mask) :]
        prompt_ids = prompt_ids[: len(prompt_ids) - len(response_mask)]

        # every call reads and writes within max_model_len, so tokens past it are what the last observation added
        # after the segment's final call: no gradient, yet a 227k-token row ran the update out of memory
        room = self.chat_model.max_model_len - len(prompt_ids)
        if 0 <= room < len(response_ids):
            if any(response_mask[room:]):
                self.logger.warning(f"generated tokens past max_model_len {self.chat_model.max_model_len}; row kept whole")
            else:
                response_ids, response_mask = response_ids[:room], response_mask[:room]
                response_logprobs = response_logprobs[:room]

        max_prompt_length = self.config.actor_rollout_ref.rollout.prompt_length
        max_response_length = self.config.actor_rollout_ref.rollout.response_length
        if len(prompt_ids) > max_prompt_length:
            self.logger.warning(
                f"prompt_ids length {len(prompt_ids)} exceeds max_prompt_length {max_prompt_length}; truncating"
            )
            prompt_ids = prompt_ids[:max_prompt_length]
        if len(response_ids) > max_response_length:
            self.logger.warning(
                f"response_ids length {len(response_ids)} exceeds max_response_length {max_response_length}; truncating"
            )
            response_ids = response_ids[:max_response_length]
            response_mask = response_mask[:max_response_length]
            response_logprobs = response_logprobs[:max_response_length]

        if routed_experts is not None:
            routed_experts = routed_experts[: len(prompt_ids) + len(response_ids)]

        multi_modal_data = {}
        extra_fields = dict(rollout_cache.get("extra_fields") or {})
        # per-turn response spans [step_idx, start, end), clamped to the shipped response
        extra_fields["turn_spans"] = [
            [step, start, min(end, len(response_ids))]
            for step, start, end in rollout_cache.get("turn_spans") or []
            if start < len(response_ids)
        ]
        turn_hints = turn_hints or {}
        extra_fields["turn_hints"] = [
            [step, hint]
            for step, _, _ in extra_fields["turn_spans"]
            if (hint := turn_hints.get(step)) is not None
        ]
        extra_fields.update(shared_extra)
        extra_fields["segment_index"] = seg_idx
        extra_fields["num_segments"] = num_segments
        # Only condensation segments (idx > 0) need their own prompt context for the
        # SDPO teacher; segment 0 uses the standard raw_prompt (avoids duplicating it).
        if seg_idx > 0 and segment.get("prompt_messages") is not None:
            extra_fields["segment_prompt"] = segment["prompt_messages"]

        return AgentLoopOutput(
            prompt_ids=prompt_ids,
            response_ids=response_ids,
            response_mask=response_mask,
            response_logprobs=response_logprobs if response_logprobs else None,
            routed_experts=routed_experts,
            multi_modal_data=multi_modal_data,
            reward_score=reward_score,
            num_turns=num_turns,
            metrics=metrics,
            extra_fields=extra_fields,
        )
