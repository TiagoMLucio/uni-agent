"""A reflector served by a hosted model instead of the policy: the OpenAI Responses API, or any
OpenAI-compatible Chat Completions endpoint (``base_url``).

One call per failed trace, after an optional digest call per task (``per: task``) that summarizes how up to three
of the task's successful attempts succeeded, for every failure's call to read as ``{digest}``. The prompt is a
labeling brief answered as a JSON object under a fixed schema: the v4 brief grades every turn and names the best ones, which become the hints in the
model's order (``parse: hints``); the protocol brief names one turn and its hint (``parse:
turn_hint``). The trajectory is rendered turn by turn as the agent generated it (its reasoning,
any text and its tool call), each turn followed by the output of its call.
"""

import asyncio
import os
import random
import re
import time
from typing import ClassVar

from pydantic import field_validator, model_validator

from uni_agent.reflection import chatgpt_plan
from uni_agent.reflection.base import (OVER_BUDGET, AbstractReflector, BaseReflectionConfig, ReflectionFailed,
                                      neutralised_atomic)
from uni_agent.reflection.facts import attempt_facts, patch_view
from uni_agent.reflection.pipeline import CallSpec, PipelineReflectionConfig, _fields
from uni_agent.reflection.registry import register_reflector
from uni_agent.tracing import register_langfuse_op, rollout_trace_op, rollout_trace_span

#: the fields a brief may name; {first} and {last} are the attempt's turn range
FIELDS = frozenset({"task", "outcome", "gold", "agent_patch", "feedback", "turns", "first", "last", "facts",
                    "max_selected_turns"})
#: the fields the digest call may name: the issue, the gold patch and the successful attempts it summarizes
DIGEST_FIELDS = frozenset({"task", "gold", "successes"})
#: the most successful attempts one digest reads; fewer when they do not fit the window together
MAX_DIGEST_SUCCESSES = 3
#: the ``{digest}`` of a failure whose task had no successful attempt, or whose digest could not be written
NO_DIGEST = "(none)"
#: ``{success}`` is one successful attempt of the failure's task: its reasoning whole (a runaway turn cut to its first
#: and last characters), each tool call's first lines, each output's first and last lines, its patch capped
SUCCESS_THOUGHT_CHARS = (8000, 4000)
SUCCESS_CALL_LINES = 3
SUCCESS_CALL_CHARS = 150
SUCCESS_VALUE_END_CHARS = 60
SUCCESS_OUTPUT_LINES = 2
SUCCESS_OUTPUT_CHARS = 300
SUCCESS_PATCH_CHARS = 20_000
#: the fields the writer may name: only the turns before the placed one, and the placement's diagnosis
WRITER_FIELDS = frozenset({"task", "turn", "turns_before", "mistake", "type", "type_rule", "seen_before", "gold"})
#: the fields the judge may name: the attempt up to its last hint with every hint placed before its turn, and the hinted
#: turns as a list
JUDGE_FIELDS = frozenset({"task", "turns", "hinted_turns"})
#: the judge's verdicts; a hint is kept when everything it claims is supported by or derivable from the turns before it
VERDICTS = ("supported", "derivable", "unsupported")
KEPT_VERDICTS = frozenset({"supported", "derivable"})
#: the efforts a Chat Completions endpoint takes as reasoning_effort; another (Qwen3.8's xhigh) goes to its chat template
CHAT_EFFORTS = ("low", "medium", "high")
#: a high-effort read of a 150-turn trace takes minutes
TIMEOUT_S = 1200.0
#: the client's own retries, with backoff, on transient server errors
MAX_RETRIES = 8
#: how long one reflection keeps waiting out the account's tokens-per-minute limit: the failed
#: rollouts of a step all ask at once, and the client's own backoff gives up within seconds
RATE_LIMIT_WAIT_S = 1800.0
#: one whole reflection, retries and rate-limit waits included: the step waits for every rollout,
#: and a stalled request is resent MAX_RETRIES times at TIMEOUT_S each
WALL_S = 1800.0
#: "try again in 1.2s", "20ms", "6m0s", "7h12m0s": a per-day limit asks for hours
RETRY_IN = re.compile(r"try again in ((?:[\d.]+(?:ms|h|m|s))+)")
RETRY_UNIT = re.compile(r"([\d.]+)(ms|h|m|s)")
SECONDS = {"h": 3600.0, "m": 60.0, "s": 1.0, "ms": 0.001}
#: chat-template control tokens and lone surrogates: the teacher encodes a hint with special tokens parsed
UNSAFE = re.compile(r"<\|[^<>|\n]*\|>|</?(?:tool_call|tool_response|think)>|[\ud800-\udfff]")
#: token use per call, summed over the trajectory's calls
USAGE = ("reflect_input_tokens", "reflect_cached_tokens", "reflect_output_tokens", "reflect_reasoning_tokens")
#: ChatGPT plan errors: a spent allowance or a refused user rests that plan for PLAN_REST_S; a busy service is retried
PLAN_OFF = frozenset({"subscription_sharing_usage_limit_exceeded", "subscription_sharing_user_not_eligible",
                      "subscription_sharing_invalid_user", "subscription_sharing_route_not_supported"})
PLAN_BUSY = frozenset({"subscription_sharing_usage_unavailable", "subscription_sharing_user_unavailable"})
PLAN_TRIES = 3
PLAN_BUSY_WAIT_S = 20.0
#: how long a plan that refused rests before this process tries it again: an allowance frees up over hours
PLAN_REST_S = 900.0
#: credentials file -> monotonic time its rest ends; shared by the process's reflectors (one per rollout)
_PLAN_REST: dict[str, float] = {}

#: the chat template's special tokens, which a turn's raw response still carries
SPECIAL = re.compile(r"<\|[^<>|\n]*\|>")
CALL_MARKERS = ("<tool_call>", neutralised_atomic("<tool_call>"))
#: a generated call in the qwen3_coder notation, an unclosed one running to the end of the turn
TOOL_CALL = re.compile(r"<tool_call>(.*?)(?:</tool_call>|$)", re.S)
FUNCTION = re.compile(r"<function=([^>\n]*)>(.*?)(?:</function>|$)", re.S)
PARAMETER = re.compile(r"<parameter=([^>\n]*)>\n?(.*?)\n?</parameter>", re.S)
MARKUP = re.compile(r"</?(?:tool_call|think)>|<function=|</function>|<parameter=")
#: the editor's confirmation of an edit, which echoes the edited lines; any warning after it is kept
EDIT_ECHO = re.compile(r"(The file \S+ has been edited\.) "
                       r"Here's the result of running `cat -n` on a snippet of [^\n]*:\n(.*?)\n"
                       r"Review the changes and make sure they are as expected[^\n]*?"
                       r"Edit the file again if necessary\.", re.S)
ISSUE = re.compile(r"<issue_description>(.*?)</issue_description>", re.S)
#: what a hint may cite by name: every identifier in backticks, and bare dotted paths, snake_case, CamelCase
QUOTED = re.compile(r"`([^`\n]+)`")
IDENT = re.compile(r"\b[A-Za-z_]\w*(?:\.[A-Za-z_]\w*)*\b")
BARE = re.compile(r"\b(?:[A-Za-z_]\w*(?:\.[A-Za-z_]\w*)+|[a-z]\w*_\w+|[A-Z][a-z0-9]+[A-Z]\w*)\b")

_PROBLEMS = {"type": "array", "items": {
    "type": "object", "additionalProperties": False, "required": ["id", "where", "why", "timeline"], "properties": {
        "id": {"type": "string"}, "where": {"type": "string"}, "why": {"type": "string"},
        "timeline": {"type": "array", "items": {
            "type": "object", "additionalProperties": False, "required": ["turn", "what"],
            "properties": {"turn": {"type": "integer"}, "what": {"type": "string"}}}}}}}
_TURNS = {"type": "array", "items": {
    "type": "object", "additionalProperties": False,
    "required": ["turn", "seen", "doing", "grade", "problem", "reason", "hint"], "properties": {
        "turn": {"type": "integer"}, "seen": {"type": "string"}, "doing": {"type": "string"},
        "grade": {"type": "integer", "enum": [-1, 0, 1, 2, 3]}, "problem": {"type": ["string", "null"]},
        "reason": {"type": "string"}, "hint": {"type": ["string", "null"]}}}}
_TOP = {"type": "array", "maxItems": 3, "items": {
    "type": "object", "additionalProperties": False, "required": ["turn", "problem", "hint", "why"], "properties": {
        "turn": {"type": "integer"}, "problem": {"type": "string"}, "hint": {"type": "string"}, "why": {"type": "string"}}}}
ANSWER_SCHEMA = {"type": "object", "additionalProperties": False, "required": ["problems", "turns", "top"],
                 "properties": {"problems": _PROBLEMS, "turns": _TURNS, "top": _TOP}}
#: written in this order, so the turn is chosen after naming the problem and the hint after its evidence
TURN_HINT_SCHEMA = {"type": "object", "additionalProperties": False, "required": ["problem", "turn", "evidence", "hint"],
                    "properties": {"problem": {"type": "string"}, "turn": {"type": "integer"},
                                   "evidence": {"type": "string"}, "hint": {"type": "string"}}}
#: what the note says for each type of mistake; the writer reads only its own type's line
TYPE_RULES = {
    "wrong conclusion": "what the agent already saw that does not fit its conclusion.",
    "incomplete fix": "the other place or case, and what it does now.",
    "weak check": "one case its check misses, or what the result it just read may show, and what to compare with.",
    "broke working code": "that this code may already be correct, and why.",
    "wrong place": "another place to look, with the reason taken from what it saw.",
    "process": "a different way forward, based on what it saw.",
}
_STR = {"type": "string"}
_TURN_OR_NULL = {"type": ["integer", "null"]}
PLACEMENT_SCHEMA = {"type": "object", "additionalProperties": False,
                    "required": ["mistake", "type", "statements", "turn", "quote", "seen_before", "later_turn",
                                 "later_quote", "later_evidence", "no_note_reason"],
                    "properties": {"mistake": _STR, "type": {"type": "string", "enum": list(TYPE_RULES)},
                                   "statements": {"type": "array", "items": {"type": "integer"}},
                                   "turn": _TURN_OR_NULL, "quote": _STR, "seen_before": _STR,
                                   "later_turn": _TURN_OR_NULL, "later_quote": _STR, "later_evidence": _STR,
                                   "no_note_reason": _STR}}
NOTE_SCHEMA = {"type": "object", "additionalProperties": False, "required": ["note", "check"],
               "properties": {"note": _STR, "check": _STR}}
_PLACED = {"mistake": _STR, "type": {"type": "string", "enum": list(TYPE_RULES)},
           "statements": {"type": "array", "items": {"type": "integer"}}, "turn": {"type": "integer"},
           "quote": _STR, "seen_before": _STR, "note": _STR, "check": _STR}
#: one call places a note on each turn it chooses and writes it; the hint is each note's check
PLACED_CHECKS_SCHEMA = {"type": "object", "additionalProperties": False, "required": ["notes", "no_note_reason"],
                        "properties": {"notes": {"type": "array", "items": {
                            "type": "object", "additionalProperties": False, "required": list(_PLACED),
                            "properties": _PLACED}}, "no_note_reason": _STR}}
_PLACED_NOTE = {key: value for key, value in _PLACED.items() if key != "check"}
#: the same call writing only the note, which is the hint
PLACED_NOTES_SCHEMA = {"type": "object", "additionalProperties": False, "required": ["notes", "no_note_reason"],
                       "properties": {"notes": {"type": "array", "items": {
                           "type": "object", "additionalProperties": False, "required": list(_PLACED_NOTE),
                           "properties": _PLACED_NOTE}}, "no_note_reason": _STR}}
#: notes labelled by the prompt's group and case, the evidence written before the note (fields keep this order)
_GROUPED_NOTE = {"group": _STR, "trigger": _STR, "turn": {"type": "integer"}, "quote": _STR, "evidence": _STR,
                 "note": _STR}
GROUPED_NOTES_SCHEMA = {"type": "object", "additionalProperties": False, "required": ["notes", "no_note_reason"],
                        "properties": {"notes": {"type": "array", "items": {
                            "type": "object", "additionalProperties": False, "required": list(_GROUPED_NOTE),
                            "properties": _GROUPED_NOTE}}, "no_note_reason": _STR}}
DIGEST_SCHEMA = {"type": "object", "additionalProperties": False, "required": ["digest"],
                 "properties": {"digest": _STR}}
_REFERENCE_HINT = {"turn": {"type": "integer"}, "quote": _STR, "reason": _STR, "note": _STR}
_SUCCESS_HINT = {"turn": {"type": "integer"}, "quote": _STR, "success_turn": _STR, "reason": _STR, "note": _STR}
#: the failure in a sentence or two, then the notes; a success hint names the successful attempt's turn it rests on
SUCCESS_HINTS_SCHEMA, REFERENCE_HINTS_SCHEMA = (
    {"type": "object", "additionalProperties": False, "required": ["failure", "notes", "no_note_reason"],
     "properties": {"failure": _STR, "notes": {"type": "array", "items": {
         "type": "object", "additionalProperties": False, "required": list(note), "properties": note}},
         "no_note_reason": _STR}}
    for note in (_SUCCESS_HINT, _REFERENCE_HINT))
VERDICTS_SCHEMA = {"type": "object", "additionalProperties": False, "required": ["verdicts"],
                   "properties": {"verdicts": {"type": "array", "items": {
                       "type": "object", "additionalProperties": False, "required": ["turn", "verdict", "claim", "reason"],
                       "properties": {"turn": {"type": "integer"}, "verdict": {"type": "string", "enum": list(VERDICTS)},
                                      "claim": _STR, "reason": _STR}}}}}
SCHEMAS = {"hints": ("hint_positions", ANSWER_SCHEMA), "turn_hint": ("hint_turn", TURN_HINT_SCHEMA),
           "placement": ("hint_placement", PLACEMENT_SCHEMA), "note": ("hint_note", NOTE_SCHEMA),
           "check": ("hint_note", NOTE_SCHEMA), "placed_checks": ("hint_notes", PLACED_CHECKS_SCHEMA),
           "placed_notes": ("hint_notes", PLACED_NOTES_SCHEMA), "grouped_notes": ("hint_notes", GROUPED_NOTES_SCHEMA),
           "digest": ("success_digest", DIGEST_SCHEMA),
           "success_hints": ("hint_notes", SUCCESS_HINTS_SCHEMA),
           "reference_hints": ("hint_notes", REFERENCE_HINTS_SCHEMA),
           "verdicts": ("hint_verdicts", VERDICTS_SCHEMA)}


def fence(text: str, lang: str = "") -> str:
    ticks = "`" * max(3, max((len(m) for m in re.findall(r"`+", text)), default=0) + 1)
    return f"{ticks}{lang}\n{text.rstrip()}\n{ticks}"


def raw_turn(response: str) -> str:
    """The turn as the agent generated it: the special tokens dropped, and the reasoning's opening
    tag, which the chat template writes into the prompt, put back."""
    raw = SPECIAL.sub("", response).strip()
    return "<think>\n" + raw if "</think>" in raw and not raw.startswith("<think>") else raw


def call_parts(inner: str) -> tuple[str, list[tuple[str, str]]] | None:
    """A tool call's function and its parameters in the order written; ``None`` unless the call is exactly that (a
    parameter left open, stray text or a tag inside a value: the call is shown as written, so nothing is dropped)."""
    function = FUNCTION.search(inner)
    if not function or inner[:function.start()].strip() or inner[function.end():].strip():
        return None
    body, last, params = function.group(2), 0, []
    for m in PARAMETER.finditer(body):
        if body[last:m.start()].strip() or MARKUP.search(m.group(2)):
            return None
        params.append((m.group(1), m.group(2)))
        last = m.end()
    return None if body[last:].strip() else (function.group(1), params)


def labelled_turn(raw: str) -> str:
    """A turn as its reasoning under "Reasoning:" and each call under "Tool Call:" (the function, then one
    "name: value" per parameter), without the generated tags; a call that does not parse is shown as written.
    A turn with no closed reasoning and no call is reasoning cut off by the turn's token limit."""
    raw = SPECIAL.sub("", raw).strip()
    thought, closed, rest = raw.partition("</think>")
    if not closed:
        thought, rest = "", raw
    calls = list(TOOL_CALL.finditer(rest))
    words = (rest[: calls[0].start()] if calls else rest).strip()
    if not closed:
        thought, words = words, ""
    thought = thought.replace("<think>", "", 1).strip()
    parts = [f"Reasoning:\n{thought}"] if thought else []
    parts += [words] if words else []
    for i, call in enumerate(calls):
        parsed = call_parts(call.group(1))
        shown = call.group(1).strip() if parsed is None else "\n".join(
            [parsed[0]] + [f"{k}:\n{v}" if "\n" in v else f"{k}: {v}" for k, v in parsed[1]])
        parts.append(f"Tool Call:\n{shown}")
        between = rest[call.end():calls[i + 1].start() if i + 1 < len(calls) else len(rest)].strip()
        parts += [between] if between else []
    return "\n\n".join(parts)


def cut_line(line: str, cap: int) -> str:
    """A line cut to ``cap`` characters, saying how many it left out."""
    return line if len(line) <= cap else f"{line[:cap]} [+{len(line) - cap} chars]"


def compact_call(turn: dict) -> str:
    """A turn's first tool call in a few lines: "[function]" with its one-line parameters (command and path first),
    then one line per multi-line parameter, its first and last lines and its line count, so an edit shows the span
    it replaces. A call that does not parse is its stored command."""
    text = SPECIAL.sub("", turn["response"])
    _, closed, after = text.partition("</think>")
    calls = list(TOOL_CALL.finditer(after if closed else text))
    parsed = call_parts(calls[0].group(1)) if calls else None
    more = f" (+{len(calls) - 1} more calls)" if len(calls) > 1 else ""
    if parsed is None:
        lines = " | ".join(str(t["action"] or "").strip() for t in turn["tools"]).splitlines() or [
            "(rejected call)" if turn.get("format_error") else "(no tool call)"]
        left = len(lines) - SUCCESS_CALL_LINES
        return "\n".join(cut_line(line, SUCCESS_CALL_CHARS) for line in lines[:SUCCESS_CALL_LINES]) + (
            f" (+{left} lines)" if left > 0 else "")
    name, params = parsed
    params = sorted(params, key=lambda p: {"command": 0, "path": 1, "old_str": 2, "new_str": 3}.get(p[0], 4))
    single = [(k, v.strip()) for k, v in params if "\n" not in v.strip()]
    multi = [(k, v.strip().splitlines()) for k, v in params if "\n" in v.strip()]
    end = SUCCESS_VALUE_END_CHARS
    lines = [cut_line((f"[{name}] " + ", ".join(f"{k}: {v}" for k, v in single)).rstrip(), SUCCESS_CALL_CHARS)]
    lines += [f"{k}: {cut_line(ls[0].strip(), end)} ... {cut_line(ls[-1].strip(), end)} ({len(ls)} lines)"
              for k, ls in multi]
    left = len(lines) - SUCCESS_CALL_LINES
    return "\n".join(lines[:SUCCESS_CALL_LINES]) + (f" (+{left} more parameters)" if left > 0 else "") + more


def compact_output(turn: dict) -> str:
    """A turn's output as its first and last lines, the ones between counted; a rejected call's error stands for it."""
    text = "\n".join(str(t["observation"] or "").replace("Observation:", "", 1) for t in turn["tools"])
    lines = [line.strip() for line in (text or turn.get("format_error") or "").splitlines() if line.strip()]
    if not lines:
        return "(no output)"
    n = SUCCESS_OUTPUT_LINES
    cap = SUCCESS_OUTPUT_CHARS // (2 * n)
    if len(lines) <= 2 * n:
        joined = "\n".join(lines)
        return joined if len(joined) <= SUCCESS_OUTPUT_CHARS else "\n".join(cut_line(line, cap) for line in lines)
    head, tail = ("\n".join(cut_line(line, cap) for line in part) for part in (lines[:n], lines[-n:]))
    return f"{head}\n... ({len(lines) - 2 * n} more lines) ...\n{tail}"


def unseen_names(hint: str, seen: str) -> list[str]:
    """Names the hint cites that appear nowhere in what the agent had seen before its turn."""
    names = {name for quoted in QUOTED.findall(hint) for name in IDENT.findall(quoted) if len(name) >= 3}
    names |= set(BARE.findall(QUOTED.sub(" ", hint)))
    return sorted(name for name in names if name not in seen and not all(part in seen for part in name.split(".")))


def retry_after(message: str) -> float | None:
    """The wait a 429 asks for, in seconds; ``None`` when it names none."""
    match = RETRY_IN.search(message)
    if match is None:
        return None
    return sum(float(n) * SECONDS[unit] for n, unit in RETRY_UNIT.findall(match.group(1)))


class ApiReflectionConfig(BaseReflectionConfig):
    """One call to a hosted model; the brief's prompts come in ``calls`` as for the pipeline."""

    calls: list[CallSpec]
    #: the hosted model's id, and its reasoning effort
    model: str
    reasoning_effort: str = "high"
    #: None is the OpenAI Responses API; a URL is an OpenAI-compatible Chat Completions endpoint there
    base_url: str | None = None
    #: the environment variable holding the endpoint's key; not read with plans set
    api_key_env: str = "OPENAI_API_KEY"
    #: extra request parameters: a Chat Completions endpoint's recommended sampling, or the Responses API's
    #: service_tier (flex bills half and may queue; its capacity 429s are waited out like rate limits)
    sampling: dict = {}
    #: ChatGPT plan credentials files (chatgpt_plan login), tried in order: a call goes to the first plan that serves
    #: it and waits when none can; with plans set the API key is never used. A folder is listed again on every call:
    #: its *.json entries by name, each resolved to the login file it links to, so plans change without a restart
    plan_credentials: str | list[str] | None = None
    #: a failure's call is not made in its rollout: its inputs are stored, and the trainer makes it once every rollout of
    #: the step is done, on reflector servers that use the rollout's GPUs in between (``base_url`` is theirs)
    deferred: bool = False

    @field_validator("sampling", mode="before")
    @classmethod
    def _cleared_sampling(cls, value):
        # a reflector that inherits another's sampling clears it with null: the endpoint's own defaults apply
        return {} if value is None else value

    @property
    def plan_logins(self) -> list[tuple[str, str]]:
        """Each plan in order: its name (the folder entry or the file named, less .json) and its login file."""
        plans = self.plan_credentials
        out: list[tuple[str, str]] = []
        for entry in [] if not plans else [plans] if isinstance(plans, str) else list(plans):
            path = os.path.expanduser(entry)
            if not os.path.isdir(path):
                out.append((os.path.basename(path).removesuffix(".json"), path))
                continue
            for name in sorted(os.listdir(path)):
                # *.json only: a login file's .lock and .tmp siblings are skipped, and so is a broken link
                real = os.path.realpath(os.path.join(path, name))
                if name.endswith(".json") and os.path.isfile(real) and real not in (p for _, p in out):
                    out.append((name.removesuffix(".json"), real))
        return out

    @property
    def api_key(self) -> str | None:
        # on plans no call goes through this client, which cannot be built without a key
        return "unused" if self.plan_credentials else os.environ.get(self.api_key_env)

    @property
    def plan_files(self) -> list[str]:
        return [path for _, path in self.plan_logins]

    @property
    def digest_call(self) -> CallSpec | None:
        return next((call for call in self.calls if call.per == "task"), None)

    @property
    def trace_calls(self) -> list[CallSpec]:
        return [call for call in self.calls if call.per not in ("task", "hints")]

    @property
    def judge_call(self) -> CallSpec | None:
        return next((call for call in self.calls if call.per == "hints"), None)

    @property
    def reads_successes(self) -> bool:
        """Whether a failure's call reads one of its task's successful attempts, which are awaited first."""
        return [call.parse for call in self.trace_calls] == ["success_hints", "reference_hints"]

    @model_validator(mode="after")
    def _check_calls(self):
        if any(call.parse == "verdicts" for call in self.trace_calls):
            raise ValueError("verdicts are the judge's answer: its call is per=hints")
        digest = self.digest_call
        if digest is not None:
            if self.calls[0] is not digest or sum(call.per == "task" for call in self.calls) > 1:
                raise ValueError("the digest call is the api reflector's first call and its only per-task one")
            if digest.parse != "digest":
                raise ValueError(f"call {digest.id!r}: a per-task call parses its answer as digest")
            unknown = _fields(digest.user) - DIGEST_FIELDS
            if unknown:
                raise ValueError(f"call {digest.id!r} references fields it cannot be given: {sorted(unknown)}")
            if not self.failed_only:
                raise ValueError("a digest call serves the failures' reflections: failed_only must stay on")
            if not any("digest" in _fields(call.user) for call in self.trace_calls):
                raise ValueError(f"call {digest.id!r} writes a digest no call names as {{digest}}")
        parses = [call.parse for call in self.trace_calls]
        if "digest" in parses or any(call.per != "trace" for call in self.trace_calls):
            raise ValueError("the api reflector's calls after the digest are per-trace calls")
        if self.reads_successes:
            if digest is not None or not self.failed_only:
                raise ValueError("a success_hints call reads a failure's successful sibling: no digest call, and "
                                 "failed_only stays on")
            if ["success" in _fields(call.user) for call in self.trace_calls] != [True, False]:
                raise ValueError("the success_hints call names {success}; the reference_hints call, for a task no "
                                 "attempt solved, does not")
            allowed = (FIELDS | {"success"}, FIELDS)
        elif len(parses) == 2:
            if parses[0] != "placement" or parses[1] not in ("note", "check"):
                raise ValueError("the api reflector's two calls are a placement, then a note or a check, or a "
                                 "success_hints call, then a reference_hints call")
            allowed = (FIELDS, WRITER_FIELDS)
        elif len(parses) == 1:
            if parses[0] not in ("hints", "turn_hint", "placed_checks", "placed_notes", "grouped_notes"):
                raise ValueError("the api reflector's call parses its answer as hints, turn_hint, placed_checks, "
                                 "placed_notes or grouped_notes")
            allowed = (FIELDS,)
        else:
            raise ValueError("the api reflector makes one call per trace, or a placement and a writer call")
        if self.plan_credentials and self.base_url is not None:
            raise ValueError("ChatGPT plan calls go to the OpenAI Responses API: plan_credentials needs no base_url")
        judge = self.judge_call
        if judge is not None:
            if self.calls[-1] is not judge or sum(call.per == "hints" for call in self.calls) > 1:
                raise ValueError("the judge call is the api reflector's last call and its only per-hints one")
            if judge.parse != "verdicts":
                raise ValueError(f"call {judge.id!r}: a per-hints call parses its answer as verdicts")
            unknown = _fields(judge.user) - JUDGE_FIELDS
            if unknown:
                raise ValueError(f"call {judge.id!r} references fields it cannot be given: {sorted(unknown)}")
        if self.deferred and (self.base_url is not None or self.plan_credentials):
            raise ValueError("a deferred reflection runs on the job's own reflector servers: no base_url and no plans")
        if self.deferred and digest is not None:
            raise ValueError("a digest call is made during the rollouts: a deferred reflection has none")
        if digest is not None:
            allowed = tuple(fields | {"digest"} for fields in allowed)
        for call, fields in zip(self.trace_calls, allowed, strict=True):
            unknown = _fields(call.user) - fields
            if unknown:
                raise ValueError(f"call {call.id!r} references fields it cannot be given: {sorted(unknown)}")
        if self.enabled:
            PipelineReflectionConfig._check_inputs(self)
        return self


@register_reflector("openai")
class ApiReflector(AbstractReflector):
    """The render is measured with the policy's tokenizer, which over the hosted calls measured
    counted 1-16% more tokens than the endpoint billed, so the shared ladder cuts on the safe side;
    a context error from the endpoint moves on to the next step all the same."""

    Config: ClassVar[type[BaseReflectionConfig]] = ApiReflectionConfig
    #: dropped if the plan refuses the strict answer schema; the parser reads the JSON from the text alone
    _plan_schema: bool = True

    @rollout_trace_op
    async def reflect_trajectory(
        self, task: str, turns: list[dict], gold: str, feedback: str, outcome: str = "", agent_patch: str = "",
        digest: str | None = None, success: dict | None = None,
    ) -> dict[int, str]:
        hints = await self._write(task, turns, gold, feedback, outcome, agent_patch, digest, success)
        if hints and self.config.judge_call is not None:
            hints = await self._judged(hints, turns, task)
        return hints

    async def _write(
        self, task: str, turns: list[dict], gold: str, feedback: str, outcome: str = "", agent_patch: str = "",
        digest: str | None = None, success: dict | None = None,
    ) -> dict[int, str]:
        from openai import AsyncOpenAI, BadRequestError, RateLimitError

        cfg = self.config
        # a task no attempt solved is read against the reference alone, by the second call
        first = cfg.trace_calls[1 if cfg.reads_successes and success is None else 0]
        issue = ISSUE.search(task or "")
        attempt = (fence(self._clip(patch_view(agent_patch, gold), cfg.max_patch_chars), "diff") if agent_patch
                   else "(empty: no change was extracted from the attempt)")
        values = {
            "task": issue.group(1).strip() if issue else task,
            "outcome": outcome or "(not available)",
            "agent_patch": attempt if cfg.include_agent_patch else "(not available)",
            "gold": fence(self._clip(gold, cfg.max_patch_chars), "diff") if cfg.include_gold and gold else "(not available)",
            "feedback": fence(feedback) if cfg.include_exec_feedback and feedback else "(not available)",
            "first": str(turns[0]["step"]),
            "last": str(turns[-1]["step"]),
            "max_selected_turns": str(cfg.max_selected_turns),
        }
        if "facts" in _fields(first.user):
            values["facts"] = attempt_facts(turns, agent_patch, gold)
        if "digest" in _fields(first.user):
            values["digest"] = digest or NO_DIGEST
        if "success" in _fields(first.user):
            values["success"] = self._render_success(success, gold)

        def render_user(obs_cap, resp_cap):
            return first.user.format(**values, turns=self._render_attempt(turns, obs_cap, resp_cap))

        deadline = time.monotonic() + WALL_S
        async with AsyncOpenAI(api_key=cfg.api_key, base_url=cfg.base_url,
                               timeout=TIMEOUT_S, max_retries=MAX_RETRIES) as client:
            async def ask(call, render, use):
                result = await self._ask(client, BadRequestError, RateLimitError, call, render, use, deadline)
                # a failed call, not an empty one: the trainer's writer check counts it
                if result is None:
                    raise ReflectionFailed(f"{call.id}: no reply the parser could read")
                return result

            if first.parse != "placement":
                try:
                    return await ask(first, render_user,
                                     lambda text: self._use_hints(text, turns, task, first.parse)) or {}
                except ReflectionFailed as exc:
                    # a comparison too long at every step is written from the reference fix, which is far shorter
                    if not (cfg.reads_successes and first is cfg.trace_calls[0] and "over budget" in str(exc)):
                        raise
                self._counts["reflect_reference_fallback"] += 1
                reference = cfg.trace_calls[1]

                def render_reference(obs_cap, resp_cap):
                    return reference.user.format(**values, turns=self._render_attempt(turns, obs_cap, resp_cap))

                return await ask(reference, render_reference,
                                 lambda text: self._use_hints(text, turns, task, reference.parse)) or {}
            placed = await ask(first, render_user, lambda text: self._use_placement(text, turns))
            if not placed or placed["turn"] is None:
                return {}
            writer, step = cfg.trace_calls[1], placed["turn"]
            before = [turn for turn in turns if turn["step"] < step]
            filled = {"task": values["task"], "gold": values["gold"], "turn": str(step), "mistake": placed["mistake"],
                      "type": placed["type"], "type_rule": TYPE_RULES[placed["type"]], "seen_before": placed["seen_before"]}

            def render_writer(obs_cap, resp_cap):
                return writer.user.format(**filled, turns_before=self._render_attempt(before, obs_cap, resp_cap)
                                          or "(nothing yet)")

            return await ask(writer, render_writer, lambda text: self._use_note(text, turns, task, step, writer.parse)) or {}

    async def write_digest(self, task: str, gold: str, successes: list[dict]) -> str:
        """The digest call over up to MAX_DIGEST_SUCCESSES successful attempts (each ``{"turns", "agent_patch"}``),
        one fewer each time they do not fit the window together. Raises ``ReflectionFailed`` when the call fails or
        not even one attempt fits."""
        from openai import AsyncOpenAI, BadRequestError, RateLimitError

        cfg = self.config
        call = cfg.digest_call
        if call is None or not successes:
            raise ReflectionFailed("digest: no digest call, or no successful attempt to summarize")
        issue = ISSUE.search(task or "")
        gold = fence(self._clip(gold, cfg.max_patch_chars), "diff") if cfg.include_gold and gold else "(not available)"
        values = {"task": issue.group(1).strip() if issue else task, "gold": gold}
        deadline = time.monotonic() + WALL_S
        async with AsyncOpenAI(api_key=cfg.api_key, base_url=cfg.base_url,
                               timeout=TIMEOUT_S, max_retries=MAX_RETRIES) as client:
            for count in range(min(len(successes), MAX_DIGEST_SUCCESSES), 0, -1):
                def render_user(obs_cap, resp_cap, chosen=successes[:count]):
                    return call.user.format(**values, successes=self._render_successes(chosen, obs_cap, resp_cap))

                try:
                    text = await self._ask(client, BadRequestError, RateLimitError, call, render_user,
                                           self._use_digest, deadline)
                except ReflectionFailed as exc:
                    if count > 1 and "over budget" in str(exc):
                        continue
                    raise
                if not text:
                    raise ReflectionFailed("digest: no usable reply")
                self._counts["reflect_digest_attempts"] = count
                return text
        raise ReflectionFailed("digest: render over budget at every shrink level")

    def _use_digest(self, text: str):
        answer = self._extract_json_object(text, strict=False)
        digest = answer.get("digest") if isinstance(answer, dict) else None
        if not isinstance(digest, str) or not digest.strip():
            return None, {"digest": answer}
        return digest.strip(), {"digest": digest}

    def _render_successes(self, successes: list[dict], obs_cap: int | None, resp_cap: int | None) -> str:
        parts = []
        for k, attempt in enumerate(successes, 1):
            patch = attempt.get("agent_patch") or ""
            patch = fence(self._clip(patch, self.config.max_patch_chars), "diff") if patch else "(empty)"
            turns = self._render_attempt(attempt.get("turns") or [], obs_cap, resp_cap)
            parts.append(f"<successful_attempt S{k}>\n{turns}\n\n### Final patch of S{k}\n{patch}\n"
                         f"</successful_attempt S{k}>")
        return "\n\n".join(parts)

    async def _ask(self, client, bad_request_error, rate_limit_error, call, render_user, use, deadline):
        """One call through the render ladder. ``use`` turns a reply into its result and the fields
        recorded with it; a falsy result is unusable and is drawn again at the same rung. After the
        draws, the last result the parser read (an empty one), or None when it could read none."""
        cfg = self.config
        max_tokens = call.max_output_tokens or cfg.max_output_tokens
        unserved = {"model": cfg.model, "served_model": None, "plan": None, "schema": call.parse}
        parsed = None
        async for rung, obs_cap, resp_cap, messages, _, _ in self._renders(
            call.system, render_user, max_tokens, call.id, None
        ):
            for draw in range(1 + cfg.redraws_per_rung):
                start = time.monotonic()
                try:
                    with rollout_trace_span(f"reflect:{call.id}", metadata={
                            "model": cfg.model, "obs_cap": obs_cap, "resp_cap": resp_cap}):
                        text, usage, status, served = await asyncio.wait_for(
                            self._request(client, rate_limit_error, messages, max_tokens, call.parse),
                            timeout=deadline - start)
                except bad_request_error as exc:
                    if "context" not in str(exc).lower():
                        self.logger.warning(f"Reflection call failed; no hints for this rollout: {exc}")
                        await self._record(call.id, None, messages, None, None, obs_cap, resp_cap, error=repr(exc),
                                           extra=unserved)
                        raise ReflectionFailed(f"reflection call failed: {exc!r}") from exc
                    self.logger.info(f"Reflection render over budget (obs_cap={obs_cap}, resp_cap={resp_cap}): {exc}")
                    await self._record(call.id, None, messages, None, None, obs_cap, resp_cap, error=OVER_BUDGET,
                                       extra=unserved)
                    break
                except asyncio.TimeoutError as exc:
                    await self._record(call.id, None, messages, None, None, obs_cap, resp_cap,
                                       error=f"over the {WALL_S:.0f} s wall budget", extra=unserved)
                    raise ReflectionFailed(f"reflection over its {WALL_S:.0f} s wall budget") from exc
                except Exception as exc:
                    self.logger.warning(f"Reflection call failed; no hints for this rollout: {exc}")
                    await self._record(call.id, None, messages, None, None, obs_cap, resp_cap, error=repr(exc),
                                       extra=unserved)
                    raise ReflectionFailed(f"reflection call failed: {exc!r}") from exc
                result, recorded = use(text)
                await self._record(call.id, None, messages, text, usage.get("input_tokens"), obs_cap, resp_cap,
                                   draw=draw, extra={**unserved, **served, "status": status,
                                                     "seconds": round(time.monotonic() - start, 1),
                                                     "usage": usage, **recorded})
                if result:
                    self._counts["reflect_rung"] = max(self._counts["reflect_rung"], rung)
                    self.logger.info(f"Reflection {call.id} ok: {usage}")
                    return result
                parsed = result if result is not None else parsed
                self.logger.info(f"Reflection reply unusable (draw {draw + 1}, status {status})")
            else:
                # a reply the parser could not use is no reason to ask again from a smaller view
                return parsed
        raise ReflectionFailed("render over budget at every shrink level")

    def _use_hints(self, text: str, turns: list[dict], task: str, parse: str):
        hints, leaks = self._hints(text, turns, task, parse)
        if hints is None:
            return None, {"hints": {}, "unseen_names": {}}
        self._counts["reflect_leaky_hints"] += sum(1 for step in hints if leaks.get(step))
        return hints, {"hints": hints, "unseen_names": leaks}

    def _use_placement(self, text: str, turns: list[dict]):
        """The placement, or None when its turn is not one of the attempt's; a null turn is the
        answer that no note fits, kept as given."""
        answer = self._extract_json_object(text, strict=False)
        if not isinstance(answer, dict) or answer.get("type") not in TYPE_RULES:
            return None, {"placement": answer}
        step = answer.get("turn")
        if step is not None and step not in {turn["step"] for turn in turns}:
            return None, {"placement": answer}
        fields = {key: str(answer.get(key) or "") for key in ("mistake", "type", "seen_before")}
        return {**fields, "turn": step}, {"placement": answer}

    def _use_note(self, text: str, turns: list[dict], task: str, step: int, parse: str):
        """The writer's ``note`` or ``check`` as the hint for the placed turn."""
        answer = self._extract_json_object(text, strict=False)
        hint = answer.get(parse) if isinstance(answer, dict) else None
        if not isinstance(hint, str) or not hint.strip():
            return None, {"note": answer}
        if UNSAFE.search(hint):
            self._counts["reflect_unsafe_hints"] += 1
            self.logger.warning(f"Hint for turn {step} dropped, it carries chat control text: {hint!r}")
            return {}, {"note": answer}
        hints = {step: self._clip_diagnosis(hint.strip())}
        leaks = self._leaks(hints, turns, task)
        self._counts["reflect_leaky_hints"] += sum(1 for s in hints if leaks.get(s))
        return hints, {"hints": hints, "unseen_names": leaks, "note": answer}

    async def _judged(self, hints: dict[int, str], turns: list[dict], task: str) -> dict[int, str]:
        """The hints the judge keeps, read in one call against the attempt up to the last hint, each hint placed just
        before its turn. A hint it finds unsupported is dropped, and so is every hint of a reply that does not give each
        one a verdict: a wrong hint costs more than a good one lost."""
        from openai import AsyncOpenAI, BadRequestError, RateLimitError

        cfg, judge = self.config, self.config.judge_call
        issue = ISSUE.search(task or "")
        before = [turn for turn in turns if turn["step"] < max(hints)]
        values = {"task": issue.group(1).strip() if issue else task,
                  "hinted_turns": ", ".join(f"turn {step}" for step in sorted(hints))}

        def render(obs_cap, resp_cap):
            return judge.user.format(**values, turns=self._render_attempt(before, obs_cap, resp_cap, hints))

        self._counts["reflect_judged"] += len(hints)
        async with AsyncOpenAI(api_key=cfg.api_key, base_url=cfg.base_url,
                               timeout=TIMEOUT_S, max_retries=MAX_RETRIES) as client:
            try:
                verdicts = await self._ask(client, BadRequestError, RateLimitError, judge, render,
                                           lambda text: self._use_verdicts(text, hints), time.monotonic() + WALL_S)
            except ReflectionFailed:
                verdicts = None
        if not verdicts:
            self._counts["reflect_judge_dropped"] += len(hints)
            self._counts["reflect_judge_failed"] += len(hints)
            return {}
        kept = {step: hint for step, hint in hints.items() if verdicts[step] in KEPT_VERDICTS}
        self._counts["reflect_judge_dropped"] += len(hints) - len(kept)
        return kept

    def _use_verdicts(self, text: str, hints: dict[int, str]):
        """Each hinted turn's verdict, or None unless every hint has one."""
        answer = self._extract_json_object(text, strict=False)
        entries = answer.get("verdicts") if isinstance(answer, dict) else None
        got = {}
        for entry in entries if isinstance(entries, list) else []:
            if isinstance(entry, dict) and entry.get("verdict") in VERDICTS:
                try:
                    got[int(entry.get("turn"))] = entry["verdict"]
                except (TypeError, ValueError):
                    continue
        verdicts = {step: got[step] for step in hints if step in got}
        return (verdicts if len(verdicts) == len(hints) else None), {"verdicts": answer}

    async def _request(self, client, rate_limit_error, messages, max_tokens, parse) -> tuple[str, dict, str, dict]:
        """One call on either API: (reply text, token use, completion status, who served it: the model id the response
        names and the plan's name, None off the plans)."""
        cfg = self.config
        if cfg.base_url is None:
            name, schema = SCHEMAS[parse]
            # with plans configured the API key is never used: when every plan rests or refuses, or a plan folder is
            # empty, the call waits for one, bounded by the reflection's wall budget
            while cfg.plan_credentials:
                plans = cfg.plan_logins
                for i, (plan, path) in enumerate(plans):
                    if _PLAN_REST.get(path, 0.0) > time.monotonic():
                        continue
                    served = await self._plan_request(path, messages, name, schema)
                    if served is not None:
                        self._counts["reflect_plan_backup_calls"] += i > 0
                        text, usage, status, model = served
                        return text, usage, status, {"served_model": model, "plan": plan}
                self._counts["reflect_plan_waits"] += 1
                first_free = min((_PLAN_REST.get(path, 0.0) for _, path in plans), default=0.0)
                await asyncio.sleep(max(first_free - time.monotonic(), PLAN_BUSY_WAIT_S))
            response = await self._create(
                client.responses.create, rate_limit_error,
                model=cfg.model, instructions=messages[0]["content"], input=messages[1]["content"],
                reasoning={"effort": cfg.reasoning_effort}, max_output_tokens=max_tokens,
                text={"format": {"type": "json_schema", "name": name, "schema": schema, "strict": True}},
                **cfg.sampling,
            )
            u = response.usage
            usage = {} if u is None else {
                "input_tokens": u.input_tokens or 0,
                "cached_tokens": getattr(u.input_tokens_details, "cached_tokens", 0) or 0,
                "output_tokens": u.output_tokens or 0,
                "reasoning_tokens": getattr(u.output_tokens_details, "reasoning_tokens", 0) or 0,
            }
            return (response.output_text or "", self._tally(usage), response.status,
                    {"served_model": getattr(response, "model", None), "plan": None})
        effort = cfg.reasoning_effort
        response = await self._create(
            client.chat.completions.create, rate_limit_error,
            model=cfg.model, messages=messages, max_tokens=max_tokens, response_format={"type": "json_object"},
            extra_body={"reasoning_effort": effort} if effort in CHAT_EFFORTS
            else {"chat_template_kwargs": {"reasoning_effort": effort}}, **cfg.sampling,
        )
        u = response.usage
        usage = {} if u is None else {
            "input_tokens": u.prompt_tokens or 0,
            "cached_tokens": getattr(getattr(u, "prompt_tokens_details", None), "cached_tokens", 0) or 0,
            "output_tokens": u.completion_tokens or 0,
            "reasoning_tokens": getattr(getattr(u, "completion_tokens_details", None), "reasoning_tokens", 0) or 0,
        }
        choice = response.choices[0]
        return (choice.message.content or "", self._tally(usage), choice.finish_reason,
                {"served_model": getattr(response, "model", None), "plan": None})

    def _rest(self, path: str, why) -> None:
        _PLAN_REST[path] = time.monotonic() + PLAN_REST_S
        self.logger.warning(f"ChatGPT plan {os.path.basename(path)} rests {PLAN_REST_S / 60:.0f} min ({why}); the next "
                            "plan serves until then, or the call waits")

    async def _plan_request(self, path, messages, name, schema) -> tuple[str, dict, str, str | None] | None:
        """One call on the ChatGPT plan whose credentials are at ``path``, in the form that path requires (streamed,
        not stored, no output cap): (reply text, token use, completion status, the model id the response names); None
        when it cannot serve it. A context error goes back to the ladder."""
        from openai import APIStatusError, AsyncOpenAI, BadRequestError

        cfg = self.config
        for attempt in range(PLAN_TRIES):
            code = None
            try:
                token = await asyncio.to_thread(chatgpt_plan.access_token, path)
                body = {"model": cfg.model, "instructions": messages[0]["content"],
                        "input": [{"role": "user", "content": messages[1]["content"]}],
                        "reasoning": {"effort": cfg.reasoning_effort}, "store": False, "stream": True}
                if self._plan_schema:
                    body["text"] = {"format": {"type": "json_schema", "name": name, "schema": schema, "strict": True}}
                # unstored responses complete with an empty output: the answer exists only in the text deltas
                final, text = None, ""
                async with AsyncOpenAI(api_key=token, timeout=TIMEOUT_S, max_retries=0) as plan:
                    async for event in await plan.responses.create(**body):
                        if event.type == "response.output_text.delta":
                            text += event.delta or ""
                        elif event.type == "response.completed":
                            final = event.response
                        elif event.type in ("response.failed", "error"):
                            failed = getattr(getattr(event, "response", None), "error", None) or event
                            code = getattr(failed, "code", None)
                            raise RuntimeError(f"plan call failed: {code}: {getattr(failed, 'message', '')}")
                if final is None:
                    raise RuntimeError("plan stream ended without response.completed")
                u = final.usage
                usage = {} if u is None else {
                    "input_tokens": u.input_tokens or 0,
                    "cached_tokens": getattr(u.input_tokens_details, "cached_tokens", 0) or 0,
                    "output_tokens": u.output_tokens or 0,
                    "reasoning_tokens": getattr(u.output_tokens_details, "reasoning_tokens", 0) or 0,
                }
                self._counts["reflect_plan_calls"] += 1
                return text or final.output_text or "", self._tally(usage), final.status, getattr(final, "model", None)
            except chatgpt_plan.PlanUnavailable as exc:
                self._rest(path, exc)
                break
            except BadRequestError as exc:
                if "context" in str(exc).lower():
                    raise
                if exc.code == "subscription_sharing_unsupported_capability" and self._plan_schema:
                    self._plan_schema = False
                    self.logger.warning(f"ChatGPT plan refused the answer schema ({exc.param}); asking without it")
                    continue
                self.logger.warning(f"ChatGPT plan call refused, the next plan serves it or the call waits: {exc}")
                code = exc.code
                break
            except APIStatusError as exc:
                code = exc.code
                self.logger.warning(f"ChatGPT plan call failed ({exc.status_code} {code}): {exc}")
            except Exception as exc:
                self.logger.warning(f"ChatGPT plan call failed: {exc!r}")
            if code in PLAN_OFF:
                self._rest(path, code)
                break
            if code not in PLAN_BUSY or attempt + 1 == PLAN_TRIES:
                break
            await asyncio.sleep(PLAN_BUSY_WAIT_S + random.uniform(0.0, 10.0))
        return None

    async def _create(self, create, rate_limit_error, **request):
        """One request, waiting out 429s for as long as the API asks, up to RATE_LIMIT_WAIT_S in all;
        a wait that would pass it (a per-day limit) fails at once."""
        deadline = time.monotonic() + RATE_LIMIT_WAIT_S
        while True:
            try:
                return await create(**request)
            except rate_limit_error as exc:
                # a spent quota, or one request above the per-minute limit, never clears by waiting
                if "insufficient_quota" in str(exc) or "Request too large" in str(exc):
                    raise
                wait = retry_after(str(exc))
                wait = (20.0 if wait is None else wait) + random.uniform(1.0, 10.0)
                if time.monotonic() + wait > deadline:
                    raise
                self._counts["reflect_rate_limited"] += 1
                await asyncio.sleep(wait)

    def call_metrics(self) -> dict[str, float]:
        out = {**super().call_metrics(), **{key: float(self._counts[key]) for key in (
            *USAGE, "reflect_leaky_hints", "reflect_rate_limited", "reflect_unsafe_hints", "reflect_plan_calls",
            "reflect_plan_backup_calls", "reflect_plan_fallbacks", "reflect_plan_waits", "reflect_reference_fallback")}}
        if self.config.judge_call is not None:
            out.update({key: float(self._counts[key]) for key in (
                "reflect_judged", "reflect_judge_dropped", "reflect_judge_failed")})
        # only the trajectory that wrote its task's digest reports how many attempts it read
        if self._counts["reflect_digest_attempts"]:
            out["reflect_digest_attempts"] = float(self._counts["reflect_digest_attempts"])
        return out

    def _tally(self, usage: dict[str, int]) -> dict[str, int]:
        for key, value in usage.items():
            self._counts[f"reflect_{key}"] += value
        return usage

    def _hints(self, text: str, turns: list[dict], task: str,
               parse: str = "hints") -> tuple[dict[int, str] | None, dict[int, list[str]]]:
        """The best turns in the model's order, capped at the budget, with the names each hint
        cites that the agent had not seen before that turn (logged, never used to drop a hint).
        None for a reply the parser cannot read: no answer object, no list of picks, or no pick
        with its hint's field."""
        answer = self._extract_json_object(text, strict=False)
        if not isinstance(answer, dict):
            top = None
        elif parse == "turn_hint":
            top = [{"turn": answer.get("turn"), "hint": answer.get("hint")}]
        elif parse in ("placed_checks", "placed_notes", "grouped_notes", "success_hints", "reference_hints"):
            notes, version = answer.get("notes"), "check" if parse == "placed_checks" else "note"
            top = [{"turn": n.get("turn"), "hint": n.get(version)} if isinstance(n, dict) else None for n in notes] \
                if isinstance(notes, list) else None
        else:
            top = answer.get("top")
        if not isinstance(top, list) or top and not any(
                isinstance(pick, dict) and isinstance(pick.get("hint"), str) for pick in top):
            return None, {}
        valid = {turn["step"] for turn in turns}
        hints: dict[int, str] = {}
        for pick in top if isinstance(top, list) else []:
            if len(hints) >= self.config.max_selected_turns:
                break
            step, hint = (pick.get("turn"), pick.get("hint")) if isinstance(pick, dict) else (None, None)
            # a reply no schema bound may give the turn as a string
            if isinstance(step, str) and step.strip().isdigit():
                step = int(step)
            if step in valid and step not in hints and isinstance(hint, str) and hint.strip():
                if UNSAFE.search(hint):
                    self._counts["reflect_unsafe_hints"] += 1
                    self.logger.warning(f"Hint for turn {step} dropped, it carries chat control text: {hint!r}")
                    continue
                hints[step] = self._clip_diagnosis(hint.strip())
        return hints, self._leaks(hints, turns, task)

    @staticmethod
    def _leaks(hints: dict[int, str], turns: list[dict], task: str) -> dict[int, list[str]]:
        leaks = {}
        for step in hints:
            seen = "\n".join([task] + ["\n".join([turn["response"], *(t["observation"] or "" for t in turn["tools"]),
                                                  turn.get("format_error") or ""])
                                       for turn in turns if turn["step"] < step])
            names = unseen_names(hints[step], seen)
            if names:
                leaks[step] = names
        return leaks

    def _render_success(self, success: dict, gold: str) -> str:
        """A successful attempt as a failure's comparison reads it: every turn's reasoning, the first lines of its tool
        call, the first and last lines of its output, then the attempt's patch. Its turns are P1, P2, ... to stay apart
        from the failure's."""
        head, tail = SUCCESS_THOUGHT_CHARS
        rows = []
        for turn in success.get("turns") or []:
            thought, closed, _ = SPECIAL.sub("", turn["response"]).partition("</think>")
            thought = thought.replace("<think>", "").strip() if closed else ""
            if len(thought) > head + tail:
                thought = (f"{thought[:head]}\n[... {len(thought) - head - tail} characters of reasoning cut ...]\n"
                           f"{thought[-tail:]}")
            output = compact_output(turn)
            rows.append(f"### P{turn['step']}\n" + (f"Reasoning:\n{thought}\n" if thought else "")
                        + f"Tool Call: {compact_call(turn)}\nOutput:" + ("\n" if "\n" in output else " ") + output)
        patch = success.get("agent_patch") or ""
        patch = fence(self._clip(patch_view(patch, gold), SUCCESS_PATCH_CHARS), "diff") if patch else "(empty)"
        return ("<successful_attempt>\n" + "\n\n".join(rows) + "\n</successful_attempt>\n\n"
                "Final result of the successful attempt:\n" + patch)

    def _render_attempt(self, turns: list[dict], obs_cap: int | None, resp_cap: int | None,
                        hints: dict[int, str] | None = None) -> str:
        # once the ladder cuts outputs, an edit's confirmation keeps its first sentence and any warning after it
        short_echo = obs_cap is not None and obs_cap < self.config.max_observation_chars
        parts = []
        for turn in turns:
            # the judge reads each hint where the agent would: just before its turn
            if hints and turn["step"] in hints:
                parts.append(f"### Hint shown to the agent before turn {turn['step']}\n{hints[turn['step']]}")
            output = ("\n".join(t["observation"] or "" for t in turn["tools"]) if turn["tools"]
                      else turn.get("format_error") or "(no tool call)")
            if short_echo:
                output = EDIT_ECHO.sub(lambda m: f"{m[1]} [the {m[2].count(chr(10)) + 1} edited line"
                                                 f"{'s' if chr(10) in m[2] else ''} it echoed: not shown]", output)
            shown = labelled_turn(self._clip_turn(raw_turn(turn["response"]), resp_cap))
            parts.append(f"### Turn {turn['step']}\n{shown}\n\n"
                         f"### Output of turn {turn['step']}\n{self._clip(output, obs_cap)}")
        rendered = {turn["step"] for turn in turns}
        parts += [f"### Hint shown to the agent before turn {step}\n{hints[step]}"
                  for step in sorted(hints or {}) if step not in rendered]
        return "\n\n".join(parts)

    def _clip_turn(self, raw: str, cap: int | None) -> str:
        """The reasoning stays whole; ``cap`` cuts only the reply after it, as ``_clip_response`` cuts a reply.
        A turn with neither a closed reasoning nor a call is reasoning cut off by the turn's token limit."""
        thought, sep, rest = raw.partition("</think>")
        if sep:
            return thought + sep + self._clip_response(rest, cap)
        return self._clip_response(raw, cap) if any(m in raw for m in CALL_MARKERS) else raw


register_langfuse_op("ApiReflector.reflect_trajectory", name="reflection", as_type="evaluator")
