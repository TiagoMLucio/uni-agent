"""Several calls per rollout: one drafts hints, later ones select turns or repair each hint.

A call sees exactly the fields its ``user`` template names, so a stage is kept from the reference
patch by construction rather than by an instruction it can disregard: a repair stage naming only
``{task} {prefix} {turn} {hint}`` cannot reach the patch at all. That is what a single call cannot
express, since ``{prefix}`` is the trajectory truncated to the hinted turn.
"""

import asyncio
import json
import re
from collections import Counter
from string import Formatter
from typing import Any, ClassVar, Literal

from pydantic import BaseModel, ConfigDict, model_validator

from uni_agent.reflection.base import FINAL_MARKER, AbstractReflector, BaseReflectionConfig, ReflectionFailed
from uni_agent.reflection.facts import patch_delta, patch_view, turn_candidates
from uni_agent.reflection.registry import register_reflector
from uni_agent.tracing import register_langfuse_op, rollout_trace_op

TURNS_MARKER = "FINAL_TURNS_JSON:"
#: the answers only the api reflector parses
API_PARSES = frozenset({"turn_hint", "placement", "note", "check", "placed_checks", "placed_notes", "grouped_notes",
                        "digest", "verdicts"})

TRACE_FIELDS = frozenset({"task", "outcome", "gold", "agent_patch", "feedback", "turns",
                         "candidates", "delta"})
TURN_FIELDS = frozenset({"prefix", "turn", "hint"})
#: the previous call's reply, so a stage can react to one without being handed the trajectory
PREV_FIELD = "prev"
#: each privileged input and the user fields it fills; {delta} is built from both patches, so a
#: stage naming it consumes them without naming either
INPUT_FIELDS = {
    "include_gold": ("gold", "delta"),
    "include_agent_patch": ("agent_patch", "delta"),
    "include_exec_feedback": ("feedback",),
}

_JSON_DECODER = json.JSONDecoder()
_DROP = {"DROP", "NONE", "REMOVE"}
#: chat-template control tokens survive in the raw completion; a trailing <|im_end|>
#: made every reply look like a rewrite, since it is a word the draft cannot contain
_SPECIAL = re.compile(r"<\|[^|]*\|>")


def _fields(template: str) -> set[str]:
    return {name for _, name, _, _ in Formatter().parse(template) if name} - {"k"}


def _words(text: str) -> list[str]:
    """Words reduced to letters and digits, so a deletion may reflow punctuation at the seam."""
    return [w for w in (re.sub(r"[^a-z0-9]+", "", t.lower()) for t in (text or "").split()) if w]


def is_deletion_of(candidate: str, original: str) -> bool:
    """Whether ``candidate`` is ``original`` with whole words removed and nothing added."""
    it = iter(_words(original))
    return all(any(w == o for o in it) for w in _words(candidate))


class CallSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str
    system: str
    user: str
    #: ``task`` is the api reflector's digest call: once per task, over its successful attempts; ``hints`` its judge
    #: call, once per failure over the hints written for it
    per: Literal["trace", "turn", "task", "hints"] = "trace"
    #: ``turn_hint`` is the api reflector's answer naming one turn and its hint; ``placement`` then
    #: ``note`` or ``check`` are its two calls, the first naming the turn, the second writing its hint;
    #: ``placed_checks`` is its one call that places notes on several turns and writes each one's check,
    #: ``placed_notes`` a call that places them and writes only each note, which is the hint;
    #: ``grouped_notes`` the same with each note labelled by its prompt's group and case and the evidence before it;
    #: ``digest`` the per-task call's summary of the successful attempts;
    #: ``success_hints`` a call that reads one of the task's successful attempts as ``{success}`` and names, with each
    #: hint, the turn of it that went the other way; ``reference_hints`` its counterpart for a task no attempt solved;
    #: ``verdicts`` the judge's reading of each hint: supported, derivable or unsupported by what the agent had seen
    parse: Literal["text", "turns", "hints", "turn_hint", "placement", "note", "check", "placed_checks",
                   "placed_notes", "grouped_notes", "digest", "success_hints", "reference_hints", "verdicts"] = "text"
    #: ``delete_only`` refuses a reply that introduces a word the draft did not have. The stage
    #: sees the draft, which was written with the patch, so an unconstrained rewrite can restate
    #: privileged content the stage itself never saw.
    edit: Literal["free", "delete_only"] = "free"
    max_output_tokens: int | None = None


class PipelineReflectionConfig(BaseReflectionConfig):
    calls: list[CallSpec]

    @model_validator(mode="after")
    def _check_calls(self):
        if not self.calls:
            raise ValueError("pipeline reflector needs at least one call")
        if self.calls[-1].parse != "hints":
            raise ValueError("the last call must have parse=hints, or the pipeline yields none")
        for index, call in enumerate(self.calls):
            if call.per == "task":
                raise ValueError(f"call {call.id!r}: per=task is the api reflector's digest call")
            if call.per == "hints":
                raise ValueError(f"call {call.id!r}: per=hints is the api reflector's judge call")
            allowed = set(TRACE_FIELDS)
            if index:
                allowed.add(PREV_FIELD)
            if call.per == "turn":
                allowed |= TURN_FIELDS
            unknown = _fields(call.user) - allowed
            if unknown:
                raise ValueError(f"call {call.id!r} references fields it cannot be given: {sorted(unknown)}")
            if call.parse in API_PARSES:
                raise ValueError(f"call {call.id!r}: parse={call.parse} is the api reflector's answer")
            if call.per == "turn" and call.parse == "turns":
                raise ValueError(f"call {call.id!r}: a per-turn call cannot select the turns")
            if call.edit == "delete_only" and call.parse != "hints":
                raise ValueError(f"call {call.id!r}: edit=delete_only only applies to parse=hints")
        if self.enabled:
            self._check_inputs()
        return self

    def _check_inputs(self) -> None:
        """Each privileged input against the fields the stages name: an input nothing names is
        gathered for nothing, and a field whose input is off renders as "(not available)", so the
        prompt reasons from something it was never given."""
        named = set().union(*(_fields(call.user) for call in self.calls))
        for flag, fields in INPUT_FIELDS.items():
            used = sorted(f for f in fields if f in named)
            slots = " or ".join("{" + f + "}" for f in fields)
            if getattr(self, flag) and not used:
                raise ValueError(f"{flag} is on but no call names {slots}")
            if not getattr(self, flag) and used:
                raise ValueError(
                    f"{flag} is off but a call names {' and '.join('{' + f + '}' for f in used)}, "
                    "which would render as (not available)"
                )


@register_reflector("pipeline")
class PipelineReflector(AbstractReflector):
    Config: ClassVar[type[BaseReflectionConfig]] = PipelineReflectionConfig

    @rollout_trace_op
    async def reflect_trajectory(
        self, task: str, turns: list[dict], gold: str, feedback: str, outcome: str = "", agent_patch: str = ""
    ) -> dict[int, str]:
        cfg = self.config
        k = str(cfg.max_selected_turns)
        gold = self._clip(gold, cfg.max_patch_chars) if gold else gold
        attempt = (self._clip(patch_view(agent_patch, gold), cfg.max_patch_chars) if agent_patch
                   else "(empty: no change was extracted from the attempt)")
        base: dict[str, Any] = {
            "task": task,
            "outcome": outcome or "(not available)",
            "agent_patch": attempt if cfg.include_agent_patch else "(not available)",
            "gold": gold if cfg.include_gold and gold else "(not available)",
            "feedback": feedback if cfg.include_exec_feedback and feedback else "(not available)",
            "candidates": turn_candidates(turns),
            #: the two patches as a replacement rather than two diffs to be compared:
            #: asked to do that comparison itself the writer reads the deleted side as
            #: the destination and prescribes the bug
            "delta": (patch_delta(gold, agent_patch)
                      if cfg.include_gold and gold else "(not available)"),
        }
        hints: dict[int, str] = {}
        selected: list[int] = []
        prev = ""

        for call in cfg.calls:
            if call.per == "turn":
                if not selected:
                    break
                hints = await self._run_per_turn(call, selected, turns, base, prev, k, hints)
                selected = sorted(hints)
                continue

            # what this stage would keep: also the retry's acceptance test, so a reply is
            # re-drawn exactly when it would have produced nothing
            if call.parse == "turns":
                usable = lambda t: bool([s for s in self._parse_turns(t)
                                         if s in {x["step"] for x in turns}])
            elif call.parse == "hints":
                usable = lambda t: bool(self._keep_valid(self._parse(t), turns))
            else:
                usable = None

            text = await self._ask(
                call.system.replace("{k}", k),
                lambda obs, resp, c=call, p=prev: self._render(c.user, k, base, turns, obs, resp, prev=p),
                call.max_output_tokens,
                stage=call.id,
                accept=usable,
            )
            # before any hint, a stage finding nothing is an empty reflection; once hints exist, a
            # stage still unusable after its redraws means the pipeline did not run as decided
            if call.parse == "turns":
                fresh = [step for step in self._parse_turns(text) if step in {t["step"] for t in turns}]
                if not fresh:
                    if hints:
                        raise ReflectionFailed(f"{call.id}: no usable turns after every redraw")
                    break
                selected = fresh
            elif call.parse == "hints":
                fresh = self._keep_valid(self._parse(text), turns)
                if not fresh:
                    if hints:
                        raise ReflectionFailed(f"{call.id}: no usable hints after every redraw")
                    break
                hints = fresh
                selected = sorted(hints)
            prev = text
        return hints

    async def _run_per_turn(self, call, selected, turns, base, prev, k, hints) -> dict[int, str]:
        replies = await asyncio.gather(
            *(self._ask(
                call.system.replace("{k}", k),
                lambda obs, resp, s=step: self._render(
                    call.user, k, base, turns, obs, resp, prev=prev, step=s, hint=hints.get(s, "")
                ),
                call.max_output_tokens,
                stage=call.id,
                step=step,
            ) for step in selected),
            # every call finishes before one failure fails the stage, so none is left running
            return_exceptions=True,
        )
        failure = next((reply for reply in replies if isinstance(reply, BaseException)), None)
        if failure is not None:
            raise failure
        if call.parse != "hints":
            return hints
        out, tally = dict(hints), Counter()
        for step, reply in zip(selected, replies, strict=True):
            # a rewrite leaves the drafted hint standing, which is the worst case this stage can produce
            text, outcome = self._adopt(reply, hints.get(step, ""), call.edit)
            tally[outcome] += 1
            if text:
                out[step] = self._clip_diagnosis(text)
            else:
                out.pop(step, None)
        # "unchanged" is the stage saying there is nothing to cut; "rewrote" is the guard firing.
        # Reporting them together once hid a run where every reply was a rewrite.
        summary = ", ".join(f"{n} {k}" for k, n in sorted(tally.items()))
        self.logger.info(f"Reflection {call.id}: {summary}")
        return out

    def _render(self, template, k, base, turns, obs_cap, resp_cap, prev="", step=None, hint="") -> str:
        wanted = _fields(template)
        values = {name: base[name] for name in wanted if name in base}
        if "turns" in wanted:
            values["turns"] = self._render_turns(turns, obs_cap, resp_cap)
        if "prefix" in wanted:
            before = [turn for turn in turns if turn["step"] < step]
            values["prefix"] = self._render_turns(before, obs_cap, resp_cap) or "(nothing yet)"
        if "turn" in wanted:
            values["turn"] = str(step)
        if "hint" in wanted:
            values["hint"] = hint
        if PREV_FIELD in wanted:
            values[PREV_FIELD] = prev
        return template.replace("{k}", k).format(**values)

    def _adopt(self, raw: str, original: str, edit: str) -> tuple[str | None, str]:
        """The stage's hint for one turn, with what it did: the text, or ``original`` when it
        declines to edit, or None to drop.

        Without the marker the reply is taken as its last line: a stage that writes its audit and
        forgets the marker would otherwise ship the whole audit as the hint.
        """
        if FINAL_MARKER in raw:
            text = raw.rsplit(FINAL_MARKER, 1)[1]
        else:
            text = next((line for line in reversed((raw or "").splitlines()) if line.strip()), "")
        text = " ".join(_SPECIAL.sub(" ", text).split()).strip().strip('"')
        if not text:
            return (original or None), "empty"
        if text.upper() in _DROP:
            return None, "dropped"
        if text == " ".join(original.split()):
            return original, "unchanged"
        if edit == "delete_only" and not is_deletion_of(text, original):
            # the lab sees no rewrites at all on this prompt, so when training sees nothing but,
            # the reply itself is the only evidence of what the stage is really being asked
            self.logger.info(f"Reflection rewrote, draft kept | draft={original[:160]!r} "
                             f"| reply={text[:220]!r}")
            return (original or None), "rewrote"
        return text, "edited"

    @staticmethod
    def _parse_turns(text: str) -> list[int]:
        tail = text.rsplit(TURNS_MARKER, 1)[1] if TURNS_MARKER in text else text
        index = tail.find("{")
        while index != -1:
            try:
                obj = _JSON_DECODER.raw_decode(tail, index)[0]
            except json.JSONDecodeError:
                index = tail.find("{", index + 1)
                continue
            if isinstance(obj, dict) and isinstance(obj.get("turns"), list):
                return [int(x) for x in obj["turns"] if str(x).lstrip("-").isdigit()]
            index = tail.find("{", index + 1)
        found = re.findall(r"\[([\d,\s]*)\]", tail)
        return [int(x) for x in re.findall(r"\d+", found[-1])] if found else []


register_langfuse_op("PipelineReflector.reflect_trajectory", name="reflection", as_type="evaluator")
