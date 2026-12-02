"""A failure's reflection reading one successful attempt of its task: which attempt, how it is shown, the call a task
with a success gets and the call a task with none gets, and the agent loop's step that hands it over."""

import asyncio
import json
import sys

import pytest

from uni_agent.reflection.api import SUCCESS_PATCH_CHARS, ApiReflector
from uni_agent.reflection.base import ReflectionFailed
from uni_agent.reflection.facts import closest_success
from uni_agent.reflection.group import TaskGroup

from .test_reflection_api_on_cpu import TASK, TURNS, Policy, fake_openai
from .test_reflection_group_on_cpu import attempt, fast_polls  # noqa: F401

SUCCESS_CALL = {"id": "success", "parse": "success_hints", "system": "sys", "user": "{task}|{turns}|{success}"}
REFERENCE_CALL = {"id": "reference", "parse": "reference_hints", "system": "sys", "user": "{task}|{turns}|{gold}"}


def success_config(**over):
    return ApiReflector.Config(**{"name": "openai", "model": "gpt-6-luna", "enabled": True, "max_selected_turns": 5,
                                  "include_agent_patch": False, "include_exec_feedback": False,
                                  "calls": [SUCCESS_CALL, REFERENCE_CALL], **over})


def patch(path, start, text="x"):
    return f"diff --git a/{path} b/{path}\n--- a/{path}\n+++ b/{path}\n@@ -{start},2 +{start},2 @@\n-{text}\n+{text}2\n"


def turn(step, action, thought="I look.", observation="out"):
    return {"step": step, "response": f"{thought}\n</think>\n\n<tool_call>...</tool_call>",
            "tools": [{"action": action, "observation": observation}]}


# --- which successful attempt ----------------------------------------------------------------------


def test_the_closest_success_shares_changed_files_then_places_then_named_files_then_is_shorter():
    mine, turns = patch("pkg/a.py", 40), [turn(1, "cat pkg/a.py"), turn(2, "cat pkg/util.py")]
    other_file = {"turns": [turn(1, "cat pkg/a.py")], "agent_patch": patch("pkg/b.py", 40)}
    same_file = {"turns": [turn(1, "ls"), turn(2, "ls")], "agent_patch": patch("pkg/a.py", 400)}
    same_place = {"turns": [turn(1, "ls"), turn(2, "ls"), turn(3, "ls")], "agent_patch": patch("pkg/a.py", 45)}
    assert closest_success(mine, turns, [other_file, same_file, same_place]) is same_place
    assert closest_success(mine, turns, [other_file, same_file]) is same_file
    # no changed file in common: the files both named in a command, then the fewer turns
    named = {"turns": [turn(1, "cat pkg/util.py"), turn(2, "ls")], "agent_patch": patch("pkg/c.py", 1)}
    short = {"turns": [turn(1, "ls")], "agent_patch": patch("pkg/c.py", 1)}
    assert closest_success(mine, turns, [short, named]) is named
    assert closest_success(mine, [turn(1, "ls")], [named, short]) is short
    assert closest_success(mine, turns, []) is None
    assert closest_success(mine, turns, [{"turns": [], "agent_patch": mine}]) is None, "an attempt with no turns is not read"


def test_tests_and_scripts_do_not_make_two_attempts_close():
    mine = patch("tests/test_a.py", 1) + patch("reproduce_issue.py", 1)
    theirs = {"turns": [turn(1, "ls")] * 9, "agent_patch": patch("tests/test_a.py", 1) + patch("reproduce_issue.py", 1)}
    short = {"turns": [turn(1, "ls")], "agent_patch": patch("pkg/a.py", 1)}
    assert closest_success(mine, [], [theirs, short]) is short


# --- how it is shown -------------------------------------------------------------------------------


def test_a_success_reads_as_its_reasoning_with_the_first_lines_of_each_call_and_output():
    reflector = ApiReflector(Policy(), success_config())
    success = {"agent_patch": patch("pkg/a.py", 40), "turns": [
        turn(1, "cd /repo && python - <<'EOF'\nimport pkg\nprint(pkg.f())\nEOF", thought="<think>\nThe cause is in f.",
             observation="Observation:\nfirst line\nmiddle\n\nlast line"),
        turn(2, "ls", thought="x" * 15_000, observation="one line"),
        {"step": 3, "response": "no reasoning tag here", "tools": []},
    ]}
    shown = reflector._render_success(success, gold="")
    assert shown.startswith("<successful_attempt>\n### P1\nReasoning:\nThe cause is in f.\n"
                            "Tool Call: cd /repo && python - <<'EOF'\nimport pkg\nprint(pkg.f()) (+1 lines)\n"
                            "Output:\nfirst line\nmiddle\nlast line\n\n### P2\n")
    assert "[... 3000 characters of reasoning cut ...]" in shown, "a runaway reasoning turn keeps its start and its end"
    assert "Tool Call: ls\nOutput: one line\n\n### P3\nTool Call: (no tool call)\nOutput: (no output)\n</successful_attempt>" in shown
    assert shown.endswith("Final result of the successful attempt:\n```diff\n" + patch("pkg/a.py", 40).rstrip() + "\n```")
    huge = dict(success, agent_patch=patch("pkg/a.py", 1, "y" * (3 * SUCCESS_PATCH_CHARS)))
    assert len(reflector._render_success(huge, gold="")) < len(shown) + 2 * SUCCESS_PATCH_CHARS


# --- the call a failure gets -----------------------------------------------------------------------


def reply(*turns, success=True):
    note = {"quote": "q", "reason": "r", **({"success_turn": "P3"} if success else {})}
    return json.dumps({"failure": "it stopped early", "no_note_reason": "",
                       "notes": [{"turn": t, **note, "note": f"note {t}"} for t in turns]})


def test_a_task_with_a_success_gets_the_success_call_and_a_task_with_none_the_reference_call(monkeypatch):
    success = {"turns": [turn(7, "ls")], "agent_patch": patch("pkg/a.py", 1)}
    for given, success_read, tail in ((success, True, "</successful_attempt>"), (None, False, "|```diff\ng\n```")):
        seen = []
        monkeypatch.setitem(sys.modules, "openai", fake_openai([reply(1, 2, success=success_read)], seen))
        reflector = ApiReflector(Policy(), success_config())
        hints = asyncio.run(reflector.reflect_trajectory(task=TASK, turns=TURNS, gold="g", feedback="f", success=given))
        assert hints == {1: "note 1", 2: "note 2"}
        assert ("### P7" in seen[0]["input"]) is success_read and tail in seen[0]["input"]
        wanted = seen[0]["text"]["format"]["schema"]["properties"]["notes"]["items"]["required"]
        assert ("success_turn" in wanted) is success_read


def test_a_hint_for_the_start_is_one_note_at_the_first_turn(monkeypatch):
    first = TURNS[0]["step"]
    monkeypatch.setitem(sys.modules, "openai", fake_openai([reply(first, 2)], []))
    reflector = ApiReflector(Policy(), success_config(max_selected_turns=1))
    hints = asyncio.run(reflector.reflect_trajectory(task=TASK, turns=TURNS, gold="g", feedback="f", success=None))
    assert hints == {first: f"note {first}"}


NO_NOTE = json.dumps({"failure": "it stopped early", "notes": [], "no_note_reason": "nothing to add"})
UNREADABLE = ("I would look at the parser first.",
              json.dumps({"failure": "f", "hints": [{"turn": 1, "note": "n"}], "no_note_reason": ""}),
              json.dumps({"failure": "f", "notes": [{"turn": 1, "hint": "h"}], "no_note_reason": ""}))


def test_a_reply_the_parser_cannot_read_fails_the_call_and_one_with_no_note_is_empty(monkeypatch):
    """Prose, or the answer under other field names, at every draw is a failed call; a reply that parses to no note, or
    to notes the parser drops, is an empty one. Either is drawn once more first."""
    for given in UNREADABLE:
        seen = []
        monkeypatch.setitem(sys.modules, "openai", fake_openai([given], seen))
        reflector = ApiReflector(Policy(), success_config())
        call = reflector.reflect_trajectory(task=TASK, turns=TURNS, gold="g", feedback="f", success=None)
        with pytest.raises(ReflectionFailed, match="no reply the parser could read"):
            asyncio.run(call)
        assert len(seen) == 2, given
    for given in (NO_NOTE, reply(99, success=False)):
        seen = []
        monkeypatch.setitem(sys.modules, "openai", fake_openai([given], seen))
        reflector = ApiReflector(Policy(), success_config())
        assert asyncio.run(reflector.reflect_trajectory(task=TASK, turns=TURNS, gold="g", feedback="f")) == {}
        assert len(seen) == 2, given
    # one readable draw among unreadable ones makes the call empty, not failed
    monkeypatch.setitem(sys.modules, "openai", fake_openai([UNREADABLE[0], NO_NOTE], []))
    reflector = ApiReflector(Policy(), success_config())
    assert asyncio.run(reflector.reflect_trajectory(task=TASK, turns=TURNS, gold="g", feedback="f")) == {}


def test_the_two_calls_come_in_order_without_a_digest_and_only_the_first_names_the_success():
    assert success_config().reads_successes
    assert not success_config(calls=[dict(REFERENCE_CALL, parse="grouped_notes")]).reads_successes
    with pytest.raises(ValueError, match="names {success}"):
        success_config(calls=[SUCCESS_CALL, dict(REFERENCE_CALL, user="{task}|{success}")])
    with pytest.raises(ValueError, match="names {success}"):
        success_config(calls=[dict(SUCCESS_CALL, user="{task}|{gold}"), REFERENCE_CALL])
    with pytest.raises(ValueError, match="failed_only stays on"):
        success_config(failed_only=False)
    with pytest.raises(ValueError):
        success_config(calls=[REFERENCE_CALL, SUCCESS_CALL])


# --- the agent loop's step (imports verl) -----------------------------------------------------------


class StubReflector:
    def __init__(self, log):
        self.log = log

    async def reflect_trajectory(self, **kwargs):
        self.log.append(kwargs.get("success"))
        return {0: "a note"}

    def call_metrics(self):
        return {"reflect_calls": 1.0}


def run_group(monkeypatch, tmp_path, rewards):
    from uni_agent import agent_loop
    from uni_agent.agent_loop import UniAgentLoop

    log = []
    monkeypatch.setattr(agent_loop, "load_reflector", lambda *a, **k: StubReflector(log))
    block = success_config().model_dump()
    attempts = [attempt(tmp_path, f"a{i}", r, log, size=len(rewards)) for i, r in enumerate(rewards)]

    async def go():
        return await asyncio.gather(*(UniAgentLoop._maybe_reflect(loop, result, {"reflection": block}, validate=False)
                                      for loop, result in attempts))

    return asyncio.run(go()), [result for _, result in attempts], log


def test_a_failure_reads_a_successful_sibling_and_a_task_with_none_reads_none(monkeypatch, tmp_path):
    hints, results, log = run_group(monkeypatch, tmp_path, [0.0, 1.0, 0.0])
    assert hints == [{0: "a note"}, {}, {0: "a note"}], "a success is never reflected"
    assert [s["agent_patch"] for s in log] == ["patch-a1"] * 2, "each failure is handed its task's success"
    assert all(results[i]["metrics"]["agent/reflect_success"] == 1.0 for i in (0, 2))
    hints, results, log = run_group(monkeypatch, tmp_path / "all_fail", [0.0, 0.0])
    assert hints == [{0: "a note"}] * 2 and log == [None, None]
    assert all(r["metrics"]["agent/reflect_success"] == 0.0 for r in results)


def test_the_loop_counts_a_writer_nothing_can_read_as_failed_and_a_reply_with_no_note_as_empty(monkeypatch, tmp_path):
    """The flags the trainer's writer check reads."""
    import types

    from .test_reflection_on_cpu import _maybe_reflect, _traj_step

    block = success_config().model_dump()
    quiet = types.SimpleNamespace(critical=lambda _m: None)
    for given, flags in ((UNREADABLE[0], (1.0, 0.0)), (UNREADABLE[2], (1.0, 0.0)), (NO_NOTE, (0.0, 1.0)),
                         (reply(0, success=False), (0.0, 0.0))):
        monkeypatch.setitem(sys.modules, "openai", fake_openai([given], []))
        hints, _, result = _maybe_reflect(tmp_path, block, [_traj_step(0)], logger=quiet)
        assert (result["metrics"]["reflect_failed"], result["metrics"]["reflect_empty"]) == flags, given
        assert bool(hints) is (flags == (0.0, 0.0))


def test_a_success_call_makes_the_attempts_of_a_task_meet(tmp_path):
    import types

    from uni_agent.agent_loop import UniAgentLoop

    loop = types.SimpleNamespace(
        config=types.SimpleNamespace(actor_rollout_ref=types.SimpleNamespace(rollout=types.SimpleNamespace(n=8))),
        run_id="r")
    block = {"reflection": success_config().model_dump(), "log_dir": str(tmp_path)}
    assert isinstance(UniAgentLoop._task_group(loop, block, {"uid": "u"}), TaskGroup)
    assert UniAgentLoop._task_group(loop, block, {"uid": "u", "validate": True}) is None
