"""A reflection deferred to the trainer and judged note by note: the judge call's place in a config, the notes it keeps,
a failure that stores its call instead of making it, and the trainer's phase that makes the stored calls on the job's
own servers and hands each segment row the hints of its turns."""

import asyncio
import gzip
import json
import sys
import types

import pytest

from uni_agent.reflection import deferred
from uni_agent.reflection.api import ApiReflector
from uni_agent.reflection.base import ReflectionFailed
from uni_agent.reflection.pipeline import PipelineReflectionConfig

from .test_reflection_api_on_cpu import TASK, TURNS, Policy, fake_openai
from .test_reflection_success_on_cpu import SUCCESS_CALL, REFERENCE_CALL, reply
from .test_reflection_group_on_cpu import attempt, fast_polls  # noqa: F401

JUDGE_CALL = {"id": "judge", "per": "hints", "parse": "verdicts", "system": "sys",
              "user": "{task}|{turns}|{hinted_turns}"}


def judged_config(**over):
    return ApiReflector.Config(**{"name": "openai", "model": "Qwen/Qwen3.8-27B-FP8", "enabled": True,
                                  "max_selected_turns": 5, "include_agent_patch": False, "include_exec_feedback": False,
                                  "base_url": "http://node:8100/v1", "reasoning_effort": "xhigh",
                                  "calls": [SUCCESS_CALL, REFERENCE_CALL, JUDGE_CALL], **over})


def verdicts(**by_turn):
    return json.dumps({"verdicts": [{"turn": int(t[1:]), "verdict": v, "claim": "", "reason": "r"}
                                    for t, v in by_turn.items()]})


# --- the judge call's place ------------------------------------------------------------------------


def test_the_judge_is_the_last_call_reads_only_its_fields_and_answers_verdicts():
    config = judged_config()
    assert config.judge_call.id == "judge" and [c.id for c in config.trace_calls] == ["success", "reference"]
    assert config.reads_successes
    with pytest.raises(ValueError, match="last call"):
        judged_config(calls=[SUCCESS_CALL, JUDGE_CALL, REFERENCE_CALL])
    with pytest.raises(ValueError, match="parses its answer as verdicts"):
        judged_config(calls=[SUCCESS_CALL, REFERENCE_CALL, dict(JUDGE_CALL, parse="hints")])
    with pytest.raises(ValueError, match="cannot be given"):
        judged_config(calls=[SUCCESS_CALL, REFERENCE_CALL, dict(JUDGE_CALL, user="{gold}|{turns}")])
    with pytest.raises(ValueError, match="judge's answer"):
        judged_config(calls=[SUCCESS_CALL, dict(REFERENCE_CALL, parse="verdicts")])
    with pytest.raises(ValueError, match="per=hints"):
        PipelineReflectionConfig(name="pipeline", enabled=True,
                                 calls=[dict(JUDGE_CALL, parse="hints", user="{turns}")])


def test_a_deferred_reflection_has_no_endpoint_no_plans_and_no_digest():
    assert judged_config(base_url=None, deferred=True).deferred
    with pytest.raises(ValueError, match="own reflector servers"):
        judged_config(deferred=True)
    with pytest.raises(ValueError, match="own reflector servers"):
        judged_config(base_url=None, deferred=True, plan_credentials=["plan.json"])


def test_a_null_sampling_clears_an_inherited_one():
    assert judged_config(sampling=None).sampling == {}
    assert judged_config(sampling={"temperature": 1.0}).sampling == {"temperature": 1.0}


# --- the hints it keeps ----------------------------------------------------------------------------


def run_judged(monkeypatch, judge_replies, **over):
    seen = []
    monkeypatch.setitem(sys.modules, "openai", fake_openai([reply(1, 2, success=False), *judge_replies], seen))
    reflector = ApiReflector(Policy(), judged_config(**over))
    hints = asyncio.run(reflector.reflect_trajectory(task=TASK, turns=TURNS, gold="g", feedback="f"))
    return hints, seen, reflector.call_metrics()


def test_the_judge_keeps_supported_and_derivable_hints_and_drops_unsupported_ones(monkeypatch):
    hints, seen, metrics = run_judged(monkeypatch, [verdicts(t1="supported", t2="unsupported")])
    assert hints == {1: "note 1"} and len(seen) == 2, "one judge call for the failure's hints"
    assert (metrics["reflect_judged"], metrics["reflect_judge_dropped"], metrics["reflect_judge_failed"]) == (2, 1, 0)
    hints, _, _ = run_judged(monkeypatch, [verdicts(t1="derivable", t2="supported")])
    assert hints == {1: "note 1", 2: "note 2"}


def test_the_judge_reads_the_attempt_up_to_the_last_hint_with_each_hint_before_its_turn(monkeypatch):
    _, seen, _ = run_judged(monkeypatch, [verdicts(t1="supported", t2="supported")])
    prompt = seen[1]["messages"][1]["content"]
    marks = ["### Turn 0", "### Hint shown to the agent before turn 1\nnote 1", "### Turn 1",
             "### Hint shown to the agent before turn 2\nnote 2"]
    assert [prompt.index(mark) for mark in marks] == sorted(prompt.index(mark) for mark in marks)
    assert "### Turn 2" not in prompt and prompt.endswith("|turn 1, turn 2")


def test_a_note_whose_turn_is_a_string_keeps_its_turn(monkeypatch):
    seen = []
    replies = [reply("1", "2", success=False), verdicts(t1="supported", t2="supported")]
    monkeypatch.setitem(sys.modules, "openai", fake_openai(replies, seen))
    hints = asyncio.run(ApiReflector(Policy(), judged_config()).reflect_trajectory(task=TASK, turns=TURNS, gold="g",
                                                                                 feedback="f"))
    assert hints == {1: "note 1", 2: "note 2"} and len(seen) == 2, "kept from the first reply, no second draw"


def test_a_reply_without_a_verdict_for_every_hint_drops_them_all(monkeypatch):
    hints, _, metrics = run_judged(monkeypatch, [verdicts(t1="supported"), verdicts(t1="supported")])
    assert hints == {}
    assert metrics["reflect_judge_failed"] == 2 and metrics["reflect_judge_dropped"] == 2


def test_an_effort_beyond_the_endpoints_schema_goes_through_the_chat_template(monkeypatch):
    _, seen, _ = run_judged(monkeypatch, [verdicts(t1="supported", t2="supported")])
    assert seen[0]["extra_body"] == {"chat_template_kwargs": {"reasoning_effort": "xhigh"}}
    _, seen, _ = run_judged(monkeypatch, [verdicts(t1="supported", t2="supported")], reasoning_effort="high")
    assert seen[0]["extra_body"] == {"reasoning_effort": "high"}


# --- a failure stores its call instead of making it ------------------------------------------------


def test_a_deferred_failure_stores_its_call_with_its_closest_success_and_makes_none(monkeypatch, tmp_path):
    from uni_agent import agent_loop
    from uni_agent.agent_loop import UniAgentLoop

    calls = []
    monkeypatch.setattr(agent_loop, "load_reflector", lambda *a, **k: calls.append(a) or None)
    block = judged_config(base_url=None, deferred=True).model_dump()
    attempts = [attempt(tmp_path, f"a{i}", r, [], size=3) for i, r in enumerate([0.0, 1.0, 0.0])]
    for loop, _ in attempts:
        loop.output_dir.mkdir(parents=True)
        loop._store_reflection_request = types.MethodType(UniAgentLoop._store_reflection_request, loop)

    async def go():
        return await asyncio.gather(*(UniAgentLoop._maybe_reflect(loop, result, {"reflection": block}, validate=False)
                                      for loop, result in attempts))

    hints = asyncio.run(go())
    assert hints == [{}, {}, {}] and not calls
    results = [result for _, result in attempts]
    assert "reflection_request" not in results[1], "a success is never reflected"
    for i in (0, 2):
        assert results[i]["metrics"]["agent/reflect_deferred"] == 1.0
        with gzip.open(results[i]["reflection_request"], "rt") as fh:
            body = json.load(fh)
        assert body["reflection"]["deferred"] and body["record_path"].endswith(f"a{i}/reflection.jsonl.gz")
        assert body["request"]["success"]["agent_patch"] == "patch-a1"
        assert body["request"]["agent_patch"] == f"patch-a{i}" and body["request"]["gold"] == "gold"


# --- the trainer's phase ---------------------------------------------------------------------------


def stored(tmp_path, name):
    path = tmp_path / f"{name}.json.gz"
    body = {"reflection": judged_config(base_url=None, deferred=True).model_dump(), "run_id": name,
            "record_path": str(tmp_path / f"{name}.jsonl.gz"), "identity": {},
            "request": {"task": TASK, "turns": TURNS, "gold": "g", "feedback": "f"}}
    with gzip.open(path, "wt") as fh:
        json.dump(body, fh)
    return str(path)


def test_the_phase_hands_each_segment_row_the_hints_of_its_own_turns(monkeypatch, tmp_path):
    (tmp_path / "endpoints").mkdir()
    (tmp_path / "endpoints" / "node1").write_text("http://node1:8100/v1\nhttp://node1:8101/v1\n")

    async def control(urls, action):
        return list(urls), [1.0] * len(urls)

    monkeypatch.setattr(deferred, "_all", control)
    monkeypatch.setattr(deferred, "_Measure", lambda tokenizer: Policy())
    seen = []
    monkeypatch.setitem(sys.modules, "openai", fake_openai(
        [reply(1, 2, success=False), verdicts(t1="supported", t2="supported")], seen))
    path = stored(tmp_path, "a0")
    rows = [{"reflection_request": path, "turn_spans": [[1, 0, 5]]},
            {"reflection_request": path, "turn_spans": [[2, 0, 5], [3, 5, 9]]},
            {"turn_spans": [[1, 0, 5]], "turn_hints": []}]
    metrics = deferred.reflect_rows(rows, tokenizer=None, folder=str(tmp_path / "endpoints"))
    assert [row.get("turn_hints") for row in rows] == [[[1, "note 1"]], [[2, "note 2"]], []]
    assert [row.get("timings") for row in rows] == [{"reflect_failed": 0.0, "reflect_empty": 0.0}] * 2 + [None]
    assert metrics["reflection/requests"] == 1 and metrics["reflection/hinted"] == 1
    assert metrics["reflection/servers"] == 2 and metrics["reflection/judged"] == 2
    assert seen[0]["model"] == "Qwen/Qwen3.8-27B-FP8"
    # each call's record names the model the server reports, no plan, and the call's parser
    with gzip.open(tmp_path / "a0.jsonl.gz", "rt") as fh:
        found = [json.loads(line) for line in fh]
    assert [(r["stage"], r["served_model"], r["plan"], r["schema"]) for r in found] == [
        ("reference", "Qwen/Qwen3.8-27B-FP8-served", None, "reference_hints"),
        ("judge", "Qwen/Qwen3.8-27B-FP8-served", None, "verdicts")]


def test_each_row_reports_whether_its_failure_was_served_as_the_in_loop_reflection_does(monkeypatch, tmp_path):
    (tmp_path / "endpoints").mkdir()
    (tmp_path / "endpoints" / "node1").write_text("http://node1:8100/v1\n")

    async def control(urls, action):
        return list(urls), [1.0] * len(urls)

    async def reflect(path, url, measure):
        if path.endswith("lost.json.gz"):
            raise ConnectionError("server gone")
        return {}, {"reflect_calls": 1.0}

    monkeypatch.setattr(deferred, "_all", control)
    monkeypatch.setattr(deferred, "_reflect", reflect)
    rows = [{"reflection_request": str(tmp_path / "lost.json.gz"), "turn_spans": [], "timings": {"loop_wall": 9.0}},
            {"reflection_request": str(tmp_path / "empty.json.gz"), "turn_spans": [], "timings": {}}]
    metrics = deferred.reflect_rows(rows, tokenizer=None, folder=str(tmp_path / "endpoints"))
    assert rows[0]["timings"] == {"loop_wall": 9.0, "reflect_failed": 1.0, "reflect_empty": 0.0}
    assert rows[1]["timings"] == {"reflect_failed": 0.0, "reflect_empty": 1.0}
    assert metrics["reflection/failed"] == 0.5 and metrics["reflection/empty"] == 0.5


class GoneError(Exception):
    pass


class SlowError(GoneError):
    pass


def run_phase(monkeypatch, reflect, n_paths, servers=("http://a:1/v1", "http://b:1/v1")):
    monkeypatch.setitem(sys.modules, "openai",
                        types.SimpleNamespace(APIConnectionError=GoneError, APITimeoutError=SlowError))

    async def control(urls, action):
        return list(urls), [1.0] * len(urls)

    monkeypatch.setattr(deferred, "_all", control)
    monkeypatch.setattr(deferred, "_reflect", reflect)
    monkeypatch.setattr(deferred, "POLL_S", 0.01)
    paths = [f"p{i:02d}" for i in range(n_paths)]
    return asyncio.run(deferred._phase(paths, list(servers), tokenizer=None))


def unserved(error=GoneError):
    exc = ReflectionFailed("reflection call failed")
    exc.__cause__ = error()
    return exc


def test_a_dead_servers_failures_go_to_a_live_one_and_it_takes_no_more(monkeypatch):
    asked = []

    async def reflect(path, url, measure):
        asked.append((path, url))
        await asyncio.sleep(0)
        if "//a" in url:
            raise unserved()
        return {1: path}, {}

    out, live, _, _ = run_phase(monkeypatch, reflect, 30)
    assert len(out) == 30 and all(hints == {1: path} for path, (hints, _) in out.items())
    assert live == ["http://b:1/v1"], "the dead server counts as down"
    assert sum("//a" in url for _, url in asked) <= deferred.PER_SERVER


def test_an_idle_server_takes_a_failure_handed_back_at_the_end(monkeypatch):
    async def reflect(path, url, measure):
        if "//a" in url:
            await asyncio.sleep(0.2)
            raise unserved()
        return {1: path}, {}

    out, _, _, _ = run_phase(monkeypatch, reflect, 16)
    assert all(hints == {1: path} for path, (hints, _) in out.items()) and len(out) == 16


def test_a_failure_that_kills_its_server_twice_is_given_up(monkeypatch):
    servers = [f"http://{name}:1/v1" for name in "abcd"]

    async def reflect(path, url, measure):
        await asyncio.sleep(0)
        if path == "p00":
            raise unserved()
        await asyncio.sleep(0.05)
        return {1: path}, {}

    out, live, _, _ = run_phase(monkeypatch, reflect, 4, servers)
    assert out["p00"] == (None, {}) and len(live) == 2
    assert all(hints == {1: path} for path, (hints, _) in out.items() if path != "p00")


def test_a_slow_or_refused_call_fails_its_failure_and_keeps_its_server(monkeypatch):
    async def reflect(path, url, measure):
        raise unserved(SlowError) if path == "p00" else ReflectionFailed("no reply")

    out, live, _, _ = run_phase(monkeypatch, reflect, 3, ["http://a:1/v1"])
    assert out == {p: (None, {}) for p in ("p00", "p01", "p02")} and live == ["http://a:1/v1"]


def test_failures_left_when_every_server_is_gone_are_failed_ones(monkeypatch, tmp_path):
    (tmp_path / "endpoints").mkdir()
    (tmp_path / "endpoints" / "node1").write_text("http://a:1/v1\n")

    async def control(urls, action):
        return list(urls), [1.0] * len(urls)

    async def reflect(path, url, measure):
        await asyncio.sleep(0)
        raise unserved()

    monkeypatch.setitem(sys.modules, "openai",
                        types.SimpleNamespace(APIConnectionError=GoneError, APITimeoutError=SlowError))
    monkeypatch.setattr(deferred, "_all", control)
    monkeypatch.setattr(deferred, "_reflect", reflect)
    rows = [{"reflection_request": f"p{i:02d}", "turn_spans": []} for i in range(20)]
    metrics = deferred.reflect_rows(rows, tokenizer=None, folder=str(tmp_path / "endpoints"))
    assert all(row["timings"]["reflect_failed"] == 1.0 for row in rows)
    assert metrics["reflection/failed"] == 1.0 and metrics["reflection/servers_down"] == 1.0


def test_the_phase_needs_the_jobs_servers_and_skips_a_batch_with_nothing_deferred(tmp_path):
    assert deferred.reflect_rows([{"turn_spans": []}], tokenizer=None) == {}
    with pytest.raises(RuntimeError, match="names no folder"):
        deferred.endpoints(str(tmp_path / "missing"))
    (tmp_path / "empty").mkdir()
    with pytest.raises(RuntimeError, match="no reflector server"):
        deferred.endpoints(str(tmp_path / "empty"))


def test_a_server_sleeps_at_level_two_and_wakes_by_reloading_its_weights_before_its_cache():
    import httpx

    calls, asleep = [], {"on": True}

    def handler(request):
        calls.append((request.url.path, request.url.query.decode(), request.content.decode()))
        if request.url.path == "/is_sleeping":
            return httpx.Response(200, json={"is_sleeping": asleep["on"]})
        if request.url.path == "/wake_up" and "kv_cache" in request.url.query.decode():
            asleep["on"] = False
        if request.url.path == "/sleep":
            asleep["on"] = True
        return httpx.Response(200, json=[None])

    async def run(action):
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            return await deferred._control(client, "http://node:8100/v1", action)

    asyncio.run(run("wake"))
    posts = [c for c in calls if c[0] != "/is_sleeping"]
    assert posts == [("/wake_up", "tags=weights", ""), ("/collective_rpc", "", '{"method":"reload_weights"}'),
                     ("/wake_up", "tags=kv_cache", "")]
    calls.clear()
    asyncio.run(run("sleep"))
    assert [c[:2] for c in calls if c[0] != "/is_sleeping"] == [("/sleep", "level=2")]
