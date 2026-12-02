"""The rollout dump is best effort and written off the event loop.

It goes to the shared filesystem, where a write can stall or fail. On the event loop a stall
holds every other rollout of the worker; inside the rollout's ``try`` a failure turned a scored,
hinted trajectory into an ``agent_loop_failed`` dummy row.
"""

from __future__ import annotations

import asyncio
import json
import threading
import types

from uni_agent import agent_loop as agent_loop_module
from uni_agent import async_logging
from uni_agent.agent_loop import UniAgentLoop


class _Env:
    privileged_context = ""

    async def clear_attached(self):
        pass

    async def close(self):
        pass


class _Interaction:
    # the bounds the episode backstop is derived from
    max_turns, action_timeout, attached_kill_timeout, episode_timeout = 1, 1, 1, None
    def __init__(self, **_kwargs):
        pass

    async def run(self):
        return {"trajectory": [], "execution_time": 0.0, "messages": [], "rollout_cache": {"response_mask": []}}


def _loop(tmp_path, monkeypatch):
    monkeypatch.setattr(UniAgentLoop, "_semaphore", None)
    monkeypatch.setattr(agent_loop_module, "AgentInteraction", _Interaction)
    loop = UniAgentLoop.__new__(UniAgentLoop)
    loop.config = types.SimpleNamespace(
        actor_rollout_ref=types.SimpleNamespace(
            model=types.SimpleNamespace(path="m"),
            rollout=types.SimpleNamespace(agent=types.SimpleNamespace(num_workers=1)),
        )
    )
    config = {"model": {}, "tools": [], "env": {}, "interaction": {}, "reward": None, "log_dir": str(tmp_path)}

    async def converted(interaction_result):
        return [("scored", interaction_result["reward_score"])]

    async def no_op(*_args, **_kwargs):
        pass

    loop._init_config = lambda *_args, **_kwargs: config
    loop._init_chat_model = lambda _cfg: types.SimpleNamespace(max_completion_tokens=8, max_model_len=64)
    loop._init_tools_manager = lambda **_kwargs: types.SimpleNamespace(tools=[])
    loop._init_skills_manager = lambda _cfg: None
    loop._init_condense = lambda _cfg: (None, {})
    loop._init_env = lambda _cfg: _Env()
    loop._start_env = no_op
    loop.convert_to_agent_output = converted
    return loop


def _run(loop):
    try:
        return asyncio.run(loop.run({}, raw_prompt=[]))
    finally:
        async_logging.cleanup_handlers(loop.run_id)


def test_the_dump_is_written_off_the_event_loop(tmp_path, monkeypatch):
    loop = _loop(tmp_path, monkeypatch)
    writers = []
    save = UniAgentLoop._save_interaction_result

    def recording_save(self, interaction_result):
        writers.append(threading.current_thread() is threading.main_thread())
        save(self, interaction_result)

    monkeypatch.setattr(UniAgentLoop, "_save_interaction_result", recording_save)
    assert _run(loop) == [("scored", -100)]
    assert writers == [False]
    dumped = json.loads((tmp_path / loop.run_id / "interaction_result.json").read_text())
    assert dumped["reward_score"] == -100


def test_undecodable_bytes_in_the_trajectory_do_not_cost_the_dump(tmp_path, monkeypatch):
    bad = b"bad_\xff_name.txt".decode("utf-8", "surrogateescape")
    run = _Interaction.run

    async def run_with_bad_bytes(self):
        return {**await run(self), "messages": [{"role": "tool", "content": bad}]}

    monkeypatch.setattr(_Interaction, "run", run_with_bad_bytes)
    loop = _loop(tmp_path, monkeypatch)
    assert _run(loop) == [("scored", -100)]
    dumped = (tmp_path / loop.run_id / "interaction_result.json").read_text(encoding="utf-8")
    assert "bad_\\udcff_name.txt" in dumped
    assert json.loads(dumped)["messages"] == [{"role": "tool", "content": bad}]


def test_a_failed_dump_keeps_the_scored_row(tmp_path, monkeypatch):
    def full_disk(self, interaction_result):
        raise OSError(122, "Disk quota exceeded")

    monkeypatch.setattr(UniAgentLoop, "_save_interaction_result", full_disk)
    loop = _loop(tmp_path, monkeypatch)
    assert _run(loop) == [("scored", -100)], "the dump failure must not replace the row with a dummy"
    assert "Rollout dump not written" in (tmp_path / loop.run_id / "run.log").read_text()


def _identity(loop, log_dir, **kwargs):
    try:
        asyncio.run(loop.run({}, raw_prompt=[], **kwargs))
    finally:
        async_logging.cleanup_handlers(loop.run_id)
    return json.loads((log_dir / loop.run_id / "interaction_result.json").read_text())["identity"]


def test_the_identity_names_the_training_step_and_the_attempt(tmp_path, monkeypatch):
    loop = _loop(tmp_path, monkeypatch)
    identity = _identity(loop, tmp_path, uid="u1", global_steps=7, session_id=3)
    assert identity["uid"] == "u1" and identity["model"] == "m"
    assert identity["global_steps"] == 7 and identity["attempt"] == 3 and "ckpt_step" not in identity


def test_a_checkpoint_is_named_by_its_step_not_by_its_path(tmp_path, monkeypatch):
    loop = _loop(tmp_path, monkeypatch)
    loop.config.actor_rollout_ref.model.path = "/proj/users/someone/ckpt/run/global_step_20/actor/huggingface"
    identity = _identity(loop, tmp_path, uid="u1", global_steps=20, session_id=0, validate=True)
    assert identity["ckpt_step"] == 20 and "model" not in identity
    assert identity["global_steps"] == 20 and identity["attempt"] == 0 and identity["uid"] == "u1"
    assert "/proj" not in json.dumps(identity)


def test_a_local_model_is_named_by_its_folder_not_by_its_path(tmp_path, monkeypatch):
    loop = _loop(tmp_path, monkeypatch)
    loop.config.actor_rollout_ref.model.path = "/proj/users/someone/models/Some-7B/"
    identity = _identity(loop, tmp_path, uid="u1")
    assert identity["model"] == "Some-7B" and "/proj" not in json.dumps(identity)


def test_a_rollout_outside_the_trainer_leaves_the_step_and_the_attempt_unknown(tmp_path, monkeypatch):
    loop = _loop(tmp_path, monkeypatch)
    loop.config.actor_rollout_ref.model.path = "Qwen/Qwen3.5-4B"
    identity = _identity(loop, tmp_path)
    assert identity["model"] == "Qwen/Qwen3.5-4B" and identity["global_steps"] is None and identity["attempt"] is None
