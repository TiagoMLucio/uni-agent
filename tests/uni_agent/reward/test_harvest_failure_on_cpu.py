"""A prediction that cannot be taken from the agent's sandbox is graded unresolved, unless the harvest timed out."""

import asyncio

import pexpect
import pytest

pytest.importorskip("swesmith")

from swerex.exceptions import CommandTimeoutError

from uni_agent.reward.swe_smith import SWESmithRewardSpec, registry

NEVER_REACHED = "the extraction never reached the diff: "
HARVEST_LINE = ("Nothing graded: by the end of the attempt the sandbox's shell, system files, temporary directory or "
                "git data had been removed, or its server process had been killed, so no patch could be collected.")


def run_spec(monkeypatch, error):
    class Profile:
        def get_test_cmd(self, instance, f2p_only=False):
            return "pytest tests/test_example.py", None

        def get_test_files(self, instance):
            return ["tests/test_example.py"], []

    started, extracted = [], []
    spec = SWESmithRewardSpec(
        run_id="harvest-test",
        metadata={"instance_id": "example", "patch": ""},
        env=object(),
        feedback={"enabled": True, "format": "diagnostic", "max_chars": 8000},
        isolate=True,
        env_config={"deployment": {}},
        agent_patch_diff_args="-U10",
    )
    monkeypatch.setattr(registry, "get_from_inst", lambda instance: Profile())

    async def patch(*args):
        extracted.append(args)
        raise error

    async def sibling(*args):
        started.append(True)

    monkeypatch.setattr(spec, "_get_interaction_env_patch", patch)
    monkeypatch.setattr(spec, "_start_sibling_env", sibling)

    async def run():
        return await spec.compute_reward()

    resolved, result = asyncio.run(run())
    return resolved, result, started, extracted


@pytest.mark.parametrize("error", [
    RuntimeError(NEVER_REACHED + "bash: /tmp/.uniagent_gitattributes: No such file or directory"),
    ConnectionError("Cannot connect to host 127.0.0.1:41097"),
])
def test_a_harvest_failure_is_graded_unresolved_without_a_sibling(monkeypatch, error):
    resolved, result, started, extracted = run_spec(monkeypatch, error)
    assert not resolved and result["eval_completed"] and result["harvest_failed"] and not result["repo_missing"]
    assert not started and "eval_error" not in result and "eval_error" not in result["reward_extra_info"]
    assert extracted == [()], "the wide copy for the reflector would rerun the extraction that just failed"
    assert result["reward_extra_info"]["agent_patch"] == ""
    assert result["reward_extra_info"]["harvest_error"] == f"{type(error).__name__}: {error}"
    feedback = result["reward_extra_info"]["feedback"]
    assert HARVEST_LINE in feedback
    assert str(error) not in feedback


@pytest.mark.parametrize("error", [
    CommandTimeoutError("timeout after 60 seconds while running command 'cd /testbed && git add -u'"),
    TimeoutError(),
    pexpect.TIMEOUT("Timeout exceeded."),
])
def test_a_harvest_that_times_out_is_an_eval_error(monkeypatch, error):
    resolved, result, started, _ = run_spec(monkeypatch, error)
    assert not resolved and not result["eval_completed"] and not result["harvest_failed"] and not started
    assert f"patch harvest failed: {type(error).__name__}" in result["reward_extra_info"]["eval_error"]
    assert "harvest_error" not in result["reward_extra_info"]


def test_a_repository_without_its_git_metadata_stays_repo_missing(monkeypatch):
    error = RuntimeError(NEVER_REACHED + "fatal: not a git repository (or any of the parent directories): .git")
    resolved, result, started, extracted = run_spec(monkeypatch, error)
    assert not resolved and result["eval_completed"] and result["repo_missing"] and not result["harvest_failed"]
    assert not started and extracted == [()] and "eval_error" not in result
    feedback = result["reward_extra_info"]["feedback"]
    assert "the repository or its git metadata (.git) was gone" in feedback
    assert HARVEST_LINE not in feedback
