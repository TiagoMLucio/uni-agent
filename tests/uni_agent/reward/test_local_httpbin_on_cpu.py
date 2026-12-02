"""Tests that call httpbin.org are graded against a copy of it inside the eval container.

The live site rate-limits and its certificate fails the CA bundle old requests versions ship, so a
correct fix failed there for reasons no patch controls. The copy is set up after the patches are
applied and before the graded test output starts, for the repos that need it and for no other.
"""

from __future__ import annotations

import shutil
import subprocess

import pytest
from swebench.harness.constants import MAP_REPO_VERSION_TO_SPECS, START_TEST_OUTPUT

from uni_agent.reward.swe_bench import LOCAL_HTTPBIN_REPOS, LOCAL_HTTPBIN_SETUP, _make_eval_script_list

TEST_PATCH = """diff --git a/test_x.py b/test_x.py
new file mode 100644
index 0000000..3333333
--- /dev/null
+++ b/test_x.py
@@ -0,0 +1 @@
+# a test
"""


def _script(repo: str) -> list[str]:
    version = next(iter(MAP_REPO_VERSION_TO_SPECS[repo]))
    instance = {"repo": repo, "version": version, "base_commit": "abc", "test_patch": TEST_PATCH,
                "FAIL_TO_PASS": "[]", "PASS_TO_PASS": "[]", "instance_id": "x"}
    return _make_eval_script_list(instance, MAP_REPO_VERSION_TO_SPECS[repo][version], "testbed", "/testbed", "abc",
                                  TEST_PATCH)


def test_a_requests_task_gets_the_copy_right_before_the_graded_output():
    assert "psf/requests" in LOCAL_HTTPBIN_REPOS
    script = _script("psf/requests")
    start = script.index(f": '{START_TEST_OUTPUT}'")
    assert script[start - 1] == LOCAL_HTTPBIN_SETUP and script.count(LOCAL_HTTPBIN_SETUP) == 1
    # the test patch is in place before it, so the certificate it trusts is not part of any diff
    assert script[start - 2].startswith("git apply -v -")


def test_another_repo_is_graded_as_before():
    assert LOCAL_HTTPBIN_SETUP not in _script("django/django")


def test_the_names_point_at_the_copy_only_once_it_answers():
    lines = LOCAL_HTTPBIN_SETUP.splitlines()
    hosts = next(i for i, line in enumerate(lines) if "/etc/hosts" in line)
    checks = [i for i, line in enumerate(lines) if line.startswith("curl -sf")]
    assert len(checks) == 2 and max(checks) < hosts
    # a failing step ends the setup there and the eval script goes on
    assert lines[0].startswith("bash -e <<'LOCAL_HTTPBIN' || echo")


@pytest.mark.skipif(shutil.which("bash") is None, reason="needs bash")
def test_the_setup_is_valid_shell():
    assert subprocess.run(["bash", "-n"], input=LOCAL_HTTPBIN_SETUP, text=True, capture_output=True).returncode == 0
