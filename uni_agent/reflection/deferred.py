"""The trainer's reflection phase: once a step's rollouts are done and the policy's engines sleep, the failures whose
reflector call was deferred (``ApiReflectionConfig.deferred``) are reflected on the job's own reflector servers, woken
for the phase and put back to sleep after it, and their hints go to their rows as the rollout would have shipped them.

The servers are vLLM OpenAI servers started with ``--enable-sleep-mode`` and ``VLLM_SERVER_DEV_MODE=1`` (their
``/wake_up``, ``/sleep``, ``/is_sleeping`` and ``/collective_rpc``); ``ENDPOINTS_ENV`` names a folder holding one file per node, one server
URL per line (``http://host:port/v1``). Each server serves ``PER_SERVER`` failures at a time, a free slot taking the
next failure, and a failure's judge calls follow its writer call on the same server. A server that stops answering takes
no more failures in the phase, and the ones it held go to another.
"""
from __future__ import annotations

import asyncio
import gzip
import json
import logging
import os
import threading
import time
from collections import Counter
from pathlib import Path

from uni_agent.reflection import build_reflection_config, load_reflector

ENDPOINTS_ENV = "TACTSD_REFLECTOR_ENDPOINTS"
#: failures one server reflects at once: the 27B's aggregate decode rate keeps rising to about this many streams
PER_SERVER = 8
#: how long a wake or a sleep may take before the server is left out of the phase
CONTROL_TIMEOUT_S = 600.0
#: level 2 drops the weights too, so a sleeping server holds no host memory beside the trainer's
SLEEP_LEVEL = 2
#: a level-2 wake: the weights' memory, the weights read back from the checkpoint, then the cache
WAKE_CALLS = (("/wake_up?tags=weights", None), ("/collective_rpc", {"method": "reload_weights"}),
              ("/wake_up?tags=kv_cache", None))
#: servers that may die on a failure before it is given up, so one that kills its server does not take them all
MAX_SERVERS_LOST = 2
#: how often an idle slot looks for a failure handed back
POLL_S = 1.0
#: the job's own servers take any key; one is set when the reflector's key variable is not
LOCAL_KEY = "local-reflector"

logger = logging.getLogger(__name__)


def endpoints(folder: str | None = None) -> list[str]:
    """The job's reflector servers: every URL in the endpoint folder's files, in a stable order."""
    folder = folder or os.environ.get(ENDPOINTS_ENV)
    if not folder or not Path(folder).is_dir():
        raise RuntimeError(f"deferred reflection needs the job's reflector servers: ${ENDPOINTS_ENV} names no folder "
                           f"({folder!r})")
    urls = [line.strip() for path in sorted(Path(folder).iterdir()) if path.is_file()
            for line in path.read_text().splitlines() if line.strip()]
    if not urls:
        raise RuntimeError(f"no reflector server is listed under {folder}")
    return urls


class _Measure:
    """What a reflector needs of the policy's chat model outside a rollout: the token count of a call under the
    policy's own chat template, which its render ladder measures against the window."""

    def __init__(self, tokenizer):
        self.tokenizer = tokenizer

    async def prepare_rollout_cache(self, messages, include_tools: bool = True, chat_template_kwargs=None):
        from verl.utils.tokenizer import normalize_token_ids

        ids = await asyncio.to_thread(lambda: self.tokenizer.apply_chat_template(
            messages, add_generation_prompt=True, tokenize=True, **(chat_template_kwargs or {})))
        return {"prompt_ids": normalize_token_ids(ids)}


async def _control(client, url: str, action: str) -> float:
    """Wake a server or put it to sleep and wait until it says so; the seconds it took."""
    root = url.rstrip("/").removesuffix("/v1")
    start = time.monotonic()
    calls = WAKE_CALLS if action == "wake" else ((f"/sleep?level={SLEEP_LEVEL}", None),)
    for path, body in calls:
        (await client.post(root + path, json=body, timeout=CONTROL_TIMEOUT_S)).raise_for_status()
    want = action != "wake"
    while time.monotonic() - start < CONTROL_TIMEOUT_S:
        state = (await client.get(root + "/is_sleeping", timeout=60)).json()
        if bool(state.get("is_sleeping")) == want:
            return time.monotonic() - start
        await asyncio.sleep(1)
    raise TimeoutError(f"{root} did not {action} within {CONTROL_TIMEOUT_S:.0f} s")


async def _all(urls: list[str], action: str) -> tuple[list[str], list[float]]:
    """``action`` on every server at once: the ones that did it, and how long each took."""
    import httpx

    async with httpx.AsyncClient() as client:
        results = await asyncio.gather(*(_control(client, url, action) for url in urls), return_exceptions=True)
    done, seconds = [], []
    for url, result in zip(urls, results):
        if isinstance(result, BaseException):
            logger.error(f"reflector server {url}: {action} failed: {result!r}")
            continue
        done.append(url)
        seconds.append(result)
    return done, seconds


def _load(path: str) -> dict:
    with gzip.open(path, "rt", encoding="utf-8") as fh:
        return json.load(fh)


async def _reflect(path: str, url: str, measure: _Measure) -> tuple[dict[int, str], dict[str, float]]:
    """One deferred failure's reflection on one server: its hints and the reflector's call metrics."""
    body = await asyncio.to_thread(_load, path)
    config = build_reflection_config(body["reflection"]).model_copy(update={"base_url": url, "deferred": False})
    os.environ.setdefault(config.api_key_env, LOCAL_KEY)
    reflector = load_reflector(measure, config, run_id=body.get("run_id", ""), record_path=body.get("record_path"),
                               identity=body.get("identity"))
    hints = await reflector.reflect_trajectory(**body["request"])
    return {int(step): text for step, text in (hints or {}).items()}, reflector.call_metrics()


def _server_gone(exc: Exception) -> bool:
    """Whether a failure's calls lost their server (no connection after the client's retries), a slow reply apart."""
    if exc.__cause__ is None:
        return False
    from openai import APIConnectionError, APITimeoutError

    return isinstance(exc.__cause__, APIConnectionError) and not isinstance(exc.__cause__, APITimeoutError)


async def _phase(paths: list[str], urls: list[str], tokenizer) -> tuple[dict, list[str], list[float], list[float]]:
    """Wake the servers, reflect every failure on them, put them back to sleep whatever happened."""
    awake, wake_s = await _all(urls, "wake")
    out, dead, lost = {}, set(), Counter()
    try:
        if not awake:
            raise RuntimeError(f"none of the {len(urls)} reflector servers woke up")
        measure, queue = _Measure(tokenizer), asyncio.Queue()
        for path in paths:
            queue.put_nowait(path)

        async def slot(url: str):
            while url not in dead and len(out) < len(paths):
                if queue.empty():
                    # a failure in flight elsewhere comes back here if its server dies
                    await asyncio.sleep(POLL_S)
                    continue
                path = queue.get_nowait()
                try:
                    out[path] = await _reflect(path, url, measure)
                except Exception as exc:  # noqa: BLE001  hints are optional: the step goes on without this one's
                    gone = _server_gone(exc)
                    if gone:
                        dead.add(url)
                        lost[path] += 1
                    if gone and lost[path] < MAX_SERVERS_LOST and len(dead) < len(awake):
                        logger.error(f"reflector server {url} is gone, {path} goes to another: {exc!r}")
                        queue.put_nowait(path)
                    else:
                        logger.warning(f"deferred reflection failed for {path} on {url}: {exc!r}")
                        out[path] = (None, {})

        await asyncio.gather(*(slot(url) for url in awake for _ in range(PER_SERVER)))
    finally:
        _, sleep_s = await _all(awake, "sleep")
    return out, [url for url in awake if url not in dead], wake_s, sleep_s


def _run_in_thread(coro):
    """``asyncio.run`` on a thread of its own, so a caller that already runs an event loop can wait for it."""
    box = {}

    def target():
        try:
            box["result"] = asyncio.run(coro)
        except BaseException as exc:  # noqa: BLE001  re-raised in the caller's thread
            box["error"] = exc

    thread = threading.Thread(target=target, name="reflection-phase")
    thread.start()
    thread.join()
    if "error" in box:
        raise box["error"]
    return box["result"]


def reflect_rows(extra_fields: list[dict], tokenizer, folder: str | None = None) -> dict[str, float]:
    """Reflect every row's deferred failure and write each row its hints in place, as the rollout ships them: the
    hints of the turns whose spans the row holds. Returns the phase's metrics."""
    paths = sorted({ef["reflection_request"] for ef in extra_fields if ef.get("reflection_request")})
    if not paths:
        return {}
    urls = endpoints(folder)
    start = time.monotonic()
    results, awake, wake_s, sleep_s = _run_in_thread(_phase(paths, urls, tokenizer))
    for ef in extra_fields:
        path = ef.get("reflection_request")
        if not path:
            continue
        hints = results.get(path, (None, {}))[0]
        # the outcome an in-loop reflection reports, which the trainer's health metrics and writer check read
        ef.setdefault("timings", {}).update(reflect_failed=float(hints is None), reflect_empty=float(hints == {}))
        hints = hints or {}
        ef["turn_hints"] = [[step, hints[step]] for step, _, _ in ef.get("turn_spans") or [] if step in hints]
    totals = Counter()
    for _, call_metrics in results.values():
        totals.update(call_metrics)
    failed = sum(results.get(path, (None, {}))[0] is None for path in paths)
    hinted = sum(bool(results.get(path, (None, {}))[0]) for path in paths)
    n = len(paths)
    metrics = {"reflection/requests": float(n), "reflection/hinted": hinted / n,
               "reflection/empty": (n - hinted - failed) / n, "reflection/failed": failed / n,
               "reflection/notes_per_request": sum(len(results.get(p, (None, {}))[0] or {}) for p in paths) / n,
               "reflection/servers": float(len(awake)), "reflection/servers_down": float(len(urls) - len(awake)),
               "reflection/wake_s_max": max(wake_s), "reflection/sleep_s_max": max(sleep_s, default=0.0),
               "reflection/seconds": time.monotonic() - start}
    metrics.update({f"reflection/{key.removeprefix('reflect_')}": float(value) for key, value in totals.items()})
    return metrics
