"""Time in Kaggle's queue isn't a run's time (2 Jan 2027).

Two GPU notebooks waited 100 and 190 min in Kaggle's queue, then ran for about 40 min.
A wait that counted from the push gave up on both while they were still queued. The run's
limit now counts from when Kaggle first says "running"; the queue has its own allowance.
No network: Kaggle's status answers and the clock are made up.
"""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path
from types import SimpleNamespace

import pytest

from researchforge.kaggle import api


class Kaggle:
    """A notebook that queues ``queued`` min, then runs ``runs`` min (polled each minute)."""

    def __init__(self, queued: int, runs: int, end: str = "complete") -> None:
        self.now = 0.0
        self.queued, self.runs, self.end = queued, runs, end

    def clock(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.now += seconds

    def status(self, ref: str) -> tuple[str, str]:
        minute = self.now / 60
        if minute < 1:
            return "missing", "404 Not Found"  # just pushed: not visible yet
        if minute < self.queued:
            return "queued", 'status "KernelWorkerStatus.QUEUED"'
        if minute < self.queued + self.runs:
            return "running", 'status "KernelWorkerStatus.RUNNING"'
        return self.end, f'status "KernelWorkerStatus.{self.end.upper()}"'


@pytest.fixture
def kaggle(monkeypatch: pytest.MonkeyPatch) -> Iterator[Kaggle]:
    fake = Kaggle(queued=190, runs=40)
    monkeypatch.setattr(api, "get_kernel_run_status", fake.status)
    yield fake


def _wait(fake: Kaggle, run_min: float, queue_min: float) -> api.KernelWait:
    return api.wait_for_kernel(
        "me/nb",
        run_min * 60,
        queue_seconds=queue_min * 60,
        poll_interval_seconds=60,
        clock=fake.clock,
        sleep=fake.sleep,
    )


def test_a_long_queue_doesnt_use_up_the_runs_time(kaggle: Kaggle) -> None:
    # The second repeat of 2 Jan: 190 min queued, then about 40 min of run, 100 min limit.
    got = _wait(kaggle, run_min=100, queue_min=12 * 60)
    assert got.status == "complete" and got.finished and got.started
    assert got.queued_minutes == 190.0
    assert got.ran_minutes == 40.0


def test_a_run_that_outlasts_its_limit_still_stops(kaggle: Kaggle) -> None:
    kaggle.runs = 500
    got = _wait(kaggle, run_min=100, queue_min=12 * 60)
    assert got.status == "running" and got.started and not got.finished
    assert got.ran_minutes == 100.0 and got.queued_minutes == 190.0
    assert got.summary() == (
        "still running on Kaggle after 100 min (it waited 190 min in the queue first)"
    )


def test_a_notebook_that_never_starts_is_told_apart(kaggle: Kaggle) -> None:
    got = _wait(kaggle, run_min=100, queue_min=60)
    assert got.status == "queued" and not got.started and got.ran_minutes == 0.0
    assert got.summary() == "hasn't started on Kaggle after 60 min in its queue"
    # The old string form keeps its "timeout" prefix for older callers.
    assert "QUEUED" in got.why()


def test_an_error_after_the_queue_is_reported_as_the_error(kaggle: Kaggle) -> None:
    kaggle.end = "error"
    got = _wait(kaggle, run_min=100, queue_min=12 * 60)
    assert got.status == "error" and got.finished


def test_the_string_form_times_the_run_not_the_queue(
    kaggle: Kaggle, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(api.time, "monotonic", kaggle.clock)
    monkeypatch.setattr(api.time, "sleep", kaggle.sleep)
    # Before the fix this was "timeout (...)" after 100 min, with the notebook still queued.
    assert api.poll_kernel_until_complete("me/nb", 100 * 60, 60) == "complete"


def test_a_queued_round_is_pending_and_says_it_never_started(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from researchforge.kaggle.benchmark_runner import BenchmarkRunner
    from researchforge.kaggle.gpu_detector import GPUBackend

    seen: dict[str, float] = {}

    def wait(ref: str, run_seconds: float, **k: float) -> api.KernelWait:
        seen.update(run=run_seconds, queue=k["queue_seconds"])
        return api.KernelWait("queued", 30.0, 0.0, 60, "queued")

    monkeypatch.setattr(api, "get_kaggle_username", lambda: "me")
    monkeypatch.setattr(api, "push_kernel_versioned", lambda d, *a: (f"me/{d.name}", 1))
    monkeypatch.setattr(api, "wait_for_kernel", wait)
    setup = SimpleNamespace(
        selected_gpu=GPUBackend.KAGGLE_GPU,
        artifacts_dir=tmp_path,
        competition_slug="name-that-llm",
        baseline_result=None,
    )
    runner = BenchmarkRunner(setup)  # type: ignore[arg-type]
    monkeypatch.setattr(runner, "_add_vault", lambda *a: None)
    monkeypatch.setattr(runner, "_add_leak_scan", lambda *a: None)
    result = runner._run_kaggle_gpu("print('round')", 1800)
    # The round's limit is its run; the queue gets the same allowance again.
    assert seen == {"run": 1800, "queue": 1800}
    assert not result.passed and (result.outputs or {}).get("pending")
    assert "hasn't started on Kaggle after 30 min in its queue" in (result.error_message or "")
    assert "collected when it finishes" in (result.error_message or "")
