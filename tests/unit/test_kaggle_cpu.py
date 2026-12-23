"""Kaggle CPU: rounds run as Kaggle notebooks without asking Kaggle for a GPU.

Kaggle lets an account run only two GPU notebooks at a time. Every Kaggle round asked
for a GPU, so Santa's optimizer and quantum's verifier, which need none, held GPU
sessions, and Playground R19 and quantum R3 were refused for want of one.
"""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from researchforge.kaggle import api, control, new_project, round_target, run_config
from researchforge.kaggle.benchmark_runner import BenchmarkRunner
from researchforge.kaggle.gpu_detector import GPUBackend, resolve_compute_target
from researchforge.kaggle.orchestrator import OvernightError, code_competition_compute

SLUG = "santa-2026"


def test_the_names_resolve() -> None:
    assert resolve_compute_target("kaggle_cpu") is GPUBackend.KAGGLE_CPU
    assert resolve_compute_target("Kaggle-CPU") is GPUBackend.KAGGLE_CPU
    assert resolve_compute_target("kaggle") is GPUBackend.KAGGLE_GPU


def _pushed_metadata(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, gpu: GPUBackend, inputs: Any = None
) -> dict[str, Any]:
    """The kernel-metadata.json a round pushes, read at the moment of the push."""
    pushed: dict[str, Any] = {}

    def push(kernel_dir: Path, *a: Any, **kw: Any) -> tuple[str, int | None]:
        pushed.update(json.loads((kernel_dir / "kernel-metadata.json").read_text()))
        raise api.KaggleAPIError("stop after the push")

    monkeypatch.setattr(api, "get_kaggle_username", lambda: "me")
    monkeypatch.setattr(api, "push_kernel_versioned", push)
    runner = BenchmarkRunner.__new__(BenchmarkRunner)
    runner.setup = SimpleNamespace(
        competition_slug=SLUG,
        artifacts_dir=tmp_path,
        baseline_result=None,
        contract=None,
    )
    runner.gpu = gpu

    def write(patch_code: str, kernel_dir: Path, filename: str = "experiment.py") -> Path:
        (kernel_dir / filename).write_text(patch_code)
        return kernel_dir / filename

    runner._write_patched_script = write  # type: ignore[method-assign]
    res = runner._run_kaggle_gpu("print('CV Score: 1.0')", 60, inputs=inputs)
    assert not res.passed and "stop after the push" in str(res.error_message)
    return pushed


def test_a_kaggle_cpu_round_asks_for_no_gpu(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    meta = _pushed_metadata(tmp_path, monkeypatch, GPUBackend.KAGGLE_CPU)
    assert meta["enable_gpu"] is False
    assert meta["competition_sources"] == [SLUG]  # the data still comes from Kaggle


def test_a_kaggle_gpu_round_still_asks_for_one(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert _pushed_metadata(tmp_path, monkeypatch, GPUBackend.KAGGLE_GPU)["enable_gpu"] is True


def test_a_ported_notebook_that_names_a_gpu_keeps_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    meta = _pushed_metadata(
        tmp_path, monkeypatch, GPUBackend.KAGGLE_CPU, {"machine_shape": "NvidiaTeslaT4"}
    )
    assert meta["enable_gpu"] is True and meta["machine_shape"] == "NvidiaTeslaT4"


def test_kaggle_cpu_rounds_never_count_against_the_gpu_limits(tmp_path: Path) -> None:
    d = tmp_path / f".overnight_{SLUG}"
    d.mkdir()
    control.LoopControl(kaggle_gpu_daily_cap=1).save(d)
    for _ in range(3):
        control.record_compute_use(d, "kaggle_cpu")
    assert control.kaggle_gpu_runs_today(d) == 0
    assert not control.kaggle_gpu_cap_reached(d, "kaggle_cpu")
    control.record_compute_use(d, "kaggle_gpu")
    assert control.kaggle_gpu_cap_reached(d, "kaggle_gpu")
    assert not control.kaggle_gpu_cap_reached(d, "kaggle_cpu")


def test_a_refused_gpu_round_does_not_hold_a_cpu_round(tmp_path: Path) -> None:
    from researchforge.kaggle.experiment_loop import (
        BenchmarkResult,
        ExperimentRound,
        OvernightExperimentLoop,
    )

    d = tmp_path / f".overnight_{SLUG}"
    d.mkdir()
    loop = OvernightExperimentLoop.__new__(OvernightExperimentLoop)
    loop.db_path = d / "experiment_log.db"
    loop._init_database()
    r = ExperimentRound(round_num=3, patch_description="R3", patch_code="")
    r.full_result = BenchmarkResult(
        passed=False, metric_value=0.0, metric_improved=False, duration_seconds=1.0
    )
    r.rejected_reason = (
        "Push failed: Maximum weekly GPU quota of 30.00 hours reached. "
        "Maximum batch GPU session count of 2 reached."
    )
    r.started_at = r.completed_at = datetime.now()
    loop._persist_round(r)
    assert control.gpu_quota_pause(d, "kaggle_gpu") is not None
    assert control.gpu_quota_pause(d, "kaggle_cpu") is None
    assert control.gpu_session_wait(d, "kaggle_cpu") == ""


def test_switching_to_kaggle_cpu_keeps_the_data_on_kaggle(tmp_path: Path) -> None:
    from researchforge.kaggle.compute_policy import ComputePolicy, DataRule

    d = tmp_path / f".overnight_{SLUG}"
    d.mkdir()
    (d / "overnight_setup.json").write_text(json.dumps({"selected_gpu": "kaggle_gpu"}))
    ComputePolicy(
        target="kaggle_gpu",
        slug=SLUG,
        data=DataRule(
            location="kaggle_servers",
            experiment_code_path=f"/kaggle/input/{SLUG}/",
            can_download_locally=False,
        ),
    ).save(d)
    with pytest.raises(ValueError, match="data policy"):
        run_config.set_compute(d, "local")
    assert run_config.set_compute(d, "kaggle_cpu") == ("kaggle_gpu", "kaggle_cpu")
    setup = json.loads((d / "overnight_setup.json").read_text())
    assert setup["selected_gpu"] == "kaggle_cpu"


def test_a_code_competition_may_run_on_kaggle_cpu() -> None:
    assert code_competition_compute("kaggle_cpu") == "kaggle_cpu"
    with pytest.raises(OvernightError, match="kaggle_cpu"):
        code_competition_compute("local")
    cmds = new_project.setup_commands(
        SLUG,
        {"compute": "kaggle_cpu", "time_hours": 8, "max_experiments": 20},
        {"is_code_competition": True},
    )
    overnight = next(c for c in cmds if c[0] == "overnight")
    assert overnight[overnight.index("--gpu") + 1] == "kaggle_cpu"
    with pytest.raises(ValueError, match="Kaggle CPU"):
        new_project.setup_commands(SLUG, {"compute": "local"}, {"is_code_competition": True})


def test_the_round_brief_says_there_is_no_gpu(tmp_path: Path) -> None:
    d = tmp_path / f".overnight_{SLUG}"
    d.mkdir()
    (d / "overnight_setup.json").write_text(json.dumps({"selected_gpu": "kaggle_cpu"}))
    b = round_target.brief(d)
    assert b["target"] == "kaggle_cpu"
    assert "without a GPU" in b["runs_on"]
    assert any("no GPU" in rule for rule in b["rules"])
