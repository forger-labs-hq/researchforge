"""A Kaggle round counts as an improvement only by more than the spread its score printed.

Quantum's scorer verified every round under one fixed salt, while Kaggle scores under
secret salts and the dqi cost moves with the salt. R8 looked better than R7 locally
and was worse on Kaggle (33.64306 against 33.64340): its gain was inside the noise.
A scorer that averages several salts or seeds declares ``SCORE_SPREAD: <sd>``; a
round must then beat its reference by more than that spread.
"""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

import pytest

from researchforge.domain.contract import MetricDirection
from researchforge.kaggle import api, submission
from researchforge.kaggle.benchmark_runner import BenchmarkRunner, beats, metric_spread
from researchforge.kaggle.experiment_loop import (
    BenchmarkResult,
    ExperimentRound,
    OvernightExperimentLoop,
)

R7 = 33.64340  # the best so far, as Kaggle scored it


@pytest.mark.parametrize(
    ("text", "metric", "spread"),
    [
        ("CV Score: 33.64352\nSCORE_SPREAD: 0.00040\n", 33.64352, 0.0004),
        ("score = -0.25\n  score_spread: 1e-2\n", -0.25, 0.01),
        # The last declaration wins, as with SUBMISSION_FILE.
        ("SCORE_SPREAD: 0.5\nCV Score: 0.8123\nSCORE_SPREAD: 0.0021\n", 0.8123, 0.0021),
        # A notebook's own ± is its fold-to-fold spread, not the noise in the mean.
        ("CV Score: 0.8123 ± 0.0021\n", 0.8123, None),
        ("CV Score: 0.8123\nCV Std: 0.0021\n", 0.8123, None),
        ("CV Score: 0.8123\n", 0.8123, None),
        ("CV Score: 0.8123\nSCORE_SPREAD: 0\n", 0.8123, None),
        ("SCORE_SPREAD: 0.1\n", None, None),  # no score, nothing to judge
    ],
)
def test_the_spread_is_read_only_when_printed_with_the_score(
    text: str, metric: float, spread: float | None
) -> None:
    got = metric_spread(text, metric)
    assert got == pytest.approx(spread) if spread is not None else got is None


def test_beating_means_by_more_than_the_spread_either_direction() -> None:
    assert beats(33.6450, R7, maximize=True, spread=0.0004)
    assert not beats(33.64352, R7, maximize=True, spread=0.0004)
    assert beats(33.64352, R7, maximize=True, spread=None)  # no spread: as before
    assert beats(22.05, 22.10, maximize=False, spread=0.01)
    assert not beats(22.095, 22.10, maximize=False, spread=0.01)


def _runner(tmp_path: Path, log: str, direction: MetricDirection | None = None) -> BenchmarkRunner:
    out = tmp_path / ".overnight_q" / "kernel_outputs" / "nb"
    out.mkdir(parents=True)
    (out / "nb.log").write_text(log)
    (out / "submission.zip").write_bytes(b"PK")
    runner = BenchmarkRunner.__new__(BenchmarkRunner)
    contract = (
        SimpleNamespace(
            objective=SimpleNamespace(
                primary_metric=SimpleNamespace(name="score", direction=direction)
            )
        )
        if direction
        else None
    )
    runner.setup = SimpleNamespace(
        artifacts_dir=tmp_path / ".overnight_q",
        baseline_result=SimpleNamespace(cv_score=R7),
        contract=contract,
        competition_metadata=None,
    )
    return runner


@pytest.fixture
def kaggle_output(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        api,
        "fetch_kernel_output",
        lambda ref, out, **kw: sorted(p for p in out.iterdir() if p.is_file()),
    )


def test_a_gain_inside_the_printed_spread_is_not_an_improvement(
    tmp_path: Path, kaggle_output: None
) -> None:
    res = _runner(
        tmp_path, "dqi over 5 salts\nCV Score: 33.64352\nSCORE_SPREAD: 0.00040\n"
    ).collect_kernel("me/nb", 1, 10.0)
    assert res.passed and res.metric_value == pytest.approx(33.64352)
    assert not res.metric_improved
    assert res.outputs is not None
    assert res.outputs["metric_spread"] == pytest.approx(0.0004)
    assert res.outputs["within_noise"] is True


def test_a_gain_beyond_the_spread_is_an_improvement(tmp_path: Path, kaggle_output: None) -> None:
    res = _runner(tmp_path, "CV Score: 33.6450\nSCORE_SPREAD: 0.0004\n").collect_kernel(
        "me/nb", 1, 10.0
    )
    assert res.metric_improved
    assert res.outputs is not None and "within_noise" not in res.outputs


def test_without_a_spread_the_rule_is_unchanged(tmp_path: Path, kaggle_output: None) -> None:
    res = _runner(tmp_path, "CV Score: 33.64352\n").collect_kernel("me/nb", 1, 10.0)
    assert res.metric_improved
    assert res.outputs is not None and "metric_spread" not in res.outputs


def test_lower_is_better_uses_the_spread_too(tmp_path: Path, kaggle_output: None) -> None:
    runner = _runner(tmp_path, "score: 33.6430\nSCORE_SPREAD: 0.0010\n", MetricDirection.MINIMIZE)
    res = runner.collect_kernel("me/nb", 1, 10.0)
    assert not res.metric_improved and res.outputs and res.outputs["within_noise"]


def _project(tmp_path: Path, rows: list[tuple[int, float]]) -> Path:
    d = tmp_path / ".overnight_q"
    d.mkdir(parents=True, exist_ok=True)
    (d / "competition_metadata.json").write_text(json.dumps({"metric_direction": "maximize"}))
    loop = OvernightExperimentLoop.__new__(OvernightExperimentLoop)
    loop.db_path = d / "experiment_log.db"
    loop._init_database()
    for num, metric in rows:
        r = ExperimentRound(round_num=num, patch_description=f"R{num}", patch_code="")
        r.full_result = BenchmarkResult(
            passed=True, metric_value=metric, metric_improved=True, duration_seconds=1.0
        )
        r.started_at = r.completed_at = datetime.now()
        loop._persist_round(r)
    return d


def test_the_best_round_moves_only_by_more_than_the_spread(tmp_path: Path) -> None:
    d = _project(tmp_path, [(7, R7), (8, 33.64352)])
    submission.record_round_outputs(d, 8, {"metric_spread": 0.0004, "within_noise": True})
    best = submission.best_round(d)
    assert best is not None and best[0] == 7  # R8 is not offered as the new best

    d2 = _project(tmp_path / "b", [(7, R7), (8, 33.64352)])
    best2 = submission.best_round(d2)
    assert best2 is not None and best2[0] == 8  # without a spread: highest score, as before

    d3 = _project(tmp_path / "c", [(7, R7), (8, 33.64352), (9, 33.6450)])
    submission.record_round_outputs(d3, 8, {"metric_spread": 0.0004})
    submission.record_round_outputs(d3, 9, {"metric_spread": 0.0004})
    best3 = submission.best_round(d3)
    assert best3 is not None and best3[0] == 9
