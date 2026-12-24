"""1.4 noise bars: the noise floor a gain must clear, locally and on the leaderboard."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from researchforge.domain.baseline import BaselineRepeats, BaselineRun
from researchforge.domain.contract import MetricDirection
from researchforge.domain.experiment import DecisionFlag, DecisionOutcome, ExperimentStatus
from researchforge.execution import noise
from researchforge.execution.experiments import _full_decision
from researchforge.execution.metrics import MetricResult
from researchforge.score_audit import lb_noise
from researchforge.score_audit.models import FindingStatus
from researchforge.score_audit.run import run_audit

# ARC-AGI-3, our own submissions as Kaggle lists them (read-only snapshot, 24 Dec 2026):
# date, description, public, private.
ARC_SUBMISSIONS = [
    ("2026-08-01 07:38", "Graph-frontier exploration agent (ResearchForge-", "0.08", "0.00"),
    ("2026-08-03 13:00", "probe", "0.08", "0.00"),
    ("2026-08-05 18:55", "Qwen3-VL-32B-fp8 (auto-select on RTX6000) + grap", "0.08", "0.00"),
    ("2026-08-10 14:08", "Duck-harness (TAAF) + Qwen3.6-27B-FP8 via vLLM o", "1.21", "0.92"),
    ("2026-08-14 15:29", "", "0.58", "0.73"),
    ("2026-08-17 15:45", "", "", ""),
    ("2026-08-17 20:09", "", "", ""),
    ("2026-08-18 12:06", "", "1.55", "1.21"),
    ("2026-08-25 11:22", "", "1.94", "1.82"),
    ("2026-08-26 13:00", "", "1.35", "1.40"),
    ("2026-08-27 07:40", "", "1.20", "1.07"),
    ("2026-09-03 13:13", "Phase A re-baseline: Flash-Next NVFP4+MTP upstre", "3.62", "3.51"),
    ("2026-09-05 18:10", "Phase B A/B: TOOL_STEPS=16 (deeper per-action re", "2.52", "4.43"),
    ("2026-09-06 11:47", "Phase B A/B: TOOL_STEPS=8 (more actions)", "3.11", "2.82"),
    ("2026-09-08 07:41", "Phase B hyp-002: plateau early-stop (fixed 60min", "2.08", "4.12"),
    ("2026-09-09 10:59", "vanilla variance-harvest h1 (2026-09-09)", "3.86", "3.64"),
    ("2026-09-10 08:51", "vanilla variance-harvest h2 (2026-09-10)", "3.18", "4.35"),
    ("2026-09-11 10:35", "Phase B hyp-004: strategy-switch (pivot stuck ga", "3.52", "3.89"),
    ("2026-09-12 05:00", "vanilla variance-harvest h3 (2026-09-12)", "2.48", "4.22"),
    ("2026-09-14 13:07", "vanilla variance-harvest h4 (clean generalizing ", "2.57", "4.11"),
    ("2026-09-15 12:38", "vanilla variance-harvest h5", "3.28", "2.88"),
    ("2026-09-28 13:23", "harvest h6 (pre-milestone)", "2.68", "6.17"),
    ("2026-10-01 17:18", "dfranzen 27.89 base repro", "21.06", "29.18"),
    ("2026-10-04 09:26", "variance harvest", "22.91", "29.18"),
    ("2026-10-06 08:27", "variance harvest", "23.97", "36.30"),
    ("2026-10-07 04:26", "v5 submit", "31.66", "24.65"),
    ("2026-10-08 10:33", "", "24.62", "26.21"),
    ("2026-10-20 09:43", "v6 temp0.9 harvest", "27.40", "26.39"),
    ("2026-10-27 06:55", "endgame harvest v6", "25.89", "31.26"),
    ("2026-10-28 14:25", "daily harvest v6", "24.37", "26.61"),
    ("2026-10-29 17:56", "harvest v5", "21.75", "23.59"),
    ("2026-10-30 05:06", "harvest v5", "32.51", "25.02"),
    ("2026-10-31 03:55", "harvest v5", "27.26", "25.93"),
    ("2026-11-01 15:55", "final harvest v5", "28.24", "27.35"),
    ("2026-11-02 12:58", "REAP NVFP4 + pruned MTP spec", "5.80", "13.51"),
]


def _arc() -> list[dict[str, str]]:
    return [
        {"date": d, "description": desc, "publicscore": pub, "privatescore": priv}
        for d, desc, pub, priv in ARC_SUBMISSIONS
    ]


class TestLeaderboardNoise:
    def test_arc_v5_repeats_give_a_spread_of_about_4_3(self) -> None:
        measured = lb_noise.measure(lb_noise.scored(_arc()))
        assert measured is not None
        assert measured.groups["v5"] == [31.66, 21.75, 32.51, 27.26, 28.24]
        assert measured.sd == pytest.approx(4.27, abs=0.01)

    def test_every_late_arc_gain_is_noise(self) -> None:
        subs = lb_noise.scored(_arc())
        measured = lb_noise.measure(subs)
        assert measured is not None
        judged = [g for g in lb_noise.gains(subs, measured) if g.real is not None]
        assert [(g.previous_best, g.public) for g in judged] == [
            (21.06, 22.91),
            (22.91, 23.97),
            (23.97, 31.66),  # the first v5: private fell from 36.30 to 24.65
            (31.66, 32.51),  # 30 Oct: private 25.02
        ]
        assert all(g.real is False for g in judged)

    def test_a_jump_at_a_level_the_repeats_never_measured_is_not_judged(self) -> None:
        subs = lb_noise.scored(_arc())
        measured = lb_noise.measure(subs)
        assert measured is not None
        jump = next(g for g in lb_noise.gains(subs, measured) if g.public == 21.06)
        assert jump.previous_best == 3.86 and jump.real is None

    def test_a_quiet_configuration_does_not_hide_a_loud_one(self) -> None:
        # v6 (27.40, 25.89, 24.37) pooled with v5 would give 3.6.
        measured = lb_noise.measure(lb_noise.scored(_arc()))
        assert measured is not None and "v6" in measured.groups
        assert measured.sd == pytest.approx(4.27, abs=0.01)

    def test_resubmitting_the_same_round_counts_as_a_repeat(self) -> None:
        subs = lb_noise.scored(
            [
                {"date": "2026-12-01", "description": "RF R21: idea", "publicscore": "0.80"},
                {"date": "2026-12-02", "description": "RF R21: again", "publicscore": "0.84"},
                {"date": "2026-12-03", "description": "RF R30: other", "publicscore": "0.70"},
                {"date": "2026-12-04", "description": "RF R30: again", "publicscore": "0.66"},
            ]
        )
        measured = lb_noise.measure(subs)
        assert measured is not None and set(measured.groups) == {"R21", "R30"}

    def test_no_repeats_means_no_measurement(self) -> None:
        subs = lb_noise.scored(
            [
                {"date": "2026-12-01", "description": f"RF R{i}", "publicscore": "0.5"}
                for i in range(5)
            ]
        )
        assert lb_noise.measure(subs) is None

    def test_the_audit_reports_it_for_a_kaggle_project(self, tmp_path: Path) -> None:
        d = tmp_path / ".overnight_arc-prize-2026-arc-agi-3"
        d.mkdir()
        (d / "submissions.json").write_text(json.dumps({"submissions": _arc()}), encoding="utf-8")
        finding = next(f for f in run_audit(tmp_path).findings if f.check == "noise")
        assert finding.status is FindingStatus.OK
        assert "4.27" in finding.title and "8.54" in finding.title
        assert "4 of 4 new public bests" in finding.detail


# Spooky's real baseline log loss (benchmark seed2) and its child experiments.
SPOOKY_BASELINE = 0.3601365972812943


def _metrics(value: float) -> MetricResult:
    return MetricResult.model_validate(
        {"schema_version": 1, "primary_metric": {"name": "log_loss", "value": value}}
    )


def _judge(baseline: BaselineRun, value: float, gate: bool = True):  # type: ignore[no-untyped-def]
    return _full_decision(_metrics(value), [], baseline, MetricDirection.MINIMIZE, gate)


class TestLocalNoiseFloor:
    def _repeated(self, values: list[float]) -> BaselineRun:
        import statistics

        return BaselineRun.model_construct(
            metrics=_metrics(statistics.fmean(values)),
            repeats=BaselineRepeats(
                requested=len(values),
                values=values,
                mean=statistics.fmean(values),
                stdev=statistics.stdev(values),
            ),
        )

    def test_a_gain_inside_two_floors_is_not_an_improvement(self) -> None:
        base = self._repeated([0.3601, 0.3701, 0.3501])  # stdev 0.01
        decision, status = _judge(base, 0.3501)  # 0.01 better: inside 0.02
        assert decision.flag is DecisionFlag.WITHIN_NOISE
        assert (decision.outcome, status) == (DecisionOutcome.REJECT, ExperimentStatus.REJECTED)
        assert "within noise" in decision.reason and "3 baseline repeats" in decision.reason

    def test_a_gain_beyond_two_floors_is_kept(self) -> None:
        base = self._repeated([0.3601, 0.3701, 0.3501])
        decision, status = _judge(base, 0.2829)
        assert (decision.outcome, status) == (DecisionOutcome.KEEP, ExperimentStatus.PROMISING)

    def test_with_the_metric_gate_off_it_is_kept_for_validation(self) -> None:
        base = self._repeated([0.3601, 0.3701, 0.3501])
        decision, _ = _judge(base, 0.3501, gate=False)
        assert decision.outcome is DecisionOutcome.INVESTIGATE
        assert decision.flag is DecisionFlag.WITHIN_NOISE

    def test_identical_repeats_with_row_scores_still_have_a_floor(self, tmp_path: Path) -> None:
        # A fixed seed makes every repeat identical (stdev 0); the eval rows still move it.
        results = tmp_path / "results.json"
        results.write_text("{}", encoding="utf-8")
        rows = [0.1, 0.9, 0.3, 0.7, 0.2, 0.8] * 50  # 300 per-row log losses
        (tmp_path / noise.ROW_SCORES_FILE).write_text(
            json.dumps({"scores": rows}), encoding="utf-8"
        )
        base = BaselineRun.model_construct(
            metrics=_metrics(SPOOKY_BASELINE),
            repeats=BaselineRepeats(requested=3, values=[0.36] * 3, mean=0.36, stdev=0.0),
            results_path=str(results),
        )
        floor = noise.noise_floor(0.0, 3, results)
        assert floor is not None and floor.sd > 0
        assert "300 eval rows" in floor.source
        decision, _ = _judge(base, SPOOKY_BASELINE - floor.margin / 2)
        assert decision.flag is DecisionFlag.WITHIN_NOISE

    def test_without_any_measurement_judging_is_unchanged(self) -> None:
        base = BaselineRun.model_construct(metrics=_metrics(SPOOKY_BASELINE))
        decision, status = _judge(base, SPOOKY_BASELINE - 1e-6)
        assert (decision.outcome, status) == (DecisionOutcome.KEEP, ExperimentStatus.PROMISING)

    def test_row_scores_file_formats(self, tmp_path: Path) -> None:
        (tmp_path / noise.ROW_SCORES_FILE).write_text('[1, 2, "x", null, 3]', encoding="utf-8")
        assert noise.row_scores(tmp_path / "results.json") == [1.0, 2.0, 3.0]
        assert noise.row_scores(None) == []
        assert noise.standard_error([1.0]) is None
