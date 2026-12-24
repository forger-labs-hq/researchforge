"""1.3, repository side: does the quick screen rank experiments like the full benchmark?"""

from __future__ import annotations

from pathlib import Path

import pytest

from researchforge.autorun import unattended
from researchforge.kaggle import control
from researchforge.score_audit import repo, run, screening
from researchforge.score_audit.models import FindingStatus

# The insurance demo's real screening/full macro-F1 pairs (rf_demos, read-only).
INSURANCE = [
    ("exp-003 (run-001)", 0.668479, 0.657875),
    ("exp-004 (run-001)", 0.656144, 0.652238),
    ("exp-005 (run-002)", 0.555411, 0.556105),
    ("exp-006 (run-002)", 0.666832, 0.656205),
    ("exp-007 (run-003)", 0.665639, 0.658331),
    ("exp-008 (run-003)", 0.668129, 0.66362),
    ("exp-012 (run-005)", 0.524351, 0.520957),
    ("exp-014 (run-006)", 0.524351, 0.520957),
]
# A screen that ranks the other way: better screening, worse full.
OPPOSITE = [("exp-1 (run-1)", 0.6, 0.5), ("exp-2 (run-1)", 0.5, 0.6), ("exp-3 (run-2)", 0.4, 0.7)]


def _agree(pairs: list[tuple[str, float, float]]) -> screening.Agreement:
    from researchforge.score_audit.leaderboard import spearman

    return screening.Agreement(pairs, spearman([p[1] for p in pairs], [p[2] for p in pairs]))


class TestAuditFinding:
    def test_the_insurance_demos_screen_agrees(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(screening, "agreement", lambda root: _agree(INSURANCE))
        f = run._screening_finding(Path("."))
        assert f is not None and f.status is FindingStatus.OK
        assert "Spearman 0.88" in f.title

    def test_an_opposite_screen_is_a_warning_not_a_verdict(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(screening, "agreement", lambda root: _agree(OPPOSITE))
        f = run._screening_finding(Path("."))
        assert f is not None and f.status is FindingStatus.WARNING
        assert "opposite way" in f.title

    def test_too_few_or_none(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(screening, "agreement", lambda root: _agree(OPPOSITE[:2]))
        f = run._screening_finding(Path("."))
        assert f is not None and f.status is FindingStatus.UNKNOWN
        monkeypatch.setattr(screening, "agreement", lambda root: screening.Agreement([], None))
        assert run._screening_finding(Path(".")) is None


class TestAutoRunGate:
    @pytest.fixture
    def alerts(self, monkeypatch: pytest.MonkeyPatch) -> list[str]:
        sent: list[str] = []
        monkeypatch.setattr(control, "notify", lambda d, kind, text, **k: sent.append(text) or True)
        return sent

    def test_an_opposite_screen_pauses_once(
        self, tmp_path: Path, alerts: list[str], monkeypatch: pytest.MonkeyPatch
    ) -> None:
        d = tmp_path / ".researchforge"
        d.mkdir()
        monkeypatch.setattr(screening, "agreement", lambda root: _agree(OPPOSITE))
        unattended._pause_if_screen_disagrees(tmp_path, d)
        ctl = control.LoopControl.load(d)
        assert ctl.paused and ctl.pause_reason.startswith("screening gate")
        assert len(alerts) == 1 and "researchforge auto-run resume" in alerts[0]
        control.resume(d)
        unattended._pause_if_screen_disagrees(tmp_path, d)  # no new experiment: no refire
        assert not control.LoopControl.load(d).paused and len(alerts) == 1

    def test_an_agreeing_screen_never_pauses(
        self, tmp_path: Path, alerts: list[str], monkeypatch: pytest.MonkeyPatch
    ) -> None:
        d = tmp_path / ".researchforge"
        d.mkdir()
        monkeypatch.setattr(screening, "agreement", lambda root: _agree(INSURANCE))
        unattended._pause_if_screen_disagrees(tmp_path, d)
        assert not control.LoopControl.load(d).paused and alerts == []


def test_identical_repeats_are_not_a_noise_measurement(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The insurance demo's 3 baseline runs scored the same: noise is unknown, not zero."""
    monkeypatch.setattr(
        repo,
        "recorded_noise",
        lambda root: [repo.Noise("baseline (full) run 3 times", 0.0, 0.6406, [0.6406] * 3)],
    )
    f = run._noise_finding(tmp_path, True, [])
    assert f.status is FindingStatus.UNKNOWN
    assert "row_scores.json" in f.detail
