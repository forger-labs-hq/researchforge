"""``health --auto`` (roadmap 8.5): below the threshold, the top tasks go to the repo
loop within a budget. The launch itself is stubbed: no driver runs in tests."""

from __future__ import annotations

from contextlib import closing
from pathlib import Path

import pytest
from typer.testing import CliRunner

from researchforge.cli import app
from researchforge.health import auto, checks

FINDINGS = [
    "3 ResourceWarning(s): unclosed database — close every SQLite connection",
    "failing test: tests/test_a.py::test_one",
    "ruff: 2 errors",
    "mypy: 1 error",
]


def _report(score_checks: int = 1) -> checks.Report:
    failed = checks.Check("tests", "correctness", "failed", "1 failed", FINDINGS[:2])
    lint = checks.Check("ruff", "hygiene", "failed", "2 errors", FINDINGS[2:])
    ok = [checks.Check(f"ok{i}", "hygiene", "passed", "fine") for i in range(score_checks)]
    return checks.Report("/x", "abc123def4567890", [failed, lint, *ok], "2026-12-30T12:00:00")


def test_auto_adds_the_top_tasks_and_starts_one_capped_launch(
    cli_runner: CliRunner, isolated_project_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from researchforge.autorun import unattended as ua
    from researchforge.storage.db import open_project_db
    from researchforge.storage.hypothesis_repository import list_hypotheses

    result = cli_runner.invoke(
        app, ["project", "create", "--mode", "improve_repository", "--objective", "Be healthy"]
    )
    assert result.exit_code == 0, result.output
    (isolated_project_dir / ".researchforge" / "health.yaml").write_text("threshold: 90\n")
    started: list[Path] = []
    monkeypatch.setattr(
        ua, "start_if_ready", lambda root: started.append(root) or ("ok", "started claude")
    )
    report = _report()

    assert "needs a budget" in auto.start(isolated_project_dir, report, None)
    assert not started

    said = auto.start(isolated_project_dir, report, 2)
    assert said.startswith("added hyp-001, hyp-002, hyp-003 from the top tasks")
    assert "at most 2 round(s) today (each plan waits for Approve plan)" in said
    assert started == [isolated_project_dir]
    cfg = ua.RepoAutoRunConfig.load(isolated_project_dir)
    assert cfg.enabled and cfg.max_rounds_per_day == 2 and cfg.rounds_per_launch <= 2
    assert cfg.approval == "ask"  # the approval mode is never changed
    with closing(open_project_db(isolated_project_dir)) as conn:
        hyps = list_hypotheses(conn)
    # The health check's own ranking: failing tests, then resource leaks, then lint.
    assert [h.claim for h in hyps] == [f"Fix: {FINDINGS[i]}" for i in (1, 0, 2)]
    assert len(hyps) == 3

    again = auto.start(isolated_project_dir, report, 2)
    assert again.startswith("tasks already added")
    with closing(open_project_db(isolated_project_dir)) as conn:
        assert len(list_hypotheses(conn)) == 3


def test_auto_does_nothing_above_the_threshold(
    cli_runner: CliRunner, isolated_project_dir: Path
) -> None:
    (isolated_project_dir / ".researchforge").mkdir(exist_ok=True)
    (isolated_project_dir / ".researchforge" / "health.yaml").write_text("threshold: 10\n")
    said = auto.start(isolated_project_dir, _report(), 3)
    assert said == "health is not below its threshold: nothing to start"
