"""Does the quick screen rank experiments the way the full benchmark does?

A repository project screens every variant on a cheaper run first and rejects the ones
that do clearly worse before they pay for a full run. That only works if the screen
orders variants like the full benchmark: a screen that ranks them the other way rejects
the good ones. This compares the two over the experiments that ran both (read from the
project's database with ``mode=ro``): their Spearman rank agreement.

It is the repository side of the calibration gate (roadmap 1.3): ``researchforge audit``
reports it, and repository auto-run pauses when the screen ranks variants the opposite
way (agreement at or below 0 over 3 or more experiments).
"""

from __future__ import annotations

import contextlib
import sqlite3
from dataclasses import dataclass
from pathlib import Path

from pydantic import ValidationError

MIN_PAIRS = 3


@dataclass(frozen=True)
class Agreement:
    pairs: list[tuple[str, float, float]]  # (run/experiment, screening, full)
    rho: float | None

    @property
    def disagrees(self) -> bool:
        return self.rho is not None and len(self.pairs) >= MIN_PAIRS and self.rho <= 0


def agreement(root: Path) -> Agreement:
    """Screening against full scores for every experiment that ran both."""
    from researchforge.domain.experiment import BenchmarkStage, ExecutionRecordStatus
    from researchforge.score_audit.leaderboard import spearman
    from researchforge.storage.experiment_repository import list_executions

    db = root / ".researchforge" / "researchforge.db"
    if not db.is_file():
        return Agreement([], None)
    try:
        with contextlib.closing(sqlite3.connect(f"file:{db}?mode=ro", uri=True)) as conn:
            conn.row_factory = sqlite3.Row
            executions = list_executions(conn)
    except (sqlite3.Error, ValidationError, ValueError):
        return Agreement([], None)
    by: dict[tuple[str, str], dict[str, float]] = {}
    for e in executions:
        if e.status is not ExecutionRecordStatus.SUCCEEDED or e.metrics is None:
            continue
        if e.benchmark_stage in (BenchmarkStage.SCREENING, BenchmarkStage.FULL):
            # The latest attempt of each stage stands for that experiment.
            by.setdefault((e.run_id, e.experiment_id), {})[e.benchmark_stage.value] = (
                e.metrics.primary_metric.value
            )
    pairs = [
        (f"{exp} ({run})", d["screening"], d["full"])
        for (run, exp), d in sorted(by.items())
        if "screening" in d and "full" in d
    ]
    rho = spearman([p[1] for p in pairs], [p[2] for p in pairs]) if pairs else None
    return Agreement(pairs, rho)
