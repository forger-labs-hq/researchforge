"""The repository face: who can edit what decides the score, and how noisy it is.

Both come from what the folder already holds: the experiment contract
(``researchforge.yaml``) says which paths an experiment may change, and a
ResearchForge project's database (read with ``mode=ro``) holds the baseline repeats
and validation re-runs that already happened. Nothing is run to measure anything.
"""

from __future__ import annotations

import contextlib
import sqlite3
import statistics
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

from pydantic import ValidationError

from researchforge.domain.contract import ContractSpec
from researchforge.execution.path_guard import PathGuardError, check_changed_paths, evaluation_files
from researchforge.utils.artifact_io import ArtifactLoadError, load_artifact

CONTRACT_FILE = "researchforge.yaml"


@dataclass(frozen=True)
class ScoreFile:
    path: str  # relative to the folder
    role: str  # "benchmark script", "result file", "test setup", …
    editable: bool  # an experiment patch may change it


@dataclass(frozen=True)
class Noise:
    source: str  # where the spread was measured, in words
    stdev: float
    mean: float
    values: list[float]


def load_contract(root: Path) -> tuple[ContractSpec | None, str]:
    """The folder's experiment contract, or None with the reason it couldn't be read."""
    path = root / CONTRACT_FILE
    if not path.is_file():
        return None, ""
    try:
        return ContractSpec.model_validate(load_artifact(path)), ""
    except (ArtifactLoadError, ValidationError) as exc:
        return None, str(exc).splitlines()[0]


def score_files(spec: ContractSpec, root: Path) -> list[ScoreFile]:
    """The files that decide the score, and whether an experiment may change each one."""
    from researchforge.score_audit.split_code import scripts_in_command

    ex = spec.execution
    wanted: list[tuple[str, str]] = []
    for command, role in (
        (ex.full_command, "benchmark script"),
        (ex.screening_command, "screening script"),
        (ex.test_command, "test command script"),
        (ex.guard_command, "guard script"),
    ):
        for script in scripts_in_command(command, root):
            wanted.append((script.relative_to(root).as_posix(), role))
    wanted.append((ex.result_file, "result file"))
    for conftest in [root / "conftest.py", *sorted((root / "tests").glob("**/conftest.py"))]:
        if conftest.is_file():
            wanted.append((conftest.relative_to(root).as_posix(), "test setup"))
    if ex.test_command:
        tests = sorted((root / "tests").glob("**/test_*.py"))[:1]
        for t in tests:
            wanted.append((t.relative_to(root).as_posix(), "a test file"))

    out: list[ScoreFile] = []
    seen: set[str] = set()
    for rel, role in wanted:
        if rel in seen:
            continue
        seen.add(rel)
        try:
            editable = check_changed_paths([rel], spec.permissions, evaluation_files(spec)).allowed
        except PathGuardError:
            continue
        out.append(ScoreFile(path=rel, role=role, editable=editable))
    return out


def recorded_noise(root: Path) -> list[Noise]:
    """Spreads from repeats that already ran: baseline repeats and validation re-runs."""
    db = root / ".researchforge" / "researchforge.db"
    if not db.is_file():
        return []
    from researchforge.domain.experiment import BenchmarkStage, ExecutionRecordStatus
    from researchforge.storage.baseline_repository import list_baseline_runs
    from researchforge.storage.experiment_repository import list_executions

    found: list[Noise] = []
    try:
        with contextlib.closing(sqlite3.connect(f"file:{db}?mode=ro", uri=True)) as conn:
            conn.row_factory = sqlite3.Row
            baselines = list_baseline_runs(conn, command_kind=None)
            executions = list_executions(conn)
    except (sqlite3.Error, ValidationError, ValueError):
        return []

    for b in reversed(baselines):
        r = b.repeats
        if r is not None and r.stdev is not None and len(r.values) >= 2:
            found.append(
                Noise(
                    source=f"baseline ({b.command_kind}) run {len(r.values)} times",
                    stdev=r.stdev,
                    mean=r.mean,
                    values=list(r.values),
                )
            )
            break

    from researchforge.domain.baseline import BaselineStatus
    from researchforge.execution.noise import row_scores, standard_error

    for b in reversed(baselines):
        if b.status is BaselineStatus.SUCCEEDED and b.results_path:
            rows = row_scores(b.results_path)
            se = standard_error(rows)
            if se is not None and b.metrics is not None:
                found.append(
                    Noise(
                        source=f"standard error over the baseline's {len(rows):,} eval rows",
                        stdev=se,
                        mean=b.metrics.primary_metric.value,
                        values=[],
                    )
                )
            break

    by_experiment: dict[tuple[str, str], list[float]] = defaultdict(list)
    for e in executions:
        if (
            e.benchmark_stage is BenchmarkStage.VALIDATION
            and e.status is ExecutionRecordStatus.SUCCEEDED
            and e.metrics is not None
        ):
            by_experiment[(e.run_id, e.experiment_id)].append(e.metrics.primary_metric.value)
    for (run_id, exp_id), values in by_experiment.items():
        if len(values) >= 2:
            found.append(
                Noise(
                    source=f"{exp_id} in {run_id}, validated {len(values)} times",
                    stdev=statistics.stdev(values),
                    mean=statistics.fmean(values),
                    values=values,
                )
            )
    return found
