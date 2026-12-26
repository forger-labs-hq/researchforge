"""A quick screen for a slow benchmark: proposed, checked by the engine, then adopted.

When the full benchmark is slow and the contract has no screening command,
every variant pays for a full run, including the ones a minute of screening
would have thrown out. On the Spooky MLE-bench task that was about two hours
per variant.

A screen is a ``screening_command`` plus, when the benchmark has no quick mode
of its own, a ``screening_patch`` that adds one (a subsample, one fold, fewer
epochs). The patch is applied only to screening runs: the screening baseline
and each variant's screen get it on top, full runs never see it. So the frozen
full baseline stays valid, nothing is committed to the person's branch, and a
screen compares like with like.

Before a screen is adopted the engine runs it at the baseline commit and checks
it: it must succeed, report the contract's primary metric, and take at most
``SCREEN_MAX_SHARE`` of the full benchmark's time. Adopting writes the patch
under ``.researchforge/`` and the three ``execution.screening_*`` fields, with
the patch's SHA-256, into ``researchforge.yaml``; approving that contract
version is still the person's (or, in unattended auto-run, their standing
approval's).
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import platform as platform_module
import re
import sqlite3
import subprocess
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from uuid import uuid4

from pydantic import BaseModel, Field

from researchforge.config.paths import artifacts_dir, contract_path, researchforge_dir
from researchforge.domain.baseline import EnvironmentFingerprint
from researchforge.domain.contract import ContractSpec
from researchforge.execution import venv_exec
from researchforge.execution.evaluation import EvaluationStatus, run_evaluation
from researchforge.execution.path_guard import check_changed_paths, evaluation_files
from researchforge.execution.runner import CommandRunner, SubprocessRunner
from researchforge.execution.worktrees import WorktreeError, WorktreeManager

SCREEN_SUGGEST_SECONDS = 10 * 60
"""A full benchmark slower than this, with no screen, gets one proposed."""

SCREEN_MAX_SHARE = 0.2
"""A screen may take at most this share of the full benchmark's time."""

SCREENING_PATCH = "screening.patch"
"""File name of an adopted screening patch, under `.researchforge/`."""

SCREEN_CHECK_WORKTREE = "screen-check"


class ScreeningPatchError(RuntimeError):
    """The approved screening patch is missing or changed since approval."""


class ScreenCheck(BaseModel):
    """One engine check of a proposed screen, kept as evidence."""

    check_id: str
    command: str
    patch_sha256: str | None = None
    ok: bool
    reasons: list[str] = Field(default_factory=list)  # why it was refused
    notes: list[str] = Field(default_factory=list)  # true, but not disqualifying
    metric_name: str
    screen_value: float | None = None
    full_value: float
    screen_seconds: float
    full_seconds: float
    baseline_id: str
    contract_version: int
    checked_at: datetime
    artifacts: str

    @property
    def share(self) -> float:
        return self.screen_seconds / self.full_seconds if self.full_seconds else 1.0

    def summary(self) -> str:
        value = f"{self.screen_value:.4g}" if self.screen_value is not None else "no value"
        timing = (
            f"{self.screen_seconds / 60:.1f} min vs {self.full_seconds / 60:.1f} min for a "
            f"full run ({self.share:.0%})"
        )
        return f"{timing}; {self.metric_name} {value} on the screen vs {self.full_value:.4g} full"


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


RECENT_FULL_RUNS = 5


def full_run_seconds(conn: sqlite3.Connection, baseline_seconds: float) -> float:
    """What a full run costs here: the baseline's time, or recent variants' if slower.

    On Spooky the baseline took 3 minutes and the variants 8 to 222: what a
    screen saves is measured against the variants, not the simple first model.
    """
    from statistics import median

    from researchforge.domain.experiment import BenchmarkStage, ExecutionRecordStatus
    from researchforge.storage.experiment_repository import list_executions

    full = [
        e
        for e in list_executions(conn)
        if e.benchmark_stage is BenchmarkStage.FULL
        and e.status is ExecutionRecordStatus.SUCCEEDED
        and e.duration_seconds > 0
    ]
    full.sort(key=lambda e: e.started_at)
    recent = [e.duration_seconds for e in full[-RECENT_FULL_RUNS:]]
    return max(baseline_seconds, median(recent)) if recent else baseline_seconds


def needs_screen(spec: ContractSpec, full_seconds: float) -> bool:
    """A slow full run and no screen: worth proposing one."""
    return spec.execution.screening_command is None and full_seconds > SCREEN_SUGGEST_SECONDS


def only_screening_differs(a: ContractSpec, b: ContractSpec) -> bool:
    """True when two contracts differ at most in how variants are screened.

    A plan stays valid across such a change: the screen decides which variants
    reach the full benchmark, never what a variant is or how it is judged there.
    """

    def without_screen(spec: ContractSpec) -> ContractSpec:
        execution = spec.execution.model_copy(
            update={
                "screening_command": None,
                "screening_patch": None,
                "screening_patch_sha256": None,
            }
        )
        return spec.model_copy(update={"execution": execution})

    return without_screen(a) == without_screen(b)


def approved_screening_patch(spec: ContractSpec, repo_root: Path) -> Path | None:
    """The contract's screening patch, checked against its approved SHA-256."""
    relative = spec.execution.screening_patch
    if relative is None:
        return None
    path = repo_root / relative
    if not path.is_file():
        raise ScreeningPatchError(
            f"execution.screening_patch {relative} is missing; restore it or adopt a new "
            "screen with `researchforge baseline screen --adopt`."
        )
    if sha256_text(path.read_text(encoding="utf-8")) != spec.execution.screening_patch_sha256:
        raise ScreeningPatchError(
            f"execution.screening_patch {relative} changed since the contract was approved; "
            "adopt it again with `researchforge baseline screen --adopt` and re-approve."
        )
    return path


def apply_screening_patch(
    manager: WorktreeManager, worktree: Path, patch: Path, base_commit: str | None = None
) -> str | None:
    """Apply the screening patch on top of whatever the worktree holds.

    Returns None when it applied, else why not. A plain apply first. When a
    variant changed lines near the screen's (its patch's context no longer
    matches), each file is merged three ways instead: the file at
    `base_commit`, the screen's version of it, and the variant's. Changes
    that don't overlap combine; a real overlap is a conflict and is refused.
    """
    try:
        manager.apply_patch(worktree, patch)
        return None
    except WorktreeError as plain:
        if base_commit is None:
            return str(plain)
        try:
            return _merge_three_way(manager, worktree, patch, base_commit)
        except (OSError, subprocess.SubprocessError, WorktreeError) as exc:
            return f"{plain}; three-way merge failed: {exc}"


def _merge_three_way(
    manager: WorktreeManager, worktree: Path, patch: Path, base_commit: str
) -> str | None:
    import tempfile

    paths = manager.patch_numstat(worktree, patch)
    with tempfile.TemporaryDirectory() as tmp:
        base_dir, screen_dir = Path(tmp) / "base", Path(tmp) / "screen"
        for path in paths:
            shown = subprocess.run(
                ["git", "-C", str(worktree), "show", f"{base_commit}:{path}"],
                capture_output=True,
                text=True,
            )
            content = shown.stdout if shown.returncode == 0 else ""
            for root in (base_dir, screen_dir):
                (root / path).parent.mkdir(parents=True, exist_ok=True)
                (root / path).write_text(content, encoding="utf-8")
        # The screen's version of each file: the patch on the baseline content.
        applied = subprocess.run(
            ["git", "apply", str(patch.resolve())], cwd=screen_dir, capture_output=True, text=True
        )
        if applied.returncode != 0:
            return f"the screening patch does not apply to the baseline: {applied.stderr.strip()}"
        merged: dict[str, str] = {}
        for path in paths:
            current = worktree / path
            if not current.is_file():
                return f"{path} is gone in this variant"
            result = subprocess.run(
                [
                    "git",
                    "merge-file",
                    "-p",
                    str(current),
                    str(base_dir / path),
                    str(screen_dir / path),
                ],
                capture_output=True,
                text=True,
            )
            if result.returncode != 0:
                return f"{path}: this variant changes the same lines as the screening patch"
            merged[path] = result.stdout
        for path, text in merged.items():
            (worktree / path).write_text(text, encoding="utf-8")
    return None


def check_screen(
    conn: sqlite3.Connection,
    command: str,
    patch_text: str | None = None,
    *,
    runner: CommandRunner | None = None,
    on_phase: Callable[[str], None] | None = None,
) -> ScreenCheck:
    """Run a proposed screen at the frozen baseline commit and judge it.

    Never changes the contract: `adopt_screen` does that, for a check that passed.
    """
    from researchforge.execution.baseline import baseline_gate, prepare_baseline

    prep = prepare_baseline(conn)
    baseline = baseline_gate(conn)
    spec = prep.contract.spec
    assert baseline.metrics is not None  # a succeeded baseline always has metrics
    runs = baseline.repeats.requested if baseline.repeats else 1
    full_seconds = full_run_seconds(conn, baseline.duration_seconds / max(runs, 1))
    metric_name = spec.objective.primary_metric.name

    check_id = uuid4().hex[:12]
    where = artifacts_dir(prep.repo_root) / "screen_checks" / check_id
    where.mkdir(parents=True, exist_ok=True)
    reasons: list[str] = []
    notes: list[str] = []
    patch_path: Path | None = None
    if patch_text:
        patch_path = where / SCREENING_PATCH
        patch_path.write_text(patch_text, encoding="utf-8")

    manager = WorktreeManager(prep.repo_root)
    worktree = manager.create(SCREEN_CHECK_WORKTREE, baseline.commit_sha, recreate=True)
    secrets = venv_exec.forwarded_values(spec.secrets.forward_environment_variables)
    screen_seconds = 0.0
    screen_value: float | None = None
    try:
        if patch_path is not None:
            if on_phase:
                on_phase("Applying the screening patch…")
            failed = apply_screening_patch(manager, worktree, patch_path)
            if failed is not None:
                reasons.append(f"the screening patch does not apply to the baseline: {failed}")
            else:
                # A screen may touch only what a variant may: editable, unprotected paths.
                guard = check_changed_paths(
                    manager.changed_paths(worktree), spec.permissions, evaluation_files(spec)
                )
                if not guard.allowed:
                    touched = ", ".join(v.path for v in guard.violations)
                    reasons.append(
                        f"the screening patch touches protected paths ({touched}); a screen "
                        "may add a quick mode to editable code, never change how results "
                        "are judged"
                    )
        if not reasons:
            if on_phase:
                on_phase(f"Running the screen at the baseline commit… ({command})")
            started = datetime.now(UTC)
            outcome = run_evaluation(
                spec=spec,
                engine=prep.resolution.execution_mode,
                command=command,
                worktree=worktree,
                run_artifacts=where,
                runner=runner or SubprocessRunner(),
                secrets=secrets,
                timeout_seconds=spec.execution.timeout_minutes * 60.0,
                fingerprint=EnvironmentFingerprint(
                    platform=platform_module.platform(),
                    execution_mode=prep.resolution.execution_mode,
                    contract_id=prep.contract.contract_id,
                    contract_version=prep.contract.contract_version,
                    commit_sha=baseline.commit_sha,
                ),
                name_slug=f"sc-{check_id}",
                on_phase=on_phase,
            )
            screen_seconds = (datetime.now(UTC) - started).total_seconds()
            if outcome.status is not EvaluationStatus.SUCCEEDED or outcome.metrics is None:
                reasons.append(
                    f"the screen did not produce a result ({outcome.status.value}"
                    f"{': ' + outcome.failure_reason if outcome.failure_reason else ''})"
                )
            else:
                reported = outcome.metrics.primary_metric
                if reported.name != metric_name:
                    reasons.append(
                        f"the screen reports {reported.name!r}, not the contract's primary "
                        f"metric {metric_name!r}"
                    )
                else:
                    screen_value = reported.value
                missing = [
                    c.name
                    for c in spec.objective.hard_constraints
                    if c.name != metric_name and c.name not in outcome.metrics.secondary_metrics
                ]
                if missing:
                    notes.append(
                        f"the screen does not report {', '.join(missing)}, so those hard "
                        "constraints are checked only on the full benchmark"
                    )
                if screen_seconds > SCREEN_MAX_SHARE * full_seconds:
                    reasons.append(
                        f"the screen took {screen_seconds / 60:.1f} min, more than "
                        f"{SCREEN_MAX_SHARE:.0%} of a full run's {full_seconds / 60:.1f} min"
                    )
    finally:
        with contextlib.suppress(WorktreeError):
            manager.remove(SCREEN_CHECK_WORKTREE)

    check = ScreenCheck(
        check_id=check_id,
        command=command,
        patch_sha256=sha256_text(patch_text) if patch_text else None,
        ok=not reasons,
        reasons=reasons,
        notes=notes,
        metric_name=metric_name,
        screen_value=screen_value,
        full_value=baseline.metrics.primary_metric.value,
        screen_seconds=screen_seconds,
        full_seconds=full_seconds,
        baseline_id=baseline.baseline_id,
        contract_version=prep.contract.contract_version,
        checked_at=datetime.now(UTC),
        artifacts=str(where),
    )
    (where / "check.json").write_text(check.model_dump_json(indent=2), encoding="utf-8")
    return check


def load_check(repo_root: Path, check_id: str) -> ScreenCheck:
    path = artifacts_dir(repo_root) / "screen_checks" / check_id / "check.json"
    if not path.is_file():
        raise FileNotFoundError(f"No screen check {check_id!r} under {path.parent.parent}.")
    return ScreenCheck.model_validate_json(path.read_text(encoding="utf-8"))


def adopt_screen(repo_root: Path, check: ScreenCheck) -> Path:
    """Write a passed screen into researchforge.yaml. Returns the contract path.

    The patch is kept as `.researchforge/screening.patch` (a protected path, so
    no variant can edit it). The contract still needs approving afterwards.
    """
    from researchforge.contract.validate import validate_contract_file

    if not check.ok:
        raise ValueError("Only a screen that passed its check can be adopted.")
    values: dict[str, str | None] = {"screening_command": check.command}
    if check.patch_sha256:
        source = Path(check.artifacts) / SCREENING_PATCH
        text = source.read_text(encoding="utf-8")
        if sha256_text(text) != check.patch_sha256:
            raise ValueError("The checked screening patch changed after its check.")
        target = researchforge_dir(repo_root) / SCREENING_PATCH
        target.write_text(text, encoding="utf-8")
        values["screening_patch"] = target.relative_to(repo_root).as_posix()
        values["screening_patch_sha256"] = check.patch_sha256
    else:
        values["screening_patch"] = None
        values["screening_patch_sha256"] = None

    path = contract_path(repo_root)
    before = path.read_text(encoding="utf-8")
    path.write_text(set_execution_values(before, values), encoding="utf-8")
    result = validate_contract_file(path, project=None, scan=None)
    if not result.ok:
        path.write_text(before, encoding="utf-8")
        raise ValueError(
            "The adopted screen made the contract invalid: " + "; ".join(result.errors)
        )
    return path


_KEY_LINE = re.compile(r"^(\s+)([A-Za-z_][A-Za-z0-9_]*)\s*:")


def set_execution_values(text: str, values: dict[str, str | None]) -> str:
    """Set (or, for None, remove) keys in the contract's `execution:` block.

    Edits the lines in place so the person's comments and layout survive; a new
    key goes right before `full_command`.
    """
    lines = text.splitlines(keepends=True)
    start = next((i for i, line in enumerate(lines) if line.rstrip() == "execution:"), None)
    if start is None:
        raise ValueError("researchforge.yaml has no execution: section.")
    end = start + 1
    while end < len(lines) and (lines[end].startswith((" ", "\t")) or not lines[end].strip()):
        end += 1
    block = lines[start + 1 : end]
    indent = "  "
    for line in block:
        m = _KEY_LINE.match(line)
        if m:
            indent = m.group(1)
            break

    def render(key: str, value: str) -> str:
        return f"{indent}{key}: {json.dumps(value)}\n"

    remaining = dict(values)
    out: list[str] = []
    for line in block:
        m = _KEY_LINE.match(line)
        key = m.group(2) if m and m.group(1) == indent else None
        if key in remaining:
            value = remaining.pop(key)
            if value is not None:
                out.append(render(key, value))
            continue
        if key == "full_command":
            for new_key in [k for k in values if k in remaining]:
                value = remaining.pop(new_key)
                if value is not None:
                    out.append(render(new_key, value))
        out.append(line)
    for key, value in remaining.items():  # no full_command line: append at the end
        if value is not None:
            out.append(render(key, value))
    return "".join(lines[: start + 1] + out + lines[end:])
