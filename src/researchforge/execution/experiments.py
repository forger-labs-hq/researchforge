"""Experiment funnel execution: screening -> full, one experiment at a time.

Every stage attempt runs in its own detached worktree at the plan's baseline
commit, with the experiment patch applied and re-checked against the path
guard before any command runs (defense in depth — import already rejected
protected-path patches). Failures never abort the run; results persist under
artifacts after the worktree is removed.
"""

from __future__ import annotations

import contextlib
import platform as platform_module
import sqlite3
import time
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from uuid import uuid4

from researchforge.config.paths import (
    contract_path,
    experiment_artifacts_dir,
)
from researchforge.config.settings import ResearchSettings, load_settings
from researchforge.contract.service import check_contract_drift
from researchforge.domain.baseline import BaselineRun, BaselineStatus, EnvironmentFingerprint
from researchforge.domain.contract import ExperimentContract, MetricDirection
from researchforge.domain.environment import DockerProbe, EnvironmentResolution
from researchforge.domain.experiment import (
    BenchmarkStage,
    ConstraintResult,
    Decision,
    DecisionFlag,
    DecisionOutcome,
    ExecutionArtifacts,
    ExecutionRecordStatus,
    Experiment,
    ExperimentExecution,
    ExperimentPlan,
    ExperimentRunGroup,
    ExperimentStatus,
    PlanStatus,
    RunStatus,
    advance,
    execution_status_from_evaluation,
)
from researchforge.domain.project import Project
from researchforge.domain.repo_scan import CompatibilityStatus
from researchforge.execution import venv_exec
from researchforge.execution.baseline import BaselineBlockedError, _redact_logs, baseline_gate
from researchforge.execution.constraints import evaluate_constraints, violated
from researchforge.execution.environment import probe_docker, resolve_environment
from researchforge.execution.evaluation import EvaluationOutcome, EvaluationStatus, run_evaluation
from researchforge.execution.halving import HALVING_MIN
from researchforge.execution.log_signals import LogSignal, hidden_error, infrastructure_failure
from researchforge.execution.metrics import MetricResult
from researchforge.execution.noise import NoiseFloor, Paired, compare, noise_floor
from researchforge.execution.path_guard import check_changed_paths, evaluation_files
from researchforge.execution.runner import CommandRunner, SubprocessRunner
from researchforge.execution.screening import (
    ScreeningPatchError,
    apply_screening_patch,
    approved_screening_patch,
    only_screening_differs,
)
from researchforge.execution.worktrees import WorktreeError, WorktreeManager
from researchforge.experiments.graph import ancestor_order
from researchforge.experiments.measurements import (
    latest_full_execution,
    measured_metrics,
    measured_values,
    same_measurement,
)
from researchforge.storage.baseline_repository import insert_baseline_run
from researchforge.storage.contract_repository import get_active_contract
from researchforge.storage.experiment_repository import (
    get_experiment,
    get_open_run_for_plan,
    get_plan,
    get_run,
    insert_execution,
    insert_run,
    list_executions,
    list_experiments,
    list_plans,
    list_runs,
    next_run_id,
    patch_ancestry,
    update_execution,
    update_experiment,
    update_plan_status,
    update_run,
)
from researchforge.storage.project_repository import get_project
from researchforge.storage.scan_repository import get_latest_scan

PhaseFn = Callable[[str], None]
"""Where a stage announces what it is doing, for a caller that shows progress."""


def _phase(sink: PhaseFn | None, message: str) -> None:
    if sink is not None:
        sink(message)


def _prefixed(sink: PhaseFn | None, label: str) -> PhaseFn | None:
    """The same sink, with every message announcing which experiment it is."""
    if sink is None:
        return None
    return lambda message: sink(f"{label} · {message}")


class ExperimentBlockedError(Exception):
    """The run cannot proceed; message is user-facing."""

    def __init__(self, reason: str, resolution: EnvironmentResolution | None = None) -> None:
        self.reason = reason
        self.resolution = resolution
        super().__init__(reason)


@dataclass
class RunPreparation:
    project: Project
    contract: ExperimentContract
    plan: ExperimentPlan
    baseline: BaselineRun
    repo_root: Path
    resolution: EnvironmentResolution
    settings: ResearchSettings


@dataclass
class RunSummary:
    run_id: str
    counts: dict[str, int]
    promising: list[str]
    next_action: str


def prepare_run(
    conn: sqlite3.Connection,
    plan_id: str,
    docker: DockerProbe | None = None,
    *,
    allow_completed: bool = False,
) -> RunPreparation:
    """All gates, in order, each with an exact explanation."""
    project = get_project(conn)
    if project is None:
        raise ExperimentBlockedError("No project found. Run `researchforge project create`.")
    contract = get_active_contract(conn)
    if contract is None:
        raise ExperimentBlockedError("No approved contract. Run `researchforge contract approve`.")
    repo_root = Path(project.repository.path) if project.repository.path else Path.cwd()
    if check_contract_drift(conn, contract_path(repo_root)):
        raise ExperimentBlockedError(
            "researchforge.yaml changed since approval — re-approve before running experiments."
        )
    try:
        baseline = baseline_gate(conn)
    except BaselineBlockedError as exc:
        raise ExperimentBlockedError(str(exc)) from None

    plan = get_plan(conn, plan_id)
    if plan is None:
        raise ExperimentBlockedError(
            f"Unknown plan: {plan_id}. See `researchforge experiment list`."
        )
    if plan.status is PlanStatus.PLANNED:
        raise ExperimentBlockedError(
            f"{plan_id} is not approved — run `researchforge experiment approve {plan_id}`."
        )
    blocked_states = (
        (PlanStatus.CANCELLED,) if allow_completed else (PlanStatus.COMPLETED, PlanStatus.CANCELLED)
    )
    if plan.status in blocked_states:
        raise ExperimentBlockedError(f"{plan_id} is {plan.status.value} — plan a new batch.")
    if plan.contract_version != contract.contract_version and not _screen_change_only(
        conn, plan.contract_version, contract
    ):
        raise ExperimentBlockedError(
            f"{plan_id} was planned against contract v{plan.contract_version} but "
            f"v{contract.contract_version} is active — re-plan and re-import (stale plan)."
        )
    try:
        approved_screening_patch(contract.spec, repo_root)
    except ScreeningPatchError as exc:
        raise ExperimentBlockedError(str(exc)) from None
    unlocked = contract.spec.permissions.unlocked_paths
    if unlocked and baseline.fingerprint.contract_version != contract.contract_version:
        # Guarded evals (4.2): an approved validation change takes effect only against a
        # baseline measured the new way, so the old score never stands in for it.
        raise ExperimentBlockedError(
            f"The contract unlocks evaluation files ({', '.join(unlocked)}) and changed "
            f"since the baseline was measured (v{baseline.fingerprint.contract_version} → "
            f"v{contract.contract_version}): re-run the baseline first "
            "(`researchforge baseline run`), then re-plan."
        )
    if plan.baseline_id != baseline.baseline_id:
        raise ExperimentBlockedError(
            f"{plan_id} was planned against baseline {plan.baseline_id[:12]} but the "
            "latest successful baseline differs — re-plan and re-import (stale plan)."
        )

    scan = get_latest_scan(conn)
    if scan is None:
        raise ExperimentBlockedError("No repository scan. Run `researchforge repo scan`.")
    resolution = resolve_environment(contract.spec, scan, docker or probe_docker())
    if resolution.status is not CompatibilityStatus.READY:
        raise ExperimentBlockedError("The repository is not ready for execution.", resolution)
    if resolution.execution_mode is not baseline.fingerprint.execution_mode:
        raise ExperimentBlockedError(
            f"Environment mode changed: the baseline ran in "
            f"{baseline.fingerprint.execution_mode.value} but "
            f"{resolution.execution_mode.value} would be used now — results would not "
            "be comparable. Re-run `researchforge baseline run` or restore the "
            "original environment."
        )

    return RunPreparation(
        project=project,
        contract=contract,
        plan=plan,
        baseline=baseline,
        repo_root=repo_root,
        resolution=resolution,
        settings=load_settings(),
    )


def _screen_change_only(
    conn: sqlite3.Connection, planned_version: int, active: ExperimentContract
) -> bool:
    """A plan survives a new contract version that only changed the screen."""
    from researchforge.storage.contract_repository import list_contracts

    planned = next((c for c in list_contracts(conn) if c.contract_version == planned_version), None)
    return planned is not None and only_screening_differs(planned.spec, active.spec)


def _run_screening_baseline(
    conn: sqlite3.Connection, prep: RunPreparation, run_id: str, runner: CommandRunner
) -> BaselineRun:
    """Execute the screening command at the baseline commit (spec §4.3:
    screening metrics are only comparable to a screening-stage baseline)."""
    spec = prep.contract.spec
    assert spec.execution.screening_command is not None
    manager = WorktreeManager(prep.repo_root)
    worktree = manager.create(
        f"{run_id}-screening-baseline", prep.plan.baseline_commit, recreate=True
    )
    baseline_id = uuid4().hex
    run_artifacts = experiment_artifacts_dir(prep.repo_root) / run_id / "screening-baseline"
    run_artifacts.mkdir(parents=True, exist_ok=True)
    secrets = venv_exec.forwarded_values(spec.secrets.forward_environment_variables)
    started_at = datetime.now(UTC)

    fingerprint = EnvironmentFingerprint(
        platform=platform_module.platform(),
        execution_mode=prep.resolution.execution_mode,
        contract_id=prep.contract.contract_id,
        contract_version=prep.contract.contract_version,
        commit_sha=prep.plan.baseline_commit,
    )
    patch = approved_screening_patch(spec, prep.repo_root)
    not_applied = apply_screening_patch(manager, worktree, patch) if patch else None
    outcome = (
        EvaluationOutcome(
            status=EvaluationStatus.FAILED_SETUP,
            failure_reason=f"the screening patch does not apply to the baseline: {not_applied}",
            fingerprint=fingerprint,
        )
        if not_applied is not None
        else run_evaluation(
            spec=spec,
            engine=prep.resolution.execution_mode,
            command=spec.execution.screening_command,
            worktree=worktree,
            run_artifacts=run_artifacts,
            runner=runner,
            secrets=secrets,
            timeout_seconds=spec.execution.timeout_minutes * 60.0,
            fingerprint=fingerprint,
            name_slug=f"sb-{baseline_id[:12]}",
        )
    )
    _redact_logs(sorted(run_artifacts.glob("*.log")), secrets)
    manager.remove(f"{run_id}-screening-baseline")

    completed_at = datetime.now(UTC)
    status_map = {
        "succeeded": BaselineStatus.SUCCEEDED,
        "failed_setup": BaselineStatus.FAILED_SETUP,
        "failed_tests": BaselineStatus.FAILED_EXECUTION,
        "failed_execution": BaselineStatus.FAILED_EXECUTION,
        "failed_timeout": BaselineStatus.FAILED_TIMEOUT,
        "failed_invalid_result": BaselineStatus.FAILED_INVALID_RESULT,
    }
    run = BaselineRun(
        baseline_id=baseline_id,
        contract_id=prep.contract.contract_id,
        contract_version=prep.contract.contract_version,
        commit_sha=prep.plan.baseline_commit,
        execution_mode=prep.resolution.execution_mode,
        command=spec.execution.screening_command,
        command_kind="screening",
        status=status_map[outcome.status.value],
        failure_reason=outcome.failure_reason,
        metrics=outcome.metrics,
        warnings=outcome.warnings,
        fingerprint=outcome.fingerprint,
        stdout_path=str(run_artifacts / "stdout.log"),
        stderr_path=str(run_artifacts / "stderr.log"),
        results_path=outcome.results_path,
        started_at=started_at,
        completed_at=completed_at,
        duration_seconds=(completed_at - started_at).total_seconds(),
    )
    (run_artifacts / "baseline_run.json").write_text(run.model_dump_json(indent=2), "utf-8")
    insert_baseline_run(conn, prep.project.id, run)
    return run


def start_run(
    conn: sqlite3.Connection,
    plan_id: str,
    *,
    runner: CommandRunner | None = None,
    docker: DockerProbe | None = None,
) -> tuple[RunPreparation, ExperimentRunGroup]:
    """Create a run group and its screening baseline (if configured)."""
    prep = prepare_run(conn, plan_id, docker)
    open_run = get_open_run_for_plan(conn, plan_id)
    if open_run is not None:
        raise ExperimentBlockedError(
            f"{open_run.run_id} is already in progress for {plan_id} — use "
            f"`researchforge experiment resume {open_run.run_id}`."
        )

    active_runner: CommandRunner = runner or SubprocessRunner()
    run = ExperimentRunGroup(
        run_id=next_run_id(conn),
        plan_id=plan_id,
        execution_mode=prep.resolution.execution_mode,
        started_at=datetime.now(UTC),
    )
    insert_run(conn, prep.project.id, run)
    update_plan_status(conn, plan_id, PlanStatus.RUNNING)

    if prep.contract.spec.execution.screening_command is not None:
        screening_baseline = _run_screening_baseline(conn, prep, run.run_id, active_runner)
        run = run.model_copy(update={"screening_baseline_id": screening_baseline.baseline_id})
        if screening_baseline.status is not BaselineStatus.SUCCEEDED:
            run = run.model_copy(
                update={
                    "status": RunStatus.COMPLETED,
                    "completed_at": datetime.now(UTC),
                    "warnings": [
                        f"{SCREENING_BASELINE_FAILED} "
                        f"({screening_baseline.status.value}: "
                        f"{screening_baseline.failure_reason}) — screening comparisons "
                        "would be meaningless, so no experiments were run."
                    ],
                }
            )
            # Nothing ran, so the plan is still waiting to run, not running. On a
            # dead remote machine this left plans "running" and their experiments
            # "approved" for good (Spooky attempt 3: 45 plans), with nothing to say
            # they could simply be run again once the machine was back.
            update_plan_status(conn, plan_id, PlanStatus.APPROVED)
        update_run(conn, run)
    return prep, run


SCREENING_BASELINE_FAILED = "Screening baseline failed"


def screening_failure(run: ExperimentRunGroup) -> str | None:
    """Why this run never ran an experiment because its unchanged code failed, or None.

    The screening baseline runs the plan's starting commit, unchanged, before any
    variant. When that fails, the failure belongs to the machine or its environment
    (a dead remote VM, a broken install), not to any idea in the plan.
    """
    if run.status is not RunStatus.COMPLETED:
        return None
    for warning in run.warnings:
        if warning.startswith(SCREENING_BASELINE_FAILED):
            return warning
    return None


def retire_stranded_plan(conn: sqlite3.Connection, plan_id: str, reason: str) -> None:
    """Drop a plan that never ran and can no longer run (planned against an older
    baseline or contract, say), so it cannot hold up the loop.

    Its experiments end cancelled as the machine's doing, not the idea's, so the
    idea can be planned again against what is current.
    """
    for experiment in list_experiments(conn, plan_id):
        if experiment.status is ExperimentStatus.APPROVED:
            update_experiment(
                conn,
                experiment.model_copy(
                    update={
                        "status": advance(experiment.status, ExperimentStatus.CANCELLED),
                        "decision": Decision(
                            outcome=DecisionOutcome.REJECT,
                            reason=(
                                "never ran: the unchanged code failed on the machine, and "
                                f"by the time it could run again the plan was blocked ({reason})"
                            ),
                            flag=DecisionFlag.INFRASTRUCTURE,
                        ),
                    }
                ),
            )
    update_plan_status(conn, plan_id, PlanStatus.CANCELLED)


def stranded_plans(conn: sqlite3.Connection) -> list[str]:
    """Approved plans that were started but never ran an experiment, oldest first.

    That is what a failed screening baseline leaves behind: every experiment still
    approved, and no run in progress. Planning them cost an AI call already, so they
    are run again before anything new is planned.
    """
    runs = list_runs(conn)
    started = {run.plan_id for run in runs if screening_failure(run) is not None}
    open_runs = {run.plan_id for run in runs if run.status is RunStatus.IN_PROGRESS}
    stranded: list[str] = []
    for plan in list_plans(conn):
        if plan.plan_id not in started or plan.plan_id in open_runs:
            continue
        if plan.status not in (PlanStatus.APPROVED, PlanStatus.RUNNING):
            continue
        experiments = list_experiments(conn, plan.plan_id)
        if experiments and all(e.status is ExperimentStatus.APPROVED for e in experiments):
            stranded.append(plan.plan_id)
    return stranded


def _screening_decision(
    metrics: MetricResult | None,
    constraint_results: list[ConstraintResult],
    screening_baseline: BaselineRun | None,
    direction: MetricDirection,
    settings: ResearchSettings,
    results_path: str | None = None,
) -> Decision:
    """Shortlist rule: valid metrics, no violated evaluated constraint, and
    primary not clearly worse than the screening baseline.

    "Clearly worse" is the measured noise when there is one (3.1-A): more than two
    paired standard errors when both screens kept their per-row scores, else more
    than two of the screening baseline's own floor. Only without either does the
    fixed ``screening_reject_margin_pct`` apply, and the reason says which it was.
    """
    assert metrics is not None  # caller checks evaluation succeeded
    bad = violated(constraint_results)
    if bad:
        names = ", ".join(f"{v.name} ({v.detail})" for v in bad)
        return Decision(
            outcome=DecisionOutcome.REJECT, reason=f"hard constraint violated at screening: {names}"
        )
    if (
        settings.metric_gate
        and screening_baseline is not None
        and screening_baseline.metrics is not None
    ):
        base_value = screening_baseline.metrics.primary_metric.value
        candidate = metrics.primary_metric.value
        worse_by = (
            candidate - base_value
            if direction is MetricDirection.MINIMIZE
            else (base_value - candidate)
        )
        vs_base = compare(results_path, screening_baseline.results_path, "screening baseline")
        floor = None if vs_base is not None else _noise_floor(screening_baseline)
        noise = (
            (vs_base.margin, vs_base.source)
            if vs_base is not None
            else (floor.margin, f"floor {floor.sd:.4g} from {floor.source}")
            if floor is not None
            else None
        )
        if noise is not None:
            if worse_by > noise[0]:
                return Decision(
                    outcome=DecisionOutcome.REJECT,
                    reason=(
                        f"screening primary metric {candidate} is worse than the screening "
                        f"baseline {base_value} by {worse_by:.4g}, more than two standard "
                        f"errors ({noise[0]:.4g}; {noise[1]})"
                    ),
                )
            return Decision(
                outcome=DecisionOutcome.KEEP,
                reason=f"passed screening (within {noise[0]:.4g} of the screening baseline; "
                f"{noise[1]})",
            )
        margin = settings.screening_reject_margin_pct / 100.0
        if base_value != 0:
            if direction is MetricDirection.MAXIMIZE:
                worse = (base_value - candidate) / abs(base_value)
            else:
                worse = (candidate - base_value) / abs(base_value)
            if worse > margin:
                return Decision(
                    outcome=DecisionOutcome.REJECT,
                    reason=(
                        f"screening primary metric {candidate} is {worse * 100.0:.1f}% worse "
                        f"than the screening baseline {base_value} "
                        f"(> {settings.screening_reject_margin_pct}% margin; no measured "
                        "screening noise)"
                    ),
                )
    return Decision(outcome=DecisionOutcome.KEEP, reason="passed screening")


@dataclass(frozen=True)
class ParentReference:
    """What a child is judged against besides the baseline: the node it was built on.

    For a merge, the best of its parents. A child of the baseline has none.
    """

    experiment_id: str
    value: float
    log_paths: tuple[str, ...]
    metrics: MetricResult | None = None
    results_path: str | None = None  # its full run's result file, for a paired comparison


def parent_reference(
    conn: sqlite3.Connection, experiment: Experiment, direction: MetricDirection
) -> ParentReference | None:
    """The measured parent this experiment must beat, or None for a child of the baseline."""
    if not experiment.parent_experiment_ids:
        return None
    executions = list_executions(conn)
    values = measured_values(executions)
    all_metrics = measured_metrics(executions)
    measured = [p for p in experiment.parent_experiment_ids if p in values]
    if not measured:
        return None
    pick = max if direction is MetricDirection.MAXIMIZE else min
    best = pick(measured, key=lambda p: values[p])
    logs: list[str] = []
    for parent_id in experiment.parent_experiment_ids:
        latest = latest_full_execution(executions, parent_id)
        if latest is not None:
            logs += [latest.artifacts.stdout_path, latest.artifacts.stderr_path]
    best_run = latest_full_execution(executions, best)
    return ParentReference(
        best,
        values[best],
        tuple(logs),
        all_metrics.get(best),
        best_run.artifacts.results_path if best_run is not None else None,
    )


def _unchanged(metrics: MetricResult, value: float, reference: MetricResult | None) -> bool:
    """Same primary value as the reference and, where known, the same secondaries."""
    if reference is None:
        return metrics.primary_metric.value == value
    return same_measurement(metrics, reference)


def _better(candidate: float, reference: float, direction: MetricDirection) -> bool:
    if direction is MetricDirection.MAXIMIZE:
        return candidate > reference
    return candidate < reference


def _noise_floor(baseline: BaselineRun) -> NoiseFloor | None:
    """The baseline's noise floor: its repeats' spread or its row-level standard error."""
    r = baseline.repeats
    return noise_floor(
        r.stdev if r is not None else None,
        len(r.values) if r is not None else 0,
        baseline.results_path,
    )


def _full_decision(
    metrics: MetricResult | None,
    constraint_results: list[ConstraintResult],
    full_baseline: BaselineRun,
    direction: MetricDirection,
    metric_gate: bool = True,
    *,
    parent: ParentReference | None = None,
    hidden: LogSignal | None = None,
    results_path: str | None = None,
) -> tuple[Decision, ExperimentStatus]:
    """Judge a successful full benchmark against the baseline and its parent.

    An experiment is promising only when it beats both: the baseline it is
    ultimately measured against, and the node it was built on. Judging a child
    against the baseline alone called every child of a good parent an
    improvement, including ones that made it worse and ones whose change never
    ran. Those two are told apart and flagged, so the search never builds on a
    result that does not measure its own change.
    """
    assert metrics is not None
    bad = violated(constraint_results)
    if bad:
        names = ", ".join(f"{v.name} ({v.detail})" for v in bad)
        return (
            Decision(outcome=DecisionOutcome.REJECT, reason=f"hard constraint violated: {names}"),
            ExperimentStatus.REJECTED,
        )
    candidate = metrics.primary_metric.value
    if hidden is not None:
        return (
            Decision(
                outcome=DecisionOutcome.REJECT,
                reason=(
                    f"the run exited cleanly but its log shows {hidden.describe()} — what it "
                    f"measured ({candidate}) is not its change"
                ),
                flag=DecisionFlag.HIDDEN_ERROR,
            ),
            ExperimentStatus.REJECTED,
        )
    if parent is not None and _unchanged(metrics, parent.value, parent.metrics):
        return (
            Decision(
                outcome=DecisionOutcome.REJECT,
                reason=(
                    f"no effect: scored exactly what its parent {parent.experiment_id} scored "
                    f"({candidate}), so its change most likely never ran"
                ),
                flag=DecisionFlag.NO_EFFECT,
            ),
            ExperimentStatus.REJECTED,
        )
    assert full_baseline.metrics is not None
    base_value = full_baseline.metrics.primary_metric.value
    if parent is None and _unchanged(metrics, base_value, full_baseline.metrics):
        return (
            Decision(
                outcome=DecisionOutcome.REJECT,
                reason=(
                    f"no effect: scored exactly the baseline ({candidate}), so its change "
                    "most likely never ran"
                ),
                flag=DecisionFlag.NO_EFFECT,
            ),
            ExperimentStatus.REJECTED,
        )
    improved = _better(candidate, base_value, direction)
    # Same rows, row by row, when both runs kept their per-row scores (3.1-A): far
    # tighter than the unpaired floor, which called every Spooky step noise.
    vs_base = compare(results_path, full_baseline.results_path, "baseline")
    floor = _noise_floor(full_baseline)
    if improved and vs_base is not None and vs_base.within():
        reason = (
            f"within noise: beat the baseline by {abs(candidate - base_value):.4g} "
            f"({base_value} -> {candidate}), not more than two paired standard errors "
            f"({vs_base.margin:.4g}; {vs_base.source})"
        )
    elif (
        improved
        and vs_base is None
        and floor is not None
        and (abs(candidate - base_value) <= floor.margin)
    ):
        reason = (
            f"within noise: beat the baseline by {abs(candidate - base_value):.4g} "
            f"({base_value} -> {candidate}), not more than two noise floors "
            f"({floor.margin:.4g}; floor {floor.sd:.4g} from {floor.source})"
        )
    else:
        reason = ""
    if reason:
        outcome = DecisionOutcome.INVESTIGATE if not metric_gate else DecisionOutcome.REJECT
        if not metric_gate:
            reason += "; metric gate off — kept for validation against the real score"
        return (
            Decision(outcome=outcome, reason=reason, flag=DecisionFlag.WITHIN_NOISE),
            ExperimentStatus.REJECTED,
        )
    if improved and parent is not None and not _better(candidate, parent.value, direction):
        reason = (
            f"beat the baseline ({base_value} -> {candidate}) but not its parent "
            f"{parent.experiment_id} ({parent.value})"
        )
        if not metric_gate:
            return (
                Decision(
                    outcome=DecisionOutcome.INVESTIGATE,
                    reason=(
                        f"{reason}; metric gate off — kept for validation against the real score"
                    ),
                    flag=DecisionFlag.WORSE_THAN_PARENT,
                ),
                ExperimentStatus.REJECTED,
            )
        return (
            Decision(
                outcome=DecisionOutcome.REJECT, reason=reason, flag=DecisionFlag.WORSE_THAN_PARENT
            ),
            ExperimentStatus.REJECTED,
        )
    vs_parent: Paired | None = (
        compare(results_path, parent.results_path, parent.experiment_id)
        if improved and parent is not None
        else None
    )
    if parent is not None and vs_parent is not None and vs_parent.within():
        reason = (
            f"within noise of its parent {parent.experiment_id}: moved it by "
            f"{abs(candidate - parent.value):.4g} ({parent.value} -> {candidate}), not more "
            f"than two paired standard errors ({vs_parent.margin:.4g}; {vs_parent.source})"
        )
        outcome = DecisionOutcome.INVESTIGATE if not metric_gate else DecisionOutcome.REJECT
        if not metric_gate:
            reason += "; metric gate off — kept for validation against the real score"
        return (
            Decision(outcome=outcome, reason=reason, flag=DecisionFlag.WITHIN_NOISE),
            ExperimentStatus.REJECTED,
        )
    if improved:
        versus = (
            f"; and its parent {parent.experiment_id} ({parent.value})"
            if parent is not None
            else ""
        )
        if vs_parent is not None:
            versus += f", by more than two paired standard errors ({vs_parent.margin:.4g})"
        return (
            Decision(
                outcome=DecisionOutcome.KEEP,
                reason=(
                    f"primary metric improved vs baseline ({base_value} -> {candidate}){versus}; "
                    "one controlled run — not yet validated"
                ),
            ),
            ExperimentStatus.PROMISING,
        )
    if not metric_gate:
        # Recorded, not judged: it stays in the graph (rejected nodes remain
        # branchable) and is flagged for validation against the real score.
        return (
            Decision(
                outcome=DecisionOutcome.INVESTIGATE,
                reason=(
                    f"primary metric did not improve locally ({base_value} -> {candidate}); "
                    "metric gate off — kept for validation against the real score"
                ),
            ),
            ExperimentStatus.REJECTED,
        )
    return (
        Decision(
            outcome=DecisionOutcome.REJECT,
            reason=f"primary metric did not improve vs baseline ({base_value} -> {candidate})",
        ),
        ExperimentStatus.REJECTED,
    )


def execute_stage(
    conn: sqlite3.Connection,
    prep: RunPreparation,
    run: ExperimentRunGroup,
    experiment: Experiment,
    stage: BenchmarkStage,
    attempt: int,
    runner: CommandRunner,
    *,
    extra_env: dict[str, str] | None = None,
    on_phase: PhaseFn | None = None,
) -> ExperimentExecution:
    """Run one stage attempt in a fresh worktree; persists the execution row
    (inserted as `running` first so interruptions are detectable)."""
    spec = prep.contract.spec
    command = (
        spec.execution.screening_command
        if stage is BenchmarkStage.SCREENING
        else spec.execution.full_command
    )
    assert command is not None
    worktree_name = f"{run.run_id}-{experiment.experiment_id}-{stage.value}-a{attempt}"
    run_artifacts = (
        experiment_artifacts_dir(prep.repo_root)
        / run.run_id
        / experiment.experiment_id
        / f"{stage.value}-a{attempt}"
    )
    run_artifacts.mkdir(parents=True, exist_ok=True)
    diff_path = run_artifacts / "diff.patch"
    diff_path.write_text(experiment.patch_text, encoding="utf-8")

    execution = ExperimentExecution(
        execution_id=uuid4().hex,
        experiment_id=experiment.experiment_id,
        run_id=run.run_id,
        hypothesis_id=experiment.hypothesis_id,
        baseline_commit=prep.plan.baseline_commit,
        parent_experiment_ids=list(experiment.parent_experiment_ids),
        execution_mode=prep.resolution.execution_mode,
        benchmark_stage=stage,
        attempt=attempt,
        change_summary=experiment.change_summary,
        changed_files=experiment.changed_files,
        commands=[],
        started_at=datetime.now(UTC),
        status=ExecutionRecordStatus.RUNNING,
        artifacts=ExecutionArtifacts(
            diff_path=str(diff_path),
            stdout_path=str(run_artifacts / "stdout.log"),
            stderr_path=str(run_artifacts / "stderr.log"),
        ),
        fingerprint=EnvironmentFingerprint(
            platform=platform_module.platform(),
            execution_mode=prep.resolution.execution_mode,
            contract_id=prep.contract.contract_id,
            contract_version=prep.contract.contract_version,
            commit_sha=prep.plan.baseline_commit,
        ),
    )
    insert_execution(conn, prep.project.id, execution)

    # Ancestor patches in dependency order, applied before the experiment's own
    # patch so it runs on the state it was written against. A merge has several
    # parents, so the order comes from a topological walk rather than a linear
    # one, and each ancestor contributes at most once however many paths reach
    # it. Import already proved this composes and the lineage is acyclic. A
    # re-authored merge contributes no chain at all: its own patch is already
    # the combined state.
    ancestor_patches: list[Path] = []
    for depth, ancestor_id in enumerate(
        ancestor_order(experiment.experiment_id, patch_ancestry(conn))
    ):
        ancestor_experiment = get_experiment(conn, ancestor_id)
        assert ancestor_experiment is not None  # import validated the lineage
        if not ancestor_experiment.patch_text:
            continue
        chain_path = run_artifacts / f"chain-{depth}.patch"
        chain_path.write_text(ancestor_experiment.patch_text, encoding="utf-8")
        ancestor_patches.append(chain_path)

    manager = WorktreeManager(prep.repo_root)
    secrets = venv_exec.forwarded_values(spec.secrets.forward_environment_variables)
    try:
        _phase(on_phase, "Checking out an isolated worktree at the baseline commit…")
        worktree = manager.create(worktree_name, prep.plan.baseline_commit, recreate=True)
        # An env-override variant and a pure merge both have an empty patch_text:
        # the first changes no files at all, the second is exactly its ancestors.
        has_own_patch = bool(experiment.patch_text)
        try:
            if has_own_patch or ancestor_patches:
                _phase(on_phase, "Applying the experiment's patch…")
            for depth, chain_path in enumerate(ancestor_patches):
                try:
                    manager.apply_patch(worktree, chain_path)
                except WorktreeError as exc:
                    raise WorktreeError(
                        f"ancestor patch #{depth + 1} ({chain_path.name}) failed: {exc}"
                    ) from exc
            if has_own_patch:
                manager.apply_patch(worktree, diff_path)
        except WorktreeError as exc:
            execution = execution.model_copy(
                update={
                    "status": ExecutionRecordStatus.FAILED_SETUP,
                    "failure_reason": f"patch failed to apply: {exc}",
                    "completed_at": datetime.now(UTC),
                }
            )
            update_execution(conn, execution)
            return execution

        # Defense in depth: re-check what actually landed in the worktree, and
        # refuse symlinks. Ancestor patches count — a merge's whole change is
        # its ancestors', so it must be guarded like any other file change.
        if has_own_patch or ancestor_patches:
            changed_now = manager.changed_paths(worktree)
            guard = check_changed_paths(changed_now, spec.permissions, evaluation_files(spec))
            symlinks = [path for path in changed_now if (worktree / path).is_symlink()]
            if not guard.allowed or symlinks:
                details = ", ".join(
                    [f"{v.path} ({v.rule.value})" for v in guard.violations]
                    + [f"{s} (symlink)" for s in symlinks]
                )
                execution = execution.model_copy(
                    update={
                        "status": ExecutionRecordStatus.REJECTED_PATHS,
                        "failure_reason": f"applied patch touches disallowed paths: {details}",
                        "completed_at": datetime.now(UTC),
                    }
                )
                update_execution(conn, execution)
                return execution

        # A screen runs with the approved screening patch on top: the quick mode
        # the screening command needs. Full runs never get it.
        screening_patch = (
            approved_screening_patch(spec, prep.repo_root)
            if stage is BenchmarkStage.SCREENING
            else None
        )
        if screening_patch is not None:
            not_applied = apply_screening_patch(
                manager, worktree, screening_patch, prep.plan.baseline_commit
            )
            if not_applied is not None:
                execution = execution.model_copy(
                    update={
                        "status": ExecutionRecordStatus.SCREEN_NOT_APPLICABLE,
                        "failure_reason": (
                            "the screening patch does not apply on top of this change, so it "
                            f"skips the screen and runs the full benchmark: {not_applied}"
                        ),
                        "completed_at": datetime.now(UTC),
                    }
                )
                update_execution(conn, execution)
                return execution

        # Merge experiment-level env overrides (env_overrides > extra_env > secrets).
        combined_env: dict[str, str] | None = {
            **(extra_env or {}),
            **experiment.env_overrides,
        } or None

        outcome = run_evaluation(
            spec=spec,
            engine=prep.resolution.execution_mode,
            command=command,
            worktree=worktree,
            run_artifacts=run_artifacts,
            runner=runner,
            secrets=secrets,
            timeout_seconds=spec.execution.timeout_minutes * 60.0,
            fingerprint=execution.fingerprint,
            name_slug=f"{experiment.experiment_id}-{stage.value}-a{attempt}",
            test_command=spec.execution.test_command,
            extra_env=combined_env,
            on_phase=on_phase,
        )
        constraint_results = (
            evaluate_constraints(outcome.metrics, spec.objective.hard_constraints, stage=stage)
            if outcome.ok
            else []
        )
        _redact_logs(sorted(run_artifacts.glob("*.log")), secrets)
        completed_at = datetime.now(UTC)
        execution = execution.model_copy(
            update={
                "status": execution_status_from_evaluation(outcome.status),
                "failure_reason": outcome.failure_reason,
                "metrics": outcome.metrics,
                "constraints": constraint_results,
                "commands": outcome.commands,
                "warnings": outcome.warnings,
                "fingerprint": outcome.fingerprint,
                "completed_at": completed_at,
                "duration_seconds": (completed_at - execution.started_at).total_seconds(),
                "artifacts": execution.artifacts.model_copy(
                    update={"results_path": outcome.results_path}
                ),
            }
        )
        update_execution(conn, execution)
        return execution
    finally:
        with contextlib.suppress(WorktreeError):
            manager.remove(worktree_name)
        (run_artifacts / "manifest.json").write_text(
            execution.model_dump_json(indent=2), encoding="utf-8"
        )


def _set_experiment(
    conn: sqlite3.Connection,
    experiment: Experiment,
    status: ExperimentStatus,
    decision: Decision | None = None,
) -> Experiment:
    updated = experiment.model_copy(
        update={
            "status": advance(experiment.status, status),
            "decision": decision if decision is not None else experiment.decision,
        }
    )
    update_experiment(conn, updated)
    return updated


INFRA_RETRY_PAUSE_SECONDS = 30.0
"""How long to wait before retrying a stage the machine broke (memory, GPU, network)."""


def _stage_with_retry(
    conn: sqlite3.Connection,
    prep: RunPreparation,
    run: ExperimentRunGroup,
    experiment: Experiment,
    stage: BenchmarkStage,
    attempt: int,
    runner: CommandRunner,
    on_phase: PhaseFn | None,
) -> tuple[ExperimentExecution, LogSignal | None]:
    """Run one stage; when the machine broke it, wait and run it once more as it is.

    Returns the last execution and, if it still failed for a machine reason, what
    the logs showed. A crash in a few seconds from memory another process held
    is not evidence against the idea: on the Spooky benchmark two of them parked
    the winning hypothesis for most of the night.
    """
    execution = execute_stage(
        conn, prep, run, experiment, stage, attempt, runner, on_phase=on_phase
    )
    signal = _machine_failure(execution)
    if signal is None:
        return execution, None
    _phase(
        on_phase,
        f"{signal.describe()[:120]} — retrying once in {INFRA_RETRY_PAUSE_SECONDS:.0f} s…",
    )
    time.sleep(INFRA_RETRY_PAUSE_SECONDS)
    execution = execute_stage(
        conn, prep, run, experiment, stage, attempt + 1, runner, on_phase=on_phase
    )
    return execution, _machine_failure(execution)


def _machine_failure(execution: ExperimentExecution) -> LogSignal | None:
    if execution.status not in (
        ExecutionRecordStatus.FAILED_EXECUTION,
        ExecutionRecordStatus.FAILED_SETUP,
    ):
        return None
    if (execution.failure_reason or "").startswith("patch failed to apply"):
        return None  # the change itself, not the machine
    return infrastructure_failure(
        [execution.artifacts.stdout_path, execution.artifacts.stderr_path],
        execution.failure_reason,
    )


def _infrastructure_decision(execution: ExperimentExecution, signal: LogSignal) -> Decision:
    return Decision(
        outcome=DecisionOutcome.REJECT,
        reason=(
            f"infrastructure failure — {signal.describe()} (retried once; not counted against "
            f"the hypothesis). {execution.failure_reason or ''}"
        ).strip(),
        flag=DecisionFlag.INFRASTRUCTURE,
    )


def _screen_and_halve(
    conn: sqlite3.Connection,
    prep: RunPreparation,
    run: ExperimentRunGroup,
    experiments: list[Experiment],
    screening_baseline: BaselineRun | None,
    runner: CommandRunner,
    on_phase: PhaseFn | None,
    on_result: PhaseFn | None,
) -> list[Experiment]:
    """Screen every variant, then keep only the best few for full runs (3.1-B).

    Variants the screen rejects, or that fail it, end here as before. Of those that
    passed, the ones halving drops are rejected with their rank. Returns the ones that
    go on, still ``running``, in their original order.
    """
    from researchforge.execution.halving import Screened, halving_keep

    passed: list[Experiment] = []
    for position, experiment in enumerate(experiments, start=1):
        counted = f"{experiment.experiment_id} (screen {position}/{len(experiments)})"
        _phase(on_phase, f"{counted} {experiment.title}")
        result = _run_one_experiment(
            conn,
            prep,
            run,
            experiment,
            screening_baseline,
            runner,
            on_phase=_prefixed(on_phase, counted),
            stop_after_screen=True,
        )
        if result.status is ExperimentStatus.RUNNING:
            passed.append(result)
        else:
            _phase(on_result, _verdict(conn, result, prep))
    screens: dict[str, ExperimentExecution] = {}
    for execution in list_executions(conn):
        if (
            execution.run_id == run.run_id
            and execution.benchmark_stage is BenchmarkStage.SCREENING
            and execution.status is ExecutionRecordStatus.SUCCEEDED
            and execution.metrics is not None
        ):
            screens[execution.experiment_id] = execution  # the latest attempt stands
    candidates = [
        Screened(
            e.experiment_id,
            screens[e.experiment_id].metrics.primary_metric.value  # type: ignore[union-attr]
            if e.experiment_id in screens
            else None,
            screens[e.experiment_id].artifacts.results_path if e.experiment_id in screens else None,
        )
        for e in passed
    ]
    goes_on, dropped = halving_keep(
        candidates,
        prep.contract.spec.objective.primary_metric.direction,
        prep.settings.screening_keep_fraction,
    )
    kept: list[Experiment] = []
    for experiment in passed:
        if experiment.experiment_id in dropped:
            result = _set_experiment(
                conn,
                experiment,
                ExperimentStatus.REJECTED,
                Decision(outcome=DecisionOutcome.REJECT, reason=dropped[experiment.experiment_id]),
            )
            _phase(on_result, _verdict(conn, result, prep))
        elif experiment.experiment_id in goes_on:
            kept.append(experiment)
    return kept


def _run_one_experiment(
    conn: sqlite3.Connection,
    prep: RunPreparation,
    run: ExperimentRunGroup,
    experiment: Experiment,
    screening_baseline: BaselineRun | None,
    runner: CommandRunner,
    *,
    attempt: int = 1,
    on_phase: PhaseFn | None = None,
    stop_after_screen: bool = False,
    screened_already: bool = False,
) -> Experiment:
    """Screening (if configured) then full benchmark for one experiment.

    Successive halving (3.1-B) splits the two: ``stop_after_screen`` leaves a variant
    that passed its screen ``running`` for ranking, and ``screened_already`` takes a
    promoted one straight to its full benchmark.
    """
    spec = prep.contract.spec
    direction = spec.objective.primary_metric.direction
    if not screened_already:
        experiment = _set_experiment(conn, experiment, ExperimentStatus.PREPARING)

    def staged(stage: str) -> PhaseFn | None:
        if on_phase is None:
            return None
        return lambda message: on_phase(f"{stage}: {message}")

    screened = spec.execution.screening_command is not None and not screened_already
    if screened:
        experiment = _set_experiment(conn, experiment, ExperimentStatus.RUNNING)
        screening, machine = _stage_with_retry(
            conn,
            prep,
            run,
            experiment,
            BenchmarkStage.SCREENING,
            attempt,
            runner,
            staged("screening"),
        )
        screened = screening.status is not ExecutionRecordStatus.SCREEN_NOT_APPLICABLE
    if screened:
        if machine is not None:
            return _set_experiment(
                conn,
                experiment,
                ExperimentStatus.FAILED_EXECUTION,
                _infrastructure_decision(screening, machine),
            )
        if screening.status is ExecutionRecordStatus.REJECTED_PATHS:
            return _set_experiment(
                conn,
                experiment,
                ExperimentStatus.REJECTED,
                Decision(outcome=DecisionOutcome.REJECT, reason=screening.failure_reason or ""),
            )
        if screening.status is ExecutionRecordStatus.FAILED_SETUP:
            return _set_experiment(
                conn,
                experiment,
                ExperimentStatus.FAILED_SETUP,
                Decision(outcome=DecisionOutcome.REJECT, reason=screening.failure_reason or ""),
            )
        if screening.status is ExecutionRecordStatus.FAILED_TESTS:
            return _set_experiment(
                conn,
                experiment,
                ExperimentStatus.REJECTED,
                Decision(
                    outcome=DecisionOutcome.REJECT,
                    reason=f"failed required tests: {screening.failure_reason}",
                ),
            )
        if screening.status is ExecutionRecordStatus.FAILED_INVALID_RESULT:
            return _set_experiment(
                conn,
                experiment,
                ExperimentStatus.REJECTED,
                Decision(
                    outcome=DecisionOutcome.REJECT,
                    reason=f"invalid metrics: {screening.failure_reason}",
                ),
            )
        if screening.status is not ExecutionRecordStatus.SUCCEEDED:
            return _set_experiment(
                conn,
                experiment,
                ExperimentStatus.FAILED_EXECUTION,
                Decision(outcome=DecisionOutcome.REJECT, reason=screening.failure_reason or ""),
            )
        decision = _screening_decision(
            screening.metrics,
            screening.constraints,
            screening_baseline,
            direction,
            prep.settings,
            screening.artifacts.results_path,
        )
        screening = screening.model_copy(update={"decision": decision})
        update_execution(conn, screening)
        if decision.outcome is DecisionOutcome.REJECT:
            return _set_experiment(conn, experiment, ExperimentStatus.REJECTED, decision)
    elif experiment.status is not ExperimentStatus.RUNNING:  # no screen, or it didn't apply
        experiment = _set_experiment(conn, experiment, ExperimentStatus.RUNNING)
    if stop_after_screen:
        return experiment

    full, machine = _stage_with_retry(
        conn,
        prep,
        run,
        experiment,
        BenchmarkStage.FULL,
        attempt,
        runner,
        staged("benchmark"),
    )
    if machine is not None:
        return _set_experiment(
            conn,
            experiment,
            ExperimentStatus.FAILED_EXECUTION,
            _infrastructure_decision(full, machine),
        )
    if full.status is ExecutionRecordStatus.REJECTED_PATHS:
        return _set_experiment(
            conn,
            experiment,
            ExperimentStatus.REJECTED,
            Decision(outcome=DecisionOutcome.REJECT, reason=full.failure_reason or ""),
        )
    if full.status is ExecutionRecordStatus.FAILED_SETUP:
        return _set_experiment(
            conn,
            experiment,
            ExperimentStatus.FAILED_SETUP,
            Decision(outcome=DecisionOutcome.REJECT, reason=full.failure_reason or ""),
        )
    if full.status is ExecutionRecordStatus.FAILED_TESTS:
        return _set_experiment(
            conn,
            experiment,
            ExperimentStatus.REJECTED,
            Decision(
                outcome=DecisionOutcome.REJECT,
                reason=f"failed required tests: {full.failure_reason}",
            ),
        )
    if full.status is ExecutionRecordStatus.FAILED_INVALID_RESULT:
        return _set_experiment(
            conn,
            experiment,
            ExperimentStatus.REJECTED,
            Decision(
                outcome=DecisionOutcome.REJECT, reason=f"invalid metrics: {full.failure_reason}"
            ),
        )
    if full.status is not ExecutionRecordStatus.SUCCEEDED:
        return _set_experiment(
            conn,
            experiment,
            ExperimentStatus.FAILED_EXECUTION,
            Decision(outcome=DecisionOutcome.REJECT, reason=full.failure_reason or ""),
        )

    # Guard check — must pass before we consider the metric improvement
    guard_command = prep.contract.spec.execution.guard_command
    if guard_command:
        from researchforge.execution.guard import run_guard

        worktree_path = (
            prep.repo_root / ".researchforge" / "worktrees" / f"exp-{experiment.experiment_id}"
        )
        # fall back to repo root if the worktree was already cleaned up
        wt = worktree_path if worktree_path.exists() else prep.repo_root
        _phase(on_phase, "Running guard command…")
        guard_result = run_guard(
            guard_command,
            wt,
            timeout_seconds=prep.contract.spec.execution.timeout_minutes * 60.0,
        )
        if not guard_result.passed:
            reason = guard_result.failure_reason()
            full = full.model_copy(
                update={
                    "warnings": list(full.warnings) + [f"guard failed: {guard_command}"],
                }
            )
            update_execution(conn, full)
            return _set_experiment(
                conn,
                experiment,
                ExperimentStatus.REJECTED,
                Decision(outcome=DecisionOutcome.REJECT, reason=reason),
            )

    parent = parent_reference(conn, experiment, direction)
    reference_logs = (
        list(parent.log_paths)
        if parent is not None
        else [prep.baseline.stdout_path, prep.baseline.stderr_path]
    )
    hidden = hidden_error([full.artifacts.stdout_path, full.artifacts.stderr_path], reference_logs)
    decision, final_status = _full_decision(
        full.metrics,
        full.constraints,
        prep.baseline,
        direction,
        prep.settings.metric_gate,
        parent=parent,
        hidden=hidden,
        results_path=full.artifacts.results_path,
    )
    full = full.model_copy(update={"decision": decision})
    update_execution(conn, full)
    return _set_experiment(conn, experiment, final_status, decision)


def _next_attempt(conn: sqlite3.Connection, run_id: str, experiment_id: str) -> int:
    attempts = [
        execution.attempt
        for execution in list_executions(conn, run_id=run_id, experiment_id=experiment_id)
    ]
    return max(attempts, default=0) + 1


def _summarize(
    conn: sqlite3.Connection, run: ExperimentRunGroup, prep: RunPreparation
) -> RunSummary:
    return _summarize_paths(conn, run, prep.repo_root)


def _summarize_paths(
    conn: sqlite3.Connection, run: ExperimentRunGroup, repo_root: Path
) -> RunSummary:
    experiments = list_experiments(conn, run.plan_id)
    counts: dict[str, int] = {}
    for experiment in experiments:
        counts[experiment.status.value] = counts.get(experiment.status.value, 0) + 1
    promising = [e.experiment_id for e in experiments if e.status is ExperimentStatus.PROMISING]
    next_action = (
        f"researchforge validate {run.run_id}  # inspect first: "
        f"researchforge results show {run.run_id} or researchforge dashboard --open"
        if promising
        else "No promising experiments — plan a new batch with `researchforge experiment plan`."
    )
    summary = RunSummary(
        run_id=run.run_id, counts=counts, promising=promising, next_action=next_action
    )
    summary_path = experiment_artifacts_dir(repo_root) / run.run_id / "run_summary.json"
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    import json as json_module

    summary_path.write_text(
        json_module.dumps(
            {
                "run_id": summary.run_id,
                "counts": summary.counts,
                "promising": summary.promising,
                "next_action": summary.next_action,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    return summary


def execute_run(
    conn: sqlite3.Connection,
    prep: RunPreparation,
    run: ExperimentRunGroup,
    *,
    runner: CommandRunner | None = None,
    stall_override: int | None = None,
    plateau: int | None = None,
    on_phase: PhaseFn | None = None,
    on_result: PhaseFn | None = None,
) -> RunSummary:
    """One experiment at a time; a failure never aborts the run.

    Stops early when `stall` consecutive non-improvements are recorded.
    `stall` comes from the contract (``execution.stall``) but can be
    overridden at runtime via ``stall_override``.

    `plateau` (auto-run sets it) ends a plan once that many of its variants
    were measured and none beat what it was built on: the rest are cancelled
    with the reason, so one idea that has stopped paying cannot hold the run.

    `on_phase` hears what is happening right now and `on_result` hears each
    experiment's verdict. They are separate because one is worth overwriting
    and the other is worth keeping.
    """
    active_runner: CommandRunner = runner or SubprocessRunner()
    screening_baseline: BaselineRun | None = None
    if run.screening_baseline_id is not None:
        from researchforge.storage.baseline_repository import get_latest_baseline

        screening_baseline = get_latest_baseline(conn, command_kind="screening")

    # Stall configuration: CLI override wins; fall back to contract; None = no stall.
    stall: int | None = (
        stall_override if stall_override is not None else prep.contract.spec.execution.stall
    )
    consecutive_non_improvements = 0
    improved = 0
    not_improved = 0

    if run.status is RunStatus.IN_PROGRESS:
        all_approved = [
            e for e in list_experiments(conn, run.plan_id) if e.status is ExperimentStatus.APPROVED
        ]
        halved = (
            prep.settings.screening_halving
            and prep.contract.spec.execution.screening_command is not None
            and len(all_approved) >= HALVING_MIN
        )
        if halved:
            all_approved = _screen_and_halve(
                conn,
                prep,
                run,
                all_approved,
                screening_baseline,
                active_runner,
                on_phase,
                on_result,
            )
        for position, experiment in enumerate(all_approved, start=1):
            if plateau is not None and improved == 0 and not_improved >= plateau:
                _set_experiment(
                    conn,
                    experiment,
                    ExperimentStatus.CANCELLED,
                    Decision(
                        outcome=DecisionOutcome.REJECT,
                        reason=(
                            f"plateau: {not_improved} variant(s) of this idea were measured and "
                            "none beat what it was built on, so the rest were not run"
                        ),
                        flag=DecisionFlag.PLATEAU,
                    ),
                )
                continue
            # Stall check BEFORE running each experiment
            if stall is not None and consecutive_non_improvements >= stall:
                # Cancel remaining approved experiments
                update_experiment(
                    conn,
                    experiment.model_copy(
                        update={"status": advance(experiment.status, ExperimentStatus.CANCELLED)}
                    ),
                )
                continue

            counted = f"{experiment.experiment_id} ({position}/{len(all_approved)})"
            _phase(on_phase, f"{counted} {experiment.title}")
            result = _run_one_experiment(
                conn,
                prep,
                run,
                experiment,
                screening_baseline,
                active_runner,
                on_phase=_prefixed(on_phase, counted),
                screened_already=halved,
            )
            _phase(on_result, _verdict(conn, result, prep))
            if result.status is ExperimentStatus.PROMISING:
                consecutive_non_improvements = 0
                improved += 1
            elif not (
                result.decision is not None and result.decision.flag is DecisionFlag.INFRASTRUCTURE
            ):  # the machine's failure says nothing about the idea
                consecutive_non_improvements += 1
                if result.status is ExperimentStatus.REJECTED:
                    not_improved += 1

        run = run.model_copy(
            update={"status": RunStatus.COMPLETED, "completed_at": datetime.now(UTC)}
        )
        update_run(conn, run)
        update_plan_status(conn, run.plan_id, PlanStatus.COMPLETED)
    return _summarize(conn, run, prep)


_VERDICT_MARK = {
    ExperimentStatus.PROMISING: "✓",
    ExperimentStatus.VALIDATED: "✓",
    ExperimentStatus.IMPLEMENTATION_READY: "✓",
    ExperimentStatus.REJECTED: "·",
    ExperimentStatus.CANCELLED: "·",
}


def _verdict(conn: sqlite3.Connection, experiment: Experiment, prep: RunPreparation) -> str:
    """One line per finished experiment: what it measured, or why it did not."""
    mark = _VERDICT_MARK.get(experiment.status, "✗")
    metric = prep.contract.spec.objective.primary_metric.name
    execution = latest_full_execution(
        list_executions(conn, experiment_id=experiment.experiment_id), experiment.experiment_id
    )
    if execution is not None and execution.metrics is not None:
        value = execution.metrics.primary_metric.value
        reference = prep.baseline.metrics
        delta = (
            f" ({value - reference.primary_metric.value:+.4f} vs baseline)"
            if reference is not None
            else ""
        )
        return f"  {mark} {experiment.experiment_id} {metric} = {value:.4f}{delta}"

    reason = experiment.decision.reason if experiment.decision else ""
    detail = f" — {reason}" if reason else ""
    return f"  {mark} {experiment.experiment_id} {experiment.status.value}{detail}"


def resume_run(
    conn: sqlite3.Connection,
    run_id: str,
    *,
    runner: CommandRunner | None = None,
    docker: DockerProbe | None = None,
) -> RunSummary:
    """Recover an interrupted run: stale executions are marked failed, and
    interrupted or still-approved experiments get a fresh attempt."""
    run = get_run(conn, run_id)
    if run is None:
        raise ExperimentBlockedError(f"Unknown run: {run_id}.")
    if run.status is not RunStatus.IN_PROGRESS:
        # Completed/cancelled runs need no gates — just report their state.
        project = get_project(conn)
        assert project is not None
        repo_root = Path(project.repository.path) if project.repository.path else Path.cwd()
        return _summarize_paths(conn, run, repo_root)
    prep = prepare_run(conn, run.plan_id, docker)
    active_runner: CommandRunner = runner or SubprocessRunner()

    # Mark stale executions (process died mid-stage) as interrupted.
    interrupted_experiments: set[str] = set()
    for execution in list_executions(conn, run_id=run_id):
        if execution.status is ExecutionRecordStatus.RUNNING:
            update_execution(
                conn,
                execution.model_copy(
                    update={
                        "status": ExecutionRecordStatus.FAILED_EXECUTION,
                        "failure_reason": "interrupted (process terminated mid-stage)",
                        "completed_at": datetime.now(UTC),
                    }
                ),
            )
            interrupted_experiments.add(execution.experiment_id)

    screening_baseline: BaselineRun | None = None
    if run.screening_baseline_id is not None:
        from researchforge.storage.baseline_repository import get_latest_baseline

        screening_baseline = get_latest_baseline(conn, command_kind="screening")

    for experiment in list_experiments(conn, run.plan_id):
        # Runs are sequential, so PREPARING/RUNNING on resume always means the
        # previous process died mid-experiment — reset for a fresh attempt.
        if experiment.status in (ExperimentStatus.PREPARING, ExperimentStatus.RUNNING):
            experiment = experiment.model_copy(update={"status": ExperimentStatus.APPROVED})
            update_experiment(conn, experiment)
        if experiment.status is ExperimentStatus.APPROVED:
            attempt = _next_attempt(conn, run_id, experiment.experiment_id)
            _run_one_experiment(
                conn,
                prep,
                run,
                experiment,
                screening_baseline,
                active_runner,
                attempt=attempt,
            )

    run = run.model_copy(update={"status": RunStatus.COMPLETED, "completed_at": datetime.now(UTC)})
    update_run(conn, run)
    update_plan_status(conn, run.plan_id, PlanStatus.COMPLETED)
    return _summarize(conn, run, prep)
