"""The fresh-holdout check before ``ship`` (roadmap 4.4, repo side).

The search picks the change that scores best on the benchmark it keeps re-running, so
that score flatters it. A contract can name a ``holdout_command``: the same benchmark
on data the search never sees. Search never runs it (and its files are guarded like the
scorer's). ``ship`` runs it once, on the baseline and on the change, and reports
"search score X, holdout Y" beside each baseline. It reports; it doesn't block: the
pre-ship confirmation already decides whether the change ships.

On Kaggle this check is the vault on the final picks (1.7, G4-D); nothing here runs.
"""

from __future__ import annotations

import contextlib
import json
import platform as platform_module
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING

from researchforge.config.paths import experiment_artifacts_dir
from researchforge.domain.baseline import EnvironmentFingerprint
from researchforge.execution import venv_exec
from researchforge.execution.evaluation import run_evaluation
from researchforge.execution.runner import CommandRunner
from researchforge.execution.worktrees import WorktreeError, WorktreeManager

if TYPE_CHECKING:
    from researchforge.shipping.branch import ShipPreparation

HOLDOUT_FILE = "holdout.json"


@dataclass
class HoldoutResult:
    metric: str
    search: float  # the pre-ship confirmation, on the search's benchmark
    search_baseline: float
    holdout: float | None
    holdout_baseline: float | None
    failure: str = ""

    def line(self) -> str:
        """One line: "search score 0.81 (baseline 0.78), holdout 0.79 (baseline 0.78)"."""
        search = f"search score {self.search:.6g} (baseline {self.search_baseline:.6g})"
        if self.holdout is None:
            return f"{search}, holdout not measured: {self.failure}"
        base = (
            f" (baseline {self.holdout_baseline:.6g})" if self.holdout_baseline is not None else ""
        )
        return f"{search}, holdout {self.holdout:.6g}{base}"

    def gain_held(self, maximize: bool) -> bool | None:
        """Whether the change also beats the baseline on the holdout (None: unknown)."""
        if self.holdout is None or self.holdout_baseline is None:
            return None
        if maximize:
            return self.holdout > self.holdout_baseline
        return self.holdout < self.holdout_baseline


def recorded_line(repo_root: Path, run_id: str, experiment_id: str) -> str | None:
    """The line `ship` recorded for this experiment's holdout, if it ran one."""
    path = experiment_artifacts_dir(repo_root) / run_id / experiment_id / "holdout" / HOLDOUT_FILE
    try:
        line = json.loads(path.read_text(encoding="utf-8")).get("line")
    except (OSError, ValueError, AttributeError):
        return None
    return str(line) if line else None


def run_holdout(
    ship: ShipPreparation, runner: CommandRunner, search_value: float
) -> HoldoutResult | None:
    """Run the holdout benchmark on the baseline and on the change; None without one."""
    prep = ship.prep
    spec = prep.contract.spec
    command = spec.execution.holdout_command
    if not command:
        return None
    assert prep.baseline.metrics is not None
    experiment = ship.experiment
    art = (
        experiment_artifacts_dir(prep.repo_root)
        / ship.run.run_id
        / experiment.experiment_id
        / "holdout"
    )
    manager = WorktreeManager(prep.repo_root)
    secrets = venv_exec.forwarded_values(spec.secrets.forward_environment_variables)
    values: dict[str, float | None] = {}
    failures: list[str] = []
    sides: list[tuple[str, list[str]]] = [
        ("baseline", []),
        ("change", [p for p in [*ship.ancestor_patches, experiment.patch_text] if p]),
    ]
    for side, patches in sides:
        out = art / side
        out.mkdir(parents=True, exist_ok=True)
        name = f"{ship.run.run_id}-{experiment.experiment_id}-holdout-{side}"
        values[side] = None
        try:
            worktree = manager.create(name, prep.plan.baseline_commit, recreate=True)
            for i, text in enumerate(patches):
                patch = out / f"patch-{i}.patch"
                patch.write_text(text, encoding="utf-8")
                manager.apply_patch(worktree, patch)
            env = {"RF_HOLDOUT": "1"}
            if side == "change":
                env.update(experiment.env_overrides)
            outcome = run_evaluation(
                spec=spec,
                engine=prep.resolution.execution_mode,
                command=command,
                worktree=worktree,
                run_artifacts=out,
                runner=runner,
                secrets=secrets,
                timeout_seconds=spec.execution.timeout_minutes * 60.0,
                fingerprint=EnvironmentFingerprint(
                    platform=platform_module.platform(),
                    execution_mode=prep.resolution.execution_mode,
                    contract_id=prep.contract.contract_id,
                    contract_version=prep.contract.contract_version,
                    commit_sha=prep.plan.baseline_commit,
                ),
                name_slug=f"{experiment.experiment_id}-holdout-{side}",
                extra_env=env,
            )
            if outcome.ok and outcome.metrics is not None:
                values[side] = outcome.metrics.primary_metric.value
            else:
                failures.append(f"{side}: {outcome.status.value} ({outcome.failure_reason})")
        except WorktreeError as exc:
            failures.append(f"{side}: {exc}")
        finally:
            with contextlib.suppress(WorktreeError):
                manager.remove(name)
    result = HoldoutResult(
        metric=spec.objective.primary_metric.name,
        search=search_value,
        search_baseline=prep.baseline.metrics.primary_metric.value,
        holdout=values["change"],
        holdout_baseline=values["baseline"],
        failure="; ".join(failures),
    )
    record = {**asdict(result), "line": result.line(), "at": datetime.now(UTC).isoformat()}
    (art / HOLDOUT_FILE).write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    return result
