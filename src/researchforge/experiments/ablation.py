"""Why does it work? Switch off one part of a winner at a time (roadmap 2.4).

``plan_ablation`` takes a measured experiment and writes an ordinary plan:
- the winner's whole change against the baseline, as one self-contained patch (its
  ancestors' patches included), re-measured as the control;
- one variant per part with that part taken out.

A part is a changed file, or a hunk when only one file changed. When that is one
Python file whose hunks can't divide it (fewer than 3, or one holding almost all of
it), the parts are read from the code instead (``split_python``): each member of a
returned ensemble list, and each changed definition reverted to the baseline's; a
part that can't run on its own is left out and named. The plan goes through
the normal import, approval and run, so nothing runs without the person's yes, and on
the same compute as every other run.

``report`` then gives each part's contribution: how much worse the score is without
it than the control. Each contribution is judged against the noise: the paired
standard error when both runs kept per-row scores (3.1-A), else the baseline's floor
(1.4). A part "carries the score" only when taking it out hurts by more than two
standard errors. With no noise measured, each contribution says so rather than
claiming one. The finding is written to ``.researchforge/ablations/<plan>.json`` with
the principle it suggests, for the person to keep as a lesson.
"""

from __future__ import annotations

import json
import re
import sqlite3
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

ABLATIONS_DIR = "ablations"
_FILE_START = re.compile(r"^diff --git ", re.M)
_HUNK_START = re.compile(r"^@@ ", re.M)


class AblationError(ValueError):
    """Why an experiment can't be ablated."""


@dataclass(frozen=True)
class Part:
    label: str  # "src/model.py" or "src/model.py, hunk 2 of 3"
    text: str  # the part's own diff text


def full_patch(conn: sqlite3.Connection, repo_root: Path, experiment_id: str) -> str:
    """The experiment's whole change against the baseline, ancestors included."""
    from researchforge.execution.worktrees import WorktreeManager
    from researchforge.experiments.graph import ancestor_order
    from researchforge.storage.experiment_repository import (
        get_experiment,
        get_plan,
        patch_ancestry,
    )

    experiment = get_experiment(conn, experiment_id)
    if experiment is None:
        raise AblationError(f"no experiment {experiment_id}")
    plan = get_plan(conn, experiment.plan_id)
    if plan is None:
        raise AblationError(f"{experiment_id}'s plan {experiment.plan_id} is gone")
    texts: list[str] = []
    if not experiment.patch_includes_parents:
        for ancestor_id in ancestor_order(experiment_id, patch_ancestry(conn)):
            ancestor = get_experiment(conn, ancestor_id)
            if ancestor is not None and ancestor.patch_text:
                texts.append(ancestor.patch_text)
    if experiment.patch_text:
        texts.append(experiment.patch_text)
    if not texts:
        raise AblationError(f"{experiment_id} changes no files: nothing to switch off")
    manager = WorktreeManager(repo_root)
    name = f"ablate-{experiment_id}"
    worktree = manager.create(name, plan.baseline_commit, recreate=True)
    try:
        with tempfile.TemporaryDirectory() as tmp:
            for i, text in enumerate(texts):
                patch = Path(tmp) / f"{i}.patch"
                patch.write_text(text, encoding="utf-8")
                manager.apply_patch(worktree, patch)
        return manager.staged_diff(worktree)
    finally:
        manager.remove(name)


def _split(text: str, pattern: re.Pattern[str]) -> tuple[str, list[str]]:
    starts = [m.start() for m in pattern.finditer(text)]
    if not starts:
        return text, []
    head = text[: starts[0]]
    chunks = [text[a:b] for a, b in zip(starts, [*starts[1:], len(text)], strict=True)]
    return head, chunks


def _file_name(section: str) -> str:
    m = re.match(r"diff --git a/(\S+) b/(\S+)", section)
    return m.group(2) if m else "a file"


def parts(full: str) -> tuple[list[Part], str]:
    """The winner's parts and how they were cut ("file" or "hunk")."""
    _, files = _split(full, _FILE_START)
    if len(files) >= 2:
        return [Part(_file_name(f), f) for f in files], "file"
    if len(files) == 1:
        header, hunks = _split(files[0], _HUNK_START)
        if len(hunks) >= 2:
            name = _file_name(files[0])
            return [
                Part(f"{name}, hunk {i} of {len(hunks)}", header + h)
                for i, h in enumerate(hunks, start=1)
            ], "hunk"
    return [], ""


def without(full: str, index: int, cut: str) -> str:
    """The whole change minus one part."""
    _, files = _split(full, _FILE_START)
    if cut == "file":
        return "".join(f for i, f in enumerate(files) if i != index)
    header, hunks = _split(files[0], _HUNK_START)
    return header + "".join(h for i, h in enumerate(hunks) if i != index)


def _finer(
    repo_root: Path, baseline_commit: str, full: str
) -> tuple[list[Part], list[str], list[str]] | None:
    """Parts read from the code when one Python file's hunks can't divide the change.

    Returns (parts, their variant patches, the parts left out and why), or None.
    """
    import subprocess

    from researchforge.experiments import split_python

    path = split_python.one_python_file(full)
    if not path or not baseline_commit:
        return None
    shown = subprocess.run(
        ["git", "-C", str(repo_root), "show", f"{baseline_commit}:{path}"],
        capture_output=True,
        text=True,
        check=False,
    )
    base = shown.stdout if shown.returncode == 0 else ""  # a new file: nothing to revert to
    try:
        new = split_python.applied(base, full, path)
        pieces, skipped = split_python.python_parts(base, new)
    except (subprocess.CalledProcessError, SyntaxError, ValueError):
        return None
    found = [Part(label, "") for label, _ in pieces]
    return found, [split_python.diff(path, base, v) for _, v in pieces], skipped


def plan_ablation(
    conn: sqlite3.Connection, repo_root: Path, experiment_id: str, staging: Path
) -> tuple[Path, list[str]]:
    """Write the ablation plan and its patches into ``staging`` (the project's
    experiments folder, which plan imports read patches from).

    Returns the plan file and the parts it switches off, in variant order.
    """
    from researchforge.storage.experiment_repository import get_experiment, get_plan

    experiment = get_experiment(conn, experiment_id)
    if experiment is None:
        raise AblationError(f"no experiment {experiment_id}")
    full = full_patch(conn, repo_root, experiment_id)
    found, cut = parts(full)
    variants = [without(full, i, cut) for i in range(len(found))]
    skipped: list[str] = []
    plan = get_plan(conn, experiment.plan_id)
    finer = _finer(repo_root, plan.baseline_commit if plan else "", full)
    if finer is not None and len(finer[0]) >= 2:
        found, variants, skipped = finer
        cut = "code"
    if len(found) < 2:
        raise AblationError(
            f"{experiment_id}'s change is one piece (one file, one hunk): there is nothing "
            "to switch off part by part"
        )
    staging.mkdir(parents=True, exist_ok=True)
    (staging / "patches").mkdir(exist_ok=True)
    stem = f"ablate-{experiment_id}"
    (staging / "patches" / f"{stem}-control.patch").write_text(full, encoding="utf-8")
    lines = [
        f"hypothesis_id: {experiment.hypothesis_id}",
        f"approach_summary: 'Ablation of {experiment_id}: which of its {len(found)} parts "
        "carry the score (roadmap 2.4).'",
        "experiments:",
        "  - key: control",
        f"    title: 'Ablation control: {experiment_id} as one patch'",
        f"    change_summary: 'All of {experiment_id}, re-measured as the control.'",
        f"    patch_file: patches/{stem}-control.patch",
    ]
    for i, part in enumerate(found):
        key = f"without-{i + 1}"
        (staging / "patches" / f"{stem}-{key}.patch").write_text(variants[i], encoding="utf-8")
        label = part.label.replace("'", "")
        lines += [
            f"  - key: {key}",
            f"    title: 'Ablation: {experiment_id} without {label}'",
            f"    change_summary: 'All of {experiment_id} except {label}.'",
            f"    patch_file: patches/{stem}-{key}.patch",
        ]
    plan_file = staging / f"{stem}.yaml"
    plan_file.write_text("\n".join(lines) + "\n", encoding="utf-8")
    (staging / f"{stem}.json").write_text(
        json.dumps(
            {
                "experiment": experiment_id,
                "cut": cut,
                "parts": [p.label for p in found],
                "left_out": skipped,
            }
        ),
        encoding="utf-8",
    )
    return plan_file, [p.label for p in found]


def record_plan(base: Path, plan_id: str, plan_file: Path) -> None:
    """Remember which plan ablates which experiment, for the report."""
    meta = json.loads(plan_file.with_suffix(".json").read_text(encoding="utf-8"))
    out = base / ".researchforge" / ABLATIONS_DIR
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{plan_id}.json").write_text(json.dumps({"plan": plan_id, **meta}, indent=1))


def _principle(experiment: str, rows: list[dict[str, Any]]) -> str:
    """The finding in one line, and only what the measurements support."""
    carries = [r["part"] for r in rows if r.get("verdict") == "carries the score"]
    idle = [r["part"] for r in rows if r.get("verdict") in ("within noise", "hurts the score")]
    if not any(r.get("margin") is not None for r in rows):
        # Without a noise measurement nothing was judged: "no part carries the score"
        # would read as a finding (Spooky exp-019's ablation, 1 Jan 2027).
        return (
            f"No part of {experiment} could be judged: the noise wasn't measured. "
            "Measure it (researchforge baseline run --n-runs 3), then report again"
        )
    if carries:
        return f"In {experiment}, the score comes from {', '.join(carries)}" + (
            f"; {', '.join(idle)} can go without loss" if idle else ""
        )
    return f"No single part of {experiment} carries its score beyond the noise"


def report(conn: sqlite3.Connection, base: Path, plan_id: str) -> dict[str, Any]:
    """Each part's measured contribution, judged against the noise; written to the
    plan's ablation file."""
    from researchforge.domain.contract import MetricDirection
    from researchforge.execution.experiments import _noise_floor
    from researchforge.execution.noise import compare
    from researchforge.experiments.measurements import latest_full_execution
    from researchforge.storage.baseline_repository import get_latest_baseline
    from researchforge.storage.contract_repository import get_active_contract
    from researchforge.storage.experiment_repository import list_executions, list_experiments

    path = base / ".researchforge" / ABLATIONS_DIR / f"{plan_id}.json"
    if not path.is_file():
        raise AblationError(f"{plan_id} is not an ablation plan")
    meta = json.loads(path.read_text(encoding="utf-8"))
    contract = get_active_contract(conn)
    if contract is None:
        raise AblationError("no active contract")
    direction = contract.spec.objective.primary_metric.direction
    executions = list_executions(conn)
    by_key: dict[str, Any] = {}
    for e in list_experiments(conn, plan_id):
        run = latest_full_execution(executions, e.experiment_id)
        key = "control" if e.title.startswith("Ablation control") else e.title
        by_key[key] = (e, run)
    control = by_key.get("control")
    if control is None or control[1] is None or control[1].metrics is None:
        raise AblationError("the control hasn't been measured yet: run the plan first")
    control_value = control[1].metrics.primary_metric.value
    baseline = get_latest_baseline(conn, command_kind="full")
    floor = _noise_floor(baseline) if baseline is not None else None
    rows = []
    for i, label in enumerate(meta["parts"]):
        match = next(
            (v for k, v in by_key.items() if k != "control" and k.endswith(f"without {label}")),
            None,
        )
        if match is None or match[1] is None or match[1].metrics is None:
            rows.append({"part": label, "verdict": "not measured"})
            continue
        value = match[1].metrics.primary_metric.value
        hurt = (
            value - control_value
            if direction is MetricDirection.MINIMIZE
            else (control_value - value)
        )
        pair = compare(
            match[1].artifacts.results_path, control[1].artifacts.results_path, "control"
        )
        margin, source = (
            (pair.margin, pair.source)
            if pair is not None
            else (floor.margin, f"floor from {floor.source}")
            if floor is not None
            else (None, "no noise measured")
        )
        if margin is None:
            verdict = "unknown (no noise measured)"
        elif hurt > margin:
            verdict = "carries the score"
        elif hurt < -margin:
            verdict = "hurts the score"
        else:
            verdict = "within noise"
        rows.append(
            {
                "part": label,
                "without": value,
                "contribution": round(hurt, 6),
                "margin": None if margin is None else round(margin, 6),
                "noise": source,
                "verdict": verdict,
                "experiment": match[0].experiment_id,
                "index": i + 1,
            }
        )
    principle = _principle(meta["experiment"], rows)
    out = {**meta, "control": control_value, "parts_measured": rows, "principle": principle}
    path.write_text(json.dumps(out, indent=1), encoding="utf-8")
    return out
