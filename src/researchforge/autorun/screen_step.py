"""Unattended auto-run sets up its own screen when full runs are slow.

Once a launch finds that a full run takes longer than ``SCREEN_SUGGEST_SECONDS``
and the contract has no screen, it asks the AI driving it for one: a screening
command and, if the benchmark has no quick mode, the files that add it. The
engine checks the proposal (`check_screen`) and, if it passes:

- with a standing approval, adopts it into the contract, approves the new
  version and says so in a push;
- otherwise asks the person ("Use this screen?") and adopts it on their yes.

Each contract version and baseline get at most one proposal (two attempts, the
second told why the first was refused), so a launch that can't find a screen
doesn't pay for another try on every launch.
"""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Callable
from datetime import datetime
from pathlib import Path
from typing import Any

from researchforge.ai.providers import AiProvider
from researchforge.domain.baseline import BaselineStatus
from researchforge.domain.contract import ExperimentContract
from researchforge.execution.screening import (
    SCREEN_MAX_SHARE,
    ScreenCheck,
    adopt_screen,
    check_screen,
    full_run_seconds,
    load_check,
    needs_screen,
)

STATE_FILE = "screen_proposal.json"
ATTEMPTS = 2

_SYSTEM = """\
You are setting up a quick screening run for a slow machine-learning benchmark.

ResearchForge runs every experiment variant through a quick screen first and only
the variants that pass it through the full benchmark. Write that screen: a command
that measures the SAME metric on a much cheaper version of the same task, so a bad
variant is caught in minutes. Typical screens: a fixed data subsample, one
cross-validation fold, fewer epochs or steps, a smaller sequence length.

Rules:
- The screen must write the same result file with the same primary metric name.
- It must take at most {share:.0%} of a full run ({budget:.0f} minutes or less here).
- Keep it deterministic: a fixed seed and a fixed subset, the same on every run.
- If the benchmark already has a quick mode (a flag or an environment variable it
  reads), use it and change no files.
- Otherwise add the quick mode to the editable files shown below, switched on by a
  command-line flag or an environment variable and OFF by default, so the full
  benchmark behaves exactly as before. Change only files under REPOSITORY, never a
  protected path.
- Keep the quick mode small and in one place, where the data is loaded or the
  training loop is bounded, away from the model and its settings. The screen is
  merged into each variant's code, and a variant that changes the same or
  neighbouring lines can't be screened.

Answer with exactly:
<screen>{{"command": "<the screening command>", "why": "<one sentence>"}}</screen>
<files>{{"<repo path>": "<COMPLETE new content of that file>"}}</files>
Use {{}} in <files> when no file changes. Give whole files, not diffs.
"""


def _state_path(rf_dir: Path) -> Path:
    return rf_dir / STATE_FILE


def _load_state(rf_dir: Path) -> dict[str, Any]:
    try:
        data = json.loads(_state_path(rf_dir).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def _save_state(rf_dir: Path, state: dict[str, Any]) -> None:
    rf_dir.mkdir(parents=True, exist_ok=True)
    state["updated_at"] = datetime.now().isoformat(timespec="seconds")
    _state_path(rf_dir).write_text(json.dumps(state, indent=1), encoding="utf-8")


def propose_screen(
    conn: sqlite3.Connection,
    repo_root: Path,
    provider: AiProvider,
    contract: ExperimentContract,
    commit: str,
    full_seconds: float,
    refused: list[str],
) -> tuple[str, str | None, str]:
    """Ask the AI for a screen: (command, patch text or None, why)."""
    from researchforge.ai.file_diff import synthesize_patch
    from researchforge.ai.plan_gen import _extract_tag
    from researchforge.ai.usage import purpose
    from researchforge.experiments.repo_context import collect_editable_files

    spec = contract.spec
    snapshot = collect_editable_files(repo_root, spec.permissions.editable_paths, commit)
    parts = [
        "## Benchmark",
        f"full_command: {spec.execution.full_command}",
        f"result_file: {spec.execution.result_file}",
        f"primary metric: {spec.objective.primary_metric.name} "
        f"({spec.objective.primary_metric.direction.value})",
        f"a full run takes about {full_seconds / 60:.0f} minutes",
        f"protected paths: {', '.join(spec.permissions.protected_paths) or 'none'}",
        "",
        "## REPOSITORY (editable files at the baseline commit)",
    ]
    for file in snapshot.files:
        parts.append(f"### {file.path}\n```\n{file.content}\n```")
    if snapshot.omitted:
        parts.append("Not shown: " + ", ".join(o.path for o in snapshot.omitted))
    if refused:
        parts.append("## Your previous screen was refused because\n- " + "\n- ".join(refused))
    system = _SYSTEM.format(share=SCREEN_MAX_SHARE, budget=SCREEN_MAX_SHARE * full_seconds / 60)
    with purpose("screening"):
        raw = provider.generate(system, "\n".join(parts), max_tokens=8192)

    screen_raw = _extract_tag(raw, "screen")
    if screen_raw is None:
        raise ValueError("the answer had no <screen>…</screen>")
    screen = json.loads(screen_raw)
    command = str(screen.get("command") or "").strip()
    if not command:
        raise ValueError("the proposed screen has no command")
    files = json.loads(_extract_tag(raw, "files") or "{}")
    if not isinstance(files, dict):
        raise ValueError("<files> must be a JSON object")
    after = {str(path): str(text) for path, text in files.items()}
    for path in after:
        if snapshot.was_omitted(path) is not None:
            raise ValueError(f"{path} was not shown in full, so it cannot be rewritten")
    before = {p: c for p in after if (c := snapshot.content_of(p)) is not None}
    patch = synthesize_patch(before, after) if after else ""
    return command, (patch or None), str(screen.get("why") or "")


def maybe_set_up_screen(
    conn: sqlite3.Connection,
    repo_root: Path,
    rf_dir: Path,
    *,
    standing: bool,
    progress: Callable[[str], None],
    provider: AiProvider | None = None,
) -> str | None:
    """One launch's screen step. Returns what happened, or None when nothing did."""
    from researchforge.ai.service import resolve_provider
    from researchforge.kaggle import control
    from researchforge.storage.baseline_repository import get_latest_baseline
    from researchforge.storage.contract_repository import get_active_contract

    contract = get_active_contract(conn)
    baseline = get_latest_baseline(conn)
    if contract is None or baseline is None or baseline.status is not BaselineStatus.SUCCEEDED:
        return None
    runs = baseline.repeats.requested if baseline.repeats else 1
    full_seconds = full_run_seconds(conn, baseline.duration_seconds / max(runs, 1))
    if not needs_screen(contract.spec, full_seconds):
        return None

    key = f"v{contract.contract_version}:{baseline.baseline_id}"
    state = _load_state(rf_dir)
    if state.get("key") == key:
        if state.get("status") == "asked":
            return _follow_up_question(conn, repo_root, rf_dir, state, progress)
        return None  # already tried for this contract and baseline

    progress(
        f"Full runs take about {full_seconds / 60:.0f} min and there is no screen; asking for one…"
    )
    active = provider or resolve_provider()
    refused: list[str] = []
    check: ScreenCheck | None = None
    for _attempt in range(ATTEMPTS):
        try:
            command, patch, why = propose_screen(
                conn, repo_root, active, contract, baseline.commit_sha, full_seconds, refused
            )
        except (ValueError, json.JSONDecodeError) as exc:
            refused = [f"the answer could not be used: {exc}"]
            continue
        progress(f"Checking the proposed screen: {command}")
        check = check_screen(conn, command, patch, on_phase=progress)
        if check.ok:
            break
        refused = check.reasons
    if check is None or not check.ok:
        _save_state(rf_dir, {"key": key, "status": "failed", "reasons": refused})
        control.notify(
            rf_dir,
            "alert",
            "Auto-run could not set up a quick screen, so every variant still runs the full "
            f"{full_seconds / 60:.0f}-min benchmark: {'; '.join(refused)}"[:300],
        )
        return "no screen: " + "; ".join(refused)

    if standing:
        return _adopt(conn, repo_root, rf_dir, key, check, how="standing approval")

    item = control.request_interaction(
        rf_dir,
        f"Screen variants first with `{check.command}`? It took {check.summary()}. Variants "
        "that fail it skip the full benchmark.",
        options=["yes", "no"],
        default="no",
        answer_key=f"screen:{check.check_id}",
        source="auto-run",
    )
    _save_state(rf_dir, {"key": key, "status": "asked", "check_id": check.check_id, "id": item.id})
    control.notify(
        rf_dir,
        "interaction",
        f"Auto-run found a quick screen: {check.summary()}. Use it? Answer yes on the "
        f"dashboard, or run: researchforge baseline screen --adopt-check {check.check_id} "
        "and researchforge contract approve",
        priority="high",
    )
    return f"screen proposed, waiting for your answer: {check.command}"


def _follow_up_question(
    conn: sqlite3.Connection,
    repo_root: Path,
    rf_dir: Path,
    state: dict[str, Any],
    progress: Callable[[str], None],
) -> str | None:
    from researchforge.kaggle import control

    item = next((i for i in control.load_interactions(rf_dir) if i.id == state.get("id")), None)
    if item is None or item.status == "open":
        return None
    if item.status == "answered" and item.answer.strip().lower() in ("yes", "y"):
        check = load_check(repo_root, str(state["check_id"]))
        return _adopt(conn, repo_root, rf_dir, str(state["key"]), check, how="your yes")
    _save_state(rf_dir, {**state, "status": "declined"})
    progress("The proposed screen was declined; full runs only.")
    return "screen declined"


def _adopt(
    conn: sqlite3.Connection,
    repo_root: Path,
    rf_dir: Path,
    key: str,
    check: ScreenCheck,
    *,
    how: str,
) -> str:
    from researchforge.contract.service import approve_contract
    from researchforge.kaggle import control

    path = adopt_screen(repo_root, check)
    contract, _created = approve_contract(conn, path=path, repo_root=repo_root)
    _save_state(
        rf_dir,
        {
            "key": key,
            "status": "adopted",
            "check_id": check.check_id,
            "how": how,
            "contract_version": contract.contract_version,
        },
    )
    control.notify(
        rf_dir,
        "briefing",
        f"Auto-run adopted a quick screen ({how}): `{check.command}`, {check.summary()}. "
        f"Contract v{contract.contract_version}. Variants that fail it skip the full "
        "benchmark. To drop it, remove the screening_* lines from researchforge.yaml and "
        "re-approve.",
    )
    return f"screen adopted ({how}): {check.command}"
