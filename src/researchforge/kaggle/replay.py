"""Replay a recorded round of an ended competition, with the vault (M-E acceptance).

``researchforge kaggle replay-round <competition> <round>`` runs a round's recorded code
again in a private Kaggle notebook, wrapped in the vault (roadmap 1.5), and turns the
vault's error groups into one idea (3.2). It exists so a feature built after a
competition ended can still be measured on that competition's real rounds.

What keeps it safe:
- **Ended competitions only.** An open competition runs rounds with ``execute-round``,
  whose "ended" guard stays as it is. A replay never becomes a way round it.
- **Nothing is submitted, offered or queued.** Kaggle takes no submissions after the
  end anyway; the replay writes no question, no queue item and no submission file.
- **No competition data on this machine.** Only the notebook's log is downloaded, read
  for the vault's line (scores and group sizes, no rows), and deleted.
- **The round's own records stay as they were.** The result goes to ``replays.json``,
  not to the experiments table, round outputs or the idea pool.
- **An idea, not a score.** The vault score of a replay is internal to that replay.
"""

from __future__ import annotations

import hashlib
import json
import re
import sqlite3
import tempfile
import time
from contextlib import closing
from datetime import datetime
from pathlib import Path
from typing import Any

from researchforge.kaggle.workspace import atomic_write_json, read_json

REPLAYS_FILE = "replays.json"
NOTHING = r"^\b$"  # a file pattern no file matches: only the log comes back


def recorded_round(art: Path, round_num: int) -> tuple[str, dict[str, Any]]:
    """The round's code and notebook inputs, as recorded. ValueError when there is none."""
    from researchforge.kaggle.api import kernel_inputs

    proposal = read_json(art / f"proposal_round_{round_num}.json", {}) or {}
    code = str(proposal.get("code_changes") or "") if isinstance(proposal, dict) else ""
    if not code.strip():
        db = art / "experiment_log.db"
        if db.is_file():
            uri = f"file:{db}?mode=ro"
            with closing(sqlite3.connect(uri, uri=True)) as conn:
                try:
                    row = conn.execute(
                        "SELECT patch_code FROM experiments WHERE round_num = ?", (round_num,)
                    ).fetchone()
                except sqlite3.Error:  # an older log without the code
                    row = None
            code = str(row[0] or "") if row else ""
    if not code.strip():
        raise ValueError(f"R{round_num} has no recorded code to replay")
    return code, kernel_inputs(proposal if isinstance(proposal, dict) else {})


def refusal(art: Path) -> str:
    """Why this project can't be replayed, or ""."""
    from researchforge.kaggle import control

    if control.competition_ended(art) is None:
        return (
            "the competition hasn't ended: run rounds with execute-round, which can "
            "offer a submission; a replay never does"
        )
    return ""


def _slug(competition: str, round_num: int) -> str:
    tag = hashlib.md5(f"{competition}{round_num}{time.time()}".encode()).hexdigest()[:6]
    raw = re.sub(r"[^a-z0-9-]", "-", f"rf-replay-{competition[:24]}-r{round_num}-{tag}".lower())
    # Kaggle folds repeated hyphens, so a slug with "--" is pushed under another name and
    # every later status call asks for a notebook that doesn't exist.
    return re.sub(r"-{2,}", "-", raw).strip("-")


def _notebook(
    art: Path, competition: str, round_num: int, gpu: bool, kernel_dir: Path
) -> dict[str, Any]:
    """Write the replay's notebook (the vault around the recorded code). Returns inputs."""
    from researchforge.kaggle import vault
    from researchforge.kaggle.api import build_kernel_metadata, get_kaggle_username

    code, inputs = recorded_round(art, round_num)
    if not gpu:
        inputs.pop("machine_shape", None)  # a CPU session: the recorded GPU shape is dropped
    cfg = vault.ensure(art, competition)
    if not cfg.enabled:
        raise ValueError("the vault is turned off for this project")
    (kernel_dir / "replay.py").write_text(vault.wrap(code, cfg, competition, inputs))
    meta = build_kernel_metadata(
        username=get_kaggle_username(),
        kernel_slug=kernel_dir.name,
        script_filename="replay.py",
        competition_slug=competition,
        enable_gpu=gpu,
        enable_internet=False,
        title=kernel_dir.name,
        inputs=inputs,
    )
    meta["is_private"] = True
    (kernel_dir / "kernel-metadata.json").write_text(json.dumps(meta, indent=2))
    return inputs


def _vault_from_log(kernel_ref: str) -> tuple[dict[str, Any] | None, str]:
    """The vault's line from the notebook's log; the log is deleted once read."""
    from researchforge.kaggle import vault
    from researchforge.kaggle.api import fetch_kernel_output
    from researchforge.kaggle.benchmark_runner import kernel_log_text

    with tempfile.TemporaryDirectory() as tmp:
        files = fetch_kernel_output(kernel_ref, Path(tmp), file_pattern=NOTHING)
        logs = [p for p in files if p.suffix == ".log"]
        if not logs:
            return None, "the notebook's log couldn't be downloaded"
        for p in logs:
            found = vault.parse(kernel_log_text(p))
            if found:
                return found, ""
    return None, "the log has no vault line"


def idea(art: Path, round_num: int, result: dict[str, Any]) -> dict[str, Any] | None:
    """The replay's worst error group as an idea (3.2), or None when none stands out."""
    from researchforge.kaggle import error_ideas
    from researchforge.kaggle.vault import maximize_of

    if result.get("status") != "measured":
        return None
    overall = result.get("vault")
    if not isinstance(overall, int | float):
        return None
    noise = float(result.get("noise") or 0.0)
    groups = [g for g in result.get("groups") or [] if isinstance(g, dict)]
    g = error_ideas.worst(groups, float(overall), noise, maximize_of(art))
    if g is None:
        return None
    meta = read_json(art / "competition_metadata.json", {}) or {}
    metric = str(meta.get("metric_name") or meta.get("kaggle_metric") or "")
    entry = error_ideas.idea_for(g, float(overall), metric, round_num)
    entry["source_refs"] = [f"vault replay of round {round_num}"]
    return entry


def record(art: Path, entry: dict[str, Any]) -> None:
    data = read_json(art / REPLAYS_FILE, {}) or {}
    runs = data.get("replays") if isinstance(data, dict) else None
    runs = [*(runs if isinstance(runs, list) else []), entry]
    atomic_write_json(art / REPLAYS_FILE, {"replays": runs})


def _entry(round_num: int, gpu: bool) -> dict[str, Any]:
    return {
        "round": round_num,
        "at": datetime.now().isoformat(timespec="seconds"),
        "compute": "kaggle_gpu" if gpu else "kaggle_cpu",
        "kernel_ref": "",
        "status": "",
        "detail": "",
        "vault": None,
        "idea": None,
        "framing": "acceptance replay: an idea from the vault's errors, not a score claim",
    }


def collect(
    art: Path, round_num: int, ref: str, *, gpu: bool = False, minutes: int = 120
) -> dict[str, Any]:
    """Wait for a pushed replay notebook, read its vault line and record the result.

    Also how a replay is picked up later (``--collect REF``): after a timeout, a sleep, or
    a poll that lost its notebook.
    """
    from researchforge.kaggle.api import wait_for_kernel

    why = refusal(art)
    if why:
        raise ValueError(why)
    entry = {**_entry(round_num, gpu), "kernel_ref": ref}
    # ``minutes`` is the run's own limit, from when Kaggle starts it; the wait in its
    # queue before that has its own allowance (api.QUEUE_HOURS) and isn't compute.
    wait = wait_for_kernel(ref, minutes * 60, poll_interval_seconds=60)
    entry["minutes"] = wait.ran_minutes
    entry["queued_minutes"] = wait.queued_minutes
    if wait.status != "complete":
        entry.update(status="not complete", detail=wait.why()[:300])
        record(art, entry)
        return entry
    found, detail = _vault_from_log(ref)
    entry["vault"] = found
    if found is not None:
        entry["status"] = f"vault {found.get('status')}"
        entry["idea"] = idea(art, round_num, found)
    else:
        entry.update(status="no vault result", detail=detail)
    record(art, entry)
    return entry


def replay(
    art: Path, competition: str, round_num: int, *, gpu: bool = False, minutes: int = 120
) -> dict[str, Any]:
    """Run the replay and record it. Returns the entry written to replays.json."""
    from researchforge.kaggle.api import KaggleAPIError, push_kernel_versioned

    why = refusal(art)
    if why:
        raise ValueError(why)
    with tempfile.TemporaryDirectory() as tmp:
        kernel_dir = Path(tmp) / _slug(competition, round_num)
        kernel_dir.mkdir()
        _notebook(art, competition, round_num, gpu, kernel_dir)
        try:
            ref, _version = push_kernel_versioned(kernel_dir)
        except KaggleAPIError as exc:
            entry = {**_entry(round_num, gpu), "status": "push failed", "detail": str(exc)[:300]}
            record(art, entry)
            return entry
    print(
        f"Pushed {ref}; waiting up to {minutes} min once it starts, after any wait in Kaggle's "
        f"queue (collect later: --collect {ref})",
        flush=True,
    )
    return collect(art, round_num, ref, gpu=gpu, minutes=minutes)


def lines(entry: dict[str, Any]) -> list[str]:
    """The replay for a person: what ran, what the vault found, the idea."""
    out = [
        f"R{entry['round']} replayed on {entry['compute']} as {entry.get('kernel_ref') or '—'}: "
        f"{entry['status']}" + (f" ({entry['detail']})" if entry.get("detail") else ""),
    ]
    v = entry.get("vault") or {}
    if v.get("status") == "measured":
        out.append(f"  vault: {v.get('vault')} ± {v.get('noise')} on {v.get('n')} rows")
        for g in (v.get("groups") or [])[:5]:
            out.append(
                f"  - `{g.get('column')}` {g.get('group')}: {g.get('score')} "
                f"({g.get('n')} rows, impact {g.get('impact')})"
            )
    elif v:
        out.append(f"  vault: {v.get('status')} ({v.get('reason') or ''})")
    i = entry.get("idea")
    out.append(f"  idea: {i['idea']}\n  why: {i['rationale']}" if i else "  idea: none stands out")
    out.append(f"  ({entry['framing']}; nothing was submitted)")
    return out
