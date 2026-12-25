"""Vault gate (roadmap 1.5b): pause when local scores drift away from the vault's.

The vault (``kaggle.vault``) scores every Kaggle round on training rows no round
trained on. Its gap to the round's local score is how far the local validation
flatters the model. A gap that keeps growing means each round fits the local
validation more and the problem no better, the vault's counterpart of the
calibration gate, found without spending a submission.

It fires when, over the last three rounds with an honest vault score, the gap grew
each time and by more than twice the vault's noise in all. Like the calibration
gate, it pauses the loop (only the person resumes it), puts "fix the local
validation" at the top of Up next with the numbers, and sends one alert. While the
loop stays paused on it, more rounds are only recorded; after a resume it fires
again only on rounds it hasn't seen.
"""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Any

from researchforge.kaggle.workspace import atomic_write_json, read_json

STATE_FILE = "vault_gate.json"
WINDOW = 3


def _n(v: float) -> str:
    return f"{v:.4f}" if abs(v) < 1000 else f"{v:.1f}"


def evaluate(artifacts_dir: Path) -> dict[str, Any] | None:
    from researchforge.kaggle import vault

    maximize = vault.maximize_of(artifacts_dir)
    rounds = vault.measured_rounds(artifacts_dir)[-WINDOW:]
    if len(rounds) < WINDOW:
        return None
    # Positive: the local score flatters the model by that much.
    gaps = [(r["dev"] - r["vault"]) if maximize else (r["vault"] - r["dev"]) for r in rounds]
    noise = max(r["noise"] for r in rounds)
    growing = all(b > a for a, b in zip(gaps, gaps[1:], strict=False))
    if not growing or gaps[-1] - gaps[0] <= 2 * noise or gaps[-1] <= noise:
        return None
    first, last = rounds[0], rounds[-1]
    return {
        "rounds": [r["round"] for r in rounds],
        "summary": (
            f"the gap between local and vault scores grew over R{first['round']}–"
            f"R{last['round']}: {', '.join(_n(g) for g in gaps)} (vault noise ±{_n(noise)}); "
            f"R{last['round']} scored {_n(last['dev'])} locally and {_n(last['vault'])} on "
            "the vault"
        ),
    }


def _fix_direction(summary: str) -> str:
    return (
        "Fix the local validation before any more idea rounds: "
        f"{summary}, so recent rounds fit the local validation more and the problem no "
        "better. Look at what the last rounds changed in how they validate (folds, "
        "target encoding fit on the validation rows, thresholds or blend weights tuned "
        "on it); score the fix by its vault score, then resume auto-run."
    )


def apply(artifacts_dir: Path) -> str:
    """Fire the gate if there is new evidence. Returns what it did, or "" if nothing."""
    from researchforge.kaggle import control, steering

    fire = evaluate(artifacts_dir)
    if fire is None:
        return ""
    state = read_json(artifacts_dir / STATE_FILE, {}) or {}
    seen = {int(r) for r in state.get("rounds", []) if isinstance(r, int | str)}
    if not [r for r in fire["rounds"] if r not in seen]:
        return ""
    ctl = control.LoopControl.load(artifacts_dir)
    if ctl.paused and ctl.pause_reason.startswith(("vault gate", "calibration gate")):
        state["rounds"] = sorted(seen | set(fire["rounds"]))
        state["summary"] = fire["summary"]
        atomic_write_json(artifacts_dir / STATE_FILE, state)
        return ""
    if not ctl.paused:
        control.pause(artifacts_dir, f"vault gate: {fire['summary']}"[:300])
    direction = steering.add(
        artifacts_dir, _fix_direction(fire["summary"]), kind="next", via="vault"
    )
    slug = artifacts_dir.name.removeprefix(".overnight_")
    control.notify(
        artifacts_dir,
        "alert",
        (
            f"Auto-run paused: local scores are drifting from the vault's. {fire['summary']}. "
            "Fix the local validation (#1 in Up next), then resume: "
            f"researchforge kaggle resume {slug}"
        )[:300],
        priority="high",
    )
    atomic_write_json(
        artifacts_dir / STATE_FILE,
        {
            "fired_at": datetime.now().isoformat(timespec="seconds"),
            "summary": fire["summary"],
            "rounds": sorted(seen | set(fire["rounds"])),
            "direction": direction.id,
            "paused": not ctl.paused,
        },
    )
    return f"vault gate: {fire['summary']}; loop paused"
