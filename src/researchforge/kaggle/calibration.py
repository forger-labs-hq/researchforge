"""Calibration gate: stop idea rounds when local scores stop predicting the leaderboard.

Every idea round is kept or dropped on its local score. If that score measures
something Kaggle doesn't, every decision after it is noise. Enveda's first own
rounds (19 Nov 2026, 09:56 UTC: R87, R85, R82, R81) read 0.931–0.936 locally and
0.200–0.208 publicly, and the loop went on planning ideas against the local score
for weeks.

The gate watches the rounds that have both a local and a public score (the same
pairs ``researchforge audit`` compares) and fires on:

- **a level gap, from the first pair:** local and public differ by far more than
  leaderboard noise (``score_audit.leaderboard``: over 0.15 on a 0–1 score, three
  times the widest error bar on a public set of 100 rows or more; 10% of the score
  otherwise). Before any noise is measured, that bound is the threshold.
- **rank disagreement, once there are 3 pairs or more:** the local order doesn't
  predict the public one (Spearman at or below 0), when the local scores differ by
  enough for their order to mean anything.

When it fires it pauses the loop (only the person resumes it), puts "fix the local
validation" at the top of Up next with the numbers, and sends one alert. While the
loop stays paused on it, more disagreeing rounds are only recorded. Once the person
resumes, it fires again only on new evidence: a round it hasn't seen before.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from researchforge.kaggle.workspace import atomic_write_json, read_json

STATE_FILE = "calibration_gate.json"


@dataclass(frozen=True)
class Fire:
    trigger: str  # "level gap" or "rank"
    rounds: list[int]  # the rounds this evidence rests on
    summary: str  # the numbers, short enough for an alert
    basis: str = ""  # the rule that made it fire, in words


def _num(v: float) -> str:
    return f"{v:.4f}" if 0.0 <= v <= 1.0 else f"{v:g}"


def evaluate(artifacts_dir: Path) -> Fire | None:
    """Whether the rounds measured both locally and on Kaggle say the local score is off."""
    from researchforge.score_audit import leaderboard

    cmp = leaderboard.compare(artifacts_dir)
    if cmp.beyond:
        first = cmp.beyond[0]
        return Fire(
            trigger="level gap",
            rounds=[p.round_num for p in cmp.beyond],
            summary=(
                f"R{first.round_num} scored {_num(first.local)} locally and "
                f"{_num(first.public)} on the public leaderboard"
                + (
                    f" ({len(cmp.beyond)} of {len(cmp.pairs)} measured rounds this far apart)"
                    if len(cmp.pairs) > 1
                    else ""
                )
            ),
            basis=f"flagged at {cmp.threshold}",
        )
    rho = cmp.rank_agreement
    if rho is not None and len(cmp.pairs) >= 3 and rho <= 0:
        locals_ = [p.local for p in cmp.pairs]
        mean = sum(locals_) / len(locals_)
        if mean and (max(locals_) - min(locals_)) / abs(mean) > 0.005:
            return Fire(
                trigger="rank",
                rounds=[p.round_num for p in cmp.pairs],
                summary=(
                    f"over {len(cmp.pairs)} rounds measured both ways, a better local score "
                    f"didn't mean a better public one (Spearman {rho:.2f})"
                ),
                basis="flagged when rank agreement over 3 or more rounds is 0 or below",
            )
    return None


def _fix_direction(fire: Fire) -> str:
    return (
        "Fix the local validation before any more idea rounds: "
        f"{fire.summary} ({fire.basis}), so local scores here don't predict Kaggle's. "
        "Run `researchforge audit` on the competition folder; look for a split that "
        "leaves held-out answers on the training side (hold out whole groups), a "
        "validation set unlike the test set, or a local metric that isn't the "
        "competition's. Score the fix against a round whose public score is known, "
        "then resume auto-run."
    )


def apply(artifacts_dir: Path) -> str:
    """Fire the gate if there is new evidence. Returns what it did, or "" if nothing.

    Runs with the monitor's submission checks, so it acts within minutes of a new
    public score arriving.
    """
    from researchforge.kaggle import control, steering

    fire = evaluate(artifacts_dir)
    if fire is None:
        return ""
    state = read_json(artifacts_dir / STATE_FILE, {}) or {}
    seen = {int(r) for r in state.get("rounds", []) if isinstance(r, int | str)}
    new = [r for r in fire.rounds if r not in seen]
    if not new:
        return ""
    ctl = control.LoopControl.load(artifacts_dir)
    reason = f"calibration gate: {fire.summary}"
    if ctl.paused and ctl.pause_reason.startswith("calibration gate"):
        # Still paused on an earlier firing: more rounds measured the same way add to
        # the record, not another alert (Enveda's batch of four would have sent four).
        state["rounds"] = sorted(seen | set(fire.rounds))
        state["summary"] = fire.summary
        atomic_write_json(artifacts_dir / STATE_FILE, state)
        return ""
    if not ctl.paused:
        control.pause(artifacts_dir, reason[:300])
    direction = steering.add(artifacts_dir, _fix_direction(fire), kind="next", via="calibration")
    control.notify(
        artifacts_dir,
        "alert",
        (
            f"Auto-run paused: local scores don't predict Kaggle's. {fire.summary}. "
            "Fix the local validation (#1 in Up next), then resume: "
            f"researchforge kaggle resume {artifacts_dir.name.removeprefix('.overnight_')}"
        )[:300],
        priority="high",
    )
    atomic_write_json(
        artifacts_dir / STATE_FILE,
        {
            "fired_at": datetime.now().isoformat(timespec="seconds"),
            "trigger": fire.trigger,
            "summary": fire.summary,
            "rounds": sorted(seen | set(fire.rounds)),
            "direction": direction.id,
            "paused": not ctl.paused,
        },
    )
    return f"calibration gate ({fire.trigger}): {fire.summary}; loop paused"
