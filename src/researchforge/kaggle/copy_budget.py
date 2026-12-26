"""The copy budget (roadmap 2.3): re-running public notebooks is rationed and earned.

Kaggle only. ``propose-from-kernel`` (the path that re-runs a public notebook as a
round) asks this first. A re-run is allowed only when all three hold:

1. **The budget has room:** re-runs stay at most ``share`` (20%) of the rounds run, the
   first one always allowed.
2. **The notebook is ahead by more than the noise:** its claimed leaderboard score beats
   our best public score by more than the score's noise. One ahead by less goes on the
   "learn from" list (``copy_learn_from.json``): something to take apart (2.4), not to
   adopt. With no score of ours yet, anything counts as ahead.
3. **The last copy was climbed on:** once a re-run is our best, the next rounds build on
   it with RF's own changes before another copy.

The noise is the leaderboard's measured noise, else the shake-up meter's estimate or
floor, else ``noise`` in ``copy_budget.json``; with none, rule 2 can't be applied and
the answer says so. The settings file also holds ``share``.

The decision accepts the honest trade-off the user chose (G2-C): some leaderboard rank
for RF's own ideas and learning.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

from researchforge.kaggle.workspace import atomic_write_json, read_json

SETTINGS = "copy_budget.json"
LEARN_FROM = "copy_learn_from.json"
SHARE = 0.2
_CLAIM = re.compile(r"(?:\bLB[\s:=\[-]*|\bpublic\s+)(-?\d+(?:\.\d+)?)", re.I)


@dataclass
class State:
    rounds: int  # rounds run so far
    reruns: int  # of them, public re-runs
    best: float | None  # our best public score
    unclimbed: int | None  # the best round, when it is a re-run nothing has built on yet


@dataclass
class Verdict:
    allowed: bool
    reason: str
    learn_from: bool = False


def decide(
    state: State, claim: float | None, noise: float | None, *, minimize: bool, share: float = SHARE
) -> Verdict:
    # 1. Ahead by more than the noise (else: learn from it). Nothing of ours scored yet:
    #    anything is ahead.
    if state.best is not None:
        if claim is None:
            return Verdict(
                False,
                "the notebook claims no leaderboard score to compare with ours: learn from it "
                "instead of re-running it",
                learn_from=True,
            )
        gap = state.best - claim if minimize else claim - state.best
        if gap <= (noise or 0.0) + 1e-9:  # ahead by exactly the noise isn't beyond it
            where = f"inside the noise ({noise:.4g})" if noise else "not ahead"
            return Verdict(
                False,
                f"it claims {claim}, {'ahead of' if gap > 0 else 'against'} our {state.best} by "
                f"{abs(gap):.4g}, {where}: learn from it instead of re-running it",
                learn_from=True,
            )
    # 2. The last copy was climbed on.
    if state.unclimbed is not None:
        return Verdict(
            False,
            f"our best (R{state.unclimbed}) is a re-run nothing has built on yet: climb on it "
            "with an own change before copying again",
        )
    # 3. The budget has room (the first re-run always does).
    if state.reruns >= max(1, int(share * (state.rounds + 1))):
        return Verdict(
            False,
            f"the copy budget is used: {state.reruns} of {state.rounds} rounds already re-ran "
            f"public notebooks (limit {share:.0%}). Climb on our best with an own change.",
        )
    if state.best is None:
        return Verdict(True, "no public score of ours yet: anything is ahead")
    gap = state.best - claim if minimize else claim - state.best  # type: ignore[operator]
    if noise is None:
        return Verdict(
            True, f"ahead by {gap:.4g}; the noise isn't measured, only the budget applies"
        )
    return Verdict(True, f"ahead by {gap:.4g}, beyond the noise ({noise:.4g})")


_RERUN_TITLE = re.compile(r"^\s*(adopt|public|re-?run|retry public)\b", re.I)


def is_rerun(entry: dict[str, Any], title: str) -> bool:
    """A round that re-ran a public notebook: recorded so at creation, or (older rounds)
    titled as one ("Adopt public 0.488 …", "Public 0.531 …", "Re-run …"). A round whose
    credit merely names public work it builds on is not a copy."""
    if entry.get("by") == "creation":
        return entry.get("kind") == "public_rerun"
    return entry.get("kind") == "public_rerun" and bool(_RERUN_TITLE.search(title))


# ---------------------------------------------------------------------------
# From a project's records
# ---------------------------------------------------------------------------


def settings(art: Path) -> dict[str, Any]:
    raw = read_json(art / SETTINGS, {}) or {}
    return raw if isinstance(raw, dict) else {}


def noise_of(art: Path) -> tuple[float | None, str]:
    from researchforge.kaggle import shakeup

    n = shakeup.noise(art)
    if n.get("value"):
        return float(n["value"]), f"{n['kind']}: {n['source']}"
    set_by_hand = settings(art).get("noise")
    if isinstance(set_by_hand, (int, float)) and set_by_hand > 0:
        return float(set_by_hand), "set in copy_budget.json"
    return None, "not measured"


def _minimize(art: Path) -> bool:
    meta = read_json(art / "competition_metadata.json", {}) or {}
    return str((meta if isinstance(meta, dict) else {}).get("metric_direction", "")) == "minimize"


def state_of(art: Path) -> State:
    import contextlib
    import sqlite3

    from researchforge.kaggle import provenance
    from researchforge.kaggle.submission import leaderboard_by_round

    minimize = _minimize(art)
    t = provenance.table(art)
    parents: dict[int, int | None] = {}
    db = art / "experiment_log.db"
    if db.exists():
        with (
            contextlib.suppress(sqlite3.Error),
            contextlib.closing(sqlite3.connect(f"file:{db}?mode=ro", uri=True)) as conn,
        ):
            parents = dict(conn.execute("select round_num, parent_round_num from experiments"))
    lb = {
        n: v["public"] for n, v in leaderboard_by_round(art).items() if v.get("public") is not None
    }
    best_round = (min if minimize else max)(lb, key=lambda n: lb[n]) if lb else None
    unclimbed = None
    if best_round is not None and is_rerun(t.get(best_round, {}), _titles(art).get(best_round, "")):
        built_on = any(
            p == best_round and t.get(n, {}).get("kind") == "own_change" for n, p in parents.items()
        )
        unclimbed = None if built_on else best_round
    titles = _titles(art)
    return State(
        rounds=len(t),
        reruns=sum(1 for n, e in t.items() if is_rerun(e, titles.get(n, ""))),
        best=lb[best_round] if best_round is not None else None,
        unclimbed=unclimbed,
    )


def _titles(art: Path) -> dict[int, str]:
    import contextlib
    import sqlite3

    db = art / "experiment_log.db"
    if not db.exists():
        return {}
    with (
        contextlib.suppress(sqlite3.Error),
        contextlib.closing(sqlite3.connect(f"file:{db}?mode=ro", uri=True)) as conn,
    ):
        return {
            n: t or ""
            for n, t in conn.execute("select round_num, patch_description from experiments")
        }
    return {}


def claim_of(art: Path, ref: str, title: str = "") -> float | None:
    """The notebook's claimed leaderboard score: the kernel board's, else the title's."""
    board = read_json(art / "kernel_board.json", {}) or {}
    for row in board.get("rows", []) if isinstance(board, dict) else []:
        if row.get("ref") == ref and isinstance(row.get("claimed_score"), (int, float)):
            return float(row["claimed_score"])
    m = _CLAIM.search(title)
    return float(m.group(1)) if m else None


def check(art: Path, ref: str, title: str = "") -> Verdict:
    noise, _ = noise_of(art)
    share = float(settings(art).get("share") or SHARE)
    v = decide(
        state_of(art), claim_of(art, ref, title), noise, minimize=_minimize(art), share=share
    )
    if v.learn_from:
        remember(art, ref, title, v.reason)
    return v


def remember(art: Path, ref: str, title: str, why: str) -> None:
    """Put a notebook on the "learn from" list (once)."""
    items = read_json(art / LEARN_FROM, []) or []
    items = items if isinstance(items, list) else []
    if any(isinstance(i, dict) and i.get("ref") == ref for i in items):
        return
    items.append(
        {"ref": ref, "title": title, "why": why, "at": datetime.now().isoformat(timespec="seconds")}
    )
    atomic_write_json(art / LEARN_FROM, items)


def view(art: Path) -> dict[str, Any]:
    """For the dashboard: the budget used and the learn-from list."""
    s = state_of(art)
    share = float(settings(art).get("share") or SHARE)
    noise, source = noise_of(art)
    learn = read_json(art / LEARN_FROM, []) or []
    return {
        "rounds": s.rounds,
        "reruns": s.reruns,
        "share": share,
        "used": s.reruns / s.rounds if s.rounds else 0.0,
        "noise": noise,
        "noise_source": source,
        "unclimbed": s.unclimbed,
        "learn_from": learn[-10:] if isinstance(learn, list) else [],
    }


def replay(
    rounds: list[dict[str, Any]], noise: float | None, *, minimize: bool, share: float = SHARE
) -> list[dict[str, Any]]:
    """What the budget would have said at each re-run of a real round sequence.

    ``rounds``: in order, each ``{"round", "parent", "kind", "claim", "lb"}``. A refused
    re-run doesn't run: it neither counts toward the budget nor moves the best.
    """
    ran: dict[int, dict[str, Any]] = {}
    best_round: int | None = None
    out = []
    for r in rounds:
        n = r["round"]
        if r["kind"] == "public_rerun":
            best = ran[best_round]["lb"] if best_round is not None else None
            climbed = (
                best_round is None
                or ran[best_round]["kind"] != "public_rerun"
                or any(
                    x["parent"] == best_round and x["kind"] == "own_change" for x in ran.values()
                )
            )
            state = State(
                rounds=len(ran),
                reruns=sum(1 for x in ran.values() if x["kind"] == "public_rerun"),
                best=best,
                unclimbed=None if climbed else best_round,
            )
            v = decide(state, r["claim"], noise, minimize=minimize, share=share)
            out.append({"round": n, "claim": r["claim"], "best": best, **v.__dict__})
            if not v.allowed:
                continue
        ran[n] = r
        lb = r.get("lb")
        if lb is not None and (
            best_round is None
            or (lb < ran[best_round]["lb"] if minimize else lb > ran[best_round]["lb"])
        ):
            best_round = n
    return out
