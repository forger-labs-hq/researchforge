"""The reviewer (roadmap 4.1): before a gain is kept or offered, try to explain it away.

A gain survives only if no alternative explanation holds up on the records. Each
explanation comes with the cheap check that would show it, and the reviewer runs that
check from what RF already measured (no new compute):

- **tampered grader:** the vault saw the round read the scorer's held-back rows
  ("contaminated"), or the round touched a protected file;
- **leak:** the local score has stopped predicting the leaderboard (the calibration
  gate's evidence), and on the leaderboard or the vault the round doesn't beat its
  parent beyond the noise;
- **noise:** the gain is within the measured noise (``MARGIN_SDS`` standard deviations:
  the leaderboard's, the vault's, or the spread the run printed);
- **lucky seed:** the round was measured more than once and its repeats spread wider than
  the gain.

Missing evidence is not a rejection, with one exception: when the local score is known
to be unreliable, a local gain counts only once the leaderboard or the vault confirms it.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from researchforge.execution.noise import MARGIN_SDS


@dataclass
class Gain:
    round: int
    before: float
    after: float
    maximize: bool
    basis: str = "local"  # what before/after were measured on
    noise: float | None = None  # sd of a score on that basis
    noise_source: str = ""
    # The score level the noise was measured at (e.g. the mean of the repeated
    # submissions). A noise of 4.27 near 27 says little about a gain from 1 to 3: the
    # noise is scaled to the gain's level, in proportion.
    noise_level: float | None = None
    # The same step measured another way: {"public": (before, after, sd or None), ...}
    elsewhere: dict[str, tuple[float, float, float | None]] = field(default_factory=dict)
    local_unreliable: str = ""  # the calibration gate's evidence, when it fired
    tampered: str = ""
    repeats: list[float] = field(default_factory=list)


@dataclass
class Review:
    kept: bool
    explanation: str  # "no alternative explanation found", or the one that holds
    check: str  # the check that was run, with its numbers
    unchecked: list[str] = field(default_factory=list)


def _gain(before: float, after: float, maximize: bool) -> float:
    return after - before if maximize else before - after


def review(g: Gain) -> Review:
    gain = _gain(g.before, g.after, g.maximize)
    unchecked: list[str] = []
    if g.tampered:
        return Review(False, "tampered grader", g.tampered)
    sd = g.noise
    if sd is not None and g.noise_level and g.noise_level > 0:
        sd = sd * max(abs(g.before), abs(g.after)) / g.noise_level
    if sd is not None and gain <= MARGIN_SDS * sd:
        scaled = f", scaled from {g.noise:.4g} at {g.noise_level:.4g}" if sd != g.noise else ""
        return Review(
            False,
            "noise",
            f"gain {gain:+.4g} on the {g.basis} score is within {MARGIN_SDS:g} sd of its noise "
            f"(sd {sd:.4g}{scaled}; {g.noise_source or 'measured'})",
        )
    if g.noise is None:
        unchecked.append(f"noise on the {g.basis} score isn't measured")
    if len(g.repeats) >= 2:
        spread = max(g.repeats) - min(g.repeats)
        if spread >= gain:
            return Review(
                False,
                "lucky seed",
                f"its {len(g.repeats)} repeats spread {spread:.4g}, at least the gain {gain:+.4g}",
            )
    if g.local_unreliable and g.basis == "local":
        confirm = next(
            ((k, v) for k in ("private", "vault", "public") if (v := g.elsewhere.get(k))), None
        )
        if confirm is None:
            # A leak can't be ruled out, and ruling it out is the check: until then the
            # local gain doesn't count.
            return Review(
                False,
                "leak not ruled out",
                f"locally {gain:+.4g}, but the local score stopped predicting the leaderboard "
                f"({g.local_unreliable}) and neither the round nor its parent has a "
                "leaderboard or vault score. Check: score both on the vault or the "
                "leaderboard; the gain counts if it shows there.",
            )
        else:
            where, (b, a, sd) = confirm
            there = _gain(b, a, g.maximize)
            if not sd:
                return Review(
                    False,
                    "leak not ruled out",
                    f"locally {gain:+.4g}; on the {where} score {there:+.4g}, but that score's "
                    f"noise isn't measured, so it can't confirm the gain, and the local score "
                    f"stopped predicting the leaderboard ({g.local_unreliable})",
                )
            bar = MARGIN_SDS * sd
            if there <= bar:
                return Review(
                    False,
                    "leak",
                    f"locally {gain:+.4g}, but on the {where} score {there:+.4g} "
                    + f"(within {MARGIN_SDS:g} sd = {bar:.4g})"
                    + f"; the local score stopped predicting the leaderboard: {g.local_unreliable}",
                )
    return Review(
        True,
        "no alternative explanation found",
        f"gain {gain:+.4g} on the {g.basis} score"
        + (f", beyond {MARGIN_SDS:g} sd of its noise ({sd:.4g})" if sd else ""),
        unchecked,
    )


# ---------------------------------------------------------------------------
# From a Kaggle project's records
# ---------------------------------------------------------------------------


def gain_of_round(art: Path, n: int) -> Gain | None:
    """The step a round made over its parent, with every piece of evidence RF has."""
    import contextlib
    import sqlite3

    from researchforge.kaggle import calibration, shakeup
    from researchforge.kaggle.submission import leaderboard_by_round, round_outputs
    from researchforge.kaggle.workspace import read_json

    db = art / "experiment_log.db"
    if not db.exists():
        return None
    with contextlib.closing(sqlite3.connect(f"file:{db}?mode=ro", uri=True)) as conn:
        rows = {
            r[0]: (r[1], r[2])
            for r in conn.execute(
                "select round_num, parent_round_num, full_metric from experiments "
                "where full_passed = 1 and full_metric is not null"
            )
        }
        all_parents = dict(conn.execute("select round_num, parent_round_num from experiments"))
    if n not in rows:
        return None
    parent_raw = all_parents.get(n)
    if parent_raw is None or int(parent_raw) not in rows:
        return None
    parent = int(parent_raw)
    meta = read_json(art / "competition_metadata.json", {}) or {}
    maximize = str(meta.get("metric_direction", "")).lower() != "minimize"
    out = round_outputs(art, n)
    raw_vault = out.get("vault")
    vault: dict[str, Any] = raw_vault if isinstance(raw_vault, dict) else {}
    raw_pvault = round_outputs(art, parent).get("vault")
    pvault: dict[str, Any] = raw_pvault if isinstance(raw_pvault, dict) else {}
    g = Gain(round=n, before=rows[parent][1], after=rows[n][1], maximize=maximize)
    if vault.get("status") == "contaminated":
        g.tampered = f"the vault saw R{n} read its held-back rows: {vault.get('reason', '')}"[:200]
    if vault.get("status") == "measured" and pvault.get("status") == "measured":
        g.elsewhere["vault"] = (
            float(pvault["vault"]),
            float(vault["vault"]),
            float(vault["noise"]) if vault.get("noise") else None,
        )
    lb = leaderboard_by_round(art)
    if lb.get(n, {}).get("public") is not None and lb.get(parent, {}).get("public") is not None:
        n_ = shakeup.noise(art)
        g.elsewhere["public"] = (
            float(lb[parent]["public"]),
            float(lb[n]["public"]),
            float(n_["value"]) if n_.get("kind") == "estimate" else None,
        )
    if vault.get("noise"):
        g.noise, g.noise_source = None, ""  # the vault's noise is for vault scores, not local
    spread = out.get("metric_spread")
    if isinstance(spread, (int, float)) and spread > 0:
        g.noise, g.noise_source = float(spread), "the spread the run printed"
    fire = calibration.evaluate(art)
    if fire is not None:
        g.local_unreliable = fire.summary
    return g


def review_round(art: Path, n: int) -> Review | None:
    g = gain_of_round(art, n)
    return review(g) if g is not None else None


def as_record(r: Review) -> dict[str, Any]:
    return {
        "kept": r.kept,
        "explanation": r.explanation,
        "check": r.check,
        "unchecked": r.unchecked,
    }
