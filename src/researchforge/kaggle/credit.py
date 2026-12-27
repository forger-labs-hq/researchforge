"""The credit split (roadmap 2.2): how much of the best score is RF's own work.

For the best *trusted* score (a private score once Kaggle shows them, else the vault's,
else the public score with its noise, else the local score), ResearchForge walks that
round's line back through its parents. Each step is a round, sided as in the
diagnosis: public work (it brings in a notebook no ancestor used), mixed (it refreshes
or merges public outputs alongside its own change), or own. RF's own part is the sum of
its own steps that beat the noise; everything else belongs to the public base.

It writes the one sentence the dashboard, the close report and posts use (decision
G2-B): "Best 0.370 private (R184): public work. RF's own changes on its line added
+0.000." RF's best own change elsewhere is reported apart, with its noise bar.
"""

from __future__ import annotations

import contextlib
import sqlite3
from pathlib import Path
from typing import Any

from researchforge.kaggle.workspace import read_json

BASIS_ORDER = ("private", "vault", "public", "local")


def _minimize(art: Path) -> bool:
    meta = read_json(art / "competition_metadata.json", {}) or {}
    return str((meta if isinstance(meta, dict) else {}).get("metric_direction", "")) == "minimize"


def _rounds(art: Path) -> dict[int, dict[str, Any]]:
    db = art / "experiment_log.db"
    if not db.exists():
        return {}
    try:
        with contextlib.closing(sqlite3.connect(f"file:{db}?mode=ro", uri=True)) as conn:
            conn.row_factory = sqlite3.Row
            rows = conn.execute(
                "select round_num, parent_round_num, patch_description, source_credit, "
                "full_passed, full_metric from experiments order by round_num"
            ).fetchall()
    except sqlite3.Error:
        return {}
    return {int(r["round_num"]): dict(r) for r in rows}


def trusted_scores(art: Path, rounds: dict[int, dict[str, Any]]) -> dict[str, dict[int, float]]:
    """Each round's score on every basis that has one."""
    from researchforge.kaggle.close_report import scored_submissions
    from researchforge.kaggle.submission import leaderboard_by_round

    out: dict[str, dict[int, float]] = {b: {} for b in BASIS_ORDER}
    for s in scored_submissions(art):
        if s.round_num is not None:
            out["private"][s.round_num] = s.private
    outputs = read_json(art / "round_outputs.json", {}) or {}
    for k, v in outputs.items() if isinstance(outputs, dict) else []:
        vault = v.get("vault") if isinstance(v, dict) else None
        if str(k).isdigit() and isinstance(vault, dict) and vault.get("status") == "measured":
            with contextlib.suppress(TypeError, ValueError):
                out["vault"][int(k)] = float(vault["vault"])
    for n, v in leaderboard_by_round(art).items():
        if v.get("public") is not None:
            out["public"][n] = float(v["public"])
    for n, r in rounds.items():
        if r["full_passed"] and r["full_metric"] is not None:
            out["local"][n] = float(r["full_metric"])
    return out


def noise_of(art: Path, basis: str) -> float | None:
    """The noise of a score on ``basis``: the leaderboard's measured noise for public
    and private scores, the vault's own for vault scores; None when unknown."""
    if basis in ("public", "private"):
        from researchforge.score_audit import lb_noise

        raw = (read_json(art / "submissions.json", {}) or {}).get("submissions") or []
        measured = lb_noise.measure(lb_noise.scored(raw))
        return float(measured.sd) if measured is not None else None
    if basis == "vault":
        outputs = read_json(art / "round_outputs.json", {}) or {}
        noises = [
            float(v["vault"]["noise"])
            for v in (outputs.values() if isinstance(outputs, dict) else [])
            if isinstance(v, dict)
            and isinstance(v.get("vault"), dict)
            and isinstance(v["vault"].get("noise"), (int, float))
        ]
        return max(noises) if noises else None
    return None


def _exact(scores: dict[str, dict[int, float]]) -> bool:
    """Kaggle scored the submitted rounds exactly as they scored here: an exact score.

    Kaggle shows more digits than the log keeps (22.1080862078 vs 22.1080862), and one
    broken submission (Squares R313: 22.566 on Kaggle, 22.087 here) doesn't make a noisy
    metric of an exact one, so 90% of the pairs must agree.
    """
    pairs = [(scores["local"][n], p) for n, p in scores["public"].items() if n in scores["local"]]
    agree = sum(1 for a, b in pairs if abs(a - b) <= 1e-6 * max(1.0, abs(b)))
    return len(pairs) >= 2 and agree >= 0.9 * len(pairs)


def is_exact(art: Path) -> bool:
    """Whether Kaggle scores this competition exactly as RF does (see ``_exact``)."""
    return _exact(trusted_scores(art, _rounds(art)))


def split(art: Path) -> dict[str, Any] | None:
    """The credit split of the best trusted score, or None with nothing scored."""
    from researchforge.kaggle.diagnosis import new_public_sources, recorded_split, side_of

    minimize = _minimize(art)
    rounds = _rounds(art)
    scores = trusted_scores(art, rounds)
    basis = next((b for b in BASIS_ORDER if scores[b]), None)
    if basis is None:
        return None
    pick = min if minimize else max
    best = pick(scores[basis], key=lambda n: scores[basis][n])
    exact = _exact(scores)
    noise = 0.0 if exact else noise_of(art, basis)
    fresh = new_public_sources(art, list(rounds.values()))
    logs: dict[int, str | None] = {}
    local = scores["local"]

    def gain_of(n: int) -> float | None:
        parent = rounds[n]["parent_round_num"]
        if n not in local or parent not in local:
            return None
        return local[parent] - local[n] if minimize else local[n] - local[parent]

    # The line: the best round and its ancestors, oldest first.
    line, n, seen = [], best, set()
    while n in rounds and n not in seen:
        seen.add(n)
        line.append(n)
        n = rounds[n]["parent_round_num"]
    line.reverse()
    mixed_rounds: list[int] = []
    steps, added = [], {"own": 0.0, "mixed": 0.0, "public": 0.0}
    for cur in line:
        side = side_of(art, rounds[cur], fresh, logs)
        gain = gain_of(cur)
        beats = gain is not None and gain > (noise or 0.0)
        split = recorded_split(art, cur)
        if beats and split is not None:  # recorded amounts: exact, a mixed round split too
            added["public"] += split["public"]
            added["own"] += split["own"]
        elif beats and gain is not None:
            added[side] += gain
            if side == "mixed":
                mixed_rounds.append(cur)
        steps.append({"round": cur, "side": side, "gain": gain, "beats_noise": beats})
    # RF's best own change anywhere: the own round that added most over its parent.
    own_gains = {
        m: g
        for m in rounds
        if side_of(art, rounds[m], fresh, logs) == "own" and (g := gain_of(m)) is not None and g > 0
    }
    best_own = None
    if own_gains:
        m = max(own_gains, key=lambda k: own_gains[k])
        best_own = {
            "round": m,
            "gain": own_gains[m],
            "from": local[rounds[m]["parent_round_num"]],
            "to": local[m],
            "beats_noise": own_gains[m] > (noise or 0.0),
        }
    out = {
        "best": {"round": best, "score": scores[basis][best], "basis": basis, "noise": noise},
        "line": steps,
        "own_added": added["own"],
        "mixed_added": added["mixed"],
        "mixed_rounds": mixed_rounds,
        "public_work": added["own"] == 0.0 and added["mixed"] == 0.0,
        "best_own": best_own,
        "exact": exact,
    }
    out["sentence"] = sentence(out)
    return out


def _fmt(v: float, fine: bool = False) -> str:
    if abs(v) >= 1000:
        return f"{v:,.0f}"
    return f"{v:.7f}" if fine else f"{v:.4f}"


def _delta(v: float, scale: float) -> str:
    """A gain at the precision its score needs (+2 instructions, +0.0012 AUC, +2.7e-06)."""
    if abs(scale) >= 1000:
        return f"{v:+,.0f}"
    if v and abs(v) < 1e-4:
        return f"{v:+.1e}"
    return f"{v:+.4f}"


def sentence(s: dict[str, Any]) -> str:
    """The one wording used everywhere (G2-B)."""
    b = s["best"]
    if s["exact"]:
        bar = ", an exact score"
    elif b["noise"]:
        bar = f" ± {_fmt(b['noise'])}"
    else:
        bar = ", noise not measured"
    who = (
        "public work plus RF's own changes"
        if s["own_added"] > 0
        else "public work, with some rounds mixing in RF's own"
        if s["mixed_added"] > 0
        else "public work"
    )
    text = (
        f"Best {_fmt(b['score'])} {b['basis']}{bar} (R{b['round']}): {who}. RF's own changes "
        f"on its line added {_delta(s['own_added'], b['score'])}"
    )
    if s["mixed_added"]:
        which = ", ".join(f"R{n}" for n in s.get("mixed_rounds", [])[:4])
        more = len(s.get("mixed_rounds", [])) - 4
        which += f" and {more} more" if more > 0 else ""
        text += (
            f". Earlier on the line, rounds that mixed public outputs with RF's own change "
            f"({which}) added {_delta(s['mixed_added'], b['score'])}, split unknown"
        )
    text += "."
    if not s["exact"] and not b["noise"] and (s["own_added"] or s["mixed_added"]):
        text += " With the noise not measured, those gains can't be told from luck."
    o = s["best_own"]
    if o:
        text += (
            f" RF's best own change: R{o['round']}, {_delta(o['gain'], b['score'])} over its "
            f"parent ({_fmt(o['from'], o['gain'] < 1e-4)} → "
            f"{_fmt(o['to'], o['gain'] < 1e-4)} locally)."
        )
    else:
        text += " No change of RF's own has improved on its parent yet."
    return text
