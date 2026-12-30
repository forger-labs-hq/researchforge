"""Final-pick assistant (roadmap 1.7): which two submissions to select as finals.

Kaggle scores the finals on the private set, which no submission was tuned against.
The public best is often a lucky draw: ARC-AGI-3's highest public score (32.51, "harvest
v5" on 30 Oct) scored 25.02 private, while the baseline reproduction it "beat"
(21.06 public, 1 Oct) scored 29.18. Every new public best after that baseline beat
the previous one by less than the leaderboard's own noise (sd 4.27, from the same
configuration submitted five times).

Pick 1, best first:

1. **Vault:** among submitted rounds with an honest vault score (``kaggle.vault``), the
   best one; among those within the vault's noise of it, the least tuned (earliest).
2. **Leaderboard noise:** with the leaderboard's noise measured (``score_audit.lb_noise``),
   the last new public best whose gain beat that noise, or that came at a score level
   the noise wasn't measured at. Every later "best" is a public-only gain and is
   flagged: when nothing beats the noise, keep the least tuned.
3. Otherwise the best public score, flagged "noise unknown".

Pick 2 hedges: the same choice made among the other families (a round's lineage in
the experiment log, else the description's version tag or words), so one wrong idea
can't sink both finals.

It only suggests. The person selects the finals on Kaggle.
"""

from __future__ import annotations

import math
import re
import sqlite3
from contextlib import closing
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from researchforge.kaggle.workspace import read_json

_ROUND = re.compile(r"\bR(\d+)\b|\bround_(\d+)\b")
_VERSION = re.compile(r"(?i)\bv(\d+)\b")
_FILLER = {
    "final",
    "daily",
    "endgame",
    "submit",
    "submission",
    "retry",
    "rerun",
    "fix",
    "the",
    "and",
    "of",
    "on",
    "with",
}


@dataclass
class Entry:
    date: str
    description: str
    public: float
    private: float | None = None
    round: int | None = None
    family: str = ""
    vault: float | None = None
    vault_noise: float | None = None


@dataclass
class Picks:
    basis: str  # "vault" | "leaderboard noise" | "public (noise unknown)"
    first: Entry | None
    second: Entry | None
    public_only: list[Entry] = field(default_factory=list)  # bests that didn't beat the noise
    notes: list[str] = field(default_factory=list)


def family_of(description: str, lineage: dict[int, int | None] | None = None) -> str:
    """A submission's family: its round's root in the experiment log, else words."""
    m = _ROUND.search(description)
    if m:
        num = int(m.group(1) or m.group(2))
        seen: set[int] = set()
        while lineage and lineage.get(num) is not None and num not in seen:
            seen.add(num)
            num = int(lineage[num])  # type: ignore[arg-type]
        return f"R{num}"
    v = _VERSION.search(description)
    if v:
        return f"v{v.group(1)}"
    words = [w for w in re.findall(r"[a-z]+", description.lower()) if w not in _FILLER]
    return " ".join(words[:3]) or "(no description)"


def _better(a: float, b: float, maximize: bool) -> bool:
    return a > b if maximize else a < b


def _anchor(entries: list[Entry], sd: float, maximize: bool) -> tuple[Entry, list[Entry]]:
    """The last new best that beat the noise (or that the noise can't judge); later bests."""
    from researchforge.execution.noise import MARGIN_SDS

    margin = MARGIN_SDS * sd
    anchor = entries[0]
    best = entries[0]
    after: list[Entry] = []
    for e in entries[1:]:
        if not _better(e.public, best.public, maximize):
            continue
        gain = abs(e.public - best.public)
        if gain > margin:
            anchor, after = e, []
        else:
            after.append(e)
        best = e
    return anchor, after


def _by_vault(entries: list[Entry], maximize: bool) -> Entry | None:
    vaulted = [e for e in entries if e.vault is not None]
    if not vaulted:
        return None
    top = (max if maximize else min)(vaulted, key=lambda e: e.vault or 0.0)
    noise = max((e.vault_noise or 0.0) for e in vaulted)
    close = [e for e in vaulted if abs((e.vault or 0.0) - (top.vault or 0.0)) <= noise]
    return min(close, key=lambda e: e.date)  # least tuned: the earliest of the ties


def suggest(entries: list[Entry], noise_sd: float | None, *, maximize: bool = True) -> Picks:
    scored = sorted((e for e in entries if math.isfinite(e.public)), key=lambda e: e.date)
    if not scored:
        return Picks("none", None, None, notes=["no submission has a public score yet"])

    def choose(pool: list[Entry]) -> tuple[Entry | None, list[Entry], str]:
        if not pool:
            return None, [], ""
        v = _by_vault(pool, maximize)
        if v is not None:
            return v, [], "vault"
        if noise_sd and noise_sd > 0:
            a, after = _anchor(pool, noise_sd, maximize)
            return a, after, "leaderboard noise"
        best = (max if maximize else min)(pool, key=lambda e: e.public)
        return best, [], "public (noise unknown)"

    first, public_only, basis = choose(scored)
    picks = Picks(basis, first, None, public_only)
    if first is None:
        return picks
    others = [e for e in scored if e.family != first.family]
    if others:
        # The same choice, family by family: each family's own pick, then the best of those.
        reps = []
        for fam in {e.family for e in others}:
            rep, _, _ = choose([e for e in others if e.family == fam])
            if rep is not None:
                reps.append(rep)
        if basis == "vault" and any(r.vault is not None for r in reps):
            picks.second = _by_vault(reps, maximize)
        else:
            picks.second = (max if maximize else min)(reps, key=lambda e: e.public)
    else:
        picks.notes.append("every submission is one family: there is nothing to hedge with")
    if basis == "public (noise unknown)":
        picks.notes.append(
            "the leaderboard's noise isn't measured (no configuration submitted more than "
            "once, no vault score), so the best public score is only the best guess"
        )
    if public_only:
        picks.notes.append(
            f"{len(public_only)} later public best(s) beat the pick by less than the "
            "leaderboard's noise: public-only gains, likely luck"
        )
    return picks


# ---------------------------------------------------------------------------
# From a project folder
# ---------------------------------------------------------------------------


def _num(v: Any) -> float | None:
    try:
        f = float(str(v))
    except (TypeError, ValueError):
        return None
    return f if math.isfinite(f) else None


def _lineage(artifacts_dir: Path) -> dict[int, int | None]:
    db = artifacts_dir / "experiment_log.db"
    if not db.exists():
        return {}
    try:
        with closing(sqlite3.connect(f"file:{db}?mode=ro", uri=True)) as conn, conn:
            rows = conn.execute("SELECT round_num, parent_round_num FROM experiments").fetchall()
    except sqlite3.Error:
        return {}
    return {int(r): (int(p) if p is not None else None) for r, p in rows}


def entries_from(raw: list[dict[str, Any]], artifacts_dir: Path | None = None) -> list[Entry]:
    lineage = _lineage(artifacts_dir) if artifacts_dir else {}
    outputs = read_json(artifacts_dir / "round_outputs.json", {}) if artifacts_dir else {}
    outputs = outputs if isinstance(outputs, dict) else {}
    out = []
    for x in raw:
        public = _num(x.get("publicscore", x.get("publicScore")))
        if public is None:
            continue
        desc = str(x.get("description") or "")
        m = _ROUND.search(desc)
        num = int(m.group(1) or m.group(2)) if m else None
        o = outputs.get(str(num)) if num is not None else None
        o = o if isinstance(o, dict) else {}
        v = o.get("vault")
        v = v if isinstance(v, dict) else {}
        honest = v.get("status") == "measured" and o.get("vault_held") is not False
        out.append(
            Entry(
                date=str(x.get("date") or ""),
                description=desc,
                public=public,
                private=_num(x.get("privatescore", x.get("privateScore"))),
                round=num,
                family=family_of(desc, lineage),
                vault=_num(v.get("vault")) if honest else None,
                vault_noise=_num(v.get("noise")) if honest else None,
            )
        )
    return out


def for_project(artifacts_dir: Path) -> Picks:
    """The suggestion for a competition, from its saved submissions and round records."""
    from researchforge.kaggle import vault
    from researchforge.score_audit import lb_noise

    snap = read_json(artifacts_dir / "submissions.json", {}) or {}
    raw = (
        [x for x in snap.get("submissions", []) if isinstance(x, dict)]
        if isinstance(snap, dict)
        else []
    )
    from researchforge.kaggle import shakeup

    noise = lb_noise.measure(lb_noise.scored(raw))
    sd = noise.sd if noise else None
    if sd is None:
        # The shake-up meter's measure: the vault's noise scaled to the public set (a floor
        # when the share isn't stated: the noise is at least that much).
        sd = shakeup.noise(artifacts_dir).get("value")
    picks = suggest(entries_from(raw, artifacts_dir), sd, maximize=vault.maximize_of(artifacts_dir))
    if shakeup._share(artifacts_dir)[0] == "none" and picks.first is not None:
        # No private split: the public score is the final one, so the best public is best.
        best = suggest(
            entries_from(raw, artifacts_dir), None, maximize=vault.maximize_of(artifacts_dir)
        )
        best.basis = "public (no private split: the public order is final)"
        best.notes = [n for n in best.notes if "isn't measured" not in n]
        return best
    return picks


# ---------------------------------------------------------------------------
# For the dashboard, the CLI and the reminder before the deadline
# ---------------------------------------------------------------------------

REMINDED_FILE = "final_picks_reminded.json"
REMIND_BEFORE_HOURS = 48


def _entry_view(e: Entry | None) -> dict[str, Any] | None:
    if e is None:
        return None
    return {
        "round": e.round,
        "description": e.description,
        "date": e.date,
        "public": e.public,
        "family": e.family,
        "vault": e.vault,
    }


def view(artifacts_dir: Path) -> dict[str, Any] | None:
    """What the dashboard shows; None for an ended competition or no scored submission."""
    from researchforge.kaggle import control

    if control.competition_ended(artifacts_dir) is not None:
        return None
    picks = for_project(artifacts_dir)
    if picks.first is None:
        return None
    return {
        "basis": picks.basis,
        "first": _entry_view(picks.first),
        "second": _entry_view(picks.second),
        "public_only": [_entry_view(e) for e in picks.public_only],
        "notes": picks.notes,
    }


def describe(picks: Picks) -> list[str]:
    """The suggestion in a few plain lines."""
    if picks.first is None:
        return ["No final picks yet: " + "; ".join(picks.notes)]

    def name(e: Entry) -> str:
        what = f"R{e.round}" if e.round is not None else repr(e.description[:50])
        score = f"public {e.public:g}" + (f", vault {e.vault:g}" if e.vault is not None else "")
        return f"{what} ({score}; family {e.family})"

    lines = [f"Pick 1: {name(picks.first)}, chosen by {picks.basis}."]
    if picks.second is not None:
        lines.append(f"Pick 2: {name(picks.second)}, the best of another family, as a hedge.")
    lines += [f"Note: {n}" for n in picks.notes]
    lines.append(
        "Select them on the competition's Submissions page on Kaggle; nothing is changed here."
    )
    return lines


def remind(artifacts_dir: Path) -> str:
    """One alert with the suggestion, 48 hours before the deadline (monitor step)."""
    from datetime import UTC, datetime

    from researchforge.kaggle import control
    from researchforge.kaggle.workspace import atomic_write_json

    if (artifacts_dir / REMINDED_FILE).exists():
        return ""
    meta = read_json(artifacts_dir / "competition_metadata.json", {}) or {}
    raw = str(meta.get("deadline") or "").strip() if isinstance(meta, dict) else ""
    try:
        deadline = datetime.fromisoformat(raw.replace("Z", "+00:00"))
    except ValueError:
        return ""
    if deadline.tzinfo is None:
        deadline = deadline.replace(tzinfo=UTC)
    left = (deadline - datetime.now(UTC)).total_seconds() / 3600
    if not 0 < left <= REMIND_BEFORE_HOURS:
        return ""
    picks = for_project(artifacts_dir)
    if picks.first is None:
        return ""
    slug = artifacts_dir.name.removeprefix(".overnight_")
    control.notify(
        artifacts_dir,
        "alert",
        (f"{slug} closes in {left:.0f} h. Suggested finals: " + " ".join(describe(picks)[:2]))[
            :300
        ],
        priority="high",
    )
    atomic_write_json(
        artifacts_dir / REMINDED_FILE,
        {"at": datetime.now(UTC).isoformat(timespec="seconds"), "lines": describe(picks)},
    )
    return "final-pick reminder sent"
