"""Shake-up meter (roadmap 1.6): will the final order differ from the public board?

The public leaderboard scores a share of the test set; the private one, which decides
the competition, scores the rest. When the top teams sit closer together than a
public score's own noise, their order is mostly chance and the private reveal
reshuffles it ("lead 0.004, noise ~0.02: expect movement").

The board: the top entries of Kaggle's public leaderboard (team names and scores,
nothing else), read at most every 12 hours into ``leaderboard_top.json``.

A public score's noise, best first:

1. **Measured:** the same round submitted more than once (``score_audit.lb_noise``).
2. **From the vault:** the vault's bootstrap noise on its ``n`` held-back rows, scaled
   to the public set's size: ``noise * sqrt(n / n_public)``. With the public share
   stated by the competition, that is an estimate. Without it, the public set is at
   most the whole test set, so it gives a floor: the noise is at least this much.
3. **A sampling bound** for scores between 0 and 1 when the share is stated:
   ``0.5 / sqrt(n_public)``, a ceiling.

What it can say follows from that: a spread inside a floor means movement is coming
whatever the share; a spread far beyond a ceiling means the order should hold; in
between, or with no noise known, it shows the spreads and says it can't tell. A
competition with no public/private split has no shake-up at all.
"""

from __future__ import annotations

import math
import re
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

from researchforge.kaggle.workspace import atomic_write_json, read_json

BOARD_FILE = "leaderboard_top.json"
REFRESH = timedelta(hours=12)
TOP = 10

_SNIPPET = """
import json, sys
from kaggle.api.kaggle_api_extended import KaggleApi
api = KaggleApi()
api.authenticate()
rows = api.competition_leaderboard_view(sys.argv[1]) or []
print("RF_BOARD=" + json.dumps([[str(r.team_name), str(r.score)] for r in rows]))
"""


def fetch(slug: str) -> list[tuple[str, float]] | None:
    """The public board's top entries as (team, score), best first; None if unreadable."""
    from researchforge.kaggle.competition_reader import run_on_kaggle_python

    out = run_on_kaggle_python(_SNIPPET, slug, timeout=90)
    line = next((ln for ln in out.splitlines() if ln.startswith("RF_BOARD=")), "")
    if not line:
        return None
    import json

    try:
        raw = json.loads(line[len("RF_BOARD=") :])
    except ValueError:
        return None
    board = []
    for team, score in raw:
        try:
            board.append((str(team), float(score)))
        except (TypeError, ValueError):
            continue
    return board


def refresh(artifacts_dir: Path) -> str:
    """Read the board again when the saved one is over 12 hours old (monitor step)."""
    from researchforge.kaggle import control

    if control.competition_ended(artifacts_dir) is not None:
        return ""  # the final board is the private one; nothing left to predict
    saved = read_json(artifacts_dir / BOARD_FILE, {}) or {}
    try:
        age = datetime.now() - datetime.fromisoformat(str(saved.get("fetched_at")))
    except ValueError:
        age = REFRESH
    if isinstance(saved, dict) and age < REFRESH:
        return ""
    slug = artifacts_dir.name.removeprefix(".overnight_")
    board = fetch(slug)
    if not board:
        return ""
    atomic_write_json(
        artifacts_dir / BOARD_FILE,
        {"fetched_at": datetime.now().isoformat(timespec="seconds"), "rows": board[:50]},
    )
    return f"public board read: {len(board)} entries"


def _share(artifacts_dir: Path) -> tuple[str, float | None]:
    """("none" | "stated" | "unknown", the public fraction when stated)."""
    cached = read_json(artifacts_dir / "public_share.json", {}) or {}
    quote = str(cached.get("quote") or "") if isinstance(cached, dict) else ""
    if cached.get("status") == "stated" and re.search(r"\bno\b[^.]*\b(split|private)", quote, re.I):
        return "none", None
    found = re.search(r"(\d{1,3}(?:\.\d+)?)\s*%", quote)
    if cached.get("status") == "stated" and found and 0 < float(found.group(1)) < 100:
        return "stated", float(found.group(1)) / 100
    return "unknown", None


def _test_rows(artifacts_dir: Path) -> int | None:
    outputs = read_json(artifacts_dir / "round_outputs.json", {}) or {}
    rows: list[int] = []
    for o in outputs.values() if isinstance(outputs, dict) else []:
        if not isinstance(o, dict):
            continue
        vault = o.get("vault")
        v: dict[str, Any] = vault if isinstance(vault, dict) else {}
        for n in (v.get("test_rows"), o.get("submission_rows")):
            if isinstance(n, int) and n > 0:
                rows.append(n)
    return max(rows) if rows else None


def _vault_noise(artifacts_dir: Path) -> tuple[float, int] | None:
    """The latest measured vault's (noise, held-back rows)."""
    outputs = read_json(artifacts_dir / "round_outputs.json", {}) or {}
    best = None
    for key, o in outputs.items() if isinstance(outputs, dict) else []:
        v = o.get("vault") if isinstance(o, dict) else None
        if not isinstance(v, dict) or v.get("status") != "measured" or not str(key).isdigit():
            continue
        usable = isinstance(v.get("noise"), int | float) and isinstance(v.get("n"), int)
        if usable and v["n"] and (best is None or int(key) > best[0]):
            best = (int(key), float(v["noise"]), int(v["n"]))
    return (best[1], best[2]) if best else None


def noise(artifacts_dir: Path) -> dict[str, Any]:
    """A public score's noise: ``{"value", "kind": estimate|floor|ceiling, "source"}`` or {}."""
    from researchforge.score_audit import lb_noise

    snap = read_json(artifacts_dir / "submissions.json", {}) or {}
    raw = snap.get("submissions", []) if isinstance(snap, dict) else []
    measured = lb_noise.measure(lb_noise.scored([x for x in raw if isinstance(x, dict)]))
    if measured is not None and measured.sd > 0:
        return {
            "value": measured.sd,
            "kind": "estimate",
            "source": "the same round submitted more than once",
        }
    split, fraction = _share(artifacts_dir)
    rows = _test_rows(artifacts_dir)
    vault = _vault_noise(artifacts_dir)
    if vault and rows:
        sd, n = vault
        if split == "stated" and fraction:
            public_n = max(rows * fraction, 1.0)
            return {
                "value": sd * math.sqrt(n / public_n),
                "kind": "estimate",
                "source": f"the vault's noise scaled to the public {fraction:.0%} of the test set",
            }
        return {
            "value": sd * math.sqrt(n / rows),
            "kind": "floor",
            "source": (
                "the vault's noise scaled to the whole test set: the public share isn't "
                "stated, so this is the least the noise can be"
            ),
        }
    if split == "stated" and fraction and rows:
        return {
            "value": 0.5 / math.sqrt(rows * fraction),
            "kind": "ceiling",
            "source": f"the most a 0–1 score can vary on {rows * fraction:,.0f} public rows",
        }
    return {}


def _n(v: float) -> str:
    return f"{v:.4f}" if abs(v) < 100 else f"{v:,.1f}"


def meter(artifacts_dir: Path) -> dict[str, Any] | None:
    """What the dashboard shows; None without a saved board."""
    saved = read_json(artifacts_dir / BOARD_FILE, {}) or {}
    rows = saved.get("rows") if isinstance(saved, dict) else None
    if not isinstance(rows, list) or len(rows) < 2:
        return None
    scores = [float(r[1]) for r in rows[:TOP] if isinstance(r, list | tuple) and len(r) == 2]
    if len(scores) < 2:
        return None
    lead, spread = abs(scores[0] - scores[1]), abs(scores[0] - scores[-1])
    out: dict[str, Any] = {
        "fetched_at": saved.get("fetched_at"),
        "top": scores[0],
        "lead": lead,
        "spread": spread,
        "teams": len(scores),
    }
    split, _ = _share(artifacts_dir)
    if split == "none":
        out["verdict"] = "none, this competition has no private split"
        out["level"] = "none"
        return out
    n = noise(artifacts_dir)
    out["noise"] = n
    top = f"top {len(scores)} within {_n(spread)}, lead {_n(lead)}"
    if not n:
        out["level"] = "unknown"
        out["verdict"] = f"{top}; the noise isn't measurable yet (no vault score or repeat)"
        return out
    v, kind = float(n["value"]), n["kind"]
    approx = {"estimate": "~", "floor": "≥ ", "ceiling": "≤ "}[kind]
    head = f"{top}, noise {approx}{_n(v)}"
    if spread < v and kind in ("estimate", "floor"):
        out["level"] = "movement"
        out["verdict"] = f"{head}: expect movement at the private reveal"
    elif spread > 3 * v and kind in ("estimate", "ceiling"):
        out["level"] = "stable"
        out["verdict"] = f"{head}: the order should hold"
    elif kind == "estimate":
        out["level"] = "some"
        out["verdict"] = f"{head}: some movement likely"
    else:
        out["level"] = "unknown"
        out["verdict"] = f"{head}: can't tell without the public share"
    return out
