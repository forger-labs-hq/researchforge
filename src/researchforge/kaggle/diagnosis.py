"""A sealed diagnosis: where a Kaggle project stands, why, and what it will test next.

``researchforge kaggle diagnose <competition>`` writes ``diagnosis-vN.md`` and
``diagnosis-vN.json`` into the project folder from ResearchForge's own records, prints
the sha256 of the .md and appends it to ``diagnoses.jsonl``. A version is never written
over: running it again makes the next one. The hash is of the file's bytes, so anyone
can check it (``shasum -a 256 diagnosis-v1.md``) after the file is shared.

It exists so a plan can be committed to before it is tested: publish the hash first,
the file later. Every number in it comes from a record and says which:

1. **Starting point:** the best score, how it was reached (2.1's provenance), and how
   much of the gain since the first scored round came from public work versus RF's own
   changes.
2. **Bottlenecks** (3–5, ranked by estimated gain): each with a point estimate and a
   range, how it was derived, a confidence, and whether fixing it is a new capability or
   more of what the project already does. Estimates come from the leaderboard (what
   others reached), the project's own per-round yield, public notebooks ahead of it, and
   bounds its rounds printed (e.g. Santa's per-puzzle slack).
3. **Proposed changes** (at most 2): the top untested ideas in RF's ranked pool, each
   with its cheapest decisive experiment, a budget and a kill criterion.
4. **Sources:** the external notebooks, datasets and idea sources the records cite.

Only derived records are read (the experiment log read-only, the watchers' JSON, the
rounds' logs); no competition rows.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import re
import sqlite3
import statistics
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from researchforge import __version__
from researchforge.kaggle.workspace import read_json

LEDGER = "diagnoses.jsonl"
FORMAT = 1
MAX_BOTTLENECKS = 5
MAX_CHANGES = 2
CAPABILITY = {"new": "a new capability", "overlaps": "overlaps what the project already does"}


# ---------------------------------------------------------------------------
# Records
# ---------------------------------------------------------------------------


def _minimize(art: Path) -> bool:
    meta = read_json(art / "competition_metadata.json", {}) or {}
    return str(meta.get("metric_direction", "")).lower() == "minimize"


def _better(a: float, b: float, minimize: bool) -> bool:
    return a < b if minimize else a > b


def _rounds(art: Path) -> list[dict[str, Any]]:
    db = art / "experiment_log.db"
    if not db.exists():
        return []
    try:
        with contextlib.closing(sqlite3.connect(f"file:{db}?mode=ro", uri=True)) as conn:
            conn.row_factory = sqlite3.Row
            return [
                dict(r)
                for r in conn.execute(
                    "select round_num, parent_round_num, patch_description, source_credit, "
                    "full_passed, full_metric, full_duration, started_at from experiments "
                    "order by round_num"
                )
            ]
    except sqlite3.Error:
        return []


def _scored(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [r for r in rows if r["full_passed"] and r["full_metric"] is not None]


def _gain(before: float, after: float, minimize: bool) -> float:
    """How much better ``after`` is than ``before`` (positive = better)."""
    return before - after if minimize else after - before


def _num(v: float | None) -> str:
    if v is None:
        return "?"
    if float(v).is_integer() and abs(v) >= 100:
        return f"{int(v):,}"
    return f"{v:.4g}"


_FILE = re.compile(r"\.(py|csv|json|txt|parquet|sh|md)$")


def _known_refs(art: Path) -> set[str]:
    board = read_json(art / "kernel_board.json", {}) or {}
    return (
        {str(r.get("ref")) for r in board.get("rows", []) if isinstance(r, dict)}
        if isinstance(board, dict)
        else set()
    )


def _notebooks(text: str, known: set[str]) -> set[str]:
    """Kaggle notebooks a credit names. A file path (round_scripts/x.py) or a folder
    (closure/build) is not one: a notebook's slug is hyphenated from its title, unless
    the kernel board knows it."""
    from researchforge.kaggle import provenance

    return {
        s
        for s in provenance.public_notebooks(text)
        if not _FILE.search(s) and ("-" in s.split("/", 1)[1] or s in known)
    }


def new_public_sources(art: Path, rows: list[dict[str, Any]]) -> dict[int, list[str]]:
    """Per round, the public notebooks it brings in that none of its ancestors used.

    A credit names everything a round builds on ("Built on R1 <notebook>"), so naming a
    notebook is lineage, not adoption. A round adopts public work when it adds one; a
    round recorded at creation as a public rerun or blend adopts its sources.
    """
    from researchforge.kaggle import provenance

    prov = provenance.table(art)
    known = _known_refs(art)
    by_num = {r["round_num"]: r for r in rows}
    used: dict[int, set[str]] = {}
    out: dict[int, list[str]] = {}
    for r in rows:  # round order: parents come first
        n = r["round_num"]
        e = prov.get(n, {})
        named = _notebooks(r["source_credit"] or "", known)
        if e.get("by") == "creation" and e.get("kind") != "own_change":
            named |= set(e.get("sources") or [])
        refs = {int(m) for m in re.findall(r"\bR(\d+)\b", r["source_credit"] or "")}
        if r["parent_round_num"] is not None:
            refs.add(int(r["parent_round_num"]))
        before: set[str] = set()
        for a in refs:
            if a in by_num and a != n:
                before |= used.get(a, set())
        out[n] = sorted(named - before)
        if e.get("by") == "creation" and e.get("kind") == "own_change":
            out[n] = []
        used[n] = before | named
    return out


_REFRESH = re.compile(r"\b(pools?\s+refresh|refresh(?:ed|es)?|re-?merge|merges?|merged)\b", re.I)


_INHERITED = re.compile(
    r"\bbuilt on (?:R\d+\s*)?(?:[\w.-]+/[\w.-]+)?(?:\s*via R\d+)?"
    r"|\b(?:program\s+)?pools?\s+by\b[^;]*"
    r"|\b(?:from|on)\s+our\b[^;]*"
    r"|\bown\b[^;]*",
    re.I,
)
_OWN = re.compile(r"\b(?:our|own)\b", re.I)
_OUTSIDE_CODE = re.compile(
    r"\bCC[ -]BY\b|\bMIT\b|\bApache\b|\bGPL\b|licen[cs]e|code and data", re.I
)


def round_side(r: dict[str, Any], fresh: dict[int, list[str]]) -> str:
    """Whose work a round is: "public" (brings in a notebook no ancestor used, takes newer
    outputs of public work its credit names beyond the line it builds on, or uses outside
    code under a licence), "mixed" (public outputs refreshed or merged alongside its own
    change: one round's gain can't be split), or "own"."""
    from researchforge.kaggle.provenance import is_public_adoption

    credit = str(r.get("source_credit") or "")
    refreshed = bool(_REFRESH.search(f"{r.get('patch_description') or ''} {credit}"))
    if credit.strip().lower().startswith(("own", "our")):
        # The credit leads with RF's own method; what it names after is what it aimed at
        # or ran on ("Own slp.hop …; per-N gap targeting from <notebook>").
        return "mixed" if refreshed else "own"
    if fresh.get(r["round_num"]):
        return "public"
    if _OUTSIDE_CODE.search(credit) and _UNCHANGED.search(credit):
        return "public"  # someone's code run as published ("run unchanged", "re-run")
    if _OUTSIDE_CODE.search(credit):
        # An open-source tool (Ross Wade's sq_engine, CC BY 4.0) run on our own targets is
        # our search, like a library; its licence goes in the credit, not the split.
        credit = _OUTSIDE_CODE_PART.sub(" ", credit)
    own = bool(_OWN.search(credit))
    # Public pools are read again every round, and they improve between rounds: a round
    # that searches them can gain from them alone (Santa R11: our search saved 0, the
    # goodpjw2008 pool filled 2 puzzles). Without the log's split, that's at least mixed.
    pools = bool(_POOLS.search(credit))
    # What the credit names beyond what every round inherits: the line it builds on
    # ("Built on R1 <notebook> via R5"), the program pools it searches, its own earlier work.
    rest = _INHERITED.sub(" ", credit)
    rest = re.sub(r"\S+\.(?:py|csv|json|txt|parquet|sh|md|cpp)\b\)?", " ", rest).strip(" ;,.")
    names_public = bool(rest) and is_public_adoption(rest, "")
    if own:
        return "mixed" if names_public or refreshed or pools else "own"
    if names_public:  # a public idea, tool or newer outputs of public work
        return "public"
    return "mixed" if refreshed or pools else "own"


_POOLS = re.compile(r"\b(?:program\s+)?pools?\s+by\b", re.I)
_UNCHANGED = re.compile(r"\bunchanged\b|\bre-?run\b|\bverbatim\b", re.I)
_OUTSIDE_CODE_PART = re.compile(
    r"[^;]*(?:CC[ -]BY|MIT|Apache|GPL|licen[cs]e|code and data)[^;]*", re.I
)
SPLIT_FILE = "round_split.json"
_SPLIT_LINE = re.compile(r"^RF_SPLIT (\{.*\})\s*$", re.M)


def recorded_split(art: Path, n: int) -> dict[str, float] | None:
    """A round's split as recorded: ``round_split.json`` (``kaggle split``), else an
    ``RF_SPLIT {"public": …, "own": …}`` line its log printed. Gains are improvements
    (positive = better), in the metric's own units."""
    import json

    from researchforge.kaggle.workspace import read_json

    saved = read_json(art / SPLIT_FILE, {}) or {}
    entry = saved.get(str(n)) if isinstance(saved, dict) else None
    if isinstance(entry, dict):
        return {k: float(entry.get(k) or 0.0) for k in ("public", "own")}
    from researchforge.kaggle.benchmark_runner import kernel_log_text
    from researchforge.kaggle.submission import round_outputs

    ref = str(round_outputs(art, n).get("kernel_ref") or "").split("/")[-1]
    for log in sorted((art / "kernel_outputs" / ref).glob("*.log")) if ref else []:
        found = _SPLIT_LINE.findall(kernel_log_text(log))
        if found:
            try:
                data = json.loads(found[-1])
                return {k: float(data.get(k) or 0.0) for k in ("public", "own")}
            except (ValueError, TypeError, AttributeError):
                return None
    return None


def record_split(art: Path, n: int, public: float, own: float, note: str = "") -> None:
    from datetime import datetime

    from researchforge.kaggle.workspace import atomic_write_json, read_json

    saved = read_json(art / SPLIT_FILE, {}) or {}
    saved = saved if isinstance(saved, dict) else {}
    saved[str(n)] = {
        "public": public,
        "own": own,
        "note": note,
        "at": datetime.now().isoformat(timespec="seconds"),
    }
    atomic_write_json(art / SPLIT_FILE, saved)


def _side_from(split: dict[str, float]) -> str | None:
    pub, own = split["public"] > 0, split["own"] > 0
    return "mixed" if pub and own else "public" if pub else "own" if own else None


_SOURCE_LINE = re.compile(r"^\s*(?:frontier\s+)?source (\S+): improved/filled (\d+) puzzles", re.M)
_SAVED = re.compile(r"\bsaved (\d+)\b")


def log_side(art: Path, n: int, cache: dict[int, str | None] | None = None) -> str | None:
    """Whose work a round's gain was, from the split its own log prints, when it does.

    Santa's rounds print what each program pool filled ("source <pool>: improved/filled N
    puzzles") and what their own search saved ("… saved N"). The base fill (the first
    source, the parent's own output or the sample) isn't a gain. Public when only the
    pools improved, own when only the search did, mixed when both; None without the lines.
    """
    if cache is not None and n in cache:
        return cache[n]
    from researchforge.kaggle.benchmark_runner import kernel_log_text
    from researchforge.kaggle.submission import round_outputs

    recorded = recorded_split(art, n)
    if recorded is not None:
        side_rec = _side_from(recorded)
        if cache is not None:
            cache[n] = side_rec
        return side_rec
    side: str | None = None
    ref = str(round_outputs(art, n).get("kernel_ref") or "").split("/")[-1]
    logs = sorted((art / "kernel_outputs" / ref).glob("*.log")) if ref else []
    if logs:
        text = kernel_log_text(logs[0])
        sources = _SOURCE_LINE.findall(text)
        public = sum(
            int(k)
            for path, k in sources[1:]
            if "/rf-" not in path and "sample_submission" not in path
        )
        saved = [int(x) for x in _SAVED.findall(text)]
        if sources or saved:
            own = sum(saved)
            side = "mixed" if public and own else "public" if public else "own" if own else None
    if cache is not None:
        cache[n] = side
    return side


def side_of(
    art: Path, r: dict[str, Any], fresh: dict[int, list[str]], cache: dict[int, str | None]
) -> str:
    """The log's split when the round printed one, else the credit-text rule."""
    return log_side(art, int(r["round_num"]), cache) or round_side(r, fresh)


# ---------------------------------------------------------------------------
# 1. Starting point
# ---------------------------------------------------------------------------


def _credit_split(art: Path) -> dict[str, Any]:
    """The credit split's sentence, and the round and score it is about.

    The split is about the best *trusted* score (private, then vault, then public), so
    its round can differ from the best round in the records (Santa: R44 is best locally,
    R22 the best Kaggle scored). The diagnosis names both.
    """
    from researchforge.kaggle import credit

    try:
        split = credit.split(art)
    except Exception:  # context, never a reason for the diagnosis to fail
        return {}
    if not split:
        return {}
    best = split.get("best") or {}
    return {"sentence": split["sentence"], "round": best.get("round"), "basis": best.get("basis")}


def starting_point(art: Path, rows: list[dict[str, Any]], minimize: bool) -> dict[str, Any]:
    from researchforge.kaggle import provenance
    from researchforge.kaggle.submission import leaderboard_by_round

    scored = _scored(rows)
    if not scored:
        return {"best": None}
    prov = provenance.table(art)
    best = scored[0]
    for r in scored:
        if _better(r["full_metric"], best["full_metric"], minimize):
            best = r
    lb = {
        n: v["public"] for n, v in leaderboard_by_round(art).items() if v.get("public") is not None
    }
    # Gain attribution: each new best's step, by whether its round brought in public work.
    fresh = new_public_sources(art, rows)
    logs: dict[int, str | None] = {}
    steps = {"public": 0.0, "mixed": 0.0, "own": 0.0}
    record = None
    first = None
    step_rows = []
    for r in scored:
        m = float(r["full_metric"])
        if record is None:
            record, first = m, r
            continue
        if _better(m, record, minimize):
            g = _gain(record, m, minimize)
            side = side_of(art, r, fresh, logs)
            split = recorded_split(art, r["round_num"])
            if split is not None:
                steps["public"] += split["public"]
                steps["own"] += split["own"]
            else:
                steps[side] += g
            by = (
                f"split: public {_num(split['public'])}, own {_num(split['own'])}"
                if split is not None
                else side
            )
            step_rows.append({"round": r["round_num"], "gain": g, "by": by})
            record = m
    p = prov.get(best["round_num"], {})
    return {
        "best": {
            "round": best["round_num"],
            "local": best["full_metric"],
            "public_lb": lb.get(best["round_num"]),
            "title": best["patch_description"],
            "credit": best["source_credit"] or "",
            "provenance": p.get("kind"),
            "lineage": p.get("lineage"),
            "sources": p.get("sources", []),
        },
        "first": {"round": first["round_num"], "local": first["full_metric"]} if first else None,
        "gain_by": steps,
        "steps": step_rows,
        "rounds": {"total": len(rows), "scored": len(scored)},
        "provenance": provenance.summary(art),
        **_credit_fields(art),
    }


def _credit_label(s: dict[str, Any], b: dict[str, Any]) -> str:
    """Say which best the credit split is about when it isn't the one above."""
    n, basis = s.get("credit_round"), s.get("credit_basis")
    if n is None or n == b.get("round") or not basis:
        return "Credit split"
    if basis == "public" and b.get("public_lb") is None:
        why = f"R{b['round']} was never scored on Kaggle"
    elif basis == "public":
        why = f"R{b['round']}'s public score is worse"
    else:
        why = f"the most trusted score Kaggle or the vault gave, not R{b['round']}'s local one"
    return f"Credit split, on the best {basis} score (R{n}; {why})"


def _credit_fields(art: Path) -> dict[str, Any]:
    c = _credit_split(art)
    return {
        "credit": c.get("sentence", ""),
        "credit_round": c.get("round"),
        "credit_basis": c.get("basis"),
    }


# ---------------------------------------------------------------------------
# 2. Bottlenecks
# ---------------------------------------------------------------------------


def _leaderboard(art: Path) -> list[float]:
    top = read_json(art / "leaderboard_top.json", {}) or {}
    out = []
    for row in top.get("rows", []) if isinstance(top, dict) else []:
        with contextlib.suppress(TypeError, ValueError, IndexError):
            out.append(float(row[1]))
    return out


def _remaining_rounds(art: Path, rows: list[dict[str, Any]]) -> tuple[int, str]:
    """Rounds the project can still run: days left times its observed rounds per day."""
    meta = read_json(art / "competition_metadata.json", {}) or {}
    try:
        deadline = datetime.fromisoformat(str(meta.get("deadline")))
    except ValueError:
        return 0, "no deadline recorded"
    days_left = max(0.0, (deadline - datetime.now()).total_seconds() / 86400)
    active = sorted({str(r["started_at"] or "")[:10] for r in rows if r["started_at"]})
    per_day = len(rows) / len(active) if active else 0.0
    cap = (read_json(art / "auto_run.json", {}) or {}).get("max_rounds_per_day")
    if isinstance(cap, int) and cap > 0:
        per_day = min(per_day, cap)
    n = int(days_left * per_day)
    return n, (
        f"{days_left:.0f} days to the deadline × {per_day:.1f} rounds per active day so far "
        f"({len(rows)} rounds over {len(active)} days)"
    )


_FLOOR = re.compile(r"floor total (\d+); slack total (\d+)")
_QUANT = re.compile(r"slack quantiles p10=(\d+) p50=(\d+) p90=(\d+) max=(\d+)")
_HIST = re.compile(r"slack histogram: (\{[^}]*\})")
_PROVEN = re.compile(r"proven optimal by slack: (\{[^}]*\})")


def logged_bounds(art: Path) -> dict[str, Any] | None:
    """A lower bound on the score the rounds printed: Santa's floor and per-puzzle slack
    (program length minus target count), from the newest round log that has it."""
    from researchforge.kaggle.benchmark_runner import kernel_log_text

    outputs = read_json(art / "round_outputs.json", {}) or {}
    by_kernel = {
        str(v.get("kernel_ref", "")).split("/")[-1]: int(k)
        for k, v in (outputs.items() if isinstance(outputs, dict) else [])
        if isinstance(v, dict) and str(k).isdigit()
    }
    found: dict[str, Any] = {}
    logs = sorted((art / "kernel_outputs").glob("*/*.log"))
    for log in sorted(logs, key=lambda p: by_kernel.get(p.parent.name, -1), reverse=True):
        text = kernel_log_text(log)
        rnd = by_kernel.get(log.parent.name)
        where = f"{log.parent.name}.log" + (f" (R{rnd})" if rnd is not None else "")
        if "floor" not in found and (m := _FLOOR.search(text)):
            found["floor"] = {"floor": int(m.group(1)), "slack": int(m.group(2)), "from": where}
        if "quantiles" not in found and (m := _QUANT.search(text)):
            p10, p50, p90, mx = (int(x) for x in m.groups())
            found["quantiles"] = {"p10": p10, "p50": p50, "p90": p90, "max": mx, "from": where}
        if "histogram" not in found and (m := _HIST.search(text)):
            with contextlib.suppress(ValueError, SyntaxError):
                found["histogram"] = {"counts": _literal(m.group(1)), "from": where}
        if "proven" not in found and (m := _PROVEN.search(text)):
            with contextlib.suppress(ValueError, SyntaxError):
                found["proven"] = {"counts": _literal(m.group(1)), "from": where}
    return found or None


def _literal(text: str) -> dict[str, int]:
    import ast

    value = ast.literal_eval(text)
    return {str(k): int(v) for k, v in value.items()} if isinstance(value, dict) else {}


def _yield(
    art: Path, rows: list[dict[str, Any]], minimize: bool, own: bool
) -> tuple[list[float], list[int]]:
    """Per-round gain over the parent's score, for own changes or for public work."""
    fresh = new_public_sources(art, rows)
    logs: dict[int, str | None] = {}
    scored = _scored(rows)
    metric = {r["round_num"]: r["full_metric"] for r in scored}
    first = scored[0]["round_num"] if scored else None
    gains, nums = [], []
    for r in scored:
        side = side_of(art, r, fresh, logs)
        if side == "mixed":
            continue  # neither line: its gain can't be split
        is_own = side == "own"
        parent = r["parent_round_num"]
        if is_own != own or parent not in metric:
            continue
        if not own and parent == first and r["round_num"] != first:
            continue  # the first step off the starting round: getting started, not a trend
        gains.append(max(0.0, _gain(float(metric[parent]), float(r["full_metric"]), minimize)))
        nums.append(r["round_num"])
    return gains, nums


def bottlenecks(
    art: Path, rows: list[dict[str, Any]], start: dict[str, Any], minimize: bool
) -> list[dict[str, Any]]:
    best = (start.get("best") or {}).get("public_lb") or (start.get("best") or {}).get("local")
    if best is None:
        return []
    out: list[dict[str, Any]] = []
    remaining, budget_why = _remaining_rounds(art, rows)
    bounds = logged_bounds(art)
    floor = (bounds or {}).get("floor")
    headroom = _gain(float(floor["floor"]), float(best), not minimize) if floor else None

    board = _leaderboard(art)
    if board:
        tenth = board[min(9, len(board) - 1)]
        lo, top = _gain(float(best), tenth, minimize), _gain(float(best), board[0], minimize)
        if top > 0:
            evidence = [
                f"Kaggle's public leaderboard: 1st {_num(board[0])}, 10th {_num(tenth)}; "
                f"ours {_num(best)}"
            ]
            if floor:
                evidence.append(
                    f"logged floor {_num(floor['floor'])} ({floor['from']}): the best "
                    f"possible score, so at most {_num(headroom)} is left to gain at all"
                )
            out.append(
                {
                    "title": "Methods the leaders have that this project lacks",
                    "gain": max(0.0, lo),
                    "range": [max(0.0, lo), top],
                    "derivation": (
                        "point: the gap to the 10th place on the public leaderboard; range "
                        "up to the gap to 1st. Others reached these scores, measured by Kaggle."
                    ),
                    "confidence": "medium",
                    "capability": "new",
                    "evidence": evidence,
                }
            )

    q = (bounds or {}).get("quantiles")
    hist = (bounds or {}).get("histogram")
    if floor and headroom is not None:
        own_gains, own_rounds = _yield(art, rows, minimize, own=True)
        rate = statistics.mean(own_gains) if own_gains else 0.0
        point = min(headroom, rate * remaining)  # the mean: zero-gain rounds count too
        evidence = [
            f"slack total {_num(floor['slack'])} over a floor of {_num(floor['floor'])} "
            f"({floor['from']}); today's best leaves {_num(headroom)}"
        ]
        if q:
            evidence.append(
                f"per-puzzle slack p10={q['p10']} p50={q['p50']} p90={q['p90']} max={q['max']} "
                f"({q['from']}): the slack sits in the long tail"
            )
        if hist:
            evidence.append(f"slack histogram {hist['counts']} ({hist['from']})")
        proven = (bounds or {}).get("proven")
        if proven:
            evidence.append(f"proven optimal by slack {proven['counts']} ({proven['from']})")
        if own_gains:
            evidence.append(
                f"own search removed {_num(sum(own_gains))} in {len(own_gains)} rounds "
                f"(R{own_rounds[0]}–R{own_rounds[-1]}), {rate:.1f} per round"
            )
        out.append(
            {
                "title": "Search depth on high-slack puzzles",
                "gain": point,
                "range": [
                    min(headroom, (min(own_gains) if own_gains else 0.0) * remaining),
                    min(headroom, (max(own_gains) if own_gains else 0.0) * remaining),
                ],
                "derivation": (
                    f"point: the own-search yield per round ({rate:.1f}) × {remaining} rounds "
                    f"left ({budget_why}), capped by the logged slack; range from the least "
                    "to the most a single own round removed."
                ),
                "confidence": "high" if len(own_gains) >= 8 else "low",
                "capability": "overlaps",
                "evidence": evidence,
            }
        )
    elif rows:
        own_gains, own_rounds = _yield(art, rows, minimize, own=True)
        if own_gains:
            rate = statistics.mean(own_gains)
            out.append(
                {
                    "title": "Yield of the project's own changes",
                    "gain": rate * remaining,
                    "range": [min(own_gains) * remaining, max(own_gains) * remaining],
                    "derivation": (
                        f"own-change yield per round ({_num(rate)}) × {remaining} rounds left "
                        f"({budget_why})"
                    ),
                    "confidence": "high" if len(own_gains) >= 8 else "low",
                    "capability": "overlaps",
                    "evidence": [
                        f"{len(own_gains)} own rounds (R{own_rounds[0]}–R{own_rounds[-1]}) "
                        f"gained {_num(sum(own_gains))} in all"
                    ],
                }
            )

    pub_gains, pub_rounds = _yield(art, rows, minimize, own=False)
    if pub_gains:
        out.append(
            {
                "title": "Waiting on the public frontier",
                "gain": statistics.median(pub_gains),
                "range": [min(pub_gains), max(pub_gains)],
                "derivation": (
                    "point: the median gain over its parent of a round that brought in new "
                    "public work, leaving out the first step off the starting round; range the "
                    "least and most one gained. Each needs the public to move first."
                ),
                "confidence": "medium" if len(pub_gains) >= 3 else "low",
                "capability": "overlaps",
                "evidence": [
                    ", ".join(
                        f"R{n} +{_num(g)}" for g, n in zip(pub_gains, pub_rounds, strict=True)
                    )
                ],
            }
        )

    ahead = _untried_ahead(art, float(best), minimize)
    if ahead:
        gaps = [a["gap"] for a in ahead]
        out.append(
            {
                "title": "Public notebooks ahead that no round has tried",
                "gain": max(gaps),
                "range": [min(gaps), max(gaps)],
                "derivation": "the gap each notebook's author claims over our best (not measured)",
                "confidence": "low",
                "capability": "overlaps",
                "evidence": [f"{a['ref']} claims {_num(a['claim'])}" for a in ahead[:5]],
            }
        )

    out.sort(key=lambda b: -b["gain"])
    return out[:MAX_BOTTLENECKS]


def _untried_ahead(art: Path, best: float, minimize: bool) -> list[dict[str, Any]]:
    board = read_json(art / "kernel_board.json", {}) or {}
    out = []
    for r in board.get("rows", []) if isinstance(board, dict) else []:
        claim = r.get("claimed_score")
        if not isinstance(claim, (int, float)) or r.get("tried"):
            continue
        if _better(float(claim), best, minimize):
            out.append(
                {"ref": r["ref"], "claim": float(claim), "gap": _gain(best, claim, minimize)}
            )
    out.sort(key=lambda a: -a["gap"])
    return out


def public_improvements(art: Path, rows: list[dict[str, Any]], minimize: bool) -> dict[str, Any]:
    """What the public found: adopted by a round, or ahead and never tried."""
    fresh = new_public_sources(art, rows)
    adopted = [
        {"round": r["round_num"], "sources": fresh[r["round_num"]]}
        for r in rows
        if fresh.get(r["round_num"])
    ]
    best = min if minimize else max
    scored = [float(r["full_metric"]) for r in _scored(rows)]
    missed = _untried_ahead(art, best(scored), minimize) if scored else []
    return {"adopted": adopted, "ahead_untried": missed}


# ---------------------------------------------------------------------------
# 3. Proposed changes
# ---------------------------------------------------------------------------


def proposed_changes(
    art: Path, rows: list[dict[str, Any]], start: dict[str, Any], minimize: bool
) -> list[dict[str, Any]]:
    pool = read_json(art / "pending_hypotheses.json", []) or []
    open_ideas = [
        (i, h)
        for i, h in enumerate(pool if isinstance(pool, list) else [])
        if isinstance(h, dict) and not h.get("tested") and h.get("idea")
    ]
    best_score = (start.get("best") or {}).get("local")
    open_ideas = [
        (i, h)
        for i, h in open_ideas
        if not _followed_up(str(h["idea"]), rows)
        and not _overtaken(f"{h['idea']} {h.get('rationale') or ''}", best_score, minimize)
    ]
    open_ideas.sort(key=lambda x: (x[1].get("priority", 9), x[0]))
    durations = [r["full_duration"] for r in rows if r["full_duration"]]
    minutes = statistics.median(durations) / 60 if durations else None
    best = start.get("best") or {}
    out = []
    for _, h in open_ideas[:MAX_CHANGES]:
        out.append(
            {
                "idea": str(h["idea"]).strip(),
                "why": str(h.get("rationale") or "").strip(),
                "source": h.get("source", ""),
                "priority": h.get("priority"),
                "experiment": (
                    f"one round built on R{best.get('round')} ({_num(best.get('local'))}) that "
                    "does only this"
                    + (f", about {minutes:.0f} minutes like the median round" if minutes else "")
                ),
                "budget": "2 rounds",
                "kill": (
                    f"stop if 2 rounds don't beat {_num(best.get('local'))}"
                    + (
                        " by at least 1 (the score is exact)"
                        if _exact(art, rows)
                        else " by more than the measured noise"
                    )
                ),
            }
        )
    return out


def _followed_up(idea: str, rows: list[dict[str, Any]]) -> bool:
    """An idea about round N ("re-run R13 …") that a later round already took up ("R13
    retry: …") is done, even if the pool never marked it."""
    for n in {int(m) for m in re.findall(r"\bR(\d+)\b", idea)}:
        for r in rows:
            if r["round_num"] > n and re.search(rf"\bR{n}\b", f"{r['patch_description'] or ''}"):
                return True
    return False


_SCORE_IN_TEXT = re.compile(r"(?<![\w.])(\d{1,3}(?:,\d{3})+|\d{5,})(?![\w.])")


def _overtaken(text: str, best: float | None, minimize: bool) -> bool:
    """An idea pitched with scores ("124,130-124,167 claims") all worse than today's best
    was written against an older best: what it promised is already passed."""
    if best is None:
        return False
    scores = [float(x.replace(",", "")) for x in _SCORE_IN_TEXT.findall(text)]
    near = [v for v in scores if abs(v - best) <= 0.2 * abs(best)]  # scores, not counts
    return bool(near) and all(not _better(v, best, minimize) for v in near)


def _exact(art: Path, rows: list[dict[str, Any]]) -> bool:
    """The score is exact: the vault said so (an optimisation or puzzle competition), or
    every submitted round scored on Kaggle exactly what it scored here (2 or more)."""
    from researchforge.kaggle.submission import leaderboard_by_round

    outputs = read_json(art / "round_outputs.json", {}) or {}
    for v in outputs.values() if isinstance(outputs, dict) else []:
        vault = v.get("vault") if isinstance(v, dict) else None
        if isinstance(vault, dict) and vault.get("status") == "off":
            return True
    local = {r["round_num"]: r["full_metric"] for r in _scored(rows)}
    pairs = [
        (local[n], v["public"])
        for n, v in leaderboard_by_round(art).items()
        if n in local and v.get("public") is not None
    ]
    return len(pairs) >= 2 and all(abs(a - b) < 1e-9 for a, b in pairs)


# ---------------------------------------------------------------------------
# 4. Sources
# ---------------------------------------------------------------------------


def sources(art: Path, start: dict[str, Any], adopted: list[dict[str, Any]]) -> list[str]:
    seen: list[str] = []
    for a in adopted:
        for s in a["sources"]:
            if s not in seen:
                seen.append(s)
    ideas = read_json(art / "idea_sources.json", {}) or {}
    for s in ideas.get("sources", []) if isinstance(ideas, dict) else []:
        if isinstance(s, dict) and s.get("url") and s["url"] not in seen:
            seen.append(str(s["url"]))
    return seen


# ---------------------------------------------------------------------------
# Writing and sealing
# ---------------------------------------------------------------------------


def build(art: Path, slug: str) -> dict[str, Any]:
    minimize = _minimize(art)
    rows = _rounds(art)
    start = starting_point(art, rows, minimize)
    pub = public_improvements(art, rows, minimize)
    return {
        "format": FORMAT,
        "competition": slug,
        "researchforge": __version__,
        "written_at": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "direction": "minimize" if minimize else "maximize",
        "starting_point": start,
        "public": pub,
        "bottlenecks": bottlenecks(art, rows, start, minimize),
        "changes": proposed_changes(art, rows, start, minimize),
        "sources": sources(art, start, pub["adopted"]),
    }


def render(d: dict[str, Any]) -> str:
    s = d["starting_point"]
    b = s.get("best") or {}
    lines = [
        f"# Diagnosis: {d['competition']}",
        "",
        f"ResearchForge {d['researchforge']} · written {d['written_at']} · format {d['format']}"
        f" · score {'lower' if d['direction'] == 'minimize' else 'higher'} is better",
        "",
        "## 1. Starting point",
        "",
    ]
    if not b:
        lines += ["No scored round yet.", ""]
    else:
        lb = f", public LB {_num(b['public_lb'])}" if b.get("public_lb") is not None else ""
        lines += [
            f"- Best in the records: R{b['round']}, {_num(b['local'])} locally{lb}: {b['title']}",
            f"- How it was made: {b['provenance']} (lineage: {b['lineage']})"
            + (f"; credit: {b['credit']}" if b["credit"] else ""),
            *([f"- {_credit_label(s, b)}: {s['credit']}"] if s.get("credit") else []),
            f"- Rounds: {s['rounds']['total']} run, {s['rounds']['scored']} scored; "
            f"{len(d['public']['adopted'])} brought in new public work",
        ]
        if s.get("first"):
            g = s["gain_by"]
            lines.append(
                f"- Gain since R{s['first']['round']} ({_num(s['first']['local'])}): "
                f"{_num(g['public'])} from public work, {_num(g['own'])} from RF's own changes, "
                f"{_num(g['mixed'])} from rounds that did both (a public refresh or merge with "
                "an own change, not split)"
            )
            if s["steps"]:
                lines.append(
                    "- New bests: "
                    + ", ".join(f"R{x['round']} +{_num(x['gain'])} ({x['by']})" for x in s["steps"])
                )
        lines.append("")
    pub = d["public"]
    lines += ["### Public improvements", ""]
    if pub["adopted"]:
        lines += [f"- Adopted: R{a['round']} {', '.join(a['sources'])}" for a in pub["adopted"]]
    if pub["ahead_untried"]:
        lines += [
            f"- Ahead and never tried: {a['ref']} (claims {_num(a['claim'])})"
            for a in pub["ahead_untried"]
        ]
    if not pub["adopted"] and not pub["ahead_untried"]:
        lines.append("- None recorded.")
    lines += ["", "## 2. Bottlenecks", ""]
    if not d["bottlenecks"]:
        lines += ["Not enough records to estimate any.", ""]
    for i, x in enumerate(d["bottlenecks"], 1):
        lines += [
            f"### {i}. {x['title']}",
            "",
            f"- Estimated gain: {_num(x['gain'])} (range {_num(x['range'][0])}–"
            f"{_num(x['range'][1])}); confidence {x['confidence']}; "
            f"{CAPABILITY[x['capability']]}",
            f"- Derived: {x['derivation']}",
            *[f"- Evidence: {e}" for e in x["evidence"]],
            "",
        ]
    lines += ["## 3. Proposed changes", ""]
    if not d["changes"]:
        lines += ["No untested idea in the pool.", ""]
    for i, c in enumerate(d["changes"], 1):
        lines += [
            f"### {i}. {c['idea']}",
            "",
            *([f"- Why: {c['why']}"] if c["why"] else []),
            f"- From: the ranked idea pool ({c['source']}, priority {c['priority']})",
            f"- Cheapest decisive experiment: {c['experiment']}",
            f"- Budget: {c['budget']}",
            f"- Kill criterion: {c['kill']}",
            "",
        ]
    lines += ["## 4. Sources", ""]
    lines += [f"- {s}" for s in d["sources"]] or ["- None recorded."]
    return "\n".join(lines) + "\n"


def seal(art: Path, slug: str) -> dict[str, Any]:
    """Write the next version, never an existing one; return its path and sha256."""
    data = build(art, slug)
    text = render(data).encode("utf-8")
    n = 1
    while True:
        md = art / f"diagnosis-v{n}.md"
        try:
            with md.open("xb") as f:  # exclusive: a sealed version is never written over
                f.write(text)
            break
        except FileExistsError:
            n += 1
    digest = hashlib.sha256(text).hexdigest()
    meta = {"version": n, "file": md.name, "sha256": digest, **data}
    (art / f"diagnosis-v{n}.json").write_text(json.dumps(meta, indent=2, default=str) + "\n")
    entry = {
        "version": n,
        "file": md.name,
        "sha256": digest,
        "written_at": data["written_at"],
        "researchforge": __version__,
    }
    with (art / LEDGER).open("a", encoding="utf-8") as f:
        f.write(json.dumps(entry) + "\n")
    return {"path": md, "sha256": digest, "version": n}
