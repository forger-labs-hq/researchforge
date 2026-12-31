"""The close report: what a finished Kaggle competition taught, once private scores are out.

When a competition has ended and Kaggle shows private scores, this writes into the
project folder:

- ``close_report.md`` (and ``close_report.json``), which answers five questions:
  1. Were the finals the best private picks?
  2. How well did public rank predict private rank, overall and within the crowded top?
  3. Which kinds of rounds held up from public to private: RF's own changes, re-runs
     of public notebooks, or broken ones?
  4. How much of the final score was public work and how much RF's own?
  5. Was RF's own line as good or bad on private as on public, and how far was its
     local score from both?
- ``proposed_lessons.yaml``: lessons in the ledger's format, all ``status: proposed``.
  They're for the person to fold into the ledger; nothing is applied on its own.

It reads ``submissions.json`` and ``experiment_log.db`` (``mode=ro``), and makes no
Kaggle call of its own. It was built to reproduce the Enveda hand post-mortem (22 Dec
2026) from those two files.

The credit rule (whose work a round is) follows the benchmarks chat's ``collect.py``:
a round is a public adoption when its own credit names someone else's notebook,
dataset or handle. Its own change counts as RF's even when it was built on a public
round. That gives "RF's own line" its meaning in question 5.
"""

from __future__ import annotations

import contextlib
import json
import re
import sqlite3
import statistics
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

from researchforge.kaggle.workspace import atomic_write_json, read_json

REPORT_MD = "close_report.md"
REPORT_JSON = "close_report.json"
LESSONS_FILE = "proposed_lessons.yaml"
TOP_SHARE = 0.4  # the "crowded top": the best 40% of scored, non-degenerate submissions
MIN_TOP = 8  # fewer than this and a rank correlation within the top means nothing

_ROUND = re.compile(r"\bR(\d+)\b|\bround_(\d+)\b")
_NOTEBOOK = re.compile(r"(?<![\w/])([a-z0-9][a-z0-9_-]{2,})/([a-z0-9][a-z0-9_.-]{3,})(?![\w/])")
_NOT_SLUGS = {"ms/ms", "m/z"}
_OUTSIDE_WORDS = re.compile(r"\bpublic\b|\bnotebooks?\b|\bkernels?\b|\bdatasets?\b|\blb\b")
_HANDLE_PAREN = re.compile(r"\(([a-z][a-z0-9_.-]{3,})\)")
_NOT_HANDLES = {"our", "own", "the", "and", "with", "from", "via", "round", "rounds", "project"}


@dataclass(frozen=True)
class Scored:
    round_num: int | None
    date: str
    description: str
    public: float
    private: float

    @property
    def degenerate(self) -> bool:
        return self.public == 0 and self.private == 0


@dataclass(frozen=True)
class Round:
    round_num: int
    parent: int | None
    credit: str
    description: str
    local: float | None


@dataclass
class Report:
    slug: str
    written_at: str
    private_scored: int
    finals: list[dict[str, Any]] = field(default_factory=list)
    best_private: dict[str, Any] = field(default_factory=dict)
    rho_all: float | None = None
    rho_top: float | None = None
    top_n: int = 0
    top_min_public: float | None = None
    families: dict[str, dict[str, Any]] = field(default_factory=dict)
    finals_public_work: bool | None = None
    own_best_private: float | None = None
    own_rows: list[dict[str, Any]] = field(default_factory=list)
    first_own: dict[str, Any] = field(default_factory=dict)
    headline: list[str] = field(default_factory=list)
    credit: str = ""  # the credit split's sentence (roadmap 2.2)


def _f(v: Any) -> float | None:
    try:
        x = float(str(v))
    except (TypeError, ValueError):
        return None
    return x if x == x else None  # NaN


def scored_submissions(artifacts_dir: Path) -> list[Scored]:
    snap = read_json(artifacts_dir / "submissions.json", {}) or {}
    out: list[Scored] = []
    for x in snap.get("submissions", []) if isinstance(snap, dict) else []:
        if not isinstance(x, dict):
            continue
        pub = _f(x.get("publicscore", x.get("publicScore")))
        prv = _f(x.get("privatescore", x.get("privateScore")))
        if pub is None or prv is None:
            continue
        desc = str(x.get("description") or "")
        m = _ROUND.search(desc)
        num = int(m.group(1) or m.group(2)) if m else None
        out.append(Scored(num, str(x.get("date") or ""), desc, pub, prv))
    return sorted(out, key=lambda s: s.date)


def rounds(artifacts_dir: Path) -> dict[int, Round]:
    db = artifacts_dir / "experiment_log.db"
    if not db.is_file():
        return {}
    try:
        with contextlib.closing(sqlite3.connect(f"file:{db}?mode=ro", uri=True)) as conn:
            cols = {r[1] for r in conn.execute("PRAGMA table_info(experiments)")}
            local = "full_metric" if "full_metric" in cols else "NULL"
            passed = "full_passed" if "full_passed" in cols else "1"
            rows = conn.execute(
                "SELECT round_num, parent_round_num, source_credit, patch_description, "
                f"{local}, {passed} FROM experiments"
            ).fetchall()
    except sqlite3.Error:
        return {}
    out: dict[int, Round] = {}
    for num, parent, credit, desc, metric, ok in rows:
        value = _f(metric) if ok else None
        out[int(num)] = Round(
            int(num),
            int(parent) if parent is not None else None,
            str(credit or ""),
            str(desc or ""),
            value,
        )
    return out


def is_public_adoption(credit: str, description: str) -> bool:
    """This round's own credit names someone else's public Kaggle work (collect.py's rule)."""
    c = credit.lower()
    d = description.lower()
    if c.startswith(("own", "project's own", "projects own")):
        return False
    stripped = re.sub(r"\S*/rf-\S*", "", c)
    if any(f"{a}/{b}" not in _NOT_SLUGS for a, b in _NOTEBOOK.findall(stripped)):
        return True
    if _OUTSIDE_WORDS.search(stripped):
        return True
    if any(h not in _NOT_HANDLES for h in _HANDLE_PAREN.findall(stripped)):
        return True
    return d.startswith(("adopt public", "public ")) or "public notebook" in d


_LEAD_ROUND = re.compile(r"^R(\d+)\b")
_RF_KERNEL = re.compile(r"^[a-z0-9_-]+/rf-[\w.-]+", re.I)


def kind_of(num: int, known: dict[int, Round], seen: frozenset[int] = frozenset()) -> str:
    """ "own" (RF changed something) or "public" (a re-run of someone else's work).

    Read from the first item of the round's credit, which is what the round started
    from:
    - an RF round ("R61; REINFORCE …", "R81 overlay + …") or RF's own notebook with a
      parent round: RF's own change on top of it, even when the credit lists public
      work it used as an ingredient (Enveda R71 credits mathleteutd's network);
    - someone else's notebook ("cosmorin/casmi26-0532-…"): public work, even with a
      parent round (Enveda R185 builds on R184);
    - RF's own notebook with no parent: whatever round its description names ("Fix
      R161: rerun …" is a re-run of R161's public work).

    Otherwise collect.py's rule decides.
    """
    r = known.get(num)
    if r is None or num in seen:
        return "own"
    lead = re.split(r";|\s\+\s|\s\(", r.credit.strip(), maxsplit=1)[0].strip()
    if _LEAD_ROUND.match(lead):
        return "own"
    if _RF_KERNEL.match(lead):
        if r.parent is not None:
            return "own"
        refs = [int(m) for m in re.findall(r"\bR(\d+)\b", r.description) if int(m) != num]
        if refs:
            return kind_of(refs[0], known, seen | {num})
        return "own"
    if any(f"{a}/{b}" not in _NOT_SLUGS for a, b in _NOTEBOOK.findall(lead.lower())):
        return "public"
    return "public" if is_public_adoption(r.credit, r.description) else "own"


def _spearman(xs: list[float], ys: list[float]) -> float | None:
    from researchforge.score_audit.leaderboard import spearman

    return spearman(xs, ys)


def _family(s: Scored, known: dict[int, Round]) -> str:
    if s.degenerate:
        return "broken"
    r = known.get(s.round_num) if s.round_num is not None else None
    if r is None or s.round_num is None:
        return "unattributed"
    return kind_of(s.round_num, known)


def _stats(rows: list[Scored]) -> dict[str, Any]:
    pubs, prvs = [s.public for s in rows], [s.private for s in rows]
    return {
        "n": len(rows),
        "public_mean": round(statistics.fmean(pubs), 3) if rows else None,
        "private_mean": round(statistics.fmean(prvs), 3) if rows else None,
        "public_range": [min(pubs), max(pubs)] if rows else None,
        "private_range": [min(prvs), max(prvs)] if rows else None,
        "rounds": sorted({s.round_num for s in rows if s.round_num is not None}),
    }


def build(artifacts_dir: Path, *, maximize: bool = True) -> Report | None:
    """The report, or None when no submission has a private score yet."""
    subs = scored_submissions(artifacts_dir)
    if not subs:
        return None
    known = rounds(artifacts_dir)
    slug = artifacts_dir.name.removeprefix(".overnight_")
    rep = Report(
        slug=slug, written_at=datetime.now().isoformat(timespec="seconds"), private_scored=len(subs)
    )
    with contextlib.suppress(Exception):  # the credit split is context, never a reason to fail
        from researchforge.kaggle import credit

        split = credit.split(artifacts_dir)
        rep.credit = split["sentence"] if split else ""
    sign = 1 if maximize else -1

    # 1. The finals: Kaggle uses the two best public scores unless others were picked.
    by_public = sorted(subs, key=lambda s: (-sign * s.public, s.date))
    finals = by_public[:2]
    best_prv = max(subs, key=lambda s: sign * s.private)
    rep.finals = [asdict(s) for s in finals]
    rep.best_private = asdict(best_prv)

    # 2. Public/private rank agreement, overall and within the crowded top.
    rep.rho_all = _spearman([s.public for s in subs], [s.private for s in subs])
    live = [s for s in subs if not s.degenerate]
    top = sorted(live, key=lambda s: -sign * s.public)[: max(round(TOP_SHARE * len(live)), 0)]
    rep.top_n = len(top)
    rep.top_min_public = top[-1].public if top else None
    rep.rho_top = _spearman([s.public for s in top], [s.private for s in top]) if top else None

    # 3. Families.
    fams: dict[str, list[Scored]] = {}
    for s in subs:
        fams.setdefault(_family(s, known), []).append(s)
    rep.families = {k: _stats(v) for k, v in fams.items()}

    # 4. Credit for the final score.
    fin_fams = [_family(s, known) for s in finals]
    rep.finals_public_work = (
        all(f == "public" for f in fin_fams)
        if all(f in ("public", "own") for f in fin_fams)
        else None
    )
    own = fams.get("own", [])
    rep.own_best_private = max((s.private for s in own), default=None, key=lambda v: sign * v)

    # 5. RF's own line, on both boards, with its local score.
    rep.own_rows = [
        {
            "round": s.round_num,
            "public": s.public,
            "private": s.private,
            "local": known[s.round_num].local if s.round_num in known else None,
            "description": (known[s.round_num].description if s.round_num in known else "")[:80],
        }
        for s in sorted(own, key=lambda s: s.round_num or 0)
    ]
    first = min(
        (s for s in own if s.round_num in known and known[s.round_num].local is not None),
        key=lambda s: s.date,
        default=None,
    )
    if first is not None and first.round_num is not None:
        rep.first_own = {
            "round": first.round_num,
            "date": first.date[:16],
            "local": known[first.round_num].local,
            "public": first.public,
            "private": first.private,
        }
    rep.headline = _headline(rep)
    return rep


def _mean(rows: list[dict[str, Any]], key: str) -> float | None:
    vals = [r[key] for r in rows if isinstance(r.get(key), int | float)]
    return statistics.fmean(vals) if vals else None


def _headline(rep: Report) -> list[str]:
    out: list[str] = []
    fin = rep.finals[0] if rep.finals else None
    if fin is not None and rep.finals_public_work:
        line = f"The final score ({_fmt(fin['private'])} private) was a re-run of public work"
        if rep.own_best_private is not None:
            line += (
                f"; RF's own changes never beat {_fmt(rep.own_best_private)} on the private board"
            )
        out.append(line + ".")
    elif fin is not None and rep.finals_public_work is False:
        out.append(f"The final score ({_fmt(fin['private'])} private) came from RF's own work.")
    if rep.rho_all is not None and rep.rho_top is not None and rep.top_n >= MIN_TOP:
        out.append(
            f"Public rank carried over to private overall (Spearman {rep.rho_all:.2f}) but was "
            f"{'noise' if rep.rho_top < 0.3 else 'still informative'} within the crowded top "
            f"(Spearman {rep.rho_top:.2f} over the best {rep.top_n})."
        )
    pub, prv, loc = (_mean(rep.own_rows, k) for k in ("public", "private", "local"))
    if (
        pub is not None
        and prv is not None
        and loc is not None
        and rep.first_own
        and abs(loc - pub) > 0.15
        and abs(pub - prv) < 0.05
    ):
        out.append(
            f"RF's own line scored about {loc:.2f} locally but {pub:.3f} public and "
            f"{prv:.3f} private: the same gap on both boards, so a misleading local score "
            "hid a weak method, not a public overfit. The calibration gate would have "
            f"fired at the first own submission (R{rep.first_own['round']}, "
            f"{rep.first_own['date']} UTC: {_loc(rep.first_own['local'])} locally, "
            f"{_fmt(rep.first_own['public'])} public)."
        )
    return out


def _fmt(v: Any) -> str:
    """A leaderboard score as Kaggle shows one (0.370), anything else as it is."""
    if not isinstance(v, int | float):
        return "—"
    return f"{v:.3f}" if 0.0 <= v <= 1.0 else f"{v:g}"


def _loc(v: Any) -> str:
    """A local score, to the four places the experiment log keeps."""
    if not isinstance(v, int | float):
        return "—"
    return f"{v:.4f}" if 0.0 <= v <= 1.0 else f"{v:g}"


def render_md(rep: Report) -> str:
    lines = [
        f"# Close report: {rep.slug}",
        "",
        f"Written by ResearchForge on {rep.written_at}, from submissions.json and "
        f"experiment_log.db (read-only). {rep.private_scored} submissions have a private score.",
        "",
        "## Headline",
        "",
        *[f"{i}. {h}" for i, h in enumerate(rep.headline, 1)],
        "",
        "## 1. Were the finals the best private picks?",
        "",
    ]
    best = rep.best_private
    for f in rep.finals:
        lines.append(
            f"- {f['description'][:70]}: public {_fmt(f['public'])}, private {_fmt(f['private'])}"
        )
    if rep.finals and best:
        tied = any(f["private"] == best["private"] for f in rep.finals)
        lines.append(
            f"- Best private of all: {_fmt(best['private'])} ({best['description'][:60]}). "
            + ("The finals reached it." if tied else "The finals missed it.")
        )
    lines += [
        "",
        "## 2. Did public rank predict private rank?",
        "",
        f"- All {rep.private_scored} scored submissions: Spearman "
        + (f"{rep.rho_all:.3f}." if rep.rho_all is not None else "—."),
        f"- The crowded top (the best {rep.top_n}, public ≥ {_fmt(rep.top_min_public)}): "
        + (
            f"Spearman {rep.rho_top:.3f}."
            if rep.rho_top is not None and rep.top_n >= MIN_TOP
            else f"too few submissions to read (fewer than {MIN_TOP})."
        ),
        "",
        "## 3. Which kinds of rounds held up?",
        "",
        "| Kind | n | public mean | private mean | public range | private range |",
        "|---|---|---|---|---|---|",
    ]
    names = {
        "own": "RF's own changes",
        "public": "Public work re-run (credited)",
        "unattributed": "Not in the experiment log",
        "broken": "Broken (0 on both)",
    }
    for key in ("own", "public", "unattributed", "broken"):
        st = rep.families.get(key)
        if not st:
            continue
        pr, vr = st["public_range"], st["private_range"]
        lines.append(
            f"| {names[key]} | {st['n']} | {_fmt(st['public_mean'])} | {_fmt(st['private_mean'])} "
            f"| {_fmt(pr[0])}–{_fmt(pr[1])} | {_fmt(vr[0])}–{_fmt(vr[1])} |"
        )
    lines += ["", "## 4. Whose work was the final score?", ""]
    if rep.credit:
        lines.append(f"- Credit split: {rep.credit}")
    if rep.finals_public_work is True:
        lines.append("- Both finals re-ran credited public work: the final score is public work.")
    elif rep.finals_public_work is False:
        lines.append("- The finals were RF's own changes.")
    else:
        lines.append("- Unknown: a final isn't in the experiment log.")
    if rep.own_best_private is not None:
        lines.append(
            f"- Best private score from any of RF's own changes: {_fmt(rep.own_best_private)}."
        )
    lines += [
        "",
        "## 5. RF's own line on both boards",
        "",
        "| Round | public | private | local | what it changed |",
        "|---|---|---|---|---|",
    ]
    for r in rep.own_rows:
        lines.append(
            f"| R{r['round']} | {_fmt(r['public'])} | {_fmt(r['private'])} | {_loc(r['local'])} "
            f"| {r['description'].replace('|', '/')} |"
        )
    if rep.own_rows:
        lines.append(
            f"| **mean** | **{_fmt(round(_mean(rep.own_rows, 'public') or 0, 3))}** "
            f"| **{_fmt(round(_mean(rep.own_rows, 'private') or 0, 3))}** "
            f"| {_loc(_mean(rep.own_rows, 'local'))} | |"
        )
    if rep.first_own:
        fo = rep.first_own
        lines.append(
            f"\nFirst own submission with a local score: R{fo['round']} on {fo['date']} UTC "
            f"(local {_loc(fo['local'])}, public {_fmt(fo['public'])}, "
            f"private {_fmt(fo['private'])})."
        )
    lines += [
        "",
        f"Proposed lessons are in {LESSONS_FILE} (status: proposed; fold them into the "
        "ledger only on your yes).",
        "",
    ]
    return "\n".join(lines)


def _yaml_str(s: str) -> str:
    return json.dumps(s, ensure_ascii=False)


def render_lessons(rep: Report) -> str:
    """Lessons in the ledger's format; ids are placeholders until the person files them."""
    blocks: list[str] = []
    n = 0

    def lesson(kind: str, claim: str, numbers: str, rounds_txt: str, code: str) -> None:
        nonlocal n
        n += 1
        blocks.append(
            "\n".join(
                [
                    f"id: L-NEW-{n}  # placeholder: number it when filing",
                    f"claim: {_yaml_str(claim)}",
                    f"kind: {kind}",
                    "delivery: prompt",
                    f"code_status: {code}",
                    "status: proposed",
                    "confidence: 1",
                    "tags:",
                    "  platform: [kaggle]",
                    "evidence:",
                    f"  - project: {rep.slug}",
                    f"    rounds: {_yaml_str(rounds_txt)}",
                    f"    numbers: {_yaml_str(numbers)}",
                    f"    date: {rep.written_at[:10]}",
                    f"    source: {REPORT_MD}",
                    "applied: []",
                ]
            )
        )

    pub, prv, loc = (_mean(rep.own_rows, k) for k in ("public", "private", "local"))
    if (
        rep.first_own
        and pub is not None
        and prv is not None
        and loc is not None
        and abs(loc - pub) > 0.15
    ):
        fo = rep.first_own
        lesson(
            "validation",
            "When the local score sits far above the leaderboard, the private board usually "
            "confirms the gap: compare local with the leaderboard at the first own submission "
            "and fix validation before spending more rounds.",
            f"own line local mean {loc:.4f}, public mean {pub:.3f}, private mean {prv:.3f}; "
            f"first own submission R{fo['round']} {fo['date']} UTC: local {fo['local']:g}, "
            f"public {fo['public']:g}",
            ", ".join(f"R{r['round']}" for r in rep.own_rows),
            "shipped 0.4.21 (1.3 calibration gate)",
        )
    if rep.rho_all is not None and rep.rho_top is not None and rep.top_n >= MIN_TOP:
        lesson(
            "final_pick",
            "Public rank can carry over overall yet be noise within the crowded top; don't "
            "read the top's public order as a private ranking.",
            f"public/private Spearman {rep.rho_all:.3f} over {rep.private_scored} scored; "
            f"{rep.rho_top:.3f} within the best {rep.top_n} (public >= {rep.top_min_public:g})",
            f"{rep.private_scored} scored submissions",
            "planned (1.7 final-pick assistant)",
        )
    if rep.finals_public_work and rep.own_best_private is not None and rep.finals:
        lesson(
            "idea_failed",
            "The best result was a re-run of someone else's public notebook, and no own change "
            "came close on the private board: budget most rounds to running the best public "
            "work (credited), and validate an own change that beats it hard.",
            f"finals private {rep.finals[0]['private']:g} (public work); best private from an "
            f"own change {rep.own_best_private:g}",
            "finals " + ", ".join(f"R{f['round_num']}" for f in rep.finals if f.get("round_num")),
            "planned (2.1-2.3 provenance, credit split, copy budget)",
        )
    header = (
        f"# Proposed lessons from {rep.slug}'s close report ({rep.written_at[:10]}).\n"
        "# All status: proposed. Fold into the lessons ledger only on the person's yes.\n"
    )
    return header + "\n---\n".join(blocks) + ("\n" if blocks else "")


def write(artifacts_dir: Path, rep: Report) -> None:
    (artifacts_dir / REPORT_MD).write_text(render_md(rep), encoding="utf-8")
    from researchforge.lessons import proposed

    # Lessons the person already kept or dropped don't come back on a rewrite.
    text = proposed.without_decided(artifacts_dir, render_lessons(rep))
    (artifacts_dir / LESSONS_FILE).write_text(text, encoding="utf-8")
    atomic_write_json(artifacts_dir / REPORT_JSON, asdict(rep))
    # One experience row per finished round, private scores included (roadmap 5.7).
    try:
        from researchforge.lessons import experience

        experience.record(experience.rows_for_kaggle(artifacts_dir, rep.slug))
    except Exception:  # the log is a record, never a reason the report fails
        pass


def apply(artifacts_dir: Path) -> str:
    """Write the report once the competition has ended and private scores are out.

    Rewritten when more submissions get a private score. Returns what it did, or "".
    """
    from researchforge.kaggle import control

    if control.competition_ended(artifacts_dir) is None:
        return ""
    subs = scored_submissions(artifacts_dir)
    if not subs:
        return ""
    old = read_json(artifacts_dir / REPORT_JSON, {}) or {}
    if isinstance(old, dict) and old.get("private_scored") == len(subs):
        return ""
    facts = read_json(artifacts_dir / "facts.json", {}) or {}
    maximize = str(facts.get("metric_direction") or "maximize") != "minimize"
    rep = build(artifacts_dir, maximize=maximize)
    if rep is None:
        return ""
    write(artifacts_dir, rep)
    if not old:
        # One notification with everything: the report, its lessons and the replay offer.
        from researchforge.kaggle import ending
        from researchforge.lessons import proposed

        offered = ending.offer(artifacts_dir, rep)
        n = len(proposed.pending(artifacts_dir))
        lessons = (
            f" {n} proposed lesson(s) wait for you to keep or drop: researchforge lessons "
            f"proposed {artifacts_dir.parent}."
            if n
            else ""
        )
        ask = " A one-time replay offer is on the dashboard." if offered else ""
        control.notify(
            artifacts_dir,
            "briefing",
            (
                f"{rep.slug}'s private scores are out: the close report is in the project "
                f"folder ({REPORT_MD}). " + (rep.headline[0] if rep.headline else "")
            )[:300]
            + lessons
            + ask,
        )
    return f"close report written ({len(subs)} private scores)"
