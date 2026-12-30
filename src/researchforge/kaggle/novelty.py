"""Has someone already done this? The novelty check before a round runs (roadmap 3.3).

An idea is checked against what was public, and what we had tried, *before* the round:

- **public re-run:** the round runs a public notebook's code (it names the notebook in
  its kernel sources, or says it adopts or runs one). It counts under the copy budget
  (2.3), as before.
- **published:** a public notebook dated before the round names the same idea (its
  title shares the idea's rare words), or the round's own credit cites one. Allowed and
  credited, and ranked below untried ideas unless a lesson favours it (G3-D).
- **tried:** one of our own earlier rounds proposed the same change; shown with its
  result.
- **novel:** none of the above.

"Dated before" is strict, as in 3.4's replay cutoff: a notebook counts only when the
monitor saw it run before the round started (``watcher_config.json``'s
``kernel_runs``). One last run after the round may have existed earlier but can't be
shown to, so it is not used. Matching reads notebook titles only: a flag names the
notebook it matched so the person (or the driver, with the notebook open) can judge it.
"""

from __future__ import annotations

import contextlib
import math
import re
import sqlite3
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from researchforge.kaggle.workspace import read_json
from researchforge.research.hypothesis_dedup import terms

PUBLISHED_SCORE = 0.3  # share of the idea's rare-word weight a notebook title must cover
RARE_SHARE = 0.02  # a word in at most 2% of notebook titles is rare
TRIED_OVERLAP = 0.6  # same as hypothesis_dedup's duplicate threshold
_REF = re.compile(r"\b([A-Za-z0-9][\w.-]*/[A-Za-z0-9][\w.-]*)")
_ROUND_REF = re.compile(r"\(on R\d+\)|\bR\d+\b")
_RERUN_TITLE = ("adopt ", "public ", "reproduce ", "repro ")
_RUNS_NOTEBOOK = re.compile(r"runs the public notebook ([A-Za-z0-9][\w.-]*/[A-Za-z0-9][\w.-]*)")


@dataclass(frozen=True)
class Match:
    ref: str  # owner/slug for a notebook, "R<n>" for one of our rounds
    seen: str  # when it was public (notebook last run seen) or when our round started
    shared: tuple[str, ...] = ()
    score: float = 0.0
    result: str = ""  # our round's outcome, for "tried"


@dataclass
class Verdict:
    kind: str  # public_rerun | published | tried | novel
    why: str
    matches: list[Match] = field(default_factory=list)

    def line(self) -> str:
        names = ", ".join(m.ref for m in self.matches[:3])
        return f"{self.kind}: {self.why}" + (f" ({names})" if names else "")


def _ours(ref: str) -> bool:
    return "/rf-" in ref  # notebooks the loop pushes are named rf-<competition>-<hash>


def public_notebooks(art: Path) -> dict[str, tuple[str, set[str]]]:
    """Each public notebook the monitor has seen run: (last run seen, title words)."""
    runs = (read_json(art / "watcher_config.json", {}) or {}).get("kernel_runs") or {}
    board = read_json(art / "kernel_board.json", {}) or {}
    titles = {r.get("ref"): r.get("title", "") for r in board.get("rows") or []}
    out: dict[str, tuple[str, set[str]]] = {}
    for ref, seen in runs.items():
        if _ours(ref) or not isinstance(seen, str):
            continue
        title = titles.get(ref) or ref.split("/", 1)[-1].replace("-", " ")
        out[ref] = (seen[:19], terms(title))
    return out


def _idea_terms(text: str) -> set[str]:
    return {t for t in terms(_ROUND_REF.sub(" ", text)) if not t.isdigit()}


def _own_rounds(art: Path) -> list[tuple[int, str, str, str, str]]:
    db = art / "experiment_log.db"
    if not db.is_file():
        return []
    try:
        with contextlib.closing(sqlite3.connect(f"file:{db}?mode=ro", uri=True)) as conn:
            rows = conn.execute(
                "SELECT round_num, COALESCE(started_at, ''), COALESCE(patch_description, ''), "
                "COALESCE(full_metric, ''), COALESCE(full_improved, ''), "
                "COALESCE(rejected_reason, ''), COALESCE(source_credit, '') FROM experiments "
                "ORDER BY round_num"
            ).fetchall()
    except sqlite3.Error:
        return []
    out = []
    for n, start, desc, metric, improved, rejected, credit in rows:
        result = (
            f"full {metric}" + (" (improved)" if improved == 1 else "")
            if metric != ""
            else (f"rejected: {rejected[:60]}" if rejected else "no result")
        )
        out.append((int(n), str(start)[:19], str(desc), result, str(credit)))
    return out


def check(
    art: Path,
    text: str,
    *,
    before: str,
    credit: str = "",
    kernel_sources: list[str] | tuple[str, ...] = (),
    round_num: int | None = None,
    notebooks: dict[str, tuple[str, set[str]]] | None = None,
    own: list[tuple[int, str, str, str, str]] | None = None,
) -> Verdict:
    """The novelty verdict for one idea, against what was known before ``before``."""
    notebooks = public_notebooks(art) if notebooks is None else notebooks
    said = f"{text} {credit}".lower()
    # The notebooks the credit names come first: kernel sources also list shared inputs
    # (a scorer, a library) that many rounds attach.
    cited = list(dict.fromkeys(r for r in _REF.findall(credit) if r in notebooks))
    inputs = [r for r in dict.fromkeys(kernel_sources) if not _ours(r) and r not in cited]
    runs = [r for r in _RUNS_NOTEBOOK.findall(said) if not _ours(r)]
    if (cited or inputs) and (text.lower().startswith(_RERUN_TITLE) or runs):
        return Verdict(
            "public_rerun",
            "runs a public notebook's code; counts under the copy budget",
            [Match(r, notebooks.get(r, ("", set()))[0]) for r in [*cited, *inputs]],
        )
    cited += inputs  # own change on top of public code: credited, not a plain re-run
    known = {ref: v for ref, v in notebooks.items() if v[0] and v[0] <= before[:19]}
    words = _idea_terms(text)
    found: list[Match] = []
    if known and words:
        df: dict[str, int] = {}
        for _seen, ts in known.values():
            for t in ts:
                df[t] = df.get(t, 0) + 1
        n = len(known)

        def idf(t: str) -> float:
            return math.log((n + 1) / (df.get(t, 0) + 1))

        total = sum(idf(t) for t in words) or 1.0
        for ref, (seen, ts) in known.items():
            shared = words & ts
            if not shared or not any(df.get(t, 0) <= RARE_SHARE * n for t in shared):
                continue
            score = sum(idf(t) for t in shared) / total
            if score >= PUBLISHED_SCORE:
                found.append(Match(ref, seen, tuple(sorted(shared)), round(score, 2)))
        found.sort(key=lambda m: (-m.score, m.ref))
    for ref in reversed(cited):  # the round's own credit names where the idea came from
        if all(m.ref != ref for m in found):
            seen = notebooks.get(ref, ("", set()))[0]
            found.insert(0, Match(ref, seen, ("cited in the credit",), 1.0))
    if found:
        return Verdict(
            "published",
            "a public notebook run before this round names it; allowed and credited, "
            "ranked below untried ideas",
            found[:3],
        )
    own = _own_rounds(art) if own is None else own
    tried = []
    for n_, start, desc, result, _credit in own:
        if round_num is not None and n_ >= round_num or start > before[:19]:
            continue
        theirs = _idea_terms(desc)
        if words and theirs and len(words & theirs) / len(words | theirs) >= TRIED_OVERLAP:
            tried.append(Match(f"R{n_}", start, tuple(sorted(words & theirs)), result=result))
    if tried:
        return Verdict("tried", "one of our earlier rounds proposed it", tried[-3:])
    return Verdict("novel", "no public notebook run before it, nor our own rounds, names it")


def replay(art: Path, first: int, last: int) -> list[tuple[int, str, Verdict]]:
    """Each recorded round in [first, last], checked as of when it started."""
    notebooks = public_notebooks(art)
    own = _own_rounds(art)
    out = []
    for n, start, desc, _result, logged_credit in own:
        if not first <= n <= last or not start:
            continue
        proposal: dict[str, Any] = read_json(art / f"proposal_round_{n}.json", {}) or {}
        credit = " ".join(
            [logged_credit, *(str(proposal.get(k) or "") for k in ("source_credit", "description"))]
        )
        sources = [str(s) for s in proposal.get("kernel_sources") or []]
        verdict = check(
            art,
            str(proposal.get("title") or desc),
            before=start,
            credit=credit,
            kernel_sources=sources,
            round_num=n,
            notebooks=notebooks,
            own=own,
        )
        out.append((n, start, verdict))
    return out
