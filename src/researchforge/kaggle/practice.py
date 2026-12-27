"""Practice on closed competitions (roadmap 5.4): grade RF's judgement against the truth.

Once a competition has ended and Kaggle shows private scores, the records hold the
answer key. This replays, from records only (no new runs, no submissions):

- **the pick rule** (1.7): what ``final_picks`` would suggest from public scores, the
  vault and the noise alone, against the best private score and against simply taking
  the best public score;
- **the reviewer** (4.1): for each submitted round whose parent was submitted too,
  whether it kept or rejected the gain, against whether the gain held on the private
  score.

The verdicts are graded, not re-tuned: a check that rejected gains which held privately
says so here. The private score's own noise is unknown, so "held" means the private
score moved the same way, nothing finer.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

PRACTICE_FILE = "practice.json"


@dataclass
class Practice:
    slug: str
    maximize: bool
    scored: int
    best_private: dict[str, Any]
    pick: dict[str, Any] | None
    pick_basis: str
    top_public: dict[str, Any]
    pick_rank: int | None  # 1 = the best private score among the scored submissions
    reviewer: dict[str, int] = field(default_factory=dict)  # kept/rejected × held/not
    reviewer_rows: list[dict[str, Any]] = field(default_factory=list)

    def lines(self) -> list[str]:
        out = [f"Practice on {self.slug}: {self.scored} submissions with private scores."]
        b, t = self.best_private, self.top_public
        out.append(
            f"Best private: R{b.get('round')} {b['private']:.6g} (public {b['public']:.6g})."
        )
        out.append(
            f"Taking the best public would have scored {t['private']:.6g} private "
            f"(R{t.get('round')}, public {t['public']:.6g})."
        )
        if self.pick is not None:
            p = self.pick
            out.append(
                f"The pick rule ({self.pick_basis}) chose R{p.get('round')}: "
                f"{p['private']:.6g} private, rank {self.pick_rank} of {self.scored}."
            )
        r = self.reviewer
        if any(r.values()):
            judged = sum(r.values())
            right = r.get("kept_held", 0) + r.get("rejected_not_held", 0)
            out.append(
                f"Reviewer on {judged} submitted steps: {right} right "
                f"(kept and held {r.get('kept_held', 0)}, rejected and didn't hold "
                f"{r.get('rejected_not_held', 0)}), {judged - right} wrong (kept but didn't "
                f"hold {r.get('kept_not_held', 0)}, rejected but held "
                f"{r.get('rejected_held', 0)})."
            )
        return out


def _view(s: Any) -> dict[str, Any]:
    return {"round": s.round_num, "public": s.public, "private": s.private, "date": s.date}


def grade(art: Path, slug: str = "") -> Practice | None:
    """None until Kaggle shows private scores for this competition's submissions."""
    from researchforge.kaggle import close_report, final_picks, reviewer, vault

    subs = [s for s in close_report.scored_submissions(art) if not s.degenerate]
    if not subs:
        return None
    maximize = vault.maximize_of(art)
    pick_best = max if maximize else min
    best = pick_best(subs, key=lambda s: s.private)
    top_public = pick_best(subs, key=lambda s: s.public)
    picks = final_picks.for_project(art)
    pick = None
    rank = None
    first_private = picks.first.private if picks.first is not None else None
    if picks.first is not None and first_private is not None:
        e = picks.first
        chosen = first_private
        pick = {"round": e.round, "public": e.public, "private": chosen, "date": e.date}
        better = [
            s.private for s in subs if (s.private > chosen if maximize else s.private < chosen)
        ]
        rank = 1 + len(better)

    # The latest submission of each round stands for it.
    private_of: dict[int, float] = {}
    for s in subs:  # in date order
        if s.round_num is not None:
            private_of[s.round_num] = s.private
    known = close_report.rounds(art)
    counts = {"kept_held": 0, "kept_not_held": 0, "rejected_held": 0, "rejected_not_held": 0}
    rows: list[dict[str, Any]] = []
    for n in sorted(private_of):
        parent = known[n].parent if n in known else None
        if parent is None or parent not in private_of:
            continue
        verdict = reviewer.review_round(art, n)
        if verdict is None:
            continue
        step = private_of[n] - private_of[parent]
        held = step > 0 if maximize else step < 0
        key = ("kept" if verdict.kept else "rejected") + ("_held" if held else "_not_held")
        counts[key] += 1
        rows.append(
            {
                "round": n,
                "parent": parent,
                "verdict": verdict.explanation,
                "kept": verdict.kept,
                "private_step": step,
                "held": held,
            }
        )
    return Practice(
        slug=slug or art.name.removeprefix(".overnight_"),
        maximize=maximize,
        scored=len(subs),
        best_private=_view(best),
        pick=pick,
        pick_basis=picks.basis,
        top_public=_view(top_public),
        pick_rank=rank,
        reviewer=counts,
        reviewer_rows=rows,
    )


def as_record(p: Practice) -> dict[str, Any]:
    return {**asdict(p), "lines": p.lines()}
