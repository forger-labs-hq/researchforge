"""Practice on closed competitions (roadmap 5.4): grade the picks and the reviewer.

Replayed on a copy of Enveda's records after its close (see the PR): the pick rule chose
R184, the best private score (0.370, rank 1 of 45); the reviewer was right on 5 of the 6
submitted steps (it rejected R75, whose private score rose by 0.003).
"""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

from researchforge.kaggle import practice


def _project(tmp_path: Path) -> Path:
    art = tmp_path / ".overnight_closed"
    art.mkdir()
    (art / "competition_metadata.json").write_text(json.dumps({"metric_direction": "maximize"}))
    subs = [
        # round, public, private: R2's public gain held privately, R3's public gain didn't.
        (1, 0.50, 0.40),
        (2, 0.60, 0.48),
        (3, 0.61, 0.45),
    ]
    (art / "submissions.json").write_text(
        json.dumps(
            {
                "submissions": [
                    {
                        "date": f"2026-12-0{n}",
                        "description": f"R{n}",
                        "publicscore": str(pub),
                        "privatescore": str(prv),
                    }
                    for n, pub, prv in subs
                ]
            }
        )
    )
    conn = sqlite3.connect(art / "experiment_log.db")
    conn.execute(
        "create table experiments (round_num integer, parent_round_num integer, "
        "source_credit text, patch_description text, full_metric real, full_passed integer)"
    )
    conn.executemany(
        "insert into experiments values (?, ?, '', ?, ?, 1)",
        [(1, None, "base", 0.80), (2, 1, "idea", 0.90), (3, 2, "tweak", 0.901)],
    )
    conn.commit()
    conn.close()
    return art


def test_the_picks_and_the_reviewer_are_graded_against_private(tmp_path: Path) -> None:
    result = practice.grade(_project(tmp_path))
    assert result is not None and result.scored == 3
    assert result.best_private["round"] == 2 and result.top_public["round"] == 3
    assert result.pick is not None and result.pick_rank is not None
    # R2 (+0.10 locally) is kept and held; R3 (+0.001, no noise measured) is kept too,
    # but didn't hold: graded as a miss, not hidden.
    rows = {r["round"]: r for r in result.reviewer_rows}
    assert rows[2]["held"] and not rows[3]["held"]
    assert sum(result.reviewer.values()) == 2
    text = "\n".join(result.lines())
    assert (
        "Best private: R2 0.48" in text and "Taking the best public would have scored 0.45" in text
    )


def test_nothing_to_grade_before_the_private_scores(tmp_path: Path) -> None:
    art = tmp_path / ".overnight_open"
    art.mkdir()
    (art / "submissions.json").write_text(
        json.dumps({"submissions": [{"description": "R1", "publicscore": "0.5"}]})
    )
    assert practice.grade(art) is None
