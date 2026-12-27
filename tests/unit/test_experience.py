"""The experience log (roadmap 5.7) and family priors (5.8).

On a copy of Enveda's records after its close (see the PR): 36 finished rounds; of R62–
R87, 6 steps are measured on the private score (0.201–0.208) and 7 are local only. The
prior those rows give ("external data": 1 of 5 trusted steps held) is what a new
Kaggle project with the same data shape is shown.
"""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

from researchforge.lessons import experience


def test_families_are_named_the_same_in_every_project() -> None:
    f = experience.family_of
    assert f("GroupKFold by inchikey14 instead of KFold") == "fix validation"
    assert f("Adopt public notebook by torrr unchanged") == "public notebook"
    assert f("MassBank external-library rank-1 overlay (on R71)") == "external data"
    assert f("RRF fusion of MassBank/GNPS hits") == "external data"
    assert f("Merge R12 modified cosine + R3 neural rerank") == "ensemble"
    assert f("Entropy-similarity fragment tolerance sweep") == "tuning"
    assert f("Test-set molecular-network rerank") == "postprocess"
    assert f("TF-IDF char n-grams") == "features"
    assert f("DeBERTa transformer fine-tune") == "tuning"
    assert f("A CatBoost model") == "model"
    assert f("something else entirely") == "other"


def _project(tmp_path: Path) -> Path:
    art = tmp_path / ".overnight_comp"
    art.mkdir()
    (art / "competition_metadata.json").write_text(json.dumps({"metric_direction": "maximize"}))
    subs = [(1, 0.50, 0.40), (2, 0.60, 0.48), (3, 0.61, 0.45)]
    (art / "submissions.json").write_text(
        json.dumps(
            {
                "submissions": [
                    {
                        "date": f"2026-12-0{n}",
                        "description": f"R{n}",
                        "publicscore": str(a),
                        "privatescore": str(b),
                    }
                    for n, a, b in subs
                ]
            }
        )
    )
    conn = sqlite3.connect(art / "experiment_log.db")
    conn.execute(
        "create table experiments (round_num integer, parent_round_num integer, "
        "patch_description text, source_credit text, full_passed integer, full_metric real)"
    )
    conn.executemany(
        "insert into experiments values (?, ?, ?, '', 1, ?)",
        [
            (1, None, "baseline", 0.80),
            (2, 1, "from L-001: GroupKFold split", 0.90),
            (3, 2, "blend two models", 0.95),
            (4, 3, "a CatBoost model", 0.97),  # never submitted: local only
        ],
    )
    conn.commit()
    conn.close()
    return art


def test_one_row_per_finished_round_with_the_most_trusted_reward(tmp_path: Path) -> None:
    rows = {r["round"]: r for r in experience.rows_for_kaggle(_project(tmp_path), "comp")}
    assert rows[2]["basis"] == "private" and rows[2]["trusted"]
    assert abs(rows[2]["reward"] - 0.08) < 1e-9 and rows[2]["lessons"] == ["L-001"]
    assert rows[3]["family"] == "ensemble" and rows[3]["reward"] < 0  # held publicly, not privately
    assert rows[4]["basis"] == "local" and not rows[4]["trusted"] and rows[4]["private"] is None
    assert rows[1]["reward"] is None  # no parent
    assert experience.record(list(rows.values())) == 4
    assert experience.record(list(rows.values())) == 4  # rewritten, not duplicated
    assert len(experience.all_rows()) == 4


def test_priors_rank_families_from_matching_trusted_rows_only(tmp_path: Path) -> None:
    rows = experience.rows_for_kaggle(_project(tmp_path), "comp")
    priors = experience.family_priors({"platform": ["kaggle"]}, rows)
    assert {p["family"]: (p["wins"], p["losses"]) for p in priors} == {
        "fix validation": (1, 0),
        "ensemble": (0, 1),
    }  # the local-only CatBoost round doesn't count
    assert priors[0]["family"] == "fix validation"
    assert "fix validation (1 of 1 held)" in experience.prior_line(priors)
    # A project with another data shape, or none of the rows: no order, as before.
    assert (
        experience.family_priors({"platform": ["kaggle"], "data_shape": ["grouped_rows"]}, rows)
        == []
    )
    assert experience.family_priors({"platform": ["repo"]}, rows) == []
    assert experience.prior_line([]) == ""
