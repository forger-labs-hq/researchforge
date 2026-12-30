"""The sealed diagnosis: a fixed-format plan from RF's records, hashed before it is tested.

The project below is shaped like Santa 2026's (credits, round titles, the slack lines
its rounds print); the real acceptance ran on a copy of Santa's records (see the PR).
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
from contextlib import closing
from datetime import datetime, timedelta
from pathlib import Path

from researchforge.kaggle import diagnosis

BASE = "jaydenjurianto/santa-2026-baseline-32-bases-377424"
# (round, parent, credit, title, score, minutes)
ROUNDS = [
    (1, None, BASE, "Baseline: 32 bases (public)", 377424, 1),
    (
        2,
        1,
        f"Built on R1 {BASE}; leoprovorov/single-agent-anytime-patch",
        "Frontier merge",
        124427,
        1,
    ),
    (3, 2, f"Built on R1 {BASE}", "Value-level LNS", 124426, 21),
    (
        4,
        3,
        f"Built on R1 {BASE}; round_scripts/closure_lns.py",
        "R3 retry: closure LNS",
        124424,
        20,
    ),
    (5, 4, f"Built on R1 {BASE}", "Re-derivation LNS", 124424, 22),
    (6, 5, f"Built on R1 {BASE}; prvsiyan/santa-is-not-happy", "Merge 123,872 frontier", 123872, 2),
]
SLACK_LOG = [
    {"stream_name": "stdout", "data": "floor total 26898; slack total 97424; slack quantiles "
     "p10=22 p50=83 p90=174 max=233; zero-slack puzzles 5\n"},
    {"stream_name": "stdout", "data": "CV Score: 124424\n"},
]  # fmt: skip


def _project(tmp_path: Path) -> Path:
    art = tmp_path / ".overnight_santa-2026"
    art.mkdir()
    with closing(sqlite3.connect(art / "experiment_log.db")) as conn, conn:
        conn.execute(
            "create table experiments (round_num integer, parent_round_num integer, "
            "patch_description text, source_credit text, full_passed integer, "
            "full_metric real, full_duration real, started_at text)"
        )
        conn.executemany(
            "insert into experiments values (?, ?, ?, ?, 1, ?, ?, ?)",
            [
                (n, p, title, credit, score, minutes * 60, f"2026-12-1{5 + n // 3}T10:00:00")
                for n, p, credit, title, score, minutes in ROUNDS
            ],
        )
    (art / "competition_metadata.json").write_text(
        json.dumps(
            {"metric_direction": "minimize", "deadline": str(datetime.now() + timedelta(days=30))}
        )
    )
    (art / "leaderboard_top.json").write_text(
        json.dumps({"rows": [[f"team{i}", 118199.0 + 200 * i] for i in range(12)]})
    )
    subs = [
        {"description": f"RF R{n}: x", "status": "COMPLETE", "publicscore": str(score),
         "date": f"2026-12-2{n}"}
        for n, *_, score, _m in ROUNDS[4:]
    ]  # fmt: skip
    (art / "submissions.json").write_text(json.dumps({"submissions": subs}))
    (art / "round_outputs.json").write_text(
        json.dumps({"4": {"kernel_ref": "me/rf-santa-2026-aaaa"}})
    )
    log = art / "kernel_outputs" / "rf-santa-2026-aaaa" / "rf-santa-2026-aaaa.log"
    log.parent.mkdir(parents=True)
    log.write_text(json.dumps(SLACK_LOG))
    (art / "pending_hypotheses.json").write_text(
        json.dumps(
            [
                {"idea": "Re-run R3 without the broken dataset", "priority": 1},
                {"idea": "Merge the 124,130 frontier notebooks", "priority": 1},
                {"idea": "Plateau walk with neutral swaps", "rationale": "escape", "priority": 1},
                {"idea": "Done already", "priority": 1, "tested": True},
                {"idea": "Per-puzzle lower bounds", "priority": 2},
                {"idea": "Third idea", "priority": 3},
            ]
        )
    )
    return art


def test_naming_the_base_notebook_is_lineage_not_adoption(tmp_path: Path) -> None:
    fresh = diagnosis.new_public_sources(_project(tmp_path), [
        {"round_num": n, "parent_round_num": p, "source_credit": c} for n, p, c, *_ in ROUNDS
    ])  # fmt: skip
    assert fresh[1] == [BASE]
    assert fresh[2] == ["leoprovorov/single-agent-anytime-patch"]
    assert fresh[3] == fresh[4] == fresh[5] == []  # "Built on R1 …", and a file path
    assert fresh[6] == ["prvsiyan/santa-is-not-happy"]


def test_the_diagnosis_traces_every_estimate_to_a_record(tmp_path: Path) -> None:
    d = diagnosis.build(_project(tmp_path), "santa-2026")
    start = d["starting_point"]
    assert start["best"]["round"] == 6
    assert start["gain_by"] == {"public": 252997 + 552, "mixed": 0, "own": 3}
    titles = [b["title"] for b in d["bottlenecks"]]
    assert titles[0] == "Methods the leaders have that this project lacks"
    lead = d["bottlenecks"][0]
    assert lead["range"] == [123872 - (118199 + 1800), 123872 - 118199]
    slack = next(b for b in d["bottlenecks"] if b["title"].startswith("Search depth"))
    assert any(
        "slack total 97,424" in e and "rf-santa-2026-aaaa.log (R4)" in e for e in slack["evidence"]
    )
    assert any("p90=174" in e for e in slack["evidence"])
    assert "own search removed 3 in 3 rounds" in " ".join(slack["evidence"])
    # The pool's top ideas, minus one a later round took up and one already overtaken.
    assert [c["idea"] for c in d["changes"]] == [
        "Plateau walk with neutral swaps",
        "Per-puzzle lower bounds",
    ]
    assert "by at least 1 (the score is exact)" in d["changes"][0]["kill"]
    assert d["sources"][:2] == [BASE, "leoprovorov/single-agent-anytime-patch"]
    assert "round_scripts/closure_lns.py" not in d["sources"]


def test_a_sealed_version_is_never_written_over_and_its_hash_checks(tmp_path: Path) -> None:
    art = _project(tmp_path)
    one = diagnosis.seal(art, "santa-2026")
    first = one["path"].read_bytes()
    two = diagnosis.seal(art, "santa-2026")
    assert (one["version"], two["version"]) == (1, 2)
    assert one["path"].read_bytes() == first  # v1 untouched
    for s in (one, two):
        assert hashlib.sha256(s["path"].read_bytes()).hexdigest() == s["sha256"]
        meta = json.loads(s["path"].with_suffix(".json").read_text())
        assert meta["sha256"] == s["sha256"] and meta["file"] == s["path"].name
    ledger = [json.loads(x) for x in (art / "diagnoses.jsonl").read_text().splitlines()]
    assert [(e["version"], e["sha256"]) for e in ledger] == [
        (1, one["sha256"]),
        (2, two["sha256"]),
    ]
    text = first.decode()
    for heading in ("## 1. Starting point", "## 2. Bottlenecks", "## 3. Proposed changes"):
        assert heading in text


def test_an_empty_project_still_writes_a_diagnosis(tmp_path: Path) -> None:
    art = tmp_path / ".overnight_x"
    art.mkdir()
    sealed = diagnosis.seal(art, "x")
    assert "No scored round yet." in sealed["path"].read_text()


def test_a_round_that_refreshes_public_outputs_is_neither_side() -> None:
    fresh: dict[int, list[str]] = {12: [], 9: [], 21: ["prvsiyan/santa-is-not-happy"]}
    assert diagnosis.round_side({"round_num": 21, "patch_description": "Merge"}, fresh) == "public"
    refresh = {"round_num": 12, "patch_description": "Drop-3 closure LNS + pool refresh"}
    assert diagnosis.round_side(refresh, fresh) == "mixed"
    own = {"round_num": 9, "patch_description": "Focused C++ DAG-LNS on public puzzles"}
    assert diagnosis.round_side(own, fresh) == "own"


def test_a_recorded_split_shows_in_the_new_bests(tmp_path: Path) -> None:
    art = _project(tmp_path)
    diagnosis.record_split(art, 6, public=500.0, own=52.0, note="notes")
    text = diagnosis.render(diagnosis.build(art, "santa-2026"))
    assert "R6 +552 (split: public 500, own 52)" in text


def test_two_different_bests_are_each_labelled() -> None:
    """Santa v1: "Best: R44 123,606" and "Credit split: Best 123,872 public (R22)" read as
    two bests. Now one is the best in the records, the other the best Kaggle scored."""
    from researchforge.kaggle.diagnosis import _credit_label

    s = {"credit_round": 22, "credit_basis": "public"}
    assert _credit_label(s, {"round": 44, "public_lb": None}) == (
        "Credit split, on the best public score (R22; R44 was never scored on Kaggle)"
    )
    assert "R44's public score is worse" in _credit_label(s, {"round": 44, "public_lb": 1.0})
    assert _credit_label({"credit_round": 44, "credit_basis": "public"}, {"round": 44}) == (
        "Credit split"
    )
