"""The credit split (roadmap 2.2): how much of the best trusted score is RF's own work.

Replayed read-only on the real projects (see the PR): Enveda "Best 0.3700 private
(R184): public work. RF's own changes on its line added +0.0000"; Santa own +2 (R11),
+2 from mixed rounds (R12, R14). The credits below are real ones.
"""

from __future__ import annotations

import json
import sqlite3
from contextlib import closing
from pathlib import Path

import pytest

from researchforge.kaggle import credit
from researchforge.kaggle.diagnosis import round_side

BASE = "jaydenjurianto/santa-2026-baseline-32-bases-377424"
POOLS = "pools by leoprovorov, viktorbarbarich, ozertuu"
# (round, parent, credit, title, local)
SANTA = [
    (1, None, BASE, "Baseline", 377424),
    (2, 1, f"leoprovorov/single-agent-anytime-patch; {POOLS}", "Frontier merge", 124427),
    (6, 2, f"Program {POOLS}; LNS idea from leoprovorov/single-agent-anytime-patch", "LNS", 124426),
    (11, 6, f"Exact closure model from our R8 (round_scripts/closure_lns.py); {POOLS}",
     "Closure LNS drop-3", 124424),
    (12, 11, f"Built on R1 {BASE} via R11; closure LNS from our R8/R11; {POOLS}",
     "Drop-3 closure LNS + pool refresh", 124423),
    (21, 12, f"Built on R1 {BASE} via R20; new program sources prvsiyan/santa-is-not-happy",
     "Merge 123,872-era public frontier", 123872),
]  # fmt: skip


def _project(tmp_path: Path, rows: list[tuple], subs: list[dict]) -> Path:  # type: ignore[type-arg]
    d = tmp_path / ".overnight_santa-2026"
    d.mkdir()
    with closing(sqlite3.connect(d / "experiment_log.db")) as conn, conn:
        conn.execute(
            "create table experiments (round_num integer, parent_round_num integer, "
            "source_credit text, patch_description text, full_passed integer, full_metric real)"
        )
        conn.executemany(
            "insert into experiments values (?, ?, ?, ?, 1, ?)",
            [(n, p, c, t, m) for n, p, c, t, m in rows],
        )
    (d / "competition_metadata.json").write_text(json.dumps({"metric_direction": "minimize"}))
    (d / "submissions.json").write_text(json.dumps({"submissions": subs}))
    return d


def _sub(n: int, public: float, private: str = "") -> dict:  # type: ignore[type-arg]
    return {
        "description": f"RF R{n}: x", "status": "COMPLETE", "date": f"2026-12-2{n % 10}",
        "publicscore": str(public), "privatescore": private,
    }  # fmt: skip


def test_santa_without_logs_pools_read_again_count_as_mixed(tmp_path: Path) -> None:
    subs = [_sub(12, 124423), _sub(21, 123872)]
    s = credit.split(_project(tmp_path, SANTA, subs))
    assert s is not None
    assert s["exact"] and s["best"]["round"] == 21 and s["best"]["basis"] == "public"
    sides = {x["round"]: x["side"] for x in s["line"]}
    assert sides == {1: "public", 2: "public", 6: "public", 11: "mixed", 12: "mixed", 21: "public"}
    assert (s["own_added"], s["mixed_added"]) == (0.0, 3.0)
    assert s["mixed_rounds"] == [11, 12]
    assert (
        "Earlier on the line, rounds that mixed public outputs with RF's own change "
        "(R11, R12) added +3, split unknown." in s["sentence"]
    )


def test_the_rounds_own_log_split_decides(tmp_path: Path) -> None:
    """Santa R11's log: the goodpjw2008 pool filled 2 puzzles, our search saved 0."""
    d = _project(tmp_path, SANTA, [_sub(12, 124423), _sub(21, 123872)])
    logs = {
        11: ["source /kaggle/input/notebooks/me/rf-santa-2026-6b08c179/submission.csv: "
             "improved/filled 1000 puzzles",
             "source /kaggle/input/datasets/goodpjw2008/santa-2026-dag-lns-programs/x.csv: "
             "improved/filled 2 puzzles",
             "drop-3 closure LNS: 240/240 finished, saved 0 on 0 puzzles"],
        12: ["source /kaggle/input/notebooks/me/rf-santa-2026-7a6bdf19/submission.csv: "
             "improved/filled 1000 puzzles",
             "drop-3 closure LNS: 360/360 finished, saved 1 on 1 puzzles"],
    }  # fmt: skip
    outputs = {}
    for n, lines in logs.items():
        ref = f"rf-santa-2026-r{n}"
        (d / "kernel_outputs" / ref).mkdir(parents=True)
        chunks = [{"stream_name": "stdout", "data": ln + "\n"} for ln in lines]
        (d / "kernel_outputs" / ref / f"{ref}.log").write_text(json.dumps(chunks))
        outputs[str(n)] = {"kernel_ref": f"me/{ref}"}
    (d / "round_outputs.json").write_text(json.dumps(outputs))
    s = credit.split(d)
    assert s is not None
    sides = {x["round"]: x["side"] for x in s["line"]}
    assert (sides[11], sides[12]) == ("public", "own")
    assert s["own_added"] == 1.0 and s["best_own"]["round"] == 12


def test_a_private_score_wins_and_a_public_rerun_is_all_public(tmp_path: Path) -> None:
    rows = [
        (183, None, "ozertuu/casmi26-public-lb-0-531-neural-rank-1-swap-on", "Public 0.531", 0.53),
        (184, None, "cosmorin/casmi26-0532-repro-iter17-keep1", "Public 0.532 (cosmorin)", 0.53),
    ]
    subs = [_sub(183, 0.531, "0.364"), _sub(184, 0.532, "0.370")]
    d = _project(tmp_path, rows, subs)
    (d / "competition_metadata.json").write_text(json.dumps({"metric_direction": "maximize"}))
    s = credit.split(d)
    assert s is not None and s["best"]["basis"] == "private" and s["best"]["round"] == 184
    assert s["public_work"] and s["own_added"] == 0.0
    assert "public work. RF's own changes on its line added +0.0000." in s["sentence"]
    assert "No change of RF's own has improved on its parent yet." in s["sentence"]


@pytest.mark.parametrize(
    ("credit_text", "title", "side"),
    [
        # Squares: newer outputs of public work already used are still public work.
        ("goodpjw2008 Hopper Records LB 22.08321; kozykappa LP Polish", "Pre-pulled", "public"),
        ("Own slp.hop (R100/R102 recipe); per-N gap targeting from inversion/x-per-puzzle-lb",
         "Micro-delta re-hop", "own"),
        ("penguin069 / nilanjansaha123 public notebook outputs; own slp.hop", "Pool", "mixed"),
    ],
)  # fmt: skip
def test_squares_credit_shapes(credit_text: str, title: str, side: str) -> None:
    row = {
        "round_num": 5,
        "parent_round_num": 4,
        "source_credit": credit_text,
        "patch_description": title,
    }
    assert round_side(row, {5: []}) == side  # fmt: skip


def test_one_broken_submission_doesnt_make_an_exact_score_noisy() -> None:
    local = {n: 22.0 + n / 1000 for n in range(1, 12)}
    public = dict(local)
    public[5] = 22.566  # Squares R313: Kaggle scored a broken file
    assert credit._exact({"local": local, "public": public})
    public[6] = 23.0
    assert not credit._exact({"local": local, "public": public})


def test_an_unmeasured_noise_is_said_out_loud(tmp_path: Path) -> None:
    rows = [(1, None, "own baseline", "base", 0.80), (2, 1, "own tweak", "tweak", 0.8003)]
    d = _project(tmp_path, rows, [_sub(2, 0.79)])
    (d / "competition_metadata.json").write_text(json.dumps({"metric_direction": "maximize"}))
    s = credit.split(d)
    assert s is not None and s["best"]["basis"] == "public" and not s["exact"]
    assert "noise not measured" in s["sentence"]
    assert "those gains can't be told from luck" in s["sentence"]


def test_a_recorded_split_wins_over_every_rule(tmp_path: Path) -> None:
    """Squares R338: titled "Merge Hopper 08318", but the merge added 0 and the hop won."""
    from researchforge.kaggle import diagnosis

    rows = [
        (1, None, "own baseline", "base", 22.0832),
        (2, 1, "goodpjw2008 Hopper Records LB 22.08318", "Merge Hopper 08318 + hop n=935", 22.0831),
        (3, 2, "own hop", "hop + new union-register download", 22.0830),
    ]  # fmt: skip
    d = _project(tmp_path, rows, [_sub(1, 22.0832), _sub(3, 22.0830)])
    assert credit.split(d)["line"][1]["side"] == "public"  # the credit rule alone
    diagnosis.record_split(d, 2, public=0.0, own=1e-4, note="the merge added nothing")
    diagnosis.record_split(d, 3, public=6e-5, own=4e-5, note="part each")
    s = credit.split(d)
    assert {x["round"]: x["side"] for x in s["line"]}[2] == "own"
    assert s["own_added"] == pytest.approx(1.4e-4) and s["mixed_added"] == 0.0


def test_an_open_source_tool_is_our_search_unless_run_unchanged() -> None:
    tool = {
        "round_num": 5,
        "patch_description": "sq_engine plain hop",
        "source_credit": "Ross Wade, Growing Packings Code and Data (sq_engine, CC BY 4.0)",
    }
    assert round_side(tool, {5: []}) == "own"
    rerun = {**tool, "source_credit": "lns.cpp by prvsiyan (MIT), run unchanged from its output"}
    assert round_side(rerun, {5: []}) == "public"  # fmt: skip
