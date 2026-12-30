"""The novelty check before a round runs (roadmap 3.3)."""

from __future__ import annotations

import json
import sqlite3
from contextlib import closing
from pathlib import Path

import pytest

from researchforge.kaggle import novelty

FILLER = [f"user{i}/casmi26-baseline-pipeline-v{i}" for i in range(60)]  # common words


@pytest.fixture()
def art(tmp_path: Path) -> Path:
    a = tmp_path / ".overnight_comp"
    a.mkdir()
    runs = dict.fromkeys(FILLER, "2026-11-01 10:00:00.000")
    runs |= {
        "kozy/evidence-gated-reranking": "2026-11-18 09:00:00.000",
        "late/massbank-overlay-trick": "2026-11-25 09:00:00.000",  # after the rounds
        "cos/casmi26-0532-repro-iter17-keep1": "2026-12-09 09:00:00.000",
        "glo/casmi26-0510-trainret": "2026-11-10 09:00:00.000",
        "me/rf-comp-abc12345": "2026-11-01 09:00:00.000",  # one of ours
    }
    (a / "watcher_config.json").write_text(json.dumps({"kernel_runs": runs}))
    (a / "kernel_board.json").write_text(
        json.dumps(
            {
                "rows": [
                    {"ref": "kozy/evidence-gated-reranking", "title": "Evidence-gated reranking"}
                ]
            }
        )
    )
    rounds = [
        (10, "2026-11-15T10:00:00", "RL reranker: seed ensemble MLP policy", 0.40, 1, "", "R9"),
        (11, "2026-11-19T10:00:00", "Evidence-gated MassBank overlay (on R10)", 0.41, 0, "", "R10"),
        (12, "2026-11-19T11:00:00", "MassBank overlay trick on R10", None, None, "timeout", "R10"),
        (
            13,
            "2026-11-19T12:00:00",
            "RL reranker: seed ensemble MLP policy x3000",
            0.39,
            1,
            "",
            "R10",
        ),
        (
            14,
            "2026-11-19T13:00:00",
            "Library rank-1 overlay (on R10)",
            0.41,
            0,
            "",
            "idea from glo/casmi26-0510-trainret",
        ),
        (
            15,
            "2026-12-10T16:00:00",
            "Public 0.532 iter17 KEEP1 fusion (cos)",
            0.53,
            1,
            "",
            "cos/casmi26-0532-repro-iter17-keep1",
        ),
    ]
    with closing(sqlite3.connect(a / "experiment_log.db")) as conn, conn:
        conn.execute(
            "CREATE TABLE experiments (round_num INTEGER PRIMARY KEY, started_at TEXT, "
            "patch_description TEXT, full_metric REAL, full_improved INTEGER, "
            "rejected_reason TEXT, source_credit TEXT)"
        )
        conn.executemany("INSERT INTO experiments VALUES (?,?,?,?,?,?,?)", rounds)
    conn.close()
    (a / "proposal_round_15.json").write_text(
        json.dumps(
            {
                "title": "Public 0.532 iter17 KEEP1 fusion (cos)",
                "description": (
                    "Runs the public notebook cos/casmi26-0532-repro-iter17-keep1 as a round."
                ),
                "kernel_sources": ["pop/casmi26-scorer", "cos/casmi26-0532-repro-iter17-keep1"],
            }
        )
    )
    return a


def _verdicts(art: Path) -> dict[int, novelty.Verdict]:
    return {n: v for n, _start, v in novelty.replay(art, 1, 99)}


def test_replay_verdicts(art: Path) -> None:
    v = _verdicts(art)
    assert v[10].kind == "novel"
    # A notebook run the day before names the idea's rare words: published, and named.
    assert v[11].kind == "published"
    assert v[11].matches[0].ref == "kozy/evidence-gated-reranking"
    # The only notebook naming R12's idea was first seen after R12 started: not used.
    assert v[12].kind == "novel"
    # Our own R10 proposed the same change: tried, with its result.
    assert v[13].kind == "tried" and v[13].matches[0].ref == "R10"
    assert "full 0.4" in v[13].matches[0].result
    # The credit names the notebook the idea came from: published, credited.
    assert v[14].kind == "published" and v[14].matches[0].ref == "glo/casmi26-0510-trainret"
    # Runs a public notebook's code: a re-run, named before the shared inputs.
    assert v[15].kind == "public_rerun"
    assert [m.ref for m in v[15].matches][:2] == [
        "cos/casmi26-0532-repro-iter17-keep1",
        "pop/casmi26-scorer",
    ]


def test_our_own_notebooks_never_count(art: Path) -> None:
    verdict = novelty.check(
        art, "Rank-1 tweak", before="2026-12-01T00:00:00", credit="from me/rf-comp-abc12345"
    )
    assert verdict.kind == "novel"


def test_cli_replay_and_idea(art: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from typer.testing import CliRunner

    from researchforge.cli import app
    from researchforge.kaggle import control_cli

    monkeypatch.setattr(control_cli, "_artifacts", lambda competition: art)
    out = CliRunner().invoke(app, ["kaggle", "novelty", "comp", "--replay", "10-15"]).output
    assert "R11 (2026-11-19T10:00): published" in out
    assert "kozy/evidence-gated-reranking" in out
    assert "1 novel" in out or "2 novel" in out
    out = CliRunner().invoke(app, ["kaggle", "novelty", "comp", "Evidence-gated reranking"]).output
    assert out.startswith("published") and "kozy/evidence-gated-reranking" in out
