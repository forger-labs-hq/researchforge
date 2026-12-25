"""No local copy of a submission once Kaggle has scored it (the user's rule, 25 Dec).

A submission file carries the test set's row ids. A CSV competition's file goes once
Kaggle has its public score; a code competition's never stays, since Kaggle submits the
notebook itself. The records stay: the score, the path, when the file went.
"""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from researchforge.kaggle import api, submission
from researchforge.kaggle.benchmark_runner import BenchmarkRunner


def _project(tmp_path: Path, code: bool) -> Path:
    d = tmp_path / ".overnight_comp"
    out = d / "kernel_outputs"
    out.mkdir(parents=True)
    (d / "competition_metadata.json").write_text(json.dumps({"is_code_competition": code}))
    files = {}
    for n in (1, 2, 3):
        f = out / f"nb{n}" / "submission.csv"
        f.parent.mkdir()
        f.write_text("id,y\n1,0.5\n")
        files[str(n)] = {"kernel_ref": f"me/nb{n}", "kernel_version": 1, "submission_file": str(f)}
    (d / "round_outputs.json").write_text(json.dumps(files))
    # R1 scored, R2 still scoring, R3 never submitted.
    (d / "submissions.json").write_text(
        json.dumps(
            {
                "submissions": [
                    {
                        "description": "RF R1: a",
                        "status": "complete",
                        "publicScore": "0.83",
                        "date": "2026-12-25 10:00",
                    },
                    {"description": "RF R2: b", "status": "pending", "date": "2026-12-25 11:00"},
                ]
            }
        )
    )
    return d


def test_a_csv_competitions_file_goes_once_kaggle_scores_it(tmp_path: Path) -> None:
    d = _project(tmp_path, code=False)
    assert submission.forget_scored_files(d) == [1]
    outs = json.loads((d / "round_outputs.json").read_text())
    assert not Path(outs["1"]["submission_file"]).exists()
    assert outs["1"]["submission_file_deleted"]  # the record says when
    assert outs["1"]["submission_rows"] == 1  # the test set's size, kept for the meter
    assert Path(outs["2"]["submission_file"]).exists()  # still scoring: kept
    assert Path(outs["3"]["submission_file"]).exists()  # never submitted: kept, may be offered
    assert submission.leaderboard_by_round(d)[1]["public"] == pytest.approx(0.83)
    assert submission.forget_scored_files(d) == []  # nothing left to do


def test_a_code_competition_keeps_no_copy_and_stays_submittable(tmp_path: Path) -> None:
    d = _project(tmp_path, code=True)
    assert sorted(submission.forget_scored_files(d)) == [1, 2, 3]
    for n in (1, 2, 3):
        assert submission.submittable(d, n)  # Kaggle submits the notebook version
    # Submitting needs only the notebook and the file's name, never the local copy.
    import researchforge.kaggle.submission as sub_mod

    monkey = sub_mod.is_code_competition
    try:
        sub_mod.is_code_competition = lambda a, s: True  # type: ignore[assignment]
        argv = submission.submit_command(d, "comp", 1, "RF R1")
    finally:
        sub_mod.is_code_competition = monkey  # type: ignore[assignment]
    assert argv[argv.index("-k") + 1] == "me/nb1" and argv[argv.index("-f") + 1] == "submission.csv"


def test_collecting_a_code_competition_round_deletes_the_file_at_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    d = tmp_path / ".overnight_comp"
    logs = d / "kernel_outputs" / "nb"
    logs.mkdir(parents=True)
    (d / "competition_metadata.json").write_text(json.dumps({"is_code_competition": True}))
    (logs / "nb.log").write_text("CV Score: 0.71\n")
    (logs / "submission.csv").write_text("id,y\n1,0.5\n")
    monkeypatch.setattr(api, "fetch_kernel_output", lambda ref, o, **kw: sorted(o.iterdir()))
    runner = BenchmarkRunner.__new__(BenchmarkRunner)
    runner.setup = SimpleNamespace(
        artifacts_dir=d,
        baseline_result=SimpleNamespace(cv_score=0.5),
        contract=None,
        competition_metadata=None,
    )
    res = runner.collect_kernel("me/nb", 3, 10.0)
    assert res.outputs is not None
    assert res.outputs["submission_file"].endswith("submission.csv")  # its name is kept
    assert res.outputs["submission_file_deleted"]
    assert not (logs / "submission.csv").exists()
