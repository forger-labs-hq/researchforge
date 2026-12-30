"""Rounds link to the pool idea they tried, and Kaggle's failures aren't the idea's.

The rows below are real: Name That LLM's R195 refusal and a notebook round's
proposal as the overnight skill wrote it (2 Dec 2026).
"""

from __future__ import annotations

import json
import sqlite3
from contextlib import closing
from pathlib import Path

import pytest
from typer.testing import CliRunner

from researchforge.kaggle import idea_links as il
from researchforge.kaggle.hypothesis_pool import mark_tested

QUOTA = (
    "Push failed: Kaggle refused the push of justforgags/rf-name-that-llm-5f19dd99, so no "
    "notebook was created: Maximum weekly GPU quota of 60.00 hours reached."
)
GONE = (
    "Kaggle no longer has the notebook justforgags/rf-name-that-llm-67c3ad08 (404): it was "
    "deleted or never created, so its result cannot be collected"
)
NOTEBOOK_ROUND = {
    "title": "0.730 lightningv08 GLM vote v(12-02) + jinghengwu segs",
    "source_credit": "lightningv08/0-730-qwen3-8-27b-pb115-54-feature-glm-vote",
    "hypothesis": "",
}


class TestOutcome:
    @pytest.mark.parametrize(
        ("improved", "error", "expected"),
        [
            (True, None, "improved"),
            (False, None, "no_improvement"),
            (False, QUOTA, "infrastructure"),
            (False, GONE, "infrastructure"),
            (False, "Traceback ... torch.OutOfMemoryError: CUDA out of memory", "infrastructure"),
            (
                False,
                "still running on Kaggle as a/b after 240 min; collected when it finishes",
                "pending",
            ),
            (False, "Notebook Exceeded Allowed Compute on the hidden test set", "failed"),
            (False, "ValueError: shapes (3,) and (4,) not aligned", "failed"),
        ],
    )
    def test_labels(self, improved: bool, error: str | None, expected: str) -> None:
        assert il.classify_outcome(improved, error) == expected


class TestFindIdea:
    POOL = [
        {"idea": "Dual GLM-based classifier ensemble", "source": "kernel_watcher"},
        {
            "idea": "Run lightningv08's 0.730 GLM vote notebook",
            "source": "kernel_watcher",
            "kernel_ref": "lightningv08/0-730-qwen3-8-27b-pb115-54-feature-glm-vote",
        },
        {"idea": "Calibrate the meta-learner with temperature scaling", "source": "resynthesize"},
    ]

    def test_by_id_first(self) -> None:
        wanted = il.idea_id(self.POOL[2]["idea"])
        assert il.find_idea(self.POOL, {"idea_id": wanted, **NOTEBOOK_ROUND}) == (2, "id")

    def test_a_notebook_round_links_by_its_ref(self) -> None:
        # The old 60-character text match never linked these: the credit is a ref.
        assert il.find_idea(self.POOL, NOTEBOOK_ROUND) == (1, "notebook")

    def test_then_by_text(self) -> None:
        proposal = {"hypothesis": "calibrate the meta-learner with temperature scaling"}
        assert il.find_idea(self.POOL, proposal) == (2, "text")

    def test_nothing_is_guessed(self) -> None:
        assert il.find_idea(self.POOL, {"title": "Something else entirely"}) is None
        assert il.is_notebook_run(NOTEBOOK_ROUND)
        assert not il.is_notebook_run({"source_credit": "kchuang's E295 notebook"})

    def test_mark_tested_records_how_it_linked(self, tmp_path: Path) -> None:
        (tmp_path / "pending_hypotheses.json").write_text(json.dumps(self.POOL))
        assert mark_tested(tmp_path, NOTEBOOK_ROUND, 190, "infrastructure")
        pool = json.loads((tmp_path / "pending_hypotheses.json").read_text())
        assert pool[1]["tested_in_round"] == 190
        assert pool[1]["tested_link"] == "notebook"
        assert pool[1]["tested_outcome"] == "infrastructure"


def test_relink_reports_without_writing(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from researchforge.cli import app
    from researchforge.kaggle.experiment_loop import OvernightExperimentLoop

    d = tmp_path / ".overnight_comp"
    d.mkdir()
    (d / "overnight_setup.json").write_text(json.dumps({"competition_slug": "comp"}))
    pool = TestFindIdea.POOL
    (d / "pending_hypotheses.json").write_text(json.dumps(pool))
    loop = OvernightExperimentLoop.__new__(OvernightExperimentLoop)
    loop.db_path = d / "experiment_log.db"
    loop._init_database()
    with closing(sqlite3.connect(d / "experiment_log.db")) as c, c:
        for num, reason in ((1, None), (2, QUOTA), (3, None), (4, "ValueError: bad")):
            c.execute(
                "INSERT INTO experiments (round_num, patch_description, patch_code, "
                "rejected_reason, full_improved) VALUES (?, 't', '', ?, 0)",
                (num, reason),
            )
    (d / "proposal_round_1.json").write_text(json.dumps(NOTEBOOK_ROUND))
    (d / "proposal_round_2.json").write_text(
        json.dumps({"source_credit": "someone/another-notebook", "hypothesis": ""})
    )
    (d / "proposal_round_4.json").write_text(json.dumps({"title": "own idea", "hypothesis": ""}))
    before = (d / "pending_hypotheses.json").read_text()

    report = il.relink_report(d)
    assert report["rounds"] == 4 and report["linked_before"] == 0
    assert report["by"]["notebook"] == 1 and report["linked_after"] == 1
    assert report["notebook_runs"] == [2] and report["no_proposal"] == [3]
    assert report["unlinked"] == [4]
    assert report["relabelled"] == {"failed -> infrastructure": 1}
    assert (d / "pending_hypotheses.json").read_text() == before  # nothing written

    monkeypatch.setenv("RESEARCHFORGE_OVERNIGHT_DIR", str(d))
    monkeypatch.setenv("RESEARCHFORGE_NO_SKILL_REFRESH", "1")
    out = CliRunner().invoke(app, ["kaggle", "relink", "comp"])
    assert out.exit_code == 0, out.output
    assert "Ran a whole public notebook (a source of its own): 1" in out.output
    assert "Outcome failed -> infrastructure: 1 round(s)" in out.output
