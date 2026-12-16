"""A Kaggle-compute baseline is measured by running the notebook, never read off its title.

On 15 Dec, setup for playground-series-s6e12 recorded 0.83906 as its "Baseline CV
score": the number in a public notebook's title ("S6E12 Part 4 | … | LB 0.83906"),
from a notebook nobody had run. The notebook the project started from measured
0.836606 when it was run unchanged as round 1, and the baseline was corrected by hand.
"""

import json
from pathlib import Path
from typing import Any

import pytest

from researchforge.domain.contract import MetricDirection
from researchforge.kaggle import notebook_baseline as nb
from researchforge.kaggle.competition_reader import CompetitionMetadata
from researchforge.kaggle.contract_generator import generate_contract_for_kaggle
from researchforge.kaggle.orchestrator import OvernightSetup

TITLE = "S6E12 Part 4 | 265 OOF + GenTF Bag | LB 0.83906"
REF = "goodpjw2008/s6e12-part-4-265-oof-gentf-bag-lb-0-83906"


class _Kernel:
    ref = REF
    title = TITLE


@pytest.fixture
def no_kaggle(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(nb, "pull_kernel_source", lambda ref, dest: None)
    monkeypatch.setattr(nb, "list_competition_kernels", lambda slug, **kw: [_Kernel()])


def _meta(direction: str = "maximize") -> CompetitionMetadata:
    return CompetitionMetadata(
        slug="playground-series-s6e12", metric_name="roc_auc", metric_direction=direction
    )


def test_kaggle_compute_setup_does_not_take_the_title_as_the_baseline(
    tmp_path: Path, no_kaggle: None
) -> None:
    result = nb.run_baseline_on_kernel(REF, "playground-series-s6e12", "kaggle_gpu", None, tmp_path)

    assert result.cv_score is None
    assert result.status == nb.PENDING_FIRST_ROUND
    assert result.baseline_metrics["title_claims_lb"] == pytest.approx(0.83906)
    meta = json.loads((tmp_path / "baseline" / "baseline_meta.json").read_text())
    assert meta["cv_score"] is None


def test_no_target_until_there_is_a_baseline_to_improve_on(tmp_path: Path) -> None:
    pending = generate_contract_for_kaggle(_meta(), None, tmp_path)
    measured = generate_contract_for_kaggle(_meta(), 0.836606, tmp_path)
    lower = generate_contract_for_kaggle(_meta("minimize"), 377424.0, tmp_path)

    assert pending.objective.primary_metric.target_value is None
    assert measured.objective.primary_metric.target_value == pytest.approx(0.836606 * 1.03)
    assert lower.objective.primary_metric.target_value == pytest.approx(377424.0 * 0.97)


def test_the_next_round_is_asked_to_run_the_notebook_unchanged(
    tmp_path: Path, no_kaggle: None
) -> None:
    pending = nb.run_baseline_on_kernel(
        REF, "playground-series-s6e12", "kaggle_gpu", None, tmp_path
    )
    request = nb.baseline_round_request(pending)

    assert request is not None
    assert request["kernel_ref"] == REF
    assert "unchanged" in request["instruction"]
    assert '"baseline_round": true' in request["instruction"]
    measured = nb.BaselineResult(REF, TITLE, 0.836606, {}, nb.MEASURED_BY_ROUND)
    assert nb.baseline_round_request(measured) is None


def _setup(tmp_path: Path, direction: str = "maximize") -> Path:
    pending = nb.BaselineResult(REF, TITLE, None, {"title_claims_lb": 0.83906}, "x")
    setup = OvernightSetup(
        competition_slug="playground-series-s6e12",
        data_dir=tmp_path / "data",
        artifacts_dir=tmp_path,
        baseline_result=pending,
        contract=generate_contract_for_kaggle(_meta(direction), None, tmp_path),
    )
    setup.save()
    return tmp_path / "overnight_setup.json"


def _proposal(tmp_path: Path, round_num: int, **fields: Any) -> None:
    (tmp_path / f"proposal_round_{round_num}.json").write_text(json.dumps(fields))


def test_the_baseline_round_sets_the_baseline_and_the_target(tmp_path: Path) -> None:
    path = _setup(tmp_path)
    _proposal(tmp_path, 1, title="Baseline", baseline_round=True, source_credit=REF)

    assert nb.adopt_baseline_round(tmp_path, 1, 0.836606)

    setup = OvernightSetup.load(path)
    assert setup.baseline_result is not None
    assert setup.baseline_result.cv_score == pytest.approx(0.836606)
    assert setup.baseline_result.status == nb.MEASURED_BY_ROUND
    assert setup.baseline_result.baseline_metrics["source"] == "round R1"
    assert setup.contract is not None
    primary = setup.contract.objective.primary_metric
    assert MetricDirection(primary.direction) is MetricDirection.MAXIMIZE
    assert primary.target_value == pytest.approx(0.836606 * 1.03)
    change = json.loads((tmp_path / "config_changes.jsonl").read_text().splitlines()[-1])
    assert change["field"] == "baseline" and change["to"] == pytest.approx(0.836606)
    assert "R1" in change["via"]


def test_only_the_baseline_round_and_only_once(tmp_path: Path) -> None:
    path = _setup(tmp_path)
    _proposal(tmp_path, 1, title="An idea")
    _proposal(tmp_path, 2, title="Baseline", baseline_round=True)
    _proposal(tmp_path, 3, title="Baseline again", baseline_round=True)

    assert not nb.adopt_baseline_round(tmp_path, 1, 0.84)  # an idea's score is not a baseline
    assert nb.adopt_baseline_round(tmp_path, 2, 0.836606)
    assert not nb.adopt_baseline_round(tmp_path, 3, 0.8371)  # a re-run does not move it
    assert not nb.adopt_baseline_round(tmp_path, 2, None)

    setup = OvernightSetup.load(path)
    assert setup.baseline_result is not None
    assert setup.baseline_result.cv_score == pytest.approx(0.836606)
