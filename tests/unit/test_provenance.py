"""Provenance (roadmap 2.1): copied / blend / own, recorded by ResearchForge at creation.

Rounds from before 2.1 are tagged by the backfill, which is benchmarks' collect.py rules
moved into RF. Replayed by hand on every project in the workspace (read-only), it gives
collect.py's numbers exactly: Enveda 188 rounds, 161 crediting public work directly, 181
building on it, 7 clean own; Squares 339 / 271 / 339 / 0 (see the PR). The credit strings
below are real ones from those two projects.
"""

from __future__ import annotations

import json
import sqlite3
from contextlib import closing
from pathlib import Path

import pytest
from pydantic import ValidationError

from researchforge.experiments.context_export import PlannedExperimentEntry
from researchforge.kaggle import provenance

# (round, parent, credit, description), as Enveda's log has them.
ENVEDA = [
    (58, None, "own", "Library search baseline"),
    (61, 58, "R58; REINFORCE (Williams 1992); Plackett-Luce policy-gradient ranking", "RL"),
    (62, 61, "R61; REINFORCE (Williams 1992); PG-Rank (Singh & Joachims 2019)", "RL (on R61)"),
    (128, None, "kozykappa/enveda-casmi-2026-evidence-gated-reranking", "Evidence reranking"),
    (184, None, "cosmorin/casmi26-0532-repro-iter17-keep1", "Public 0.532 iter17 (cosmorin)"),
    (185, None, "", "Rerank tweak on R128"),
]
# Squares credits name the Kaggler without a slash.
SQUARES = [
    (28, None, "own", "Stretch-to-neighbour insert"),
    (290, None, "samanyu1808 new-bank-submit", "new bank"),
    (294, 290, "Own R28 stretch-to-neighbour insert recipe on goodpjw2008 Hopper Records", "R293"),
    (295, 290, "samanyu1808 new-bank-submit, SIS submit v2 certified search", "R293"),
]


def _log(d: Path, rows: list[tuple[int, int | None, str, str]]) -> Path:
    d.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(d / "experiment_log.db")) as conn, conn:
        conn.execute(
            "create table experiments (round_num integer, parent_round_num integer, "
            "source_credit text, patch_description text)"
        )
        conn.executemany("insert into experiments values (?, ?, ?, ?)", rows)
    return d


class TestBackfill:
    def test_enveda_copied_rounds_and_own_ones_on_public_lineage(self, tmp_path: Path) -> None:
        t = provenance.table(_log(tmp_path, ENVEDA))
        assert t[184]["kind"] == "public_rerun"
        assert t[184]["sources"] == ["cosmorin/casmi26-0532-repro-iter17-keep1"]
        assert (t[58]["kind"], t[58]["lineage"]) == ("own_change", "own")
        # R61/R62 cite papers, not notebooks: own changes, on the own R58.
        assert (t[62]["kind"], t[62]["lineage"]) == ("own_change", "own")
        # Naming R128 in the description makes it build on R128's public notebook.
        assert (t[185]["kind"], t[185]["lineage"]) == ("own_change", "public")
        assert all(e["by"] == "backfill" for e in t.values())

    def test_squares_handles_without_a_slash(self, tmp_path: Path) -> None:
        t = provenance.table(_log(tmp_path, SQUARES))
        assert t[290]["kind"] == t[295]["kind"] == "public_rerun"
        # "Own …" is its own change, but on public work (parent R290).
        assert (t[294]["kind"], t[294]["lineage"]) == ("own_change", "public")
        assert provenance.summary(tmp_path) == {
            "rounds": 4,
            "public_directly": 2,
            "public_lineage": 3,
            "own": 1,
        }

    @pytest.mark.parametrize(
        ("credit", "public"),
        [
            ("goodpjw2008 Hopper Records LB 22.08827", True),
            ("kmmmvs public merge", True),
            ("basin hopping (alexchilton)", True),
            ("idea from lightningv08 '0.717 baseline'", True),
            ("me/rf-r12 output", False),  # a notebook RF pushed itself
            ("MS/MS spectra matched by m/z", False),
            ("project's own", False),
        ],
    )
    def test_credit_rules(self, credit: str, public: bool) -> None:
        assert provenance.is_public_adoption(credit, "") is public


class TestAtCreation:
    def test_kernel_port_stamps_a_public_rerun_even_with_attached_outputs(
        self, tmp_path: Path
    ) -> None:
        from researchforge.kaggle.kernel_port import build_proposal

        k = tmp_path / "nb"
        k.mkdir()
        cells = [{"cell_type": "code", "source": ["print('hi')\n"]}]
        (k / "nb.ipynb").write_text(json.dumps({"cells": cells}))
        meta = {"kernel_sources": ["someone/upstream-notebook"]}
        (k / "kernel-metadata.json").write_text(json.dumps(meta))
        proposal, _ = build_proposal(k, "cosmorin/casmi26-0532", title="Adopt 0.532")
        assert provenance.of_proposal(proposal) == {
            "kind": "public_rerun",
            "sources": ["cosmorin/casmi26-0532"],
        }

    def test_attached_public_outputs_are_a_blend_and_rf_rounds_are_not(self) -> None:
        blend = {"kernel_sources": ["a/outputs-one", "me/rf-r12", "b/outputs-two"]}
        assert provenance.of_proposal(blend) == {
            "kind": "public_blend",
            "sources": ["a/outputs-one", "b/outputs-two"],
        }
        assert provenance.of_proposal({"kernel_sources": ["me/rf-r12"]})["kind"] == "own_change"
        assert provenance.of_proposal({"source_credit": "anything"})["kind"] == "own_change"

    def test_the_recorded_kind_wins_over_the_credit_text(self, tmp_path: Path) -> None:
        d = _log(tmp_path, [(1, None, "own", "x"), (2, 1, "a tweak", "y"), (3, 2, "", "z")])
        provenance.record(d, 2, {"provenance": {"kind": "public_rerun", "sources": ["c/nb"]}})
        provenance.record(d, 3, {})
        t = provenance.table(d)
        assert (t[2]["kind"], t[2]["by"], t[2]["sources"]) == ("public_rerun", "creation", ["c/nb"])
        assert (t[3]["kind"], t[3]["by"], t[3]["lineage"]) == ("own_change", "creation", "public")
        assert t[1]["lineage"] == "own"

    def test_a_hand_written_patch_crediting_public_work_counts_as_public(
        self, tmp_path: Path
    ) -> None:
        d = _log(tmp_path, [(1, None, "cosmorin/casmi26-0532-repro", "pasted in by hand")])
        provenance.record(d, 1, {"source_credit": "cosmorin/casmi26-0532-repro"})
        t = provenance.table(d)
        assert (t[1]["kind"], t[1]["credits_public"], t[1]["lineage"]) == (
            "own_change",
            True,
            "public",
        )
        assert provenance.summary(d)["public_directly"] == 1

    def test_no_log_yet(self, tmp_path: Path) -> None:
        assert provenance.table(tmp_path) == {}


class TestRepoPlanFields:
    def _entry(self, **extra: str) -> PlannedExperimentEntry:
        return PlannedExperimentEntry(
            key="k", title="t", change_summary="c", patch_file="patches/k.patch", **extra
        )

    def test_copied_code_names_its_licence(self) -> None:
        e = self._entry(source="https://github.com/o/r/pull/7", license="MIT")
        assert (e.source, e.licence) == ("https://github.com/o/r/pull/7", "MIT")
        with pytest.raises(ValidationError, match="source needs licence"):
            self._entry(source="https://github.com/o/r/pull/7")
        with pytest.raises(ValidationError, match="say where it came from"):
            self._entry(licence="MIT")
        assert self._entry().source is None


class TestPrBody:
    def _exp(self, n: int, parents: list[str], prov: object) -> object:
        from datetime import UTC, datetime

        from researchforge.domain.experiment import Experiment

        now = datetime.now(UTC)
        return Experiment(
            experiment_id=f"exp-00{n}",
            plan_id="plan-001",
            hypothesis_id="hyp-001",
            parent_experiment_ids=parents,
            title=f"t{n}",
            change_summary="c",
            patch_text="",
            patch_sha256="0",
            provenance=prov,
            created_at=now,
            updated_at=now,
        )

    def test_where_the_change_came_from(self) -> None:
        from researchforge.domain.experiment import ExperimentProvenance as P
        from researchforge.shipping.pr_body import _origin_lines

        base = self._exp(1, [], P(source="https://github.com/o/r/pull/7", licence="MIT"))
        fix = P(kind="validation_fix", unlocked_files=["benchmarks/evaluate.py"])
        winner = self._exp(2, ["exp-001"], fix)
        text = "\n".join(_origin_lines(winner, [base, winner]))  # type: ignore[arg-type]
        assert "## Where the change came from" in text
        assert "**exp-001** includes outside code from https://github.com/o/r/pull/7" in text
        assert "(licence: MIT)" in text
        assert "**exp-002** changes the evaluation (`benchmarks/evaluate.py`)" in text

        own = self._exp(3, [], P())
        assert "no outside code is declared" in "\n".join(_origin_lines(own, [own]))  # type: ignore[arg-type]
        legacy = self._exp(4, [], None)
        assert _origin_lines(legacy, [legacy]) == []  # type: ignore[arg-type]
