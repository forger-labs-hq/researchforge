"""1.2 leak scan, data layer: the split checked on its rows, from a split manifest."""

from __future__ import annotations

import csv
import json
from pathlib import Path

from typer.testing import CliRunner

from researchforge.cli import app
from researchforge.score_audit import split_data
from researchforge.score_audit.models import FindingStatus
from researchforge.score_audit.run import run_audit
from researchforge.split_manifest import write_split_manifest

# nomad2018's train.csv repeats lattice features with different targets (real rows).
NOMAD_HEADER = [
    "id",
    "spacegroup",
    "number_of_total_atoms",
    "percent_atom_al",
    "percent_atom_ga",
    "percent_atom_in",
    "lattice_vector_1_ang",
    "lattice_vector_2_ang",
    "lattice_vector_3_ang",
    "lattice_angle_alpha_degree",
    "lattice_angle_beta_degree",
    "lattice_angle_gamma_degree",
    "formation_energy_ev_natom",
    "bandgap_energy_ev",
]
NOMAD_ROWS = [
    [
        "649",
        "206",
        "80.0",
        "0.3438",
        "0.375",
        "0.2812",
        "9.509",
        "9.5087",
        "9.5087",
        "90.0031",
        "90.0032",
        "89.9967",
        "0.1985",
        "2.1405",
    ],
    [
        "1979",
        "206",
        "80.0",
        "0.3438",
        "0.375",
        "0.2812",
        "9.509",
        "9.5087",
        "9.5087",
        "90.0031",
        "90.0032",
        "89.9967",
        "0.2079",
        "2.1632",
    ],
    [
        "2019",
        "167",
        "30.0",
        "0.0",
        "0.6667",
        "0.3333",
        "5.2326",
        "5.232",
        "13.9994",
        "90.0004",
        "89.9997",
        "120.0003",
        "0.1413",
        "1.6924",
    ],
    [
        "2038",
        "167",
        "30.0",
        "0.0",
        "0.6667",
        "0.3333",
        "5.2326",
        "5.232",
        "13.9994",
        "90.0004",
        "89.9997",
        "120.0003",
        "0.1416",
        "1.6845",
    ],
    [
        "1",
        "33",
        "80.0",
        "0.625",
        "0.375",
        "0.0",
        "9.9523",
        "8.5513",
        "9.1775",
        "90.0026",
        "90.0023",
        "90.0017",
        "0.068",
        "3.4387",
    ],
]
NOMAD_FEATURES = NOMAD_HEADER[1:12]


def _nomad_table(folder: Path, extra: list[list[str]] | None = None) -> None:
    with (folder / "train.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(NOMAD_HEADER)
        w.writerows(NOMAD_ROWS + (extra or []))


def _finding(root: Path):  # type: ignore[no-untyped-def]
    return next(f for f in run_audit(root).findings if f.check == "split data")


class TestEnvedaSplitOnItsRows:
    """Enveda's benchmark held out one spectrum per structure and kept the rest."""

    def _structures(self) -> tuple[list[str], list[str]]:
        # Three spectra per structure, as in Enveda's synthetic_train.parquet.
        keys = [f"KEY{i:06d}" for i in range(6) for _ in range(3)]
        return [str(i) for i in range(len(keys))], keys

    def test_per_structure_holdout_puts_every_held_out_structure_in_the_pool(
        self, tmp_path: Path
    ) -> None:
        ids, keys = self._structures()
        held = [0, 3, 6]  # first spectrum of the first three structures
        kept = [i for i in range(len(ids)) if i not in held]
        write_split_manifest(
            tmp_path / "artifacts" / "split_manifest.json",
            eval_ids=[ids[i] for i in held],
            train_ids=[ids[i] for i in kept],
            groups={"inchikey14": ([keys[i] for i in held], [keys[i] for i in kept])},
        )
        finding = _finding(tmp_path)
        assert finding.status is FindingStatus.PROBLEM
        assert "3 of 3 held-out groups (100%)" in finding.detail

    def test_holding_out_whole_structures_passes(self, tmp_path: Path) -> None:
        ids, keys = self._structures()
        held = [0, 1, 2, 3, 4, 5]  # all spectra of the first two structures
        kept = [i for i in range(len(ids)) if i not in held]
        write_split_manifest(
            tmp_path / "artifacts" / "split_manifest.json",
            eval_ids=[ids[i] for i in held],
            train_ids=[ids[i] for i in kept],
            groups={"inchikey14": ([keys[i] for i in held], [keys[i] for i in kept])},
        )
        finding = _finding(tmp_path)
        assert finding.status is FindingStatus.OK
        assert finding.evidence == [
            "`inchikey14`: 0 of 2 held-out groups (0%) also have training rows"
        ]


class TestRows:
    def test_the_same_row_on_both_sides(self, tmp_path: Path) -> None:
        write_split_manifest(
            tmp_path / "artifacts" / "split_manifest.json",
            eval_ids=["a", "b"],
            train_ids=["b", "c"],
        )
        finding = _finding(tmp_path)
        assert finding.status is FindingStatus.PROBLEM
        assert "1 row id(s) are both held out and in training" in finding.detail

    def test_nomad_repeats_at_the_datas_own_rate_are_not_a_leak(self, tmp_path: Path) -> None:
        _nomad_table(tmp_path)
        write_split_manifest(
            tmp_path / "artifacts" / "split_manifest.json",
            eval_ids=["1979", "2038"],
            train_ids=["649", "2019", "1"],
            table={
                "path": "train.csv",
                "id_column": "id",
                "target": "bandgap_energy_ev",
                "features": NOMAD_FEATURES,
            },
        )
        scan = split_data.scan_manifest(tmp_path / "artifacts" / "split_manifest.json", tmp_path)
        assert scan.duplicates == 2
        assert scan.within_train_repeats == 0.0
        # Every held-out row repeats a training row here, and training rows don't repeat
        # each other, so this tiny split *is* flagged; the rate comparison is what saves
        # the real data (below).
        assert _finding(tmp_path).status is FindingStatus.PROBLEM

    def test_when_training_repeats_as_often_the_split_adds_nothing(self, tmp_path: Path) -> None:
        # Real nomad: 62.1% of held-out rows repeat a training row; 61.5% of training
        # rows repeat each other. Shape the same: pairs on both sides.
        _nomad_table(tmp_path)
        write_split_manifest(
            tmp_path / "artifacts" / "split_manifest.json",
            eval_ids=["1979", "1"],
            train_ids=["649", "2019", "2038"],
            table={
                "path": "train.csv",
                "id_column": "id",
                "target": "bandgap_energy_ev",
                "features": NOMAD_FEATURES,
            },
        )
        finding = _finding(tmp_path)
        assert finding.status is FindingStatus.OK
        assert any("the split doesn't add to it" in e for e in finding.evidence)

    def test_a_target_copied_into_a_feature(self, tmp_path: Path) -> None:
        rows = [["id", "x", "leak", "y"]] + [
            [str(i), str(i % 7), str(i % 2), str(i % 2)] for i in range(40)
        ]
        with (tmp_path / "t.csv").open("w", newline="", encoding="utf-8") as f:
            csv.writer(f).writerows(rows)
        write_split_manifest(
            tmp_path / "artifacts" / "split_manifest.json",
            eval_ids=[str(i) for i in range(0, 40, 5)],
            train_ids=[str(i) for i in range(40) if i % 5],
            table={"path": "t.csv", "id_column": "id", "target": "y"},
        )
        finding = _finding(tmp_path)
        assert finding.status is FindingStatus.PROBLEM
        assert "`leak`" in finding.detail

    def test_a_feature_that_tells_the_sides_apart(self, tmp_path: Path) -> None:
        rows = [["id", "year", "y"]] + [[str(i), str(2000 + i), str(i % 3)] for i in range(40)]
        with (tmp_path / "t.csv").open("w", newline="", encoding="utf-8") as f:
            csv.writer(f).writerows(rows)
        write_split_manifest(  # a time split: the held-out rows are all later
            tmp_path / "artifacts" / "split_manifest.json",
            eval_ids=[str(i) for i in range(30, 40)],
            train_ids=[str(i) for i in range(30)],
            table={"path": "t.csv", "id_column": "id", "target": "y"},
        )
        finding = _finding(tmp_path)
        assert finding.status is FindingStatus.WARNING
        assert "`year`" in finding.title and "AUC 1.00" in finding.title


class TestWithoutAManifest:
    def test_it_says_how_to_get_the_check(self, tmp_path: Path) -> None:
        finding = _finding(tmp_path)
        assert finding.status is FindingStatus.UNKNOWN
        assert "artifacts/split_manifest.json" in finding.detail

    def test_a_bad_manifest_is_reported_not_raised(self, tmp_path: Path) -> None:
        (tmp_path / "artifacts").mkdir()
        (tmp_path / "artifacts" / "split_manifest.json").write_text("{", encoding="utf-8")
        assert _finding(tmp_path).status is FindingStatus.UNKNOWN

    def test_another_manifest_path_from_the_command_line(
        self, cli_runner: CliRunner, tmp_path: Path
    ) -> None:
        other = tmp_path / "out" / "split.json"
        write_split_manifest(other, eval_ids=["a"], train_ids=["a"])
        result = cli_runner.invoke(
            app, ["audit", str(tmp_path), "--manifest", str(other), "--json"]
        )
        assert result.exit_code == 0, result.output
        report = json.loads(result.stdout)
        split = next(f for f in report["findings"] if f["check"] == "split data")
        assert split["status"] == "problem"
