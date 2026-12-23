"""1.1 `researchforge audit`: on Enveda's real split code and real scores."""

from __future__ import annotations

import json
import sqlite3
from contextlib import closing
from pathlib import Path

import pytest
from typer.testing import CliRunner

from researchforge.cli import app
from researchforge.score_audit import leaderboard, repo, split_code
from researchforge.score_audit.models import FindingStatus, Verdict
from researchforge.score_audit.run import run_audit

# Enveda's benchmark.py split (lines 50-63 and its scoring loop), as it ran in Nov 2026.
ENVEDA_SPLIT = """
import numpy as np

def main():
    rng = np.random.default_rng(SEED)
    spectra_per_struct = train_df.groupby("inchikey14").size()
    eligible = np.asarray(spectra_per_struct[spectra_per_struct >= 2].index)
    n_val = min(N_VAL, len(eligible))
    val_structs = rng.choice(eligible, size=n_val, replace=False)

    is_val_struct = train_df.inchikey14.isin(val_structs)
    holdout_rows = train_df[is_val_struct].groupby("inchikey14").head(1)
    val_mask = train_df.index.isin(holdout_rows.index)
    pool_mask = ~val_mask

    pool_lib = SpectralLibrary(train_df.neutral_mass.values[pool_mask])
    val_df = train_df[val_mask]
    for row in val_df.itertuples():
        guesses = rank_candidates_for_molecule(pool_lib, [row.binned_spec], row.neutral_mass)
        for rank, smi in enumerate(guesses, start=1):
            if smiles_to_key.get(smi) == row.inchikey14:
                rr = 1.0 / rank
                break
"""

# The fix: every spectrum of a held-out structure leaves the library.
ENVEDA_GROUPED = ENVEDA_SPLIT.replace(
    """    holdout_rows = train_df[is_val_struct].groupby("inchikey14").head(1)
    val_mask = train_df.index.isin(holdout_rows.index)
    pool_mask = ~val_mask""",
    """    holdout_rows = train_df[is_val_struct].groupby("inchikey14").head(1)
    val_mask = train_df.index.isin(holdout_rows.index)
    pool_mask = ~train_df["inchikey14"].isin(holdout_rows["inchikey14"])""",
)

# Enveda's contract, as written for its local MRR@25 benchmark.
CONTRACT = """
version: 1
project:
  name: "Enveda_CASMI_2026"
  mode: improve_repository
objective:
  description: "Improve MRR@25 for CASMI26 molecule identification"
  primary_metric:
    name: "mrr_at_25"
    direction: maximize
repository:
  baseline_ref: "main"
execution:
  mode: venv
  trusted_repository: true
  full_command: "python benchmark.py"
  result_file: "artifacts/results.json"
permissions:
  editable_paths:
    - "casmi_lib_search.py"
  protected_paths:
    - "benchmark.py"
"""

# Enveda's own-method rounds with both scores (experiment_log.db, submissions.json).
ENVEDA_PAIRS = [
    (87, 0.9364, "0.200", "2026-11-19 09:56:10"),
    (85, 0.9338, "0.200", "2026-11-19 09:56:40"),
    (82, 0.9324, "0.208", "2026-11-19 09:56:55"),
    (81, 0.9309, "0.208", "2026-11-19 09:57:05"),
    (75, 0.9305, "0.208", "2026-11-20 02:27:00"),
]


def _kaggle_project(root: Path, slug: str, pairs: list[tuple[int, float, str, str]]) -> Path:
    d = root / f".overnight_{slug}"
    d.mkdir(parents=True)
    with closing(sqlite3.connect(d / "experiment_log.db")) as conn:
        conn.execute(
            "CREATE TABLE experiments (round_num INTEGER PRIMARY KEY, full_passed INTEGER, "
            "full_metric REAL)"
        )
        conn.executemany(
            "INSERT INTO experiments VALUES (?, 1, ?)", [(r, local) for r, local, _, _ in pairs]
        )
        # A copied public notebook: scored on Kaggle only, never locally.
        conn.execute("INSERT INTO experiments VALUES (172, 0, 0.0)")
        conn.commit()
    subs = [
        {
            "date": date,
            "description": f"RF R{r}: own method",
            "status": "complete",
            "publicscore": public,
        }
        for r, _, public, date in pairs
    ]
    subs.append(
        {
            "date": "2026-12-09 17:38",
            "description": "RF R172: copied",
            "status": "complete",
            "publicscore": "0.524",
        }
    )
    (d / "submissions.json").write_text(json.dumps({"submissions": subs}), encoding="utf-8")
    return d


class TestSplitCode:
    def test_enveda_benchmark_is_flagged_where_the_leak_is(self) -> None:
        [leak] = split_code.scan_source(ENVEDA_SPLIT, "benchmark.py")
        assert leak.key == "inchikey14"
        assert 'groupby("inchikey14").head(1)' in leak.pick
        assert leak.complement == "pool_mask = ~val_mask"
        assert leak.answer_line is not None  # the score checks guesses against the key

    def test_holding_out_whole_groups_passes(self) -> None:
        assert split_code.scan_source(ENVEDA_GROUPED, "benchmark.py") == []

    def test_de_duplicating_and_excluding_by_key_is_not_a_leak(self) -> None:
        # From an Enveda round notebook: a key-level exclusion, a proper grouped split.
        source = (
            "nat = nat.dropna().drop_duplicates('ik14')\n"
            "ex = tr[tr['ingest_lib'] == 'enveda-np-examples']\n"
            "nat = nat[~nat['ik14'].isin(set(ex['inchikey14']))]\n"
        )
        assert split_code.scan_source(source, "kernel.py") == []

    def test_scripts_a_contract_runs_are_found(self, tmp_path: Path) -> None:
        (tmp_path / "benchmark.py").write_text("x = 1\n", encoding="utf-8")
        (tmp_path / "pkg").mkdir()
        (tmp_path / "pkg" / "eval.py").write_text("x = 1\n", encoding="utf-8")
        found = split_code.scripts_in_command("python benchmark.py && python -m pkg.eval", tmp_path)
        assert [p.name for p in found] == ["benchmark.py", "eval.py"]


class TestLocalAgainstLeaderboard:
    def test_enveda_first_own_rounds_disagree_far_beyond_noise(self, tmp_path: Path) -> None:
        d = _kaggle_project(tmp_path, "enveda", ENVEDA_PAIRS)
        cmp = leaderboard.compare(d)
        assert [p.round_num for p in cmp.pairs] == [87, 85, 82, 81, 75]  # submission order
        assert len(cmp.beyond) == 5
        assert "0.15" in cmp.threshold

    def test_a_round_never_scored_locally_is_left_out(self, tmp_path: Path) -> None:
        d = _kaggle_project(tmp_path, "enveda", ENVEDA_PAIRS)
        assert 172 not in {p.round_num for p in leaderboard.compare(d).pairs}

    def test_scores_that_agree_pass(self, tmp_path: Path) -> None:
        # S6E12, 22-23 Dec: local CV against public AUC.
        pairs = [
            (30, 0.838146, "0.83874", "2026-12-22 12:27"),
            (26, 0.838128, "0.83879", "2026-12-23 13:02"),
            (24, 0.838143, "0.83875", "2026-12-23 13:04"),
            (23, 0.838119, "0.8388", "2026-12-23 13:04"),
        ]
        d = _kaggle_project(tmp_path, "playground-series-s6e12", pairs)
        assert leaderboard.compare(d).beyond == []

    def test_spearman(self) -> None:
        assert leaderboard.spearman([1, 2, 3], [10, 20, 30]) == pytest.approx(1.0)
        assert leaderboard.spearman([1, 2, 3], [30, 20, 10]) == pytest.approx(-1.0)
        assert leaderboard.spearman([1, 2], [1, 2]) is None


class TestGraderSafety:
    def test_enveda_contract_protects_its_benchmark(self, tmp_path: Path) -> None:
        (tmp_path / "researchforge.yaml").write_text(CONTRACT, encoding="utf-8")
        (tmp_path / "benchmark.py").write_text("x = 1\n", encoding="utf-8")
        spec, error = repo.load_contract(tmp_path)
        assert spec is not None, error
        files = repo.score_files(spec, tmp_path)
        assert {f.path: f.editable for f in files} == {
            "benchmark.py": False,
            "artifacts/results.json": False,
        }

    def test_an_editable_benchmark_is_a_problem(self, tmp_path: Path) -> None:
        loose = CONTRACT.replace(
            '- "casmi_lib_search.py"', '- "casmi_lib_search.py"\n    - "benchmark.py"'
        )
        loose = loose.replace(
            '  protected_paths:\n    - "benchmark.py"\n', "  protected_paths: []\n"
        )
        (tmp_path / "researchforge.yaml").write_text(loose, encoding="utf-8")
        (tmp_path / "benchmark.py").write_text("x = 1\n", encoding="utf-8")
        report = run_audit(tmp_path)
        grader = next(f for f in report.findings if f.check == "grader safety")
        assert grader.status is FindingStatus.PROBLEM
        assert grader.evidence == ["benchmark.py (benchmark script)"]


class TestVerdict:
    def test_enveda_folder_is_not_trusted_on_both_counts(self, tmp_path: Path) -> None:
        (tmp_path / "researchforge.yaml").write_text(CONTRACT, encoding="utf-8")
        (tmp_path / "benchmark.py").write_text(ENVEDA_SPLIT, encoding="utf-8")
        _kaggle_project(tmp_path, "enveda", ENVEDA_PAIRS)
        report = run_audit(tmp_path)
        status = {f.check: f.status for f in report.findings}
        assert status["split code"] is FindingStatus.PROBLEM
        assert status["local vs leaderboard"] is FindingStatus.PROBLEM
        assert status["grader safety"] is FindingStatus.OK
        assert report.verdict is Verdict.NOT_TRUSTED
        assert "inchikey14" in report.reason

    def test_after_the_grouped_fix_the_split_passes(self, tmp_path: Path) -> None:
        (tmp_path / "researchforge.yaml").write_text(CONTRACT, encoding="utf-8")
        (tmp_path / "benchmark.py").write_text(ENVEDA_GROUPED, encoding="utf-8")
        report = run_audit(tmp_path)
        split = next(f for f in report.findings if f.check == "split code")
        assert split.status is FindingStatus.OK
        # Noise was never measured, so the local score isn't settled yet.
        assert report.verdict is Verdict.UNKNOWN

    def test_agreement_on_too_few_rounds_is_not_trust(self, tmp_path: Path) -> None:
        _kaggle_project(
            tmp_path, "c", [(1, 0.80, "0.81", "2026-12-01"), (2, 0.82, "0.82", "2026-12-02")]
        )
        report = run_audit(tmp_path)
        assert report.verdict is Verdict.UNKNOWN


class TestCommand:
    def test_a_plain_folder_is_audited_and_left_untouched(
        self, cli_runner: CliRunner, tmp_path: Path
    ) -> None:
        folder = tmp_path / "plain"
        folder.mkdir()
        (folder / "benchmark.py").write_text(ENVEDA_SPLIT, encoding="utf-8")
        before = sorted(p.name for p in folder.rglob("*"))
        result = cli_runner.invoke(app, ["audit", str(folder)])
        assert result.exit_code == 0, result.output
        assert "No ResearchForge project here" in result.stdout
        assert "Local score: NOT TRUSTED" in result.stdout
        assert sorted(p.name for p in folder.rglob("*")) == before

    def test_json_output(self, cli_runner: CliRunner, tmp_path: Path) -> None:
        result = cli_runner.invoke(app, ["audit", str(tmp_path), "--json"])
        assert result.exit_code == 0, result.output
        payload = json.loads(result.stdout)
        assert payload["verdict"] == "unknown"
        assert {f["check"] for f in payload["findings"]} >= {"split code", "noise"}

    def test_a_missing_folder_is_an_error(self, cli_runner: CliRunner, tmp_path: Path) -> None:
        result = cli_runner.invoke(app, ["audit", str(tmp_path / "nope")])
        assert result.exit_code == 1
