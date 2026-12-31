"""The vault (roadmap 1.5): held-back training rows, scored inside the notebook.

Each scenario runs the real wrapped script in its own Python process, as a Kaggle
notebook would, on a made-up competition folder: the vault line it prints, the files
it leaves behind, and what ResearchForge reads from the log.
"""

from __future__ import annotations

import csv
import json
import math
import random
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from researchforge.kaggle import api, vault
from researchforge.kaggle.benchmark_runner import BenchmarkRunner

pytest.importorskip("pandas")

SLUG = "made-up-comp"


def _write(path: Path, header: list[str], rows: list[list[Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


def _read(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def _binary_comp(root: Path, n_train: int = 2000, n_test: int = 500) -> Path:
    """A binary task where f1 predicts the target well."""
    rng = random.Random(3)
    comp = root / "input" / SLUG
    train = []
    for i in range(n_train):
        f1 = rng.random()
        train.append([i, round(f1, 6), round(rng.random(), 6), int(f1 + rng.gauss(0, 0.2) > 0.5)])
    _write(comp / "train.csv", ["id", "f1", "f2", "target"], train)
    test = [[n_train + i, round(rng.random(), 6), round(rng.random(), 6)] for i in range(n_test)]
    _write(comp / "test.csv", ["id", "f1", "f2"], test)
    _write(comp / "sample_submission.csv", ["id", "target"], [[r[0], 0.5] for r in test])
    return comp


ROUND = """
import pandas as pd
train = pd.read_csv("{comp}/train.csv")
test = pd.read_csv("{comp}/test.csv")
print("training rows", len(train))
print("CV Score: 0.9000")
pd.DataFrame({{"id": test["id"], "target": test["f1"]}}).to_csv("submission.csv", index=False)
"""


def _run(
    tmp_path: Path,
    round_code: str,
    *,
    metric: dict[str, Any] | None = None,
    inputs: dict[str, Any] | None = None,
    env: dict[str, str] | None = None,
    **cfg: Any,
) -> tuple[dict[str, Any] | None, subprocess.CompletedProcess[str], Path]:
    out = tmp_path / "working"
    out.mkdir(exist_ok=True)
    settings = vault.VaultConfig(
        seed=7, metric=metric or {"source": "standard", "name": "roc_auc", "label": "Roc Auc"}
    )
    for k, v in cfg.items():
        setattr(settings, k, v)
    script = vault.wrap(
        round_code.format(comp=tmp_path / "input" / SLUG),
        settings,
        SLUG,
        inputs,
        extra={"input_root": str(tmp_path / "input"), "work_root": str(tmp_path / "rf")},
    )
    (out / "experiment.py").write_text(script)
    import os

    done = subprocess.run(
        [sys.executable, "experiment.py"],
        cwd=out,
        capture_output=True,
        text=True,
        timeout=120,
        env={**os.environ, **(env or {})},
        check=False,
    )
    return vault.parse(done.stdout), done, out


def _auc(y: list[int], p: list[float]) -> float:
    pos = [s for s, t in zip(p, y, strict=True) if t == 1]
    neg = [s for s, t in zip(p, y, strict=True) if t == 0]
    wins = sum((a > b) + 0.5 * (a == b) for a in pos for b in neg)
    return wins / (len(pos) * len(neg))


class TestARound:
    def test_the_vault_is_held_back_scored_and_taken_out(self, tmp_path: Path) -> None:
        comp = _binary_comp(tmp_path)
        result, done, out = _run(tmp_path, ROUND)
        assert done.returncode == 0, done.stderr
        assert result is not None and result["status"] == "measured"
        assert result["strategy"] == "rows" and result["fraction"] == pytest.approx(0.2, abs=0.03)
        # Error groups (3.2), if any, are a table only: no rows or ids leave the notebook.
        table = {"column", "kind", "group", "n", "share", "score", "impact"}
        assert all(set(g) == table for g in result.get("groups", []))
        # The round trained without the vault rows...
        seen = int(
            next(x for x in done.stdout.splitlines() if x.startswith("training rows")).split()[-1]
        )
        assert seen == 2000 - result["n"]
        # ...the submission holds exactly the real test rows, in their order...
        sub = _read(out / "submission.csv")
        assert [r["id"] for r in sub] == [r["id"] for r in _read(comp / "test.csv")]
        # ...and the vault score is the metric on the held-back rows.
        held = {r["id"]: r for r in _read(tmp_path / "rf" / SLUG / "test.csv")[500:]}
        rows = [r for r in _read(comp / "train.csv") if r["id"] in held]
        expected = _auc([int(r["target"]) for r in rows], [float(r["f1"]) for r in rows])
        assert result["vault"] == pytest.approx(expected, abs=1e-6)
        assert 0 < result["noise"] < 0.05

    def test_the_same_rows_are_held_back_every_round(self, tmp_path: Path) -> None:
        _binary_comp(tmp_path)
        first, _, _ = _run(tmp_path, ROUND)
        again, _, _ = _run(tmp_path, ROUND)
        assert first and again and first["vault"] == again["vault"] and first["n"] == again["n"]

    def test_the_rounds_own_score_is_read_never_the_vaults(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _binary_comp(tmp_path)
        _, done, _ = _run(tmp_path, ROUND)
        art = tmp_path / ".overnight_q"
        logs = art / "kernel_outputs" / "nb"
        logs.mkdir(parents=True)
        (logs / "nb.log").write_text(done.stdout)
        (logs / "submission.csv").write_text("id,target\n1,0.5\n")
        monkeypatch.setattr(api, "fetch_kernel_output", lambda ref, o, **kw: sorted(o.iterdir()))
        runner = BenchmarkRunner.__new__(BenchmarkRunner)
        runner.setup = SimpleNamespace(
            artifacts_dir=art,
            baseline_result=SimpleNamespace(cv_score=0.5),
            contract=None,
            competition_metadata=None,
        )
        res = runner.collect_kernel("me/nb", 1, 10.0)
        assert res.metric_value == pytest.approx(0.9)  # the round's CV Score line
        assert res.outputs is not None and res.outputs["vault"]["status"] == "measured"
        # A log with only the vault's line has no score of the round's own.
        (logs / "nb.log").write_text('RF_VAULT {"status": "measured", "vault": 0.71}\n')
        assert runner.collect_kernel("me/nb", 1, 10.0).passed is False


class TestEveryKindOfCompetition:
    def test_an_exact_score_competition_needs_no_vault(self, tmp_path: Path) -> None:
        comp = tmp_path / "input" / SLUG
        _write(comp / "train.csv", ["id", "x"], [[i, i] for i in range(100)])
        _write(comp / "test.csv", ["id", "x"], [[i, i] for i in range(100, 110)])
        _write(comp / "sample_submission.csv", ["id", "answer"], [[i, 0] for i in range(100, 110)])
        code = 'open("submission.csv", "w").write("id,answer\\n100,1\\n")\n'
        result, done, out = _run(tmp_path, code)
        assert done.returncode == 0 and result is not None and result["status"] == "off"
        assert "exact-score" in result["reason"]
        assert (out / "submission.csv").read_text() == "id,answer\n100,1\n"  # untouched

    def test_class_probability_submissions_score_with_log_loss(self, tmp_path: Path) -> None:
        rng = random.Random(5)
        comp = tmp_path / "input" / SLUG
        authors = ["EAP", "HPL", "MWS"]
        train = [[f"id{i}", "x" * rng.randint(1, 9), rng.choice(authors)] for i in range(600)]
        _write(comp / "train.csv", ["id", "text", "author"], train)
        test = [[f"t{i}", "y"] for i in range(50)]
        _write(comp / "test.csv", ["id", "text"], test)
        _write(
            comp / "sample_submission.csv",
            ["id", *authors],
            [[r[0], 0.33, 0.33, 0.34] for r in test],
        )
        code = """
import pandas as pd
t = pd.read_csv("{comp}/test.csv")
guess = pd.DataFrame({{"id": t["id"], "EAP": 0.5, "HPL": 0.25, "MWS": 0.25}})
guess.to_csv("submission.csv", index=False)
"""
        result, done, out = _run(
            tmp_path,
            code,
            metric={"source": "standard", "name": "log_loss", "label": "Multiclass Loss"},
        )
        assert done.returncode == 0, done.stderr
        assert result is not None and result["status"] == "measured"
        assert len(_read(out / "submission.csv")) == 50
        assert 0.5 < result["vault"] < 2.0  # constant guesses: near -log(1/3)

    def test_an_older_competitions_zipped_tables_are_vaulted_too(self, tmp_path: Path) -> None:
        """Spooky's files on Kaggle are train.zip, test.zip and sample_submission.zip."""
        import pandas as pd

        rng = random.Random(6)
        comp = tmp_path / "input" / SLUG
        comp.mkdir(parents=True)
        authors = ["EAP", "HPL", "MWS"]
        train = pd.DataFrame(
            {
                "id": [f"id{i}" for i in range(600)],
                "text": ["x" * rng.randint(1, 9) for _ in range(600)],
                "author": [rng.choice(authors) for _ in range(600)],
            }
        )
        train.to_csv(comp / "train.zip", index=False)
        test = pd.DataFrame({"id": [f"t{i}" for i in range(50)], "text": "y"})
        test.to_csv(comp / "test.zip", index=False)
        sample = test[["id"]].assign(EAP=0.33, HPL=0.33, MWS=0.34)
        sample.to_csv(comp / "sample_submission.zip", index=False)
        code = """
import pandas as pd
train = pd.read_csv("{comp}/train.zip")
t = pd.read_csv("{comp}/test.zip")
print("training rows", len(train))
guess = pd.DataFrame({{"id": t["id"], "EAP": 0.5, "HPL": 0.25, "MWS": 0.25}})
guess.to_csv("submission.csv", index=False)
"""
        result, done, out = _run(
            tmp_path,
            code,
            metric={"source": "standard", "name": "log_loss", "label": "Multiclass Loss"},
        )
        assert done.returncode == 0, done.stderr
        assert result is not None and result["status"] == "measured", result
        assert len(_read(out / "submission.csv")) == 50  # the vault rows taken back out
        assert "training rows 600" not in done.stdout  # the round saw fewer: some are held back

    def test_the_test_set_comes_later_in_time_so_the_vault_is_the_latest_rows(
        self, tmp_path: Path
    ) -> None:
        comp = tmp_path / "input" / SLUG
        days = [f"2024-01-{d:02d}" for d in range(1, 29)]
        train = [[i, days[i % 28], i % 7, int(i % 7 > 3)] for i in range(560)]
        train.sort(key=lambda r: r[1])
        _write(comp / "train.csv", ["id", "date", "x", "target"], train)
        test = [[1000 + i, "2024-02-01", i % 7] for i in range(40)]
        _write(comp / "test.csv", ["id", "date", "x"], test)
        _write(comp / "sample_submission.csv", ["id", "target"], [[r[0], 0] for r in test])
        code = """
import pandas as pd
t = pd.read_csv("{comp}/test.csv")
tr = pd.read_csv("{comp}/train.csv")
print("latest training day", tr["date"].max())
pd.DataFrame({{"id": t["id"], "target": t["x"] / 7}}).to_csv("submission.csv", index=False)
"""
        result, done, _ = _run(tmp_path, code)
        assert done.returncode == 0, done.stderr
        assert result is not None and result["strategy"] == "time"
        latest = next(x for x in done.stdout.splitlines() if x.startswith("latest")).split()[-1]
        assert latest < "2024-01-28"  # the last days were held back

    def test_whole_groups_are_held_back_when_a_group_column_is_set(self, tmp_path: Path) -> None:
        comp = tmp_path / "input" / SLUG
        train = [[i, f"g{i // 10}", i % 5, int(i % 5 > 2)] for i in range(1000)]
        _write(comp / "train.csv", ["id", "molecule", "x", "target"], train)
        test = [[5000 + i, f"h{i}", i % 5] for i in range(30)]
        _write(comp / "test.csv", ["id", "molecule", "x"], test)
        _write(comp / "sample_submission.csv", ["id", "target"], [[r[0], 0] for r in test])
        code = """
import pandas as pd
t = pd.read_csv("{comp}/test.csv")
tr = pd.read_csv("{comp}/train.csv")
print("groups seen", ",".join(sorted(set(tr["molecule"]))))
pd.DataFrame({{"id": t["id"], "target": t["x"] / 5}}).to_csv("submission.csv", index=False)
"""
        result, done, _ = _run(tmp_path, code, group_column="molecule")
        assert done.returncode == 0, done.stderr
        assert result is not None and result["strategy"] == "groups"
        seen = set(
            next(x for x in done.stdout.splitlines() if x.startswith("groups"))
            .split()[-1]
            .split(",")
        )
        held = {f"g{i}" for i in range(100)} - seen
        assert held and len(seen) + len(held) == 100  # no group split across the two sides


class TestPublicNotebooksAndAccidents:
    def test_a_blend_of_other_submissions_is_not_measured(self, tmp_path: Path) -> None:
        _binary_comp(tmp_path)
        code = """
import pandas as pd
s = pd.read_csv("{comp}/sample_submission.csv").iloc[:500]
s.to_csv("submission.csv", index=False)
"""
        result, done, out = _run(tmp_path, code)
        assert done.returncode == 0 and result is not None and result["status"] == "unmeasured"
        assert len(_read(out / "submission.csv")) == 500

    def test_attached_models_mark_the_vault_contaminated(self, tmp_path: Path) -> None:
        _binary_comp(tmp_path)
        result, _, _ = _run(tmp_path, ROUND, inputs={"model_sources": ["someone/model/1"]})
        assert result is not None and result["status"] == "contaminated"
        assert "Kaggle Models" in result["reason"] and result["vault"] is not None

    def test_reading_the_original_file_around_the_guards_is_caught(self, tmp_path: Path) -> None:
        comp = _binary_comp(tmp_path)
        code = f"""
import io, pandas as pd
with io.open({str(comp.parent)!r} + "/" + {SLUG!r} + "/train.csv") as f:  # past the guards
    f.read()
t = pd.read_csv("{{comp}}/test.csv")
pd.DataFrame({{{{"id": t["id"], "target": t["f1"]}}}}).to_csv("submission.csv", index=False)
"""
        result, done, _ = _run(tmp_path, code)
        assert done.returncode == 0, done.stderr
        assert result is not None and result["status"] == "contaminated"

    def test_a_path_built_in_pieces_still_reads_the_prepared_copy(self, tmp_path: Path) -> None:
        _binary_comp(tmp_path)
        code = f"""
import os, pandas as pd
base = {str(tmp_path / "input")!r}
train = pd.read_csv(os.path.join(base, {SLUG!r}, "train.csv"))
print("training rows", len(train))
t = pd.read_csv(os.path.join(base, {SLUG!r}, "test.csv"))
pd.DataFrame({{"id": t["id"], "target": t["f1"]}}).to_csv("submission.csv", index=False)
"""
        result, done, _ = _run(tmp_path, code.replace("{", "{{").replace("}", "}}"))
        assert done.returncode == 0, done.stderr
        assert result is not None and result["status"] == "measured"
        seen = int(
            next(x for x in done.stdout.splitlines() if x.startswith("training rows")).split()[-1]
        )
        assert seen == 2000 - result["n"]

    def test_rewritten_ids_never_leave_a_file_that_could_be_submitted(self, tmp_path: Path) -> None:
        _binary_comp(tmp_path)
        code = """
import pandas as pd
t = pd.read_csv("{comp}/test.csv")
as_floats = pd.DataFrame({{"id": t["id"].astype(float), "target": t["f1"]}})
as_floats.to_csv("submission.csv", index=False)
"""
        result, done, out = _run(tmp_path, code)
        assert result is not None and result["status"] == "failed"
        assert not (out / "submission.csv").exists()

    def test_a_round_that_crashes_still_has_the_vault_taken_out(self, tmp_path: Path) -> None:
        comp = _binary_comp(tmp_path)
        code = ROUND + 'raise RuntimeError("late failure")\n'
        result, done, out = _run(tmp_path, code)
        assert done.returncode != 0 and "late failure" in done.stderr
        assert result is not None and result["status"] == "measured"
        assert len(_read(out / "submission.csv")) == len(_read(comp / "test.csv"))

    def test_kaggles_rerun_of_a_code_competition_runs_the_round_unchanged(
        self, tmp_path: Path
    ) -> None:
        _binary_comp(tmp_path)
        result, done, out = _run(tmp_path, ROUND, env={"KAGGLE_IS_COMPETITION_RERUN": "1"})
        assert done.returncode == 0 and result is not None and result["status"] == "off"
        assert "training rows 2000" in done.stdout and len(_read(out / "submission.csv")) == 500


class TestMetrics:
    def test_kaggles_own_metric_code_runs_with_its_helper_module(self, tmp_path: Path) -> None:
        _binary_comp(tmp_path)
        code = """
import kaggle_metric_utilities
import numpy as np

def score(solution, submission, row_id_column_name):
    del solution[row_id_column_name]
    del submission[row_id_column_name]
    y = solution.values[:, 0]
    p = submission.values[:, 0]
    return kaggle_metric_utilities.safe_call_score(lambda a, b: float(np.mean(np.abs(a - b))), y, p)
"""
        result, done, _ = _run(
            tmp_path, ROUND, metric={"source": "kaggle_code", "label": "Mean Abs", "code": code}
        )
        assert done.returncode == 0, done.stderr
        assert result is not None and result["status"] == "measured"
        assert result["metric_source"] == "kaggle_code" and 0 < result["vault"] < 1

    @pytest.mark.parametrize(
        ("name", "key"),
        [
            ("Roc Auc Score", "roc_auc"),
            ("Balanced Accuracy Score", "balanced_accuracy"),
            ("Categorization Accuracy", "accuracy"),
            ("Root Mean Squared Error", "rmse"),
            ("Root Mean Squared Logarithmic Error", "rmsle"),
            ("Mean Absolute Error", "mae"),
            ("Multiclass Loss", "log_loss"),
            ("MAP@3", "map@3"),
            ("Quadratic Weighted Kappa", "qwk"),
            ("Santa 2026 Metric", ""),
            ("Gemma Judge Score", ""),
        ],
    )
    def test_kaggle_metric_names_map_to_the_harness_metrics(self, name: str, key: str) -> None:
        assert vault.standard_key(name) == key

    def test_each_standard_metric_scores_a_simple_case(self) -> None:
        import pandas as pd

        from researchforge.kaggle import vault_harness as h

        sol = pd.DataFrame({"id": ["a", "b", "c", "d"], "y": ["1", "0", "1", "0"]})
        sub = pd.DataFrame({"id": ["a", "b", "c", "d"], "y": ["0.9", "0.2", "0.6", "0.4"]})
        assert h.STANDARD["roc_auc"](sol, sub, "id") == pytest.approx(1.0)
        assert h.STANDARD["rmse"](sol, sub, "id") == pytest.approx(
            math.sqrt((0.01 + 0.04 + 0.16 + 0.16) / 4)
        )
        hard = pd.DataFrame({"id": ["a", "b", "c", "d"], "y": ["1", "0", "0", "0"]})
        assert h.STANDARD["accuracy"](sol, hard, "id") == pytest.approx(0.75)
        assert h.STANDARD["balanced_accuracy"](sol, hard, "id") == pytest.approx(0.75)
        assert h.STANDARD["f1"](sol, hard, "id") == pytest.approx(2 / 3)
        assert h.STANDARD["map@3"](
            pd.DataFrame({"id": ["a"], "y": ["x"]}),
            pd.DataFrame({"id": ["a"], "y": ["q x z"]}),
            "id",
        ) == pytest.approx(0.5)


class TestOnThisMachine:
    def test_the_settings_keep_only_a_seed_and_the_metric(self, tmp_path: Path) -> None:
        cfg = vault.ensure(tmp_path, SLUG)
        saved = json.loads((tmp_path / vault.VAULT_FILE).read_text())
        assert saved["seed"] == cfg.seed > 0 and saved["metric"]["source"] == "none"
        assert vault.ensure(tmp_path, SLUG).seed == cfg.seed  # fixed for the project

    def test_a_kaggle_metric_notebooks_code_is_read_from_its_cells(self, tmp_path: Path) -> None:
        nb = {
            "cells": [
                {"cell_type": "markdown", "source": "x"},
                {
                    "cell_type": "code",
                    "source": ["import numpy as np\n", "def score(s, p, r):\n", "    return 1.0\n"],
                },
            ]
        }
        path = tmp_path / "m.ipynb"
        path.write_text(json.dumps(nb))
        assert "def score(s, p, r):" in vault._notebook_code(path)


def test_yes_no_labels_score_as_the_later_label_positive() -> None:
    """S6E12's vault failed with "could not convert string to float: 'Yes'"."""
    import pandas as pd

    from researchforge.kaggle import vault_harness as h

    sol = pd.DataFrame({"id": ["a", "b", "c", "d"], "y": ["Yes", "No", "Yes", "No"]})
    sub = pd.DataFrame({"id": ["a", "b", "c", "d"], "y": ["0.9", "0.2", "0.6", "0.4"]})
    assert h.STANDARD["roc_auc"](sol, sub, "id") == pytest.approx(1.0)
    numeric = sol.assign(y=["1", "0", "1", "0"])
    assert h.STANDARD["log_loss"](sol, sub, "id") == pytest.approx(
        h.STANDARD["log_loss"](numeric, sub, "id")
    )
    three = sol.assign(y=["Yes", "No", "Maybe", "No"])
    with pytest.raises(ValueError, match="3 distinct labels"):
        h.STANDARD["roc_auc"](three, sub, "id")


def test_a_competition_without_training_data_needs_no_vault(tmp_path: Path) -> None:
    comp = tmp_path / "input" / SLUG  # Santa: only the puzzles and a sample submission
    _write(comp / "sample_submission.csv", ["id", "x"], [[i, 0] for i in range(10)])
    code = 'open("submission.csv", "w").write("id,x\\n0,1\\n")\n'
    result, done, _ = _run(tmp_path, code)
    assert done.returncode == 0 and result is not None and result["status"] == "off"
    assert result["reason"].startswith("no training data")
    (comp / "sample_submission.csv").unlink()  # Quantum: no sample submission either
    (comp / "circuits.json").write_text("{}")
    result, _, _ = _run(tmp_path, code)
    assert result is not None and result["status"] == "off"


def test_the_dashboard_says_exact_score_or_no_training_data() -> None:
    from researchforge.kaggle.dashboard_state import _label_no_training_data

    old = "the training data isn't one table (train.csv or train.parquet)"
    santa = {"status": "unavailable", "reason": old}
    _label_no_training_data(santa, lambda: True)  # Kaggle's scores equal the local ones
    assert santa["status"] == "off" and santa["label"] == "exact score"
    # An old record that isn't an exact score may have had several training tables.
    unsure = {"status": "unavailable", "reason": old}
    _label_no_training_data(unsure, lambda: False)
    assert unsure == {"status": "unavailable", "reason": old}
    quantum = {"status": "off", "reason": "no training data, so there are no rows to hold back"}
    _label_no_training_data(quantum, lambda: False)  # salted: public != local
    assert quantum["label"] == "no training data" and "noise still applies" in quantum["reason"]
    measured = {"status": "measured", "reason": ""}
    _label_no_training_data(measured, lambda: 1 / 0)  # not asked when not needed
    assert "label" not in measured
