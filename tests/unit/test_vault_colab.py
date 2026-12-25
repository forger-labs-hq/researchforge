"""The vault on Colab rounds (roadmap 1.5c).

A Colab round downloads the competition into a writable folder on the VM and runs
there, reading files by name. The vault moves the originals aside, puts its own
versions in their place, and puts the originals back after the round. Here the real
Colab wrapper runs in a local process over made-up data; only the VM is replaced.
"""

from __future__ import annotations

import csv
import random
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from researchforge.kaggle import colab, vault
from researchforge.kaggle.benchmark_runner import BenchmarkRunner

pytest.importorskip("pandas")

SLUG = "made-up-comp"

ROUND = """
import pandas as pd
train = pd.read_csv("train.csv")
test = pd.read_csv("test.csv")
print("training rows", len(train))
print("CV Score: 0.9000")
pd.DataFrame({"id": test["id"], "target": test["f1"]}).to_csv("submission.csv", index=False)
"""


def _write(path: Path, header: list[str], rows: list[list[Any]]) -> None:
    with path.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


def _data(root: Path) -> Path:
    rng = random.Random(4)
    data = root / "rf_data"
    data.mkdir(parents=True)
    train = []
    for i in range(1500):
        f1 = rng.random()
        train.append([i, round(f1, 6), int(f1 + rng.gauss(0, 0.2) > 0.5)])
    _write(data / "train.csv", ["id", "f1", "target"], train)
    test = [[5000 + i, round(rng.random(), 6)] for i in range(300)]
    _write(data / "test.csv", ["id", "f1"], test)
    _write(data / "sample_submission.csv", ["id", "target"], [[r[0], 0.5] for r in test])
    return data


@pytest.fixture
def vm(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Colab's folders under tmp_path, and run_round as a local process."""
    data = _data(tmp_path)
    monkeypatch.setattr(colab, "REMOTE_DATA", str(data))
    monkeypatch.setattr(colab, "REMOTE_VAULT_ASIDE", str(tmp_path / "aside"))
    monkeypatch.setattr(colab, "ready", lambda: (True, "", ""))
    monkeypatch.setattr(colab, "on_battery", lambda: False)

    def run_round(code: str, slug: str, cfg: Any, workdir: Path, timeout: float) -> dict[str, Any]:
        workdir.mkdir(parents=True, exist_ok=True)
        wrapper = workdir / "colab_round.py"
        wrapper.write_text(
            colab._WRAPPER.format(slug=slug, code=code).replace("/content/rf_data", str(data))
        )
        done = subprocess.run(
            [sys.executable, str(wrapper)], capture_output=True, text=True, timeout=120, check=False
        )
        sub = data / "submission.csv"
        return {
            "ok": done.returncode == 0,
            "exit_code": done.returncode,
            "stdout_text": done.stdout,
            "stderr_text": done.stderr,
            "submission_file": str(sub) if sub.exists() else "",
        }

    monkeypatch.setattr(colab, "run_round", run_round)
    monkeypatch.setattr(colab.ColabConfig, "load", classmethod(lambda cls, d: SimpleNamespace()))
    return data


def _runner(tmp_path: Path) -> BenchmarkRunner:
    art = tmp_path / f".overnight_{SLUG}"
    art.mkdir()
    vault.VaultConfig(
        seed=11, metric={"source": "standard", "name": "roc_auc", "label": "Roc Auc"}
    ).save(art)
    runner = BenchmarkRunner.__new__(BenchmarkRunner)
    runner.setup = SimpleNamespace(
        artifacts_dir=art,
        competition_slug=SLUG,
        baseline_result=SimpleNamespace(cv_score=0.5),
        contract=None,
        competition_metadata=None,
    )
    runner._keep_file = lambda path: path  # type: ignore[method-assign]
    return runner


def test_a_colab_round_gets_a_vault_score_and_its_files_back(tmp_path: Path, vm: Path) -> None:
    originals = {
        n: (vm / n).read_bytes() for n in ("train.csv", "test.csv", "sample_submission.csv")
    }
    res = _runner(tmp_path)._run_colab_full(ROUND, 600)
    assert res.passed and res.metric_value == pytest.approx(0.9)  # the round's own score
    v = (res.outputs or {}).get("vault")
    assert v and v["status"] == "measured" and 0.5 < v["vault"] <= 1.0
    assert v["n"] == pytest.approx(1500 * 0.2, rel=0.2)
    # The vault was taken from all 1,500 training rows, so the round trained on the rest...
    assert v["rows"] == 1500 and v["strategy"] == "rows"
    # ...the submission holds exactly the real test rows...
    with (vm / "submission.csv").open() as f:
        assert len(list(csv.DictReader(f))) == 300
    # ...and the competition's own files are back, unchanged, with nothing left aside.
    for name, data in originals.items():
        assert (vm / name).read_bytes() == data
    assert not any((tmp_path / "aside").iterdir())


def test_a_colab_round_that_reads_the_set_aside_files_is_contaminated(
    tmp_path: Path, vm: Path
) -> None:
    sneaky = (
        f"open({str(tmp_path / 'aside')!r} + '/train.csv').read()\n"  # past the swap
        + ROUND
    )
    res = _runner(tmp_path)._run_colab_full(sneaky, 600)
    v = (res.outputs or {}).get("vault")
    assert v and v["status"] == "contaminated"
    assert (res.outputs or {}).get("vault_held") is None  # never decides anything


def test_a_crashing_colab_round_still_gets_its_files_back(tmp_path: Path, vm: Path) -> None:
    before = (vm / "train.csv").read_bytes()
    res = _runner(tmp_path)._run_colab_full(ROUND + "raise RuntimeError('late')\n", 600)
    assert not res.passed
    assert (vm / "train.csv").read_bytes() == before
    with (vm / "submission.csv").open() as f:
        assert len(list(csv.DictReader(f))) == 300  # vault rows taken out even so
