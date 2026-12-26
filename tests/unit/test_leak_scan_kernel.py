"""The leak scan's data check inside the notebook (roadmap 1.2b).

The wrapped script runs here as Kaggle would run it, on made-up competitions, and only
the RF_LEAKSCAN line is read back: counts, shares, AUCs, column names. The real
acceptance is a remote round, checked by listing what it downloads (see the PR).
"""

from __future__ import annotations

import csv
import json
import os
import random
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from researchforge.kaggle import leak_scan, vault
from researchforge.score_audit.models import FindingStatus
from researchforge.score_audit.run import kaggle_split_finding

pytest.importorskip("pandas")

SLUG = "made-up-comp"
ROUND = 'print("CV Score: 0.9000")\n'


def _write(path: Path, header: list[str], rows: list[list[Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


def _grouped_comp(root: Path, *, copies: int = 0) -> Path:
    """Molecules: 10 spectra each in training; test holds out 40 unseen molecules.

    ``copies`` test rows are exact copies of training rows' features.
    """
    rng = random.Random(5)
    comp = root / "input" / SLUG
    train = []
    for m in range(200):
        for _ in range(10):
            row = [len(train), f"m{m:04d}", round(rng.random(), 6), round(rng.random(), 6), m % 2]
            train.append(row)
    test = [
        [10_000 + i, f"m{1000 + i // 10:04d}", round(rng.random(), 6), round(rng.random(), 6)]
        for i in range(400)
    ]
    for i in range(copies):
        test[i][1:] = train[i * 3][1:4]
    _write(comp / "train.csv", ["id", "mol", "f1", "f2", "target"], train)
    _write(comp / "test.csv", ["id", "mol", "f1", "f2"], test)
    _write(comp / "sample_submission.csv", ["id", "target"], [[r[0], 0.5] for r in test])
    return comp


def _run(
    tmp_path: Path, script: str
) -> tuple[dict[str, Any] | None, subprocess.CompletedProcess[str]]:
    work = tmp_path / "working"
    work.mkdir(exist_ok=True)
    (work / "experiment.py").write_text(script)
    done = subprocess.run(
        [sys.executable, "experiment.py"],
        cwd=work,
        capture_output=True,
        text=True,
        timeout=180,
        env=dict(os.environ),
        check=False,
    )
    return leak_scan.parse(done.stdout), done


def _cfg(tmp_path: Path, **extra: Any) -> dict[str, Any]:
    art = tmp_path / "art"
    art.mkdir(exist_ok=True)
    return {
        **leak_scan.settings(art, SLUG, {"input_root": str(tmp_path / "input")}),
        **extra,
    }


def test_a_held_out_group_split_is_found_and_only_counts_come_back(tmp_path: Path) -> None:
    _grouped_comp(tmp_path)
    rec, done = _run(tmp_path, leak_scan.wrap(ROUND, _cfg(tmp_path)))
    assert rec is not None, done.stderr
    assert "CV Score: 0.9000" in done.stdout  # the round ran first, untouched
    k = rec["kaggle"]
    assert (k["status"], k["train_rows"], k["test_rows"]) == ("measured", 2000, 400)
    mol = next(g for g in k["groups"] if g["column"] == "mol")
    assert (mol["held_out_groups"], mol["shared"]) == (40, 0)
    assert k["target_features"] == []
    # Nothing that identifies a row or a group value leaves the notebook.
    line = next(x for x in done.stdout.splitlines() if x.startswith("RF_LEAKSCAN "))
    assert "m0001" not in line and "m1001" not in line and "10000" not in line

    f = kaggle_split_finding(3, k, None)
    assert f.status is FindingStatus.WARNING
    assert "Kaggle holds out whole `mol` groups" in f.title
    assert "R3" in f.detail


def test_copied_rows_and_a_target_copy_are_reported(tmp_path: Path) -> None:
    comp = _grouped_comp(tmp_path, copies=80)
    rows = list(csv.reader((comp / "train.csv").open()))
    rows[0].append("leaky")
    for r in rows[1:]:
        r.append(r[4])  # the target, copied into a feature
    _write(comp / "train.csv", rows[0], rows[1:])
    test = list(csv.reader((comp / "test.csv").open()))
    test[0].append("leaky")
    for r in test[1:]:
        r.append("0")
    _write(comp / "test.csv", test[0], test[1:])
    rec, done = _run(tmp_path, leak_scan.wrap(ROUND, _cfg(tmp_path)))
    assert rec is not None, done.stderr
    k = rec["kaggle"]
    assert k["target_features"] == ["leaky"]
    f = kaggle_split_finding(4, k, None)
    assert f.status is FindingStatus.PROBLEM
    assert "`leaky`" in f.title


def test_with_the_vault_the_vault_split_is_scanned_too(tmp_path: Path) -> None:
    _grouped_comp(tmp_path, copies=0)
    settings = vault.VaultConfig(
        seed=7, metric={"source": "standard", "name": "roc_auc", "label": "Roc Auc"}
    )
    script = vault.wrap(
        ROUND,
        settings,
        SLUG,
        None,
        extra={"input_root": str(tmp_path / "input"), "work_root": str(tmp_path / "rf")},
    )
    cfg = _cfg(tmp_path, vault={"seed": 7, "group_column": ""})
    rec, done = _run(tmp_path, leak_scan.wrap(script, cfg))
    assert rec is not None, done.stderr
    assert vault.parse(done.stdout) is not None  # the vault ran as before
    v = rec["vault"]
    assert v["strategy"] == "rows" and 0 < v["rows"] < 2000
    # Read from Kaggle's own files, not the vault's copy the round was pointed at.
    assert (rec["kaggle"]["train_rows"], rec["kaggle"]["test_rows"]) == (2000, 400)
    # A row split while Kaggle holds out molecules: the audit says the vault is easier.
    f = kaggle_split_finding(5, rec["kaggle"], v)
    assert f.status is FindingStatus.WARNING and "the vault's included" in f.title


def test_a_manifest_the_round_writes_is_scanned_there(tmp_path: Path) -> None:
    _grouped_comp(tmp_path)
    write = (
        "import json, pathlib\n"
        "pathlib.Path('artifacts').mkdir()\n"
        "pathlib.Path('artifacts/split_manifest.json').write_text(json.dumps({\n"
        "  'schema_version': 1,\n"
        "  'eval': {'ids': ['1', '2'], 'groups': {'mol': ['mol0', 'mol1']}},\n"
        "  'train': {'ids': ['2', '3'], 'groups': {'mol': ['mol0', 'mol2']}}}))\n"
    )
    cfg = {**_cfg(tmp_path), "full": False}
    rec, done = _run(tmp_path, leak_scan.wrap(write + ROUND, cfg))
    assert rec is not None, done.stderr
    assert "kaggle" not in rec  # already measured: not again
    m = rec["manifest"]
    assert (m["shared_ids"], m["groups"]) == (
        1,
        [{"column": "mol", "held_out_groups": 2, "shared": 1}],
    )
    assert "mol0" not in json.dumps(rec)


def test_a_failed_scan_never_fails_the_round(tmp_path: Path) -> None:
    cfg = {**_cfg(tmp_path), "input_root": str(tmp_path / "nowhere")}
    rec, done = _run(tmp_path, leak_scan.wrap(ROUND, cfg))
    assert done.returncode == 0
    assert rec is not None and rec["kaggle"]["status"] == "unavailable"


def test_kaggles_split_is_scanned_until_one_round_settles_it(tmp_path: Path) -> None:
    art = tmp_path / "art"
    art.mkdir()
    assert leak_scan.settings(art, SLUG)["full"] is True
    outputs = {"3": {"leak_scan": {"status": "measured", "kaggle": {"status": "measured"}}}}
    (art / "round_outputs.json").write_text(json.dumps(outputs))
    assert leak_scan.settings(art, SLUG)["full"] is False
    assert leak_scan.latest(art) == (3, outputs["3"]["leak_scan"])


def test_the_scan_line_is_never_read_as_the_score() -> None:
    log = 'CV Score: 0.81\nRF_LEAKSCAN {"status": "measured", "seconds": 0.93}\n'
    assert leak_scan.without_lines(log).strip() == "CV Score: 0.81"


def test_audit_reads_the_notebooks_scan_for_a_remote_project(tmp_path: Path) -> None:
    """Before 1.2b a Kaggle project said "split data: unknown (no manifest)"."""
    from researchforge.score_audit.run import run_audit

    d = tmp_path / f".overnight_{SLUG}"
    d.mkdir()
    (d / "submissions.json").write_text("[]")
    kaggle = {
        "status": "measured",
        "train_rows": 2000,
        "test_rows": 400,
        "duplicates": 0,
        "duplicate_share": 0.0,
        "within_train_repeats": 0.0,
        "groups": [{"column": "mol", "held_out_groups": 40, "shared": 0}],
        "separating": [["f1", 0.51]],
        "target_features": [],
    }
    scan = {
        "status": "measured",
        "kaggle": kaggle,
        "vault": {"strategy": "rows", "rows": 371, "duplicates": 0, "duplicate_share": 0.0},
    }
    (d / "round_outputs.json").write_text(json.dumps({"7": {"leak_scan": scan}}))
    report = run_audit(tmp_path)
    split = [f for f in report.findings if f.check == "split data"]
    assert len(split) == 1 and split[0].status is FindingStatus.WARNING
    assert "R7" in split[0].detail and "`mol`" in split[0].title
