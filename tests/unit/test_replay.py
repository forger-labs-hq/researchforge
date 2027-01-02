"""Acceptance replay of an ended competition's round (M-E, route A). Kaggle is stubbed;
made-up data only."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd
import pytest

from researchforge.kaggle import api, replay, vault, vault_harness

GOTHIC = {
    "column": "genre",
    "kind": "value",
    "group": "gothic",
    "n": 190,
    "share": 0.31,
    "score": 0.52,
    "impact": 0.034,
}
MEASURED = {"status": "measured", "vault": 0.41, "noise": 0.002, "n": 600, "groups": [GOTHIC]}


def _project(tmp_path: Path, deadline: str) -> Path:
    art = tmp_path / ".overnight_spooky"
    art.mkdir()
    (art / "competition_metadata.json").write_text(
        json.dumps(
            {"metric_direction": "minimize", "metric_name": "log_loss", "deadline": deadline}
        )
    )
    (art / "proposal_round_7.json").write_text(
        json.dumps(
            {
                "code_changes": "print('round 7')\n",
                "dataset_sources": ["someone/extlib"],
                "machine_shape": "NvidiaTeslaT4",
            }
        )
    )
    (art / vault.VAULT_FILE).write_text(
        json.dumps({"seed": 5, "metric": {"source": "standard", "name": "log_loss"}})
    )
    return art


def _kaggle(monkeypatch: pytest.MonkeyPatch, log: str) -> dict[str, Any]:
    seen: dict[str, Any] = {}

    def push(kernel_dir: Path, timeout_seconds: int = 120) -> tuple[str, int]:
        seen["meta"] = json.loads((kernel_dir / "kernel-metadata.json").read_text())
        seen["script"] = (kernel_dir / "replay.py").read_text()
        return f"me/{kernel_dir.name}", 1

    def fetch(ref: str, out: Path, force: bool = True, file_pattern: str | None = None, **_: Any):
        seen["pattern"] = file_pattern
        seen["out"] = out
        p = out / f"{ref.split('/')[-1]}.log"
        p.write_text(log)
        return [p]

    monkeypatch.setattr(api, "get_kaggle_username", lambda: "me")
    monkeypatch.setattr(api, "push_kernel_versioned", push)
    done = api.KernelWait("complete", 3.0, 21.6, 30, "", started=True)
    monkeypatch.setattr(api, "wait_for_kernel", lambda *a, **k: done)
    monkeypatch.setattr(api, "fetch_kernel_output", fetch)
    return seen


def test_an_open_competition_is_never_replayed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    art = _project(tmp_path, "2999-01-01 00:00:00")
    seen = _kaggle(monkeypatch, "")
    with pytest.raises(ValueError, match="hasn't ended: run rounds with execute-round"):
        replay.replay(art, "spooky", 7)
    assert not seen and not (art / replay.REPLAYS_FILE).exists()


def test_a_replay_brings_back_only_the_vault_line_and_one_idea(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    art = _project(tmp_path, "2017-12-15 23:59:00")
    log = f"training...\nscore: 0.39\nRF_VAULT {json.dumps(MEASURED)}\n"
    seen = _kaggle(monkeypatch, log)
    before = {p.name for p in art.iterdir()}

    entry = replay.replay(art, "spooky", 7)

    # The notebook: private, no internet, CPU (the recorded GPU shape dropped), the
    # recorded datasets attached, the vault wrapped round the round's own code.
    meta = seen["meta"]
    assert meta["is_private"] and not meta["enable_internet"] and not meta["enable_gpu"]
    assert "machine_shape" not in meta and meta["dataset_sources"] == ["someone/extlib"]
    assert meta["competition_sources"] == ["spooky"]
    assert "rf_vault_harness" in seen["script"]
    # Only the log is asked for, and it doesn't stay on this machine.
    assert seen["pattern"] == replay.NOTHING
    assert not seen["out"].exists()
    assert entry["status"] == "vault measured" and entry["vault"]["vault"] == 0.41
    assert entry["idea"]["idea"].startswith("Target the weakest group: rows with `genre` = gothic")
    assert entry["idea"]["source_refs"] == ["vault replay of round 7"]
    # Nothing else changes: no submission, question, queue item, pool entry or round output.
    after = {p.name for p in art.iterdir()}
    assert after - before == {replay.REPLAYS_FILE}
    saved = json.loads((art / replay.REPLAYS_FILE).read_text())["replays"]
    assert [r["round"] for r in saved] == [7] and "not a score claim" in saved[0]["framing"]
    text = "\n".join(replay.lines(entry))
    assert "nothing was submitted" in text and "0.41 ± 0.002 on 600 rows" in text


def test_gpu_keeps_the_recorded_machine(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    art = _project(tmp_path, "2017-12-15 23:59:00")
    seen = _kaggle(monkeypatch, "no vault here\n")
    entry = replay.replay(art, "spooky", 7, gpu=True)
    assert seen["meta"]["enable_gpu"] and seen["meta"]["machine_shape"] == "NvidiaTeslaT4"
    assert entry["status"] == "no vault result" and entry["detail"] == "the log has no vault line"
    assert entry["idea"] is None


def test_a_round_with_no_recorded_code_is_refused(tmp_path: Path) -> None:
    art = _project(tmp_path, "2017-12-15 23:59:00")
    with pytest.raises(ValueError, match="R9 has no recorded code"):
        replay.recorded_round(art, 9)


def test_zipped_tables_are_found_but_never_shadow_plain_ones(tmp_path: Path) -> None:
    old = tmp_path / "spooky"
    old.mkdir()
    frame = pd.DataFrame({"id": ["a", "b"], "text": ["x", "y"]})
    for name in ("train", "test", "sample_submission"):
        frame.to_csv(old / f"{name}.zip", index=False)
    found = vault_harness.find_files(old)
    assert isinstance(found, dict) and found["train"].name == "train.zip"
    assert list(vault_harness.read(found["train"])["text"]) == ["x", "y"]

    new = tmp_path / "images"
    new.mkdir()
    for name in ("train.csv", "test.csv", "sample_submission.csv", "test.zip"):
        (new / name).write_text("id\na\n")
    found = vault_harness.find_files(new)
    assert isinstance(found, dict) and found["test"].name == "test.csv"


def test_a_renamed_competition_metric_is_found_by_its_prefix(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Enveda: Kaggle lists "CASMI: Mean Average Precision"; the notebook is
    metric/casmi-mean-reciprocal-rank. Taken only when exactly one notebook matches."""
    import subprocess

    calls: list[list[str]] = []
    listing = {"out": "ref,title\nmetric/casmi-mean-reciprocal-rank,CASMI: Mean Reciprocal Rank\n"}

    def run(cmd: list[str], **_: Any) -> subprocess.CompletedProcess[str]:
        calls.append(cmd)
        if cmd[2] == "pull" and cmd[3] == "metric/casmi-mean-reciprocal-rank":
            (Path(cmd[5]) / "m.py").write_text("def score(sol, sub, row_id):\n    return 1\n")
        out = listing["out"] if cmd[2] == "list" else ""
        return subprocess.CompletedProcess(cmd, 0, out, "")

    monkeypatch.setattr(vault.subprocess, "run", run)
    code = vault.kaggle_metric_code("CASMI: Mean Average Precision")
    assert code.startswith("# Kaggle metric notebook metric/casmi-mean-reciprocal-rank\n")
    assert "def score(" in code
    assert [c[3] for c in calls if c[2] == "pull"] == [
        "metric/casmi-mean-average-precision",
        "metric/casmi-mean-reciprocal-rank",
    ]
    listing["out"] += "metric/casmi-top-1,CASMI: Top 1\n"  # two candidates: take neither
    assert vault.kaggle_metric_code("CASMI: Mean Average Precision") == ""
    assert vault.kaggle_metric_code("Mean Average Precision") == ""  # no prefix to go on


def test_a_long_name_never_has_a_double_hyphen_kaggle_would_fold() -> None:
    slug = replay._slug("enveda-CASMI26-molecule-id-mass-spectra", 87)
    assert "--" not in slug and slug.startswith("rf-replay-enveda-casmi26-molecule-r87-")


def test_a_pushed_replay_is_collected_later(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    art = _project(tmp_path, "2017-12-15 23:59:00")
    _kaggle(monkeypatch, f"RF_VAULT {json.dumps(MEASURED)}\n")
    entry = replay.collect(art, 7, "me/rf-replay-spooky-r7-abc123")
    assert entry["kernel_ref"] == "me/rf-replay-spooky-r7-abc123"
    assert entry["status"] == "vault measured" and entry["idea"] is not None
    queued = api.KernelWait("queued", 720.0, 0.0, 720, "queued")
    monkeypatch.setattr(api, "wait_for_kernel", lambda *a, **k: queued)
    late = replay.collect(art, 7, "me/rf-replay-spooky-r7-abc123", minutes=1)
    assert late["status"] == "not complete" and late["vault"] is None
    assert "hasn't started on Kaggle after 720 min in its queue" in late["detail"]
    assert late["minutes"] == 0.0 and late["queued_minutes"] == 720.0
