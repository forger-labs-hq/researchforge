import sqlite3
import subprocess
from contextlib import closing
from pathlib import Path

import pytest

from researchforge.kaggle.facts_gatherer import CompetitionFacts, _check_kaggle_gpu


@pytest.fixture
def kaggle_home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    home = tmp_path / "home"
    (home / ".kaggle").mkdir(parents=True)
    (home / ".kaggle" / "kaggle.json").write_text('{"username": "test-user"}', encoding="utf-8")
    monkeypatch.setattr(Path, "home", lambda: home)
    monkeypatch.setattr(subprocess, "run", lambda *a, **kw: subprocess.CompletedProcess(a, 0))
    return home


def test_remaining_kaggle_quota_is_unknown_even_when_kernel_listing_works(
    tmp_path: Path, kaggle_home: Path
) -> None:
    option = _check_kaggle_gpu(tmp_path)
    assert option.viable is True
    assert option.quota_hours_remaining is None
    assert "kaggle.com/me/account" in option.reason
    assert "30" not in option.reason


def test_recorded_refusal_reports_limit_not_remaining_time(
    tmp_path: Path, kaggle_home: Path
) -> None:
    with closing(sqlite3.connect(tmp_path / "experiment_log.db")) as conn, conn:
        conn.execute("CREATE TABLE experiments (round_num INTEGER, rejected_reason TEXT)")
        conn.executemany(
            "INSERT INTO experiments VALUES (?, ?)",
            [
                (1, "Maximum weekly GPU quota of 30.00 hours reached."),
                (2, "Push failed: Maximum weekly GPU quota of 60.00 hours reached."),
                (3, "Unrelated failure"),
            ],
        )

    option = _check_kaggle_gpu(tmp_path)
    facts = CompetitionFacts(slug="test", kaggle_gpu=option)
    facts.save(tmp_path)
    saved = CompetitionFacts.load(tmp_path)
    assert saved is not None
    assert saved.kaggle_gpu.quota_hours_remaining is None
    assert "60 hours" in saved.kaggle_gpu.reason
    assert "last recorded" in saved.kaggle_gpu.reason
