"""A Kaggle monitor must not leave a database file open each time it reads its log.

``with sqlite3.connect(db) as conn:`` commits or rolls back on exit but never closes
the connection. On Python 3.14 the connection then stays open until the garbage
collector happens to reach it, which an idle monitor rarely triggers. On 17 Dec the
Gemma 4 monitor held its ``experiment_log.db`` open 96 times and santa-2026's 74
times; every monitor that reached launchd's limit of 256 open files crashed with
"Too many open files" (Errno 24) and was restarted, dozens of times since early Dec.
"""

import gc
import json
import os
import sqlite3
from collections.abc import Callable, Iterator
from datetime import datetime
from pathlib import Path

import pytest

from researchforge.kaggle import experiment_loop, kernel_board, late_rounds, submission
from researchforge.kaggle.experiment_loop import (
    BenchmarkResult,
    ExperimentRound,
    OvernightExperimentLoop,
)
from researchforge.storage.db import db_connection

CYCLES = 60


def _open_files() -> int:
    return len(os.listdir("/dev/fd"))


@pytest.fixture
def no_gc() -> Iterator[None]:
    """A long-running, mostly idle monitor: the cycle collector does not step in."""
    gc.collect()
    gc.disable()
    try:
        yield
    finally:
        gc.enable()
        gc.collect()


@pytest.fixture
def project(tmp_path: Path) -> Path:
    """A Kaggle project with a real experiment log, written by the real loop."""
    (tmp_path / "competition_metadata.json").write_text(
        json.dumps({"is_code_competition": False, "metric_direction": "maximize"})
    )
    loop = OvernightExperimentLoop.__new__(OvernightExperimentLoop)
    loop.db_path = tmp_path / "experiment_log.db"
    loop._init_database()
    for num, metric in ((1, 0.8361), (2, 0.8372)):
        r = ExperimentRound(round_num=num, patch_description=f"idea {num}", patch_code="")
        r.full_result = BenchmarkResult(
            passed=True,
            metric_value=metric,
            metric_improved=True,
            duration_seconds=1.0,
            error_message=None,
        )
        r.started_at = r.completed_at = datetime.now()
        loop._persist_round(r)
    return tmp_path


def _monitor_reads(d: Path) -> list[Callable[[], object]]:
    """Reads a monitor makes from its log between and during cycles."""
    return [
        lambda: experiment_loop.load_rounds(d / "experiment_log.db"),
        lambda: submission.leaderboard_table(d),
        lambda: kernel_board.ahead_of_us(d),
        lambda: late_rounds._round_title(d, 1),
        lambda: late_rounds._hours_since_start(d, 2),
    ]


def test_reading_the_log_cycle_after_cycle_leaves_no_file_open(project: Path, no_gc: None) -> None:
    reads = _monitor_reads(project)
    for read in reads:  # warm imports and caches before counting
        read()
    before = _open_files()

    for _ in range(CYCLES):
        for read in reads:
            read()

    assert _open_files() == before


def test_a_db_connection_is_closed_and_still_commits(tmp_path: Path, no_gc: None) -> None:
    db = tmp_path / "x.db"
    before = _open_files()
    with db_connection(db) as conn:
        conn.execute("CREATE TABLE t (a)")
        conn.execute("INSERT INTO t VALUES (1)")
    with db_connection(db) as conn:
        assert conn.execute("SELECT count(*) FROM t").fetchone()[0] == 1

    assert _open_files() == before
    with pytest.raises(sqlite3.ProgrammingError):  # closed, not just committed
        conn.execute("SELECT 1")


def test_a_failed_block_rolls_back_and_still_closes(tmp_path: Path, no_gc: None) -> None:
    db = tmp_path / "x.db"
    with db_connection(db) as conn:
        conn.execute("CREATE TABLE t (a)")
    before = _open_files()

    with pytest.raises(RuntimeError), db_connection(db) as conn:
        conn.execute("INSERT INTO t VALUES (1)")
        raise RuntimeError("the round failed half-way")

    assert _open_files() == before
    with db_connection(db) as conn:
        assert conn.execute("SELECT count(*) FROM t").fetchone()[0] == 0
