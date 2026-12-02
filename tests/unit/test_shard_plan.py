"""CI's parallel test jobs run every test file exactly once, in shards of similar length."""

from __future__ import annotations

from pathlib import Path

import pytest
from shard_plan import load_weights, parse, plan

ROOT = Path(__file__).resolve().parents[2]


def _test_files() -> list[str]:
    return sorted(p.relative_to(ROOT).as_posix() for p in (ROOT / "tests").rglob("test_*.py"))


@pytest.mark.parametrize("total", [2, 4, 6])
def test_every_test_file_lands_in_exactly_one_shard(total: int) -> None:
    files = _test_files()
    shards = plan(files, total, load_weights())
    placed = [f for shard in shards for f in shard]
    assert sorted(placed) == files  # nothing dropped, nothing twice
    assert plan(list(reversed(files)), total, load_weights()) == shards  # same plan everywhere


def test_four_shards_each_take_about_a_quarter_of_the_measured_time() -> None:
    weights = load_weights()
    files = _test_files()
    shards = plan(files, 4, weights)
    default = sorted(weights.values())[len(weights) // 2]
    loads = [sum(weights.get(f, default) for f in shard) for shard in shards]
    biggest_file = max(weights.values())
    assert max(loads) <= max(biggest_file, sum(loads) / 4) * 1.1


def test_a_bad_shard_spec_is_refused() -> None:
    assert parse("2/4") == (2, 4)
    for bad in ("0/4", "5/4", "x/4"):
        with pytest.raises(ValueError):
            parse(bad)
