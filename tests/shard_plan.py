"""Split the test files into N shards of about equal running time, for parallel CI jobs.

Each CI job runs `pytest --shard K/N`. The split is by file, from the times CI measured
(tests/shard_weights.json, written by scripts/shard_weights.py), so the jobs finish at
about the same time; a file with no measured time counts as the median. The split only
depends on the file names and the weights, so every job computes the same plan and each
file runs in exactly one shard.
"""

from __future__ import annotations

import json
import statistics
from pathlib import Path

WEIGHTS = Path(__file__).with_name("shard_weights.json")


def parse(spec: str) -> tuple[int, int]:
    """ "2/4" -> (2, 4), 1-based."""
    k, _, n = spec.partition("/")
    shard, total = int(k), int(n)
    if not 1 <= shard <= total:
        raise ValueError(f"--shard wants K/N with 1 <= K <= N, got {spec!r}")
    return shard, total


def plan(files: list[str], total: int, weights: dict[str, float]) -> list[list[str]]:
    """Files per shard: longest first, each to the shard with the least time so far."""
    default = statistics.median(weights.values()) if weights else 1.0
    shards: list[list[str]] = [[] for _ in range(total)]
    load = [0.0] * total
    for f in sorted(set(files), key=lambda f: (-weights.get(f, default), f)):
        i = min(range(total), key=lambda i: (load[i], i))
        shards[i].append(f)
        load[i] += weights.get(f, default)
    return shards


def load_weights() -> dict[str, float]:
    try:
        raw = json.loads(WEIGHTS.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return {str(k): float(v) for k, v in raw.items()}
