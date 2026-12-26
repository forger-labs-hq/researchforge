"""Check the split on the data, from the benchmark's split manifest.

The code read (``split_code``) sees the pattern; this sees the rows. Given
``artifacts/split_manifest.json`` (see ``researchforge.split_manifest``) it reports:

- **group overlap:** for each group column, the share of held-out groups that also
  have rows on the training side. Enveda's per-structure holdout: 100%.
- **the same row on both sides:** ids listed as held out and as training.
- with a ``table`` (a CSV file, or Parquet when pandas is installed):
  - **near-duplicates:** held-out rows whose features, normalised, match a training row,
    against how often training rows repeat each other;
  - **target in a feature:** a feature equal to the target on nearly every row;
  - **a feature that tells the sides apart:** per numeric feature (and text length),
    how well it separates held-out from training rows (AUC; 0.5 = not at all).

Pure Python on the manifest; nothing is trained and nothing is written. The module
uses only the standard library, so ResearchForge can paste it into a Kaggle notebook and
run the same checks there, on data that never leaves Kaggle (``kaggle/leak_harness.py``).
"""

from __future__ import annotations

import csv
import json
import math
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

_MAX_ROWS = 500_000
_NUMBER = re.compile(r"^-?\d+(\.\d+)?([eE][-+]?\d+)?$")


@dataclass(frozen=True)
class GroupOverlap:
    column: str
    held_out_groups: int
    shared: int
    examples: list[str]

    @property
    def share(self) -> float:
        return self.shared / self.held_out_groups if self.held_out_groups else 0.0


@dataclass
class DataScan:
    manifest: str
    groups: list[GroupOverlap] = field(default_factory=list)
    shared_ids: int = 0
    eval_ids: int = 0
    duplicates: int | None = None  # held-out rows matching a training row
    duplicate_examples: list[str] = field(default_factory=list)
    # Share of training rows that repeat another training row: the data's own rate.
    # A random split of data that repeats rows puts repeats on both sides at about
    # this rate (nomad2018: identical lattice features, different targets); a held-out
    # set built from copies of training rows shows far more across than within.
    within_train_repeats: float | None = None
    target_features: list[str] = field(default_factory=list)
    separating: list[tuple[str, float]] = field(default_factory=list)  # (feature, AUC)
    table_note: str = ""


def find_manifest(root: Path) -> Path | None:
    for candidate in (root / "artifacts" / "split_manifest.json", root / "split_manifest.json"):
        if candidate.is_file():
            return candidate
    return None


def _norm(value: Any) -> str:
    text = " ".join(str(value).split()).lower()
    if _NUMBER.match(text):
        with_float = float(text)
        return f"{with_float:.6g}"
    return text


def _read_table(path: Path) -> list[dict[str, Any]] | str:
    if path.suffix.lower() in (".parquet", ".pq"):
        try:
            import pandas as pd  # type: ignore[import-untyped]
        except ImportError:
            return "the table is Parquet, which needs pandas installed"
        frame = pd.read_parquet(path)
        return list(frame.head(_MAX_ROWS).to_dict("records"))
    rows: list[dict[str, Any]] = []
    with path.open(encoding="utf-8", errors="replace", newline="") as f:
        for i, row in enumerate(csv.DictReader(f)):
            if i >= _MAX_ROWS:
                break
            rows.append(row)
    return rows


def _ranks(values: list[float]) -> list[float]:
    order = sorted(range(len(values)), key=lambda i: values[i])
    ranks = [0.0] * len(values)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and values[order[j + 1]] == values[order[i]]:
            j += 1
        for k in range(i, j + 1):
            ranks[order[k]] = (i + j) / 2 + 1
        i = j + 1
    return ranks


def _auc(held: list[float], kept: list[float]) -> float | None:
    if len(held) < 5 or len(kept) < 5:
        return None
    ranks = _ranks(held + kept)
    r_held = sum(ranks[: len(held)])
    u = r_held - len(held) * (len(held) + 1) / 2
    auc = u / (len(held) * len(kept))
    return max(auc, 1 - auc)


def _as_float(value: Any) -> float | None:
    try:
        f = float(value)
    except (TypeError, ValueError):
        return None
    return f if math.isfinite(f) else None


def _table_checks(
    scan: DataScan, table: dict[str, Any], root: Path, eval_ids: list[str], train_ids: list[str]
) -> None:
    path = (root / str(table.get("path", ""))).resolve()
    id_col = str(table.get("id_column") or "")
    target = str(table.get("target") or "")
    if not path.is_file() or not id_col:
        scan.table_note = f"table {table.get('path')!r} not found or no id_column given"
        return
    rows = _read_table(path)
    if isinstance(rows, str):
        scan.table_note = rows
        return
    by_id = {str(r.get(id_col)): r for r in rows}
    held = [by_id[i] for i in eval_ids if i in by_id]
    kept = [by_id[i] for i in train_ids if i in by_id]
    if not held or not kept:
        scan.table_note = "the manifest's ids aren't in the table's id column"
        return
    features = [str(c) for c in table.get("features") or [] if c] or [
        c for c in rows[0] if c not in (id_col, target)
    ]
    check_rows(scan, held, kept, features, id_col, target)


def _every(rows: list[dict[str, Any]], at_most: int | None) -> list[dict[str, Any]]:
    """An even, repeatable sample of at most ``at_most`` rows (all of them without one)."""
    if not at_most or len(rows) <= at_most:
        return rows
    step = len(rows) / at_most
    return [rows[int(i * step)] for i in range(at_most)]


def target_copies(rows: list[dict[str, Any]], features: list[str], target: str) -> list[str]:
    """Features equal to the target on nearly every row that carries the target."""
    everyone = [r for r in rows if target in r]
    if not everyone:
        return []
    return [
        c
        for c in features
        if sum(1 for r in everyone if _norm(r.get(c, "")) == _norm(r.get(target, "")))
        >= 0.99 * len(everyone)
    ]


def check_rows(
    scan: DataScan,
    held: list[dict[str, Any]],
    kept: list[dict[str, Any]],
    features: list[str],
    id_col: str,
    target: str = "",
    sample: int | None = None,
) -> None:
    """The row checks on two sides of a split, given as rows (column -> value).

    Near-duplicates use every row; the target and separation checks use an even sample
    of at most ``sample`` rows per side when one is given. The target check reads only
    rows that carry the target (a Kaggle test set has none).
    """
    keys = [tuple(_norm(r.get(c, "")) for c in features) for r in kept]
    counts: dict[tuple[str, ...], int] = {}
    for k in keys:
        counts[k] = counts.get(k, 0) + 1
    scan.within_train_repeats = sum(1 for k in keys if counts[k] > 1) / len(keys)
    seen = {k: str(r.get(id_col)) for k, r in zip(keys, kept, strict=True)}
    dups = [r for r in held if tuple(_norm(r.get(c, "")) for c in features) in seen]
    scan.duplicates = len(dups)
    scan.duplicate_examples = [
        f"held-out {r.get(id_col)} = training {seen[tuple(_norm(r.get(c, '')) for c in features)]}"
        for r in dups[:3]
    ]

    held, kept = _every(held, sample), _every(kept, sample)
    if target:
        scan.target_features += target_copies(held + kept, features, target)

    for c in features:
        held_vals = [_as_float(r.get(c)) for r in held]
        kept_vals = [_as_float(r.get(c)) for r in kept]
        numeric = sum(v is not None for v in held_vals + kept_vals)
        if numeric >= 0.95 * (len(held) + len(kept)):
            auc = _auc(
                [v for v in held_vals if v is not None], [v for v in kept_vals if v is not None]
            )
            name = c
        else:  # text: its length is the cheapest feature that could tell the sides apart
            auc = _auc(
                [float(len(str(r.get(c, "")))) for r in held],
                [float(len(str(r.get(c, "")))) for r in kept],
            )
            name = f"len({c})"
        if auc is not None:
            scan.separating.append((name, auc))
    scan.separating.sort(key=lambda x: -x[1])


def scan_manifest(path: Path, root: Path) -> DataScan:
    """Run the data checks. Raises ValueError when the manifest can't be read."""
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"{path.name} couldn't be read: {exc}") from None
    if not isinstance(data, dict) or data.get("schema_version") != 1:
        raise ValueError(f"{path.name}: expected schema_version 1")
    held_raw, kept_raw = data.get("eval"), data.get("train")
    held_side: dict[str, Any] = held_raw if isinstance(held_raw, dict) else {}
    kept_side: dict[str, Any] = kept_raw if isinstance(kept_raw, dict) else {}
    rel = str(path.relative_to(root)) if path.is_relative_to(root) else str(path)
    scan = DataScan(manifest=rel)

    held_groups = held_side.get("groups") or {}
    kept_groups = kept_side.get("groups") or {}
    for column in sorted(set(held_groups) & set(kept_groups)):
        h = {str(v) for v in held_groups[column]}
        k = {str(v) for v in kept_groups[column]}
        shared = h & k
        scan.groups.append(GroupOverlap(column, len(h), len(shared), sorted(shared)[:3]))

    eval_ids = [str(i) for i in held_side.get("ids") or []]
    train_ids = [str(i) for i in kept_side.get("ids") or []]
    scan.eval_ids = len(eval_ids)
    scan.shared_ids = len(set(eval_ids) & set(train_ids))

    table = data.get("table")
    if isinstance(table, dict) and eval_ids and train_ids:
        _table_checks(scan, table, root, eval_ids, train_ids)
    return scan
