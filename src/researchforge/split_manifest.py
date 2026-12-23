"""Write a split manifest: which rows a benchmark held out, and which it trained on.

``researchforge audit`` reads it to check the split on the data itself: group values
on both sides, the same row on both sides, near-duplicate rows, a target hidden in a
feature, features that tell the two sides apart. A benchmark writes it next to its
results, as ``artifacts/split_manifest.json``::

    from researchforge.split_manifest import write_split_manifest

    write_split_manifest(
        "artifacts/split_manifest.json",
        eval_ids=val_df["id"],
        train_ids=train_df["id"],
        groups={"inchikey14": (val_df["inchikey14"], pool_df["inchikey14"])},
        table={"path": "data/train.csv", "id_column": "id", "target": "author"},
    )

Only plain JSON is written, so a benchmark without ResearchForge installed can
write the same file itself: ``{"schema_version": 1, "eval": {"ids": [...],
"groups": {"col": [...]}}, "train": {...}, "table": {...}}``. Every part is
optional; each check runs on the parts that are there.
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

SCHEMA_VERSION = 1
DEFAULT_PATH = "artifacts/split_manifest.json"


def _strings(values: Iterable[Any]) -> list[str]:
    return [str(v) for v in values]


def write_split_manifest(
    path: str | Path = DEFAULT_PATH,
    *,
    eval_ids: Iterable[Any] | None = None,
    train_ids: Iterable[Any] | None = None,
    groups: Mapping[str, tuple[Iterable[Any], Iterable[Any]]] | None = None,
    table: Mapping[str, Any] | None = None,
) -> Path:
    """Write the manifest. ``groups`` maps a column to (held-out values, training values).

    ``table`` points at the data the ids come from (``path``, ``id_column``, and
    optionally ``target`` and ``features``) for the checks that need the rows.
    """
    sides: dict[str, dict[str, Any]] = {"eval": {}, "train": {}}
    if eval_ids is not None:
        sides["eval"]["ids"] = _strings(eval_ids)
    if train_ids is not None:
        sides["train"]["ids"] = _strings(train_ids)
    for column, (held, kept) in (groups or {}).items():
        sides["eval"].setdefault("groups", {})[column] = _strings(held)
        sides["train"].setdefault("groups", {})[column] = _strings(kept)
    data: dict[str, Any] = {"schema_version": SCHEMA_VERSION, **sides}
    if table:
        data["table"] = dict(table)
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(data), encoding="utf-8")
    return out
