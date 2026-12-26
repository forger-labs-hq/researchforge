"""The leak scan's data check, inside the Kaggle notebook (roadmap 1.2b).

``researchforge audit`` checks a split on the rows themselves (``score_audit.split_data``).
For a Kaggle project the rows stay on Kaggle (the user's rule, 25 Dec), so ResearchForge
pastes that same module and this one into the round's notebook. After the round's own
code, this runs there and prints one line:

    RF_LEAKSCAN {"status": "measured", "kaggle": {...}, "vault": {...}, ...}

It holds counts, shares, AUCs and column names only: no ids, no group values, no rows.
Three splits are checked, each when it exists:

- **Kaggle's own** (``full`` rounds): test rows against training rows. Test rows that
  repeat a training row, against how often training rows repeat each other; features
  that tell test rows from training rows (adversarial validation, per feature, AUC); a
  feature that copies the target; for the vault's group column and any column that looks
  like one, how many test groups also have training rows (none: Kaggle holds out whole
  groups).
- **The vault's** (1.5), when the project has one: vault rows against the rest, the
  same repeat counts. If vault rows repeat training rows far more often than test rows
  do, the vault score is easier than the leaderboard.
- **The round's own**, when its code wrote ``split_manifest.json``: every manifest check.

Only the standard library and pandas (in every Kaggle image). Must stay self-contained.
"""

from __future__ import annotations

import builtins
import importlib
import io
import json
import sys
import time
from pathlib import Path
from typing import Any

LINE = "RF_LEAKSCAN "
SAMPLE = 50_000  # rows per side for the per-feature checks
TOP = 5  # separating features reported


def _module(pasted: str, installed: str) -> Any:
    found = sys.modules.get(pasted)
    return found if found is not None else importlib.import_module(installed)


def _sd() -> Any:
    return _module("rf_split_data", "researchforge.score_audit.split_data")


def _vh() -> Any:
    return _module("rf_vault_harness", "researchforge.kaggle.vault_harness")


def emit(record: dict[str, Any]) -> dict[str, Any]:
    print(LINE + json.dumps(record, default=str), flush=True)
    return record


def _r(x: float | None) -> float | None:
    return None if x is None else round(float(x), 4)


# ---------------------------------------------------------------------------
# The round's own split manifest
# ---------------------------------------------------------------------------


def manifest_summary(root: Path) -> dict[str, Any] | None:
    sd = _sd()
    path = sd.find_manifest(root)
    if path is None:
        return None
    try:
        scan = sd.scan_manifest(path, root)
    except ValueError as exc:
        return {"file": path.name, "error": str(exc)[:200]}
    return {
        "file": scan.manifest,
        "eval_ids": scan.eval_ids,
        "shared_ids": scan.shared_ids,
        "groups": [
            {"column": g.column, "held_out_groups": g.held_out_groups, "shared": g.shared}
            for g in scan.groups
        ],
        "duplicates": scan.duplicates,
        "within_train_repeats": _r(scan.within_train_repeats),
        "target_features": scan.target_features,
        "separating": [[n, _r(a)] for n, a in scan.separating[:TOP]],
        "table_note": scan.table_note,
    }


# ---------------------------------------------------------------------------
# Kaggle's split and the vault's
# ---------------------------------------------------------------------------


def row_keys(df: Any, features: list[str]) -> Any:
    """One hash per row of its features, normalised as ``split_data._norm`` does."""
    pd = importlib.import_module("pandas")
    cols = {}
    for c in features:
        s = df[c].astype(str).str.split().str.join(" ").str.lower()
        num = pd.to_numeric(s, errors="coerce")
        if len(s) and num.notna().mean() > 0.95:
            s = num.map(lambda v: "" if v != v else f"{v:.6g}")
        cols[c] = s
    return pd.util.hash_pandas_object(pd.DataFrame(cols), index=False)


def _repeats(held_keys: Any, kept_keys: Any) -> dict[str, Any]:
    """Held-out rows repeating a kept row, and how often kept rows repeat each other."""
    kept = set(kept_keys.tolist())
    across = int(sum(1 for k in held_keys.tolist() if k in kept))
    return {
        "rows": len(held_keys),
        "duplicates": across,
        "duplicate_share": _r(across / len(held_keys)) if len(held_keys) else None,
        "within_train_repeats": _r(kept_keys.duplicated(keep=False).mean())
        if len(kept_keys)
        else None,
    }


def _records(df: Any, n: int) -> list[dict[str, Any]]:
    step = max(1, len(df) // n)
    return list(df.iloc[::step].head(n).to_dict("records"))


def _read(path: Path) -> Any:
    """Kaggle's own file. For the round, the vault points ``open`` and pandas' readers
    at its copy (``vault_harness.redirect``) and leaves them so: this reads past both,
    with the real ``io.open`` and the reader kept as ``__wrapped__``."""
    pd = importlib.import_module("pandas")
    patched = builtins.open
    builtins.open = io.open
    try:
        if path.suffix.lower() == ".parquet":
            return getattr(pd.read_parquet, "__wrapped__", pd.read_parquet)(path)
        reader = getattr(pd.read_csv, "__wrapped__", pd.read_csv)
        return reader(path, dtype=str, keep_default_na=False)
    finally:
        builtins.open = patched


def kaggle_split(cfg: dict[str, Any], deadline: float) -> dict[str, Any]:
    vh, sd = _vh(), _sd()
    comp = (
        Path(cfg["comp_dir"])
        if cfg.get("comp_dir")
        else vh.find_comp_dir(str(cfg["slug"]), Path(cfg.get("input_root") or vh.INPUT))
    )
    if comp is None or not comp.is_dir():
        return {"status": "unavailable", "reason": "the competition's files aren't attached"}
    files = vh.find_files(comp)
    if isinstance(files, str):
        return {"status": "unavailable", "reason": files}
    train, test, sample = _read(files["train"]), _read(files["test"]), _read(files["sample"])
    id_col = str(sample.columns[0])
    targets = [str(c) for c in sample.columns[1:] if str(c) in train.columns]
    if not targets:  # one label column in the training data, one column per class to submit
        extra = [c for c in train.columns if c not in test.columns and c != id_col]
        targets = [str(extra[0])] if len(extra) == 1 else []
    features = [str(c) for c in test.columns if c != id_col and c in train.columns]
    if not features:
        return {"status": "unavailable", "reason": "test and training data share no feature"}
    out: dict[str, Any] = {
        "status": "measured",
        "train_rows": len(train),
        "test_rows": len(test),
        "features": len(features),
    }
    train_keys, test_keys = row_keys(train, features), row_keys(test, features)
    out.update(_repeats(test_keys, train_keys))
    out["groups"] = group_overlap(train, test, features, str(cfg.get("group_column") or ""))
    if time.time() < deadline:
        scan = sd.DataScan(manifest="kaggle")
        sd.check_rows(
            scan,
            _records(test, SAMPLE),
            _records(train, SAMPLE),
            features,
            id_col,
            sample=SAMPLE,
        )
        out["separating"] = [[n, _r(a)] for n, a in scan.separating[:TOP]]
        rows = _records(train, SAMPLE)  # only training rows carry the target
        found: list[str] = []
        for t in targets:
            found += [f for f in sd.target_copies(rows, features, t) if f not in found]
        out["target_features"] = found
    else:
        out["note"] = "per-feature checks skipped: out of time"
    if cfg.get("vault") and time.time() < deadline:
        out["vault"] = vault_split(train, test, id_col, train_keys, cfg["vault"])
    return out


def group_overlap(
    train: Any, test: Any, features: list[str], configured: str
) -> list[dict[str, Any]]:
    """For the vault's group column and every column that looks like one (its values
    repeat in the training data, and test has at least 20 of them): how many test
    values also have training rows. None at all means Kaggle holds out whole groups,
    or a later stretch of time."""
    vh = _vh()
    out = []
    for c in features:
        kept = vh._ids(train[c])
        distinct = set(kept)
        held = set(vh._ids(test[c]))
        looks = len(distinct) <= 0.5 * len(kept) and len(held) >= 20
        if c != configured and not looks:
            continue
        out.append(
            {
                "column": c,
                "held_out_groups": len(held),
                "shared": len(held & distinct),
                "configured": c == configured,
            }
        )
    return out


def vault_split(
    train: Any, test: Any, id_col: str, train_keys: Any, vault_cfg: dict[str, Any]
) -> dict[str, Any]:
    """Vault rows against the rows the round trains on (the vault's own choice of rows)."""
    strategy, mask, column = _vh().choose(train, test, id_col, vault_cfg)
    keep = [not m for m in mask]
    out = {"strategy": strategy, "column": column if strategy == "groups" else ""}
    out.update(_repeats(train_keys[mask], train_keys[keep]))
    return out


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


def run(cfg: dict[str, Any]) -> dict[str, Any]:
    """Every check that applies; one RF_LEAKSCAN line. Never raises."""
    t0 = time.time()
    deadline = t0 + float(cfg.get("max_seconds", 300))
    record: dict[str, Any] = {"status": "measured", "version": 1}
    try:
        root = Path(cfg.get("work_dir") or Path.cwd())
        m = manifest_summary(root)
        if m is not None:
            record["manifest"] = m
        if cfg.get("full"):
            k = kaggle_split(cfg, deadline)
            v = k.pop("vault", None)
            record["kaggle"] = k
            if v is not None:
                record["vault"] = v
        if "manifest" not in record and "kaggle" not in record:
            record["status"] = "nothing"
    except Exception as exc:  # the round already ran; the scan only reports
        record = {"status": "failed", "version": 1, "reason": f"{type(exc).__name__}: {exc}"[:300]}
    record["seconds"] = round(time.time() - t0, 1)
    return emit(record)
