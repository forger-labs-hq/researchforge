"""The vault, inside the Kaggle notebook (roadmap 1.5).

ResearchForge wraps each Kaggle round's script with this file (``vault.wrap``). Before
the round's code runs, it holds back a fixed slice of the training rows, the vault:
those rows leave the training file, and their features join the test file without
labels. The round trains and predicts exactly as it always does. Afterwards the vault
rows are taken back out of the submission and scored with the competition's metric,
and the submission is written back with only the real test rows. One line goes to the
log:

    RF_VAULT {"status": "measured", "vault": 0.8123, "noise": 0.0041, ...}

Nothing else leaves the notebook: not the rows, not the ids, not the predictions.

The vault takes the competition's shape: whole groups when a group column is set, the
last stretch of time when the test set comes after the training set in time, random
rows otherwise. Its size follows the data: 20% under 10,000 rows, 10% over a million,
15% between. A competition with no labels in its training data (an optimisation or
puzzle competition, scored exactly) gets no vault: ``status: "off"``.

The guards are against accidents, not against code trying to cheat: the round's file
paths, ``open`` and pandas' readers are pointed at the prepared copy, and a read of the
original training file through them marks the vault "contaminated".

Only the standard library, pandas and numpy are used (all in every Kaggle image).
This file must stay self-contained: it is pasted into the notebook.
"""

from __future__ import annotations

import base64
import builtins
import hashlib
import importlib
import json
import math
import os
import sys
import time
import types
from pathlib import Path
from typing import Any

CFG: dict[str, Any] = {}  # set by vault.wrap()
LINE = "RF_VAULT "
INPUT = Path("/kaggle/input")
TABLES = (".csv", ".parquet", ".zip")  # a .zip holds one CSV (older competitions: Spooky)
BOOTSTRAP = 200


def emit(status: str, **fields: Any) -> dict[str, Any]:
    record = {"status": status, **fields}
    print(LINE + json.dumps(record, default=str), flush=True)
    return record


def fraction_for(rows: int) -> float:
    return 0.2 if rows < 10_000 else 0.1 if rows > 1_000_000 else 0.15


def in_vault(key: Any, seed: int, fraction: float) -> bool:
    """The same key lands on the same side in every round: a fixed vault."""
    digest = hashlib.sha256(f"{seed}:{key}".encode()).digest()
    return int.from_bytes(digest[:8], "big") / 2**64 < fraction


# ---------------------------------------------------------------------------
# The competition's files
# ---------------------------------------------------------------------------


def find_comp_dir(slug: str, root: Path = INPUT) -> Path | None:
    for candidate in (root / "competitions" / slug, root / slug):
        if candidate.is_dir():
            return candidate
    return None


def _norm(p: Path) -> str:
    stem = p.stem[: -len(".csv")] if p.stem.lower().endswith(".csv") else p.stem  # train.csv.zip
    return stem.lower().replace("_", "").replace("-", "")


def _one(paths: list[Path], name: str) -> Path | None:
    exact = [p for p in paths if _norm(p) == name]
    if len(exact) == 1:
        return exact[0]
    return paths[0] if len(paths) == 1 else None


def find_files(comp: Path) -> dict[str, Path] | str:
    tables = sorted(p for p in comp.iterdir() if p.is_file() and p.suffix.lower() in TABLES)
    # A zipped table counts only when no plain table has its name: a test.zip of images
    # next to test.csv must not make the test table ambiguous.
    plain = {_norm(p) for p in tables if p.suffix.lower() != ".zip"}
    tables = [p for p in tables if p.suffix.lower() != ".zip" or _norm(p) not in plain]
    sample = [p for p in tables if "samplesubmission" in _norm(p)]
    if not sample:
        return "no sample submission file, so the submission's format is unknown"
    train = _one([p for p in tables if _norm(p).startswith("train")], "train")
    if train is None:
        return "the training data isn't one table (train.csv or train.parquet)"
    test = _one([p for p in tables if _norm(p).startswith("test")], "test")
    if test is None:
        return "no single test table to add the vault rows to"
    return {"train": train, "test": test, "sample": sample[0]}


def _pd() -> Any:
    return importlib.import_module("pandas")


def read(path: Path) -> Any:
    pd = _pd()
    if path.suffix.lower() == ".parquet":
        return pd.read_parquet(path)
    # As text: written back, every value is exactly what it was.
    return pd.read_csv(path, dtype=str, keep_default_na=False)


def write(df: Any, path: Path) -> None:
    if path.suffix.lower() == ".parquet":
        df.to_parquet(path, index=False)
    else:
        df.to_csv(path, index=False)


def _ids(series: Any) -> list[str]:
    return [str(v).strip() for v in series.tolist()]


# ---------------------------------------------------------------------------
# Choosing the vault
# ---------------------------------------------------------------------------

TIME_NAMES = ("date", "time", "timestamp", "datetime")


def _time_column(train: Any, test: Any, configured: str) -> str:
    """A column whose test values all come after the training values."""
    pd = _pd()
    names = (
        [configured]
        if configured
        else [
            c
            for c in test.columns
            if c.lower() in TIME_NAMES or c.lower().endswith(("_date", "_time", "date"))
        ]
    )
    for col in names:
        if col not in train.columns or col not in test.columns:
            continue
        tr = pd.to_datetime(train[col], errors="coerce")
        te = pd.to_datetime(test[col], errors="coerce")
        if tr.notna().mean() < 0.95 or te.notna().mean() < 0.95:
            continue
        if configured or te.min() >= tr.max():
            return str(col)
    return ""


def choose(train: Any, test: Any, id_col: str, cfg: dict[str, Any]) -> tuple[str, list[bool], str]:
    """(strategy, mask over training rows, the column it used)."""
    pd = _pd()
    seed = int(cfg.get("seed", 0))
    fraction = fraction_for(len(train))
    group = str(cfg.get("group_column") or "")
    if group and group in train.columns:
        keys = _ids(train[group])
        return "groups", [in_vault(k, seed, fraction) for k in keys], group
    tcol = _time_column(train, test, str(cfg.get("time_column") or ""))
    if tcol:
        when = pd.to_datetime(train[tcol], errors="coerce")
        cutoff = when.quantile(1 - fraction)
        return "time", [bool(w > cutoff) for w in when.tolist()], tcol
    return "rows", [in_vault(k, seed, fraction) for k in _ids(train[id_col])], id_col


# ---------------------------------------------------------------------------
# Preparing the data the round sees
# ---------------------------------------------------------------------------


def prepare(cfg: dict[str, Any]) -> dict[str, Any] | None:
    """Write the round's copy of the competition folder; None when there is no vault."""
    pd = _pd()
    slug = str(cfg["slug"])
    if os.environ.get("KAGGLE_IS_COMPETITION_RERUN"):
        # Kaggle is rerunning a code competition's notebook on its hidden test set:
        # nothing is held back and nothing is rewritten.
        emit("off", reason="Kaggle's rerun on the hidden test set")
        return None
    comp = (
        Path(cfg["comp_dir"])
        if cfg.get("comp_dir")
        else find_comp_dir(slug, Path(cfg.get("input_root") or INPUT))
    )
    if comp is None or not comp.is_dir():
        emit("unavailable", reason=f"the competition's files aren't in /kaggle/input/{slug}")
        return None
    if not any(_norm(p).startswith("train") for p in comp.iterdir()):
        # No training data at all (Santa, Quantum circuit compilation): there are no
        # rows to hold back. Not a missing vault: none is possible or needed.
        emit("off", reason="no training data, so there are no rows to hold back")
        return None
    files = find_files(comp)
    if isinstance(files, str):
        emit("unavailable", reason=files)
        return None
    train, test, sample = read(files["train"]), read(files["test"]), read(files["sample"])
    id_col = str(sample.columns[0])
    targets = [str(c) for c in sample.columns[1:]]
    label_col = ""
    missing = [t for t in targets if t not in train.columns]
    if missing:
        # One column per class in the submission, one label column in the training data.
        extra = [c for c in train.columns if c not in test.columns and c != id_col]
        if len(extra) == 1 and set(_ids(train[extra[0]])) <= set(targets):
            label_col = str(extra[0])
        else:
            emit(
                "off",
                reason=(
                    "the training data has no labels for the submission's columns "
                    f"({', '.join(missing[:3])}): an exact-score competition needs no vault"
                ),
            )
            return None
    for name, df in (("training", train), ("test", test)):
        if id_col not in df.columns:
            emit("unavailable", reason=f"the {name} data has no `{id_col}` column")
            return None
    absent = [c for c in test.columns if c not in train.columns]
    if absent:
        emit("unavailable", reason=f"test columns missing from the training data: {absent[:3]}")
        return None
    strategy, mask, used = choose(train, test, id_col, cfg)
    keep = [not m for m in mask]
    vault = train[mask]
    if len(vault) < 30 or sum(keep) < 30:
        emit("unavailable", reason=f"too few rows for a vault ({len(vault)} of {len(train)})")
        return None
    vault_ids = _ids(vault[id_col])
    test_ids = _ids(test[id_col])
    if set(vault_ids) & set(test_ids) or len(set(vault_ids)) != len(vault_ids):
        emit("unavailable", reason=f"`{id_col}` values repeat, so vault rows can't be told apart")
        return None

    hidden: dict[str, Path] = {}
    if cfg.get("in_place"):
        # A writable folder (Colab's /content/rf_data): the originals move aside, out of
        # the round's folder, and the vault's versions take their place. Every way the
        # round reads them then gets the vault's version; run() puts them back.
        out = comp
        aside = Path(cfg.get("hidden_root") or "/content/rf_vault_originals")
        aside.mkdir(parents=True, exist_ok=True)
        for key in ("train", "test", "sample"):
            hidden[key] = aside / files[key].name
            files[key].replace(hidden[key])
    else:
        out = Path(cfg.get("work_root") or "/kaggle/working/rf_vault_input") / slug
        out.mkdir(parents=True, exist_ok=True)
        for p in comp.iterdir():
            if p not in files.values() and not (out / p.name).exists():
                (out / p.name).symlink_to(p, target_is_directory=p.is_dir())
    write(train[keep], out / files["train"].name)
    write(pd.concat([test, vault[list(test.columns)]], ignore_index=True), out / files["test"].name)
    filler = sample.iloc[[0] * len(vault)].copy()
    filler[id_col] = vault[id_col].tolist()
    write(pd.concat([sample, filler], ignore_index=True), out / files["sample"].name)

    if label_col:
        labels = _ids(vault[label_col])
        solution = pd.DataFrame({id_col: vault_ids})
        for t in targets:
            solution[t] = [1.0 if v == t else 0.0 for v in labels]
    else:
        solution = vault[[id_col, *targets]].copy()
        solution[id_col] = vault_ids
    return {
        "comp": comp,
        "out": out,
        "files": files,
        "id_col": id_col,
        "targets": targets,
        "label_col": label_col,
        "solution": solution,
        # The vault rows' features, for grouping its errors (3.2). Never leaves the kernel:
        # only each group's size and score do.
        "features": vault[list(test.columns)].assign(**{id_col: vault_ids}),
        "vault_ids": set(vault_ids),
        "test_ids": set(test_ids),
        "n_test": len(test),
        "strategy": strategy,
        "column": used,
        "rows": len(train),
        "fraction": round(len(vault) / len(train), 4),
        "started": time.time(),
        "touched_original": [],
        "hidden": hidden,  # in place: where the originals wait, by file kind
        "prepared": {str(out / files[k].name) for k in ("train", "test", "sample")},
    }


# ---------------------------------------------------------------------------
# Pointing the round at the copy
# ---------------------------------------------------------------------------


def rewrite(code: str, state: dict[str, Any]) -> str:
    if state["hidden"]:
        return code  # in place: the round's own paths already lead to the vault's files
    out = str(state["out"])
    for original in sorted(
        {
            str(state["comp"]),
            f"/kaggle/input/competitions/{state['out'].name}",
            f"/kaggle/input/{state['out'].name}",
        },
        key=len,
        reverse=True,
    ):
        code = code.replace(original, out)
    return code


def redirect(state: dict[str, Any]) -> None:
    """Paths under the competition folder go to the copy; reading the original is noted."""
    comp, out = str(state["comp"]), str(state["out"])
    guarded = {str(p) for k, p in state["files"].items() if k in ("train", "test")}
    if state["hidden"]:
        # In place there is nothing to point elsewhere; only reading the originals,
        # set aside, would be contamination.
        guarded = {str(p) for k, p in state["hidden"].items() if k in ("train", "test")}

        def audit_only(event: str, args: tuple[Any, ...]) -> None:
            if event == "open" and args and isinstance(args[0], str) and args[0] in guarded:
                state["touched_original"].append(args[0])

        sys.addaudithook(audit_only)
        return

    def mapped(path: Any) -> Any:
        try:
            text = os.fspath(path)
        except TypeError:
            return path
        if isinstance(text, str) and text.startswith(comp + os.sep):
            return out + text[len(comp) :]
        return path

    real_open = builtins.open

    def rf_open(file: Any, *args: Any, **kwargs: Any) -> Any:
        return real_open(mapped(file), *args, **kwargs)

    builtins.open = rf_open
    try:
        pd = _pd()
        for name in ("read_csv", "read_parquet", "read_feather", "read_table", "read_json"):
            fn = getattr(pd, name, None)
            if fn is not None:
                setattr(pd, name, _redirected(fn, mapped))
    except ImportError:
        pass

    def audit(event: str, args: tuple[Any, ...]) -> None:
        if event == "open" and args and isinstance(args[0], str) and args[0] in guarded:
            state["touched_original"].append(args[0])

    sys.addaudithook(audit)


def _redirected(fn: Any, mapped: Any) -> Any:
    def wrapper(path: Any, *args: Any, **kwargs: Any) -> Any:
        return fn(mapped(path), *args, **kwargs)

    wrapper.__wrapped__ = fn  # type: ignore[attr-defined]
    return wrapper


# ---------------------------------------------------------------------------
# After the round: take the vault back out, score it
# ---------------------------------------------------------------------------


def written_tables(since: float, where: Path) -> list[Path]:
    found = [
        p
        for p in where.iterdir()
        if p.is_file() and p.suffix.lower() in TABLES and p.stat().st_mtime >= since - 1
    ]
    return sorted(found, key=lambda p: (not p.name.lower().startswith("submission"), p.name))


def finish(state: dict[str, Any], cfg: dict[str, Any]) -> dict[str, Any]:
    """Strip the vault rows from every file the round wrote; score the submission's."""
    id_col, vault_ids, test_ids = state["id_col"], state["vault_ids"], state["test_ids"]
    n_test, n_vault_all = state["n_test"], len(state["vault_ids"])
    where = Path(cfg.get("output_dir") or Path.cwd())
    scored: Any = None
    removed: list[str] = []
    for path in written_tables(state["started"], where):
        if str(path) in state.get("prepared", ()):
            continue  # the vault's own versions of the competition's files
        try:
            df = read(path)
        except Exception:
            continue
        if id_col not in df.columns:
            continue
        ids = _ids(df[id_col])
        is_vault = [i in vault_ids for i in ids]
        n_vault = sum(is_vault)
        n_real = sum(i in test_ids for i in ids)
        other = len(ids) - n_vault - n_real
        if n_vault == 0 and (other == 0 or n_real == 0) and len(ids) != n_test + n_vault_all:
            continue  # the real test rows only, or a file about other rows (out-of-fold)
        if other:
            # Rows the vault can't account for next to test rows (ids rewritten, say
            # 123 as 123.0): vault rows may hide among them, so the file never stays
            # where it could be submitted.
            path.unlink()
            removed.append(path.name)
            continue
        keep = [not v for v in is_vault]
        write(df[keep], path)
        if scored is None and n_vault:
            vault_rows = df[is_vault].copy()
            vault_rows[id_col] = [i for i, v in zip(ids, is_vault, strict=True) if v]
            scored = (path.name, vault_rows)
    meta = {
        "strategy": state["strategy"],
        "column": state["column"],
        "fraction": state["fraction"],
        "test_rows": state["n_test"],  # the test set's size: the shake-up meter scales by it
        "rows": state["rows"],
        "metric": (cfg.get("metric") or {}).get("label", ""),
        "metric_source": (cfg.get("metric") or {}).get("source", ""),
    }
    if removed:
        meta["removed"] = removed
        if any(n.lower().startswith("submission") for n in removed) or scored is None:
            return emit(
                "failed",
                reason=(
                    f"{', '.join(removed)}: rows that are neither test nor vault rows (ids "
                    "rewritten?); removed so they can't be submitted"
                ),
                **meta,
            )
    if state["touched_original"]:
        return emit(
            "contaminated",
            reason="the round read the original training or test file, vault rows included",
            **meta,
        )
    if scored is None:
        return emit(
            "unmeasured",
            reason=(
                "the round's predictions don't cover the vault rows (a blend of other "
                "submissions, or the test file was read another way)"
            ),
            **meta,
        )
    name, preds = scored
    solution = state["solution"]
    preds = preds[preds[id_col].isin(set(_ids(solution[id_col])))]
    if len(preds) != len(solution):
        return emit(
            "unmeasured", reason=f"{name} covers {len(preds)} of {len(solution)} vault rows", **meta
        )
    preds = preds.set_index(id_col).loc[_ids(solution[id_col])].reset_index()
    metric = metric_fn(cfg.get("metric") or {}, state)
    if metric is None:
        return emit("unmeasured", reason="no metric to score the vault with", **meta)
    try:
        value = float(metric(solution.reset_index(drop=True), preds, id_col))
        noise = bootstrap_sd(metric, solution.reset_index(drop=True), preds, id_col)
    except Exception as exc:
        return emit(
            "unmeasured", reason=f"the metric failed: {type(exc).__name__}: {exc}"[:300], **meta
        )
    if not math.isfinite(value):
        return emit("unmeasured", reason="the metric returned no finite value", **meta)
    contaminated = str(cfg.get("contaminated") or "")
    status = "contaminated" if contaminated else "measured"
    extra: dict[str, Any] = {"reason": contaminated} if contaminated else {}
    if not contaminated and state.get("features") is not None:
        try:
            groups = error_groups(metric, solution.reset_index(drop=True), preds, state, value)
        except Exception:
            groups = []
        if groups:
            extra["groups"] = groups
    return emit(
        status, vault=round(value, 6), noise=noise, n=len(solution), file=name, **extra, **meta
    )


# ---------------------------------------------------------------------------
# Where the vault's errors are (roadmap 3.2)
# ---------------------------------------------------------------------------

GROUP_MAX_LEVELS = 30  # a column with more distinct values is binned, or skipped
GROUP_MIN_SHARE = 0.02  # a group must hold at least 2% of the vault rows (and 20 rows)
GROUP_TOP = 6
GROUP_SECONDS = 90.0
_LABEL_CHARS = 40


def _keys(series: Any) -> tuple[str, Any] | None:
    """How to group rows by this column: (kind, one key per row), or None to skip it."""
    pd = _pd()
    nunique = series.nunique(dropna=False)
    if nunique < 2:
        return None
    if nunique <= GROUP_MAX_LEVELS:
        return "value", series.astype(str).str.slice(0, _LABEL_CHARS)
    if pd.api.types.is_numeric_dtype(series):
        return "quartile", pd.qcut(series, 4, duplicates="drop").astype(str)
    lengths = series.astype(str).str.len()
    if lengths.nunique() >= 4:
        return "length quartile", pd.qcut(lengths, 4, duplicates="drop").astype(str)
    return None  # an id-like text column: one value per row says nothing


def error_groups(
    metric: Any, solution: Any, preds: Any, state: dict[str, Any], overall: float
) -> list[dict[str, Any]]:
    """The vault's groups whose score differs most from the whole vault's.

    Groups come from the rows' own columns: each value of a column with few values,
    or the quartiles of a numeric column or of a text column's length. Each group is
    scored with the competition's metric. What leaves the notebook is a table: the
    column, the group's label, its size and its score. No rows, ids or predictions.
    The impact is (group score - overall) x the group's share, so a large group a
    little worse counts as much as a small one much worse; RF reads its sign with
    the metric's direction.
    """
    id_col = state["id_col"]
    feats = state["features"]
    order = _ids(solution[id_col])
    feats = feats.set_index(feats[id_col].astype(str)).loc[order].reset_index(drop=True)
    n = len(order)
    floor = max(20, int(GROUP_MIN_SHARE * n))
    deadline = time.time() + GROUP_SECONDS
    out: list[dict[str, Any]] = []
    for col in [c for c in feats.columns if c != id_col][:60]:
        if time.time() > deadline:
            break
        keyed = _keys(feats[col])
        if keyed is None:
            continue
        kind, keys = keyed
        for level in keys.unique():
            mask = (keys == level).to_numpy()
            size = int(mask.sum())
            if size < floor or size > n - floor:
                continue
            try:
                value = float(
                    metric(
                        solution[mask].reset_index(drop=True),
                        preds[mask].reset_index(drop=True),
                        id_col,
                    )
                )
            except Exception:
                continue
            if not math.isfinite(value):
                continue
            out.append(
                {
                    "column": str(col)[:_LABEL_CHARS],
                    "kind": kind,
                    "group": str(level)[:_LABEL_CHARS],
                    "n": size,
                    "share": round(size / n, 4),
                    "score": round(value, 6),
                    "impact": round((value - overall) * size / n, 6),
                }
            )
    out.sort(key=lambda g: -abs(g["impact"]))
    return out[: GROUP_TOP * 2]


def bootstrap_sd(metric: Any, solution: Any, preds: Any, id_col: str) -> float | None:
    np = importlib.import_module("numpy")
    rng = np.random.default_rng(12345)
    n, values, start = len(solution), [], time.time()
    for _ in range(BOOTSTRAP):
        idx = rng.integers(0, n, n)
        try:
            v = float(
                metric(
                    solution.iloc[idx].reset_index(drop=True),
                    preds.iloc[idx].reset_index(drop=True),
                    id_col,
                )
            )
        except Exception:
            continue
        if math.isfinite(v):
            values.append(v)
        if time.time() - start > 60:
            break
    if len(values) < 20:
        return None
    return round(float(np.std(values, ddof=1)), 6)


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------


def _floats(df: Any, cols: list[str]) -> Any:
    np = importlib.import_module("numpy")
    return np.asarray(df[cols].astype(float).to_numpy(), dtype=float)


def _truth(df: Any, col: str) -> Any:
    """A binary target as 0/1. String labels ("Yes"/"No", "True"/"False") map the way
    scikit-learn's metrics do: the later of the two sorted labels is the positive class
    (a vault of S6E12 failed with "could not convert string to float: 'Yes'")."""
    np = importlib.import_module("numpy")
    try:
        return np.asarray(df[col].astype(float).to_numpy(), dtype=float)
    except (TypeError, ValueError):
        labels = [str(v).strip() for v in df[col].tolist()]
        kinds = sorted(set(labels))
        if len(kinds) != 2:
            raise ValueError(
                f"`{col}` has {len(kinds)} distinct labels; a binary metric needs two"
            ) from None
        return np.asarray([1.0 if v == kinds[1] else 0.0 for v in labels], dtype=float)


def _labels(df: Any, col: str) -> list[str]:
    return [str(v).strip() for v in df[col].tolist()]


def _auc(y: Any, p: Any) -> float:
    np = importlib.import_module("numpy")
    pd = _pd()
    pos = y > 0.5
    n_pos, n_neg = int(pos.sum()), int((~pos).sum())
    if not n_pos or not n_neg:
        return float("nan")
    ranks = pd.Series(p).rank(method="average").to_numpy()
    del np
    return float((ranks[pos].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def _single(fn: Any) -> Any:
    def metric(sol: Any, sub: Any, id_col: str) -> float:
        targets = [c for c in sol.columns if c != id_col]
        return float(sum(fn(sol, sub, t) for t in targets) / len(targets))

    return metric


def _m_roc_auc(sol: Any, sub: Any, t: str) -> float:
    return _auc(_truth(sol, t), _floats(sub, [t])[:, 0])


def _m_rmse(sol: Any, sub: Any, t: str) -> float:
    np = importlib.import_module("numpy")
    return float(np.sqrt(np.mean((_floats(sol, [t]) - _floats(sub, [t])) ** 2)))


def _m_mse(sol: Any, sub: Any, t: str) -> float:
    np = importlib.import_module("numpy")
    return float(np.mean((_floats(sol, [t]) - _floats(sub, [t])) ** 2))


def _m_mae(sol: Any, sub: Any, t: str) -> float:
    np = importlib.import_module("numpy")
    return float(np.mean(np.abs(_floats(sol, [t]) - _floats(sub, [t]))))


def _m_rmsle(sol: Any, sub: Any, t: str) -> float:
    np = importlib.import_module("numpy")
    y, p = _floats(sol, [t]), np.clip(_floats(sub, [t]), 0, None)
    return float(np.sqrt(np.mean((np.log1p(p) - np.log1p(y)) ** 2)))


def _m_mape(sol: Any, sub: Any, t: str) -> float:
    np = importlib.import_module("numpy")
    y, p = _floats(sol, [t]), _floats(sub, [t])
    return float(np.mean(np.abs((y - p) / np.where(y == 0, 1e-12, y))))


def _m_r2(sol: Any, sub: Any, t: str) -> float:
    y, p = _floats(sol, [t]), _floats(sub, [t])
    return float(1 - ((y - p) ** 2).sum() / max(((y - y.mean()) ** 2).sum(), 1e-12))


def _m_accuracy(sol: Any, sub: Any, id_col: str) -> float:
    targets = [c for c in sol.columns if c != id_col]
    rows = zip(*[_labels(sol, t) for t in targets], strict=True)
    preds = zip(*[_labels(sub, t) for t in targets], strict=True)
    same = [a == b for a, b in zip(rows, preds, strict=True)]
    return sum(same) / len(same)


def _per_class(sol: Any, sub: Any, id_col: str) -> tuple[list[str], list[str]]:
    t = [c for c in sol.columns if c != id_col][0]
    return _labels(sol, t), _labels(sub, t)


def _m_balanced_accuracy(sol: Any, sub: Any, id_col: str) -> float:
    y, p = _per_class(sol, sub, id_col)
    recalls = []
    for c in sorted(set(y)):
        idx = [i for i, v in enumerate(y) if v == c]
        recalls.append(sum(p[i] == c for i in idx) / len(idx))
    return sum(recalls) / len(recalls)


def _f1(y: list[str], p: list[str], c: str) -> float:
    tp = sum(a == c and b == c for a, b in zip(y, p, strict=True))
    fp = sum(a != c and b == c for a, b in zip(y, p, strict=True))
    fn = sum(a == c and b != c for a, b in zip(y, p, strict=True))
    return 2 * tp / (2 * tp + fp + fn) if tp + fp + fn else 0.0


def _m_f1(sol: Any, sub: Any, id_col: str) -> float:
    y, p = _per_class(sol, sub, id_col)
    classes = sorted(set(y))
    if set(classes) <= {"0", "1"}:
        return _f1(y, p, "1")
    return sum(_f1(y, p, c) for c in classes) / len(classes)


def _m_f1_macro(sol: Any, sub: Any, id_col: str) -> float:
    y, p = _per_class(sol, sub, id_col)
    classes = sorted(set(y))
    return sum(_f1(y, p, c) for c in classes) / len(classes)


def _m_mcc(sol: Any, sub: Any, id_col: str) -> float:
    y, p = _per_class(sol, sub, id_col)
    tp = sum(a == "1" and b == "1" for a, b in zip(y, p, strict=True))
    tn = sum(a == "0" and b == "0" for a, b in zip(y, p, strict=True))
    fp = sum(a == "0" and b == "1" for a, b in zip(y, p, strict=True))
    fn = sum(a == "1" and b == "0" for a, b in zip(y, p, strict=True))
    den = math.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    return (tp * tn - fp * fn) / den if den else 0.0


def _m_qwk(sol: Any, sub: Any, id_col: str) -> float:
    y, p = _per_class(sol, sub, id_col)
    a = [int(round(float(v))) for v in y]
    b = [int(round(float(v))) for v in p]
    lo, hi = min(a + b), max(a + b)
    k = hi - lo + 1
    if k < 2:
        return 1.0
    obs = [[0.0] * k for _ in range(k)]
    for i, j in zip(a, b, strict=True):
        obs[i - lo][j - lo] += 1
    n = len(a)
    ra = [sum(r) for r in obs]
    rb = [sum(obs[i][j] for i in range(k)) for j in range(k)]
    num = den = 0.0
    for i in range(k):
        for j in range(k):
            w = (i - j) ** 2 / (k - 1) ** 2
            num += w * obs[i][j]
            den += w * ra[i] * rb[j] / n
    return 1 - num / den if den else 1.0


def _m_log_loss(sol: Any, sub: Any, id_col: str) -> float:
    np = importlib.import_module("numpy")
    targets = [c for c in sol.columns if c != id_col]
    if len(targets) == 1:  # binary: the column is the positive class's probability
        y1 = _truth(sol, targets[0])
        p1 = np.clip(_floats(sub, targets)[:, 0], 1e-15, 1 - 1e-15)
        return float(-np.mean(y1 * np.log(p1) + (1 - y1) * np.log(1 - p1)))
    y, p = _floats(sol, targets), _floats(sub, targets)
    p = np.clip(p, 1e-15, 1 - 1e-15)
    p = p / p.sum(axis=1, keepdims=True)
    return float(-np.mean((y * np.log(p)).sum(axis=1)))


def _m_map_at(k: int) -> Any:
    def metric(sol: Any, sub: Any, id_col: str) -> float:
        y, p = _per_class(sol, sub, id_col)
        total = 0.0
        for truth, pred in zip(y, p, strict=True):
            actual, guesses = set(truth.split()), pred.split()[:k]
            hits = score = 0.0
            for i, g in enumerate(guesses):
                if g in actual and g not in guesses[:i]:
                    hits += 1
                    score += hits / (i + 1)
            total += score / min(len(actual), k) if actual else 0.0
        return total / len(y)

    return metric


STANDARD: dict[str, Any] = {
    "roc_auc": _single(_m_roc_auc),
    "rmse": _single(_m_rmse),
    "mse": _single(_m_mse),
    "mae": _single(_m_mae),
    "rmsle": _single(_m_rmsle),
    "mape": _single(_m_mape),
    "r2": _single(_m_r2),
    "accuracy": _m_accuracy,
    "balanced_accuracy": _m_balanced_accuracy,
    "f1": _m_f1,
    "f1_macro": _m_f1_macro,
    "mcc": _m_mcc,
    "qwk": _m_qwk,
    "log_loss": _m_log_loss,
    **{f"map@{k}": _m_map_at(k) for k in (1, 3, 5, 10, 12)},
}


def _metric_utilities() -> types.ModuleType:
    """The helper module Kaggle's own metric code imports."""
    mod = types.ModuleType("kaggle_metric_utilities")

    class ParticipantVisibleError(Exception):
        pass

    def safe_call_score(fn: Any, *args: Any, **kwargs: Any) -> Any:
        return fn(*args, **kwargs)

    def verify_valid_probabilities(df: Any, df_name: str) -> bool:
        return True

    def treat_as_participant_error(error_message: str, solution: Any) -> bool:
        return False

    mod.ParticipantVisibleError = ParticipantVisibleError  # type: ignore[attr-defined]
    mod.HostVisibleError = Exception  # type: ignore[attr-defined]
    mod.safe_call_score = safe_call_score  # type: ignore[attr-defined]
    mod.verify_valid_probabilities = verify_valid_probabilities  # type: ignore[attr-defined]
    mod.treat_as_participant_error = treat_as_participant_error  # type: ignore[attr-defined]
    return mod


def _typed(df: Any, id_col: str) -> Any:
    """Numbers as numbers (a CSV is read as text), so Kaggle's code gets what it expects."""
    pd = _pd()
    out = df.copy()
    for col in out.columns:
        if col == id_col:
            continue
        converted = pd.to_numeric(out[col], errors="coerce")
        if converted.notna().all():
            out[col] = converted
    return out


def metric_fn(metric: dict[str, Any], state: dict[str, Any]) -> Any:
    source = metric.get("source")
    if source == "standard":
        return STANDARD.get(str(metric.get("name")))
    if source in ("kaggle_code", "written") and metric.get("code"):
        sys.modules.setdefault("kaggle_metric_utilities", _metric_utilities())
        ns: dict[str, Any] = {"__name__": "rf_vault_metric"}
        exec(compile(str(metric["code"]), "vault_metric.py", "exec"), ns)  # noqa: S102
        fn = ns.get("score")
        if callable(fn):
            return lambda sol, sub, id_col: fn(_typed(sol, id_col), _typed(sub, id_col), id_col)
    return None


# ---------------------------------------------------------------------------
# The whole round
# ---------------------------------------------------------------------------


def run(round_code_b64: str, cfg: dict[str, Any] | None = None) -> None:
    """Prepare the vault, run the round's code, take the vault back out and score it."""
    cfg = cfg if cfg is not None else CFG
    code = base64.b64decode(round_code_b64).decode("utf-8")
    try:
        state = prepare(cfg)
    except Exception as exc:  # the round still runs, without a vault
        emit(
            "unavailable", reason=f"setting up the vault failed: {type(exc).__name__}: {exc}"[:300]
        )
        state = None
    if state is not None:
        code = rewrite(code, state)
        redirect(state)
    # The notebook's own __main__: functions the round defines must pickle (joblib,
    # multiprocessing). The vault's code lives in its own module, out of the way.
    scope = (
        sys.modules["__main__"].__dict__
        if cfg.get("in_main", True)
        else {"__name__": "__main__", "__builtins__": builtins}
    )
    error: BaseException | None = None
    try:
        exec(compile(code, "experiment.py", "exec"), scope)  # noqa: S102
    except SystemExit as exc:
        if exc.code not in (None, 0):
            error = exc
    except BaseException as exc:
        error = exc
    finally:
        if state is not None:
            try:
                finish(state, cfg)
            except Exception as exc:
                # Never leave a file with vault rows where it could be submitted.
                for path in written_tables(
                    state["started"], Path(cfg.get("output_dir") or Path.cwd())
                ):
                    path.unlink(missing_ok=True)
                emit("failed", reason=f"taking the vault back out failed: {exc}"[:300])
            restore(state)
    if error is not None:
        raise error


def restore(state: dict[str, Any]) -> None:
    """In place: the competition's own files back where they were."""
    for key, original in state.get("hidden", {}).items():
        if original.exists():
            original.replace(state["files"][key])
