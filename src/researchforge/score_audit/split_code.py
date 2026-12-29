"""Read the split code: is a held-out answer still on the training side?

The common leak this finds: a benchmark holds out one row per group (one spectrum
per molecule, one visit per patient) and keeps every other row as training or
reference data. The held-out group is then still on the other side, and when the
group is the very thing being predicted, the local score measures lookup, not
generalisation. Enveda's benchmark did exactly this: ``groupby("inchikey14").head(1)``
held out one spectrum per structure, ``pool_mask = ~val_mask`` kept the rest in the
library, and the score checked each guess against ``inchikey14``. Locally 0.93,
on Kaggle 0.20.

This is a reading of the code (Python's own parser), not of the data: it sees the
pattern, not how many rows overlap. A split by group (``df[key].isin(chosen)`` or
``~df[key].isin(chosen)``, so a group's rows all land on one side) is not flagged.
"""

from __future__ import annotations

import ast
import re
import shlex
from dataclasses import dataclass, field
from pathlib import Path

# A per-group pick: one (or a few) rows from each group. (drop_duplicates is left out:
# it is nearly always de-duplication, not a holdout.)
_PER_GROUP_PICKS = frozenset({"head", "tail", "nth", "first", "last", "sample"})
_SKIP_DIRS = frozenset(
    {
        ".git",
        ".venv",
        "venv",
        "env",
        ".env",
        "node_modules",
        "__pycache__",
        ".researchforge",
        "site-packages",
        ".mypy_cache",
        ".pytest_cache",
        ".ruff_cache",
        ".tox",
        "build",
        "dist",
    }
)
_MAX_FILES = 400
_MAX_BYTES = 1_000_000
_MAX_DEPTH = 3


@dataclass(frozen=True)
class SplitLeak:
    file: str
    key: str
    pick_line: int
    pick: str  # the code that holds out rows per group
    complement_line: int
    complement: str  # the code that keeps the rest on the other side
    answer_line: int | None  # where the score compares a guess with the key, if it does


@dataclass(frozen=True)
class SplitCall:
    """A train/validation split the code makes: where, which, and how it groups rows."""

    file: str
    line: int
    call: str  # e.g. "train_test_split", "GroupKFold"
    grouped: bool  # it keeps each group's rows on one side (or follows time order)


@dataclass(frozen=True)
class SplitScan:
    files: list[str]
    leaks: list[SplitLeak]
    unreadable: list[str]
    splits: list[SplitCall] = field(default_factory=list)
    # Column names that look like a repeated id ("patient_id", "user_id") seen in the code.
    id_columns: list[str] = field(default_factory=list)


# Splitters that hold out whole groups, or keep time order: they don't mix one group's
# rows across the split. A plain row splitter does, unless every row is independent.
GROUPED_SPLITTERS = {
    "GroupKFold",
    "StratifiedGroupKFold",
    "GroupShuffleSplit",
    "LeaveOneGroupOut",
    "LeavePGroupsOut",
    "TimeSeriesSplit",
}
ROW_SPLITTERS = {
    "train_test_split",
    "KFold",
    "StratifiedKFold",
    "RepeatedKFold",
    "RepeatedStratifiedKFold",
    "ShuffleSplit",
    "StratifiedShuffleSplit",
}
# Columns that name an entity with several rows: a patient, a user, a molecule. A row's
# own id ("id", "row_id", "sample_id") is unique per row, so it says nothing about groups.
_ID_NAME = re.compile(
    r"^(?:patient|user|customer|subject|participant|person|player|account|household|"
    r"molecule|session)(?:_?id)?$"
    r"|^(?:device|store|shop|item|product|merchant|site|study|author|group|series|"
    r"family|building|well|game|match|team|image|video|song|track)_?id$"
    r"|^inchikey\d*$",
    re.IGNORECASE,
)


def split_calls(tree: ast.AST, filename: str) -> list[SplitCall]:
    """The sklearn-style splits a file makes, and whether each is group-aware."""
    out: list[SplitCall] = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        f = node.func
        name = f.id if isinstance(f, ast.Name) else f.attr if isinstance(f, ast.Attribute) else ""
        has_groups = any(k.arg == "groups" for k in node.keywords)
        if name in GROUPED_SPLITTERS:
            out.append(SplitCall(filename, node.lineno, name, True))
        elif name in ROW_SPLITTERS:
            out.append(SplitCall(filename, node.lineno, name, False))
        elif has_groups and name in (
            "split",
            "cross_val_score",
            "cross_validate",
            "cross_val_predict",
        ):
            out.append(SplitCall(filename, node.lineno, f"{name}(groups=...)", True))
    return out


def id_columns(tree: ast.AST) -> list[str]:
    """String literals that name an id-like column, e.g. df["patient_id"]."""
    found: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            v = node.value.strip()
            if 2 < len(v) < 40 and _ID_NAME.match(v) and v not in found and v.lower() != "id":
                found.append(v)
    return found


def scripts_in_command(command: str | None, root: Path) -> list[Path]:
    """The Python files a contract command runs: ``python benchmark.py``, ``python -m pkg.eval``."""
    if not command:
        return []
    try:
        tokens = shlex.split(command)
    except ValueError:
        tokens = command.split()
    found: list[Path] = []
    for i, tok in enumerate(tokens):
        candidates: list[Path] = []
        if tok.endswith(".py"):
            candidates.append(root / tok)
        elif tok == "-m" and i + 1 < len(tokens):
            mod = tokens[i + 1].replace(".", "/")
            candidates += [root / f"{mod}.py", root / mod / "__main__.py"]
        for c in candidates:
            if c.is_file() and c not in found:
                found.append(c)
    return found


def python_files(root: Path) -> list[Path]:
    """Python files under ``root``, a few levels deep, skipping environments and caches."""
    out: list[Path] = []

    def walk(d: Path, depth: int) -> None:
        if depth > _MAX_DEPTH or len(out) >= _MAX_FILES:
            return
        try:
            entries = sorted(d.iterdir())
        except OSError:
            return
        for e in entries:
            if len(out) >= _MAX_FILES:
                return
            if e.is_symlink():
                continue
            if e.is_dir():
                if e.name not in _SKIP_DIRS and not e.name.startswith("."):
                    walk(e, depth + 1)
            elif e.suffix == ".py":
                out.append(e)

    walk(root, 0)
    return out


def _const_str(node: ast.AST) -> str | None:
    return node.value if isinstance(node, ast.Constant) and isinstance(node.value, str) else None


def _column(node: ast.AST) -> str | None:
    """A column named in code: ``"k"``, ``["k"]``, ``df["k"]`` or ``df.k``."""
    if (s := _const_str(node)) is not None:
        return s
    if isinstance(node, ast.List | ast.Tuple) and node.elts:
        parts = [_const_str(e) for e in node.elts]
        return ", ".join(p for p in parts if p) or None
    if isinstance(node, ast.Subscript):
        return _const_str(node.slice)
    if isinstance(node, ast.Attribute):
        return node.attr
    return None


def _per_group_pick(node: ast.AST) -> str | None:
    """The group key when ``node`` holds out rows per group, else None."""
    for sub in ast.walk(node):
        if not (isinstance(sub, ast.Call) and isinstance(sub.func, ast.Attribute)):
            continue
        attr = sub.func.attr
        inner = sub.func.value
        if (
            attr in _PER_GROUP_PICKS
            and isinstance(inner, ast.Call)
            and isinstance(inner.func, ast.Attribute)
            and inner.func.attr == "groupby"
        ):
            arg = inner.args[0] if inner.args else None
            arg = arg or next((k.value for k in inner.keywords if k.arg == "by"), None)
            key = _column(arg) if arg is not None else None
            if key:
                return key
    return None


def _names(node: ast.AST) -> set[str]:
    return {n.id for n in ast.walk(node) if isinstance(n, ast.Name)}


def _isin_on_key(node: ast.AST, key: str) -> bool:
    """``df[key].isin(...)`` or ``df.key.isin(...)``: every row of a chosen group moves."""
    for sub in ast.walk(node):
        if (
            isinstance(sub, ast.Call)
            and isinstance(sub.func, ast.Attribute)
            and sub.func.attr == "isin"
            and _column(sub.func.value) == key
        ):
            return True
    return False


def _complement_of(node: ast.AST, tainted: set[str], key: str) -> bool:
    """Whether ``node`` takes the rows *not* held out: ``~mask``, ``df.drop(held.index)``.

    ``~df[key].isin(held[key])`` excludes whole groups, which is a split by group.
    """
    for sub in ast.walk(node):
        if (
            isinstance(sub, ast.UnaryOp)
            and isinstance(sub.op, ast.Invert)
            and _names(sub.operand) & tainted
            and not _isin_on_key(sub.operand, key)
        ):
            return True
        if isinstance(sub, ast.Call):
            func = sub.func
            name = func.attr if isinstance(func, ast.Attribute) else getattr(func, "id", "")
            if name in ("drop", "difference", "logical_not"):
                args = [*sub.args, *(k.value for k in sub.keywords)]
                if any(_names(a) & tainted for a in args):
                    return True
    return False


def _answer_line(tree: ast.AST, key: str) -> int | None:
    """Where the score compares a guess with ``key`` (so ``key`` is the answer)."""
    for sub in ast.walk(tree):
        if isinstance(sub, ast.Compare) and any(
            isinstance(op, ast.Eq | ast.NotEq | ast.In) for op in sub.ops
        ):
            for side in (sub.left, *sub.comparators):
                if any(_column(n) == key for n in ast.walk(side)):
                    return sub.lineno
    return None


def _scopes(tree: ast.Module) -> list[list[ast.stmt]]:
    funcs = [n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef | ast.AsyncFunctionDef)]
    return [tree.body, *(f.body for f in funcs)]


def _assignments(body: list[ast.stmt]) -> list[ast.Assign | ast.AnnAssign]:
    found: list[ast.Assign | ast.AnnAssign] = []
    for stmt in body:
        if isinstance(stmt, ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef):
            continue
        for sub in ast.walk(stmt):
            if isinstance(sub, ast.Assign | ast.AnnAssign) and sub.value is not None:
                found.append(sub)
    return sorted(found, key=lambda n: (n.lineno, n.col_offset))


def _targets(node: ast.Assign | ast.AnnAssign) -> set[str]:
    targets = node.targets if isinstance(node, ast.Assign) else [node.target]
    return {n.id for t in targets for n in ast.walk(t) if isinstance(n, ast.Name)}


def _snippet(source: str, node: ast.AST) -> str:
    text = ast.get_source_segment(source, node) or ""
    text = " ".join(text.split())
    return text if len(text) <= 120 else text[:117] + "..."


def scan_source(source: str, filename: str) -> list[SplitLeak]:
    return scan_source_full(source, filename)[0]


def scan_source_full(source: str, filename: str) -> tuple[list[SplitLeak], list[SplitCall]]:
    """Leaks, and hand-written splits that hold out whole groups (``isin`` on the key)."""
    tree = ast.parse(source, filename=filename)
    leaks: list[SplitLeak] = []
    whole: list[SplitCall] = []
    seen: set[tuple[str, int]] = set()
    for body in _scopes(tree):
        # name -> (key, line, code) for values that hold rows picked per group
        tainted: dict[str, tuple[str, int, str]] = {}
        for node in _assignments(body):
            value = node.value
            assert value is not None
            refs = _names(value) & tainted.keys()
            first = tainted[sorted(refs)[0]] if refs else None
            if first and _complement_of(value, set(tainted), first[0]):
                key, line, code = first
                if (key, line) not in seen:
                    seen.add((key, line))
                    leaks.append(
                        SplitLeak(
                            file=filename,
                            key=key,
                            pick_line=line,
                            pick=code,
                            complement_line=node.lineno,
                            complement=_snippet(source, node),
                            answer_line=_answer_line(tree, key),
                        )
                    )
                continue
            picked = _per_group_pick(value)
            if picked is not None:
                for t in _targets(node):
                    tainted[t] = (picked, node.lineno, _snippet(source, node))
                continue
            if refs:
                origin = tainted[sorted(refs)[0]]
                if _isin_on_key(value, origin[0]):
                    # Split by group: all of a group's rows move together.
                    whole.append(
                        SplitCall(filename, node.lineno, f"whole `{origin[0]}` groups", True)
                    )
                    continue
                for t in _targets(node):
                    tainted[t] = origin
    return leaks, whole


def scan_files(files: list[Path], root: Path) -> SplitScan:
    leaks: list[SplitLeak] = []
    unreadable: list[str] = []
    names: list[str] = []
    splits: list[SplitCall] = []
    ids: list[str] = []
    for f in files:
        rel = str(f.relative_to(root)) if f.is_relative_to(root) else str(f)
        try:
            if f.stat().st_size > _MAX_BYTES:
                continue
            source = f.read_text(encoding="utf-8", errors="replace")
            names.append(rel)
            found, whole = scan_source_full(source, rel)
            leaks.extend(found)
            tree = ast.parse(source, filename=rel)
            splits.extend(whole + split_calls(tree, rel))
            ids += [c for c in id_columns(tree) if c not in ids]
        except (OSError, SyntaxError, ValueError, RecursionError):
            unreadable.append(rel)
    return SplitScan(files=names, leaks=leaks, unreadable=unreadable, splits=splits, id_columns=ids)
