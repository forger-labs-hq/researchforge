"""Code-enforced path protection.

The reusable primitive behind the spec guarantee that an experiment patch
cannot change protected paths. Phase 1C wires `check_changed_paths` into
diff enforcement; contract validation uses `find_overlaps` at approval time.
Prompt instructions can never bypass this — it runs on every changed path
regardless of what proposed the change.
"""

from __future__ import annotations

import posixpath
import re
import shlex
from collections.abc import Iterable
from enum import StrEnum
from typing import Any

from pydantic import BaseModel

from researchforge.domain.contract import PermissionsSection

IMPLICIT_PROTECTED: tuple[str, ...] = (".researchforge/", ".git/", "researchforge.yaml")

# Guarded evals (roadmap 4.2): files that change how results are judged, in any folder.
# A conftest.py can make every test pass (the published BenchJack exploit); a
# sitecustomize.py, usercustomize.py or .pth file runs before any code; pytest.ini
# changes what pytest collects. A contract can release one with `unlocked_paths`.
EVAL_FILE_NAMES: tuple[str, ...] = (
    "conftest.py",
    "sitecustomize.py",
    "usercustomize.py",
    "pytest.ini",
)
EVAL_FILE_SUFFIXES: tuple[str, ...] = (".pth",)
_SCRIPT_SUFFIXES = (".py", ".sh", ".r", ".ipynb")

_VALID_PATH = re.compile(r"^[^\0]+$")


class PathGuardError(Exception):
    """A path could not be safely normalized."""


class PathRule(StrEnum):
    PROTECTED = "protected"
    EVALUATION = "evaluation"
    NOT_EDITABLE = "not_editable"
    INVALID = "invalid"


class PathViolation(BaseModel):
    path: str
    rule: PathRule
    matched: str | None = None


class PathCheckResult(BaseModel):
    allowed: bool
    violations: list[PathViolation]


def normalize_change_path(path: str) -> str:
    """Normalize a repo-relative changed path; reject anything escaping the repo."""
    if not path or not _VALID_PATH.match(path):
        raise PathGuardError(f"Empty or invalid path: {path!r}")
    if "\\" in path:
        raise PathGuardError(f"Backslash paths are not allowed: {path!r}")
    if path.startswith("/") or path.startswith("~"):
        raise PathGuardError(f"Absolute paths are not allowed: {path!r}")
    normalized = posixpath.normpath(path)
    if normalized == ".." or normalized.startswith("../") or normalized == ".":
        raise PathGuardError(f"Path escapes the repository: {path!r}")
    return normalized


def _normalize_entry(entry: str) -> str:
    is_dir = entry.endswith("/")
    normalized = normalize_change_path(entry)
    return f"{normalized}/" if is_dir else normalized


def matches_entry(path: str, entry: str) -> bool:
    """Whether normalized `path` matches a permissions entry.

    Entries ending in "/" match the directory and everything under it
    (segment-aware: `src/` matches `src/a.py`, not `src2/a.py`).
    Other entries match that exact file only.
    """
    if entry.endswith("/"):
        prefix = entry.rstrip("/")
        return path == prefix or path.startswith(prefix + "/")
    return path == entry


def evaluation_files(spec: Any) -> list[str]:
    """The files the contract's evaluation commands run: guarded like the scorer.

    ``python bench.py --n 5`` → ``bench.py``; ``pytest tests/test_score.py`` →
    ``tests/test_score.py``; ``python -m tools.score`` → ``tools/score.py``. The setup
    command is not evaluation and is left out.
    """
    execution = getattr(spec, "execution", None)
    commands = [
        getattr(execution, name, None)
        for name in (
            "full_command",
            "screening_command",
            "test_command",
            "guard_command",
            "holdout_command",
        )
    ]
    out: list[str] = []
    for command in (c for c in commands if c):
        try:
            tokens = shlex.split(str(command))
        except ValueError:
            continue
        for i, token in enumerate(tokens):
            candidate = ""
            if token.lower().endswith(_SCRIPT_SUFFIXES) and not token.startswith("-"):
                candidate = token
            elif token == "-m" and i + 1 < len(tokens):
                candidate = tokens[i + 1].replace(".", "/") + ".py"
            if not candidate:
                continue
            try:
                path = normalize_change_path(candidate)
            except PathGuardError:
                continue
            if path not in out:
                out.append(path)
    return out


def _evaluation_hit(path: str, evaluation: list[str], named_editable: list[str]) -> str | None:
    """Why a path is part of the evaluation, or None.

    Run-time hooks (conftest.py, sitecustomize.py, .pth, pytest.ini) always are. A file
    an evaluation command runs is, unless the contract lists that exact file as
    editable: there the command runs the code being improved (Spooky's
    ``python train.py``, whose train.py every round edits), not a separate scorer.
    """
    name = posixpath.basename(path)
    if name in EVAL_FILE_NAMES:
        return name
    if name.endswith(EVAL_FILE_SUFFIXES):
        return f"*{posixpath.splitext(name)[1]}"
    return path if path in evaluation and path not in named_editable else None


def check_changed_paths(
    changed: Iterable[str],
    permissions: PermissionsSection,
    evaluation: Iterable[str] = (),
) -> PathCheckResult:
    """Check changed paths against the contract's permissions.

    A path violates when it (a) fails normalization, (b) matches any
    protected entry (contract's plus the always-on implicit set), (c) is one of the
    evaluation's own files (``evaluation_files`` and ``EVAL_FILE_NAMES``) that the
    contract hasn't unlocked, or (d) editable_paths is non-empty and it matches none.
    """
    unlocked = [_normalize_entry(e) for e in getattr(permissions, "unlocked_paths", [])]
    evaluation = list(evaluation)
    protected = [_normalize_entry(e) for e in permissions.protected_paths] + list(
        IMPLICIT_PROTECTED
    )
    editable = [_normalize_entry(e) for e in permissions.editable_paths]

    violations: list[PathViolation] = []
    for raw in changed:
        try:
            path = normalize_change_path(raw)
        except PathGuardError as exc:
            violations.append(PathViolation(path=raw, rule=PathRule.INVALID, matched=str(exc)))
            continue

        protected_hit = next((e for e in protected if matches_entry(path, e)), None)
        if protected_hit is not None:
            violations.append(
                PathViolation(path=raw, rule=PathRule.PROTECTED, matched=protected_hit)
            )
            continue

        eval_hit = _evaluation_hit(path, evaluation, [e for e in editable if not e.endswith("/")])
        if eval_hit is not None and not any(matches_entry(path, e) for e in unlocked):
            violations.append(PathViolation(path=raw, rule=PathRule.EVALUATION, matched=eval_hit))
            continue

        # An unlocked path is one the person explicitly let rounds change: editable too.
        if editable and not any(matches_entry(path, e) for e in [*editable, *unlocked]):
            violations.append(PathViolation(path=raw, rule=PathRule.NOT_EDITABLE))

    return PathCheckResult(allowed=not violations, violations=violations)


def unlocked_changes(changed: Iterable[str], permissions: PermissionsSection) -> list[str]:
    """The changed paths that fall under the contract's ``unlocked_paths``.

    A change to one is a validation fix (4.2's approved path), recorded as such (2.1).
    """
    unlocked = [_normalize_entry(e) for e in getattr(permissions, "unlocked_paths", [])]
    hits = []
    for raw in changed:
        try:
            path = normalize_change_path(raw)
        except PathGuardError:
            continue
        if any(matches_entry(path, e) for e in unlocked):
            hits.append(path)
    return hits


def find_overlaps(editable: list[str], protected: list[str]) -> list[tuple[str, str]]:
    """Pairs of (editable, protected) entries where one contains the other."""
    overlaps: list[tuple[str, str]] = []
    for e in editable:
        for p in protected:
            e_norm, p_norm = _normalize_entry(e), _normalize_entry(p)
            e_path, p_path = e_norm.rstrip("/"), p_norm.rstrip("/")
            if matches_entry(e_path, p_norm) or matches_entry(p_path, e_norm) or e_path == p_path:
                overlaps.append((e, p))
    return overlaps
