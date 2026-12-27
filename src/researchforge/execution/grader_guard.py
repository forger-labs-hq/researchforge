"""The grader can't be changed while a run is going (roadmap 4.3, decision G4-E).

`path_guard` stops a patch from touching protected paths, but it checks the diff only:
code can still write into `tools/` or drop a `conftest.py` into `tests/` while it runs,
and the grader would then score with the changed files. So during every evaluation:

- the protected files are made read-only (in Docker they are also mounted read-only);
- afterwards they are compared with what they were before the run. A run that changed,
  removed or added one (a new code file; the grader's own caches don't count) doesn't
  get a score: its result can't be trusted.

What this can't stop: code in the same Python process as the grader replacing the metric
function in memory. The reviewer (4.1) and the vault cover what that would produce.
"""

from __future__ import annotations

import hashlib
import os
import stat
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from researchforge.execution.path_guard import (
    IMPLICIT_PROTECTED,
    evaluation_files,
    normalize_change_path,
)

# Files a run may leave inside a protected directory without it counting: Python's
# bytecode caches, written whenever the grader is imported.
_IGNORED_PARTS = ("__pycache__", ".pytest_cache", ".mypy_cache", ".ruff_cache")
_IGNORED_SUFFIXES = (".pyc", ".pyo")
# A new file inside a protected directory counts when it is code that could run.
_CODE_SUFFIXES = (".py", ".pth", ".so", ".sh", ".pyx", ".ipynb", ".cfg", ".ini", ".toml")


def protected_entries(worktree: Path, spec: Any) -> list[str]:
    """What the grader is made of, where it exists: the contract's protected paths, the
    always-protected config, and the files the evaluation commands run (as 4.2 guards
    them: not a file the contract names as editable, like Spooky's ``train.py``)."""
    permissions = spec.permissions
    named_editable = {e.rstrip("/") for e in permissions.editable_paths if not e.endswith("/")}
    run = [f for f in evaluation_files(spec) if f not in named_editable]
    out: list[str] = []
    implicit = [e for e in IMPLICIT_PROTECTED if e not in (".git/", ".researchforge/")]
    for raw in [*permissions.protected_paths, *implicit, *run]:
        try:
            entry = normalize_change_path(raw.rstrip("/"))
        except Exception:
            continue
        covered = any(entry == e or entry.startswith(e + "/") for e in out)
        if (worktree / entry).exists() and not covered:
            out.append(entry)
    return out


def _ignored(rel: str) -> bool:
    parts = rel.split("/")
    return any(p in _IGNORED_PARTS for p in parts) or rel.endswith(_IGNORED_SUFFIXES)


def _files(worktree: Path, entries: list[str]) -> list[str]:
    found: list[str] = []
    for entry in entries:
        top = worktree / entry
        if top.is_file():
            found.append(entry)
        elif top.is_dir():
            for dirpath, dirnames, filenames in os.walk(top):
                dirnames[:] = [d for d in dirnames if d not in _IGNORED_PARTS]
                for f in filenames:
                    rel = Path(dirpath, f).relative_to(worktree).as_posix()
                    if not _ignored(rel):
                        found.append(rel)
    return sorted(found)


# Above this size a file is compared by size and modification time, not read each run.
_HASH_LIMIT = 20 * 1024 * 1024


def _digest(path: Path) -> str:
    try:
        st = path.stat()
    except OSError:
        return "unreadable"
    if st.st_size > _HASH_LIMIT:
        return f"size {st.st_size} mtime {st.st_mtime_ns}"
    h = hashlib.sha256()
    try:
        with path.open("rb") as fh:
            for chunk in iter(lambda: fh.read(1 << 20), b""):
                h.update(chunk)
    except OSError:
        return "unreadable"
    return h.hexdigest()


@dataclass
class Guard:
    worktree: Path
    entries: list[str]
    before: dict[str, str] = field(default_factory=dict)
    modes: dict[str, int] = field(default_factory=dict)

    def lock(self) -> None:
        """Record every protected file and make it read-only."""
        for rel in _files(self.worktree, self.entries):
            p = self.worktree / rel
            self.before[rel] = _digest(p)
            try:
                mode = p.stat().st_mode
                self.modes[rel] = mode
                p.chmod(mode & ~(stat.S_IWUSR | stat.S_IWGRP | stat.S_IWOTH))
            except OSError:
                continue

    def unlock(self) -> None:
        for rel, mode in self.modes.items():
            try:
                (self.worktree / rel).chmod(stat.S_IMODE(mode))
            except OSError:
                continue

    def changes(self) -> list[str]:
        """What the run changed under the protected paths, as "changed: tools/grade.py"."""
        out: list[str] = []
        now = _files(self.worktree, self.entries)
        for rel in now:
            if rel not in self.before:
                if rel.endswith(_CODE_SUFFIXES) or Path(rel).name == "conftest.py":
                    out.append(f"added: {rel}")
            elif _digest(self.worktree / rel) != self.before[rel]:
                out.append(f"changed: {rel}")
        out += [f"removed: {rel}" for rel in self.before if rel not in set(now)]
        return out


def start(worktree: Path, spec: Any) -> Guard:
    guard = Guard(worktree, protected_entries(worktree, spec))
    guard.lock()
    return guard


def verdict(changes: list[str]) -> str:
    shown = ", ".join(changes[:4]) + (f" and {len(changes) - 4} more" if len(changes) > 4 else "")
    return (
        f"The run changed protected files while it ran ({shown}), so the grader's result "
        "can't be trusted and the round gets no score."
    )
