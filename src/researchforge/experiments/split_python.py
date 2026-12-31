"""Finer ablation parts for a Python file the hunk split can't divide (roadmap 2.4).

A winner that rewrites one file is often one or two hunks: Spooky seed1's exp-019 was
2, with almost all its new code in the first, so "switch off one part" meant "switch
off everything" (31 Dec acceptance). Then the parts are read from the code instead:

- **members:** each entry of a list or tuple a function returns, when it has 3 or more
  (an ensemble's members, as ``make_base_models()`` returns them);
- **changed definitions:** a function, class or constant that the baseline also has
  and the winner changed, switched off by putting the baseline's version back.

Every variant is checked before anything runs: it must compile, and it must not use a
name it no longer defines (a member's own helper class stays; a definition whose
baseline version needs something the winner removed is left out, with the reason).
"""

from __future__ import annotations

import ast
import builtins
import difflib
import re
import subprocess
import tempfile
from pathlib import Path

MIN_MEMBERS = 3
MAX_PARTS = 12
_HUNK = re.compile(r"^@@ -\d+(?:,\d+)? \+\d+(?:,\d+)? @@", re.M)
_FILE = re.compile(r"^diff --git a/(\S+) b/(\S+)", re.M)


def one_python_file(full: str) -> str:
    """The path when the whole change is one .py file the hunk split divides poorly."""
    files = _FILE.findall(full)
    if len(files) != 1 or not files[0][1].endswith(".py"):
        return ""
    hunks = _HUNK.split(full)[1:]
    sizes = [sum(1 for line in h.splitlines() if line[:1] in "+-") for h in hunks]
    total = sum(sizes) or 1
    if len(hunks) < 3 or max(sizes, default=0) >= 0.8 * total:
        return str(files[0][1])
    return ""


def applied(base: str, patch: str, path: str) -> str:
    """The file after the patch, applied with git in a scratch folder."""
    with tempfile.TemporaryDirectory() as tmp:
        target = Path(tmp) / path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(base, encoding="utf-8")
        (Path(tmp) / "change.patch").write_text(patch, encoding="utf-8")
        subprocess.run(["git", "init", "-q"], cwd=tmp, check=True)
        subprocess.run(
            ["git", "apply", "--whitespace=nowarn", "change.patch"],
            cwd=tmp,
            check=True,
            capture_output=True,
        )
        return target.read_text(encoding="utf-8")


def diff(path: str, base: str, variant: str) -> str:
    """A git-style patch from the baseline to the variant."""
    lines = difflib.unified_diff(
        base.splitlines(keepends=True),
        variant.splitlines(keepends=True),
        fromfile=f"a/{path}",
        tofile=f"b/{path}",
    )
    body = "".join(line if line.endswith("\n") else line + "\n" for line in lines)
    return f"diff --git a/{path} b/{path}\n{body}" if body else ""


def _pos(text: str, line: int, col: int) -> int:
    # ast columns are UTF-8 byte offsets within the line.
    lines = text.splitlines(keepends=True)
    before = sum(len(s) for s in lines[: line - 1])
    return before + len(lines[line - 1].encode("utf-8")[:col].decode("utf-8", "ignore"))


def _label(elt: ast.expr, index: int) -> str:
    if isinstance(elt, ast.Tuple) and elt.elts:
        first = elt.elts[0]
        if isinstance(first, ast.Constant) and isinstance(first.value, str):
            return first.value
    text = ast.unparse(elt)
    return text[:40] + ("…" if len(text) > 40 else "") if text else f"entry {index}"


def members(new: str) -> list[tuple[str, str]]:
    """(label, variant) for each member of each returned list or tuple of 3 or more."""
    tree = ast.parse(new)
    out: list[tuple[str, str]] = []
    for fn in tree.body:
        if not isinstance(fn, ast.FunctionDef | ast.AsyncFunctionDef):
            continue
        for node in ast.walk(fn):
            if not (isinstance(node, ast.Return) and isinstance(node.value, ast.List | ast.Tuple)):
                continue
            elts = node.value.elts
            if len(elts) < MIN_MEMBERS:
                continue
            spans = [
                (
                    _pos(new, e.lineno, e.col_offset),
                    _pos(new, e.end_lineno or e.lineno, e.end_col_offset or 0),
                )
                for e in elts
            ]
            for i, elt in enumerate(elts):
                if i + 1 < len(elts):
                    cut = (spans[i][0], spans[i + 1][0])
                else:
                    cut = (spans[i - 1][1], spans[i][1])
                variant = new[: cut[0]] + new[cut[1] :]
                out.append((f"member '{_label(elt, i + 1)}' of {fn.name}()", variant))
    return out


def _top(tree: ast.Module) -> dict[str, ast.stmt]:
    named: dict[str, ast.stmt] = {}
    for node in tree.body:
        if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef):
            named[node.name] = node
        elif isinstance(node, ast.Assign) and len(node.targets) == 1:
            target = node.targets[0]
            if isinstance(target, ast.Name):
                named[target.id] = node
    return named


def _span(text: str, node: ast.stmt) -> tuple[int, int]:
    first = min([node.lineno, *(d.lineno for d in getattr(node, "decorator_list", []))])
    start = _pos(text, first, 0)
    return start, _pos(text, node.end_lineno or node.lineno, node.end_col_offset or 0)


def changed_definitions(base: str, new: str) -> list[tuple[str, str]]:
    """(label, variant) for each top-level definition both have and the winner changed."""
    old_top, new_top = _top(ast.parse(base)), _top(ast.parse(new))
    out: list[tuple[str, str]] = []
    for name, node in new_top.items():
        old = old_top.get(name)
        if old is None or ast.dump(old) == ast.dump(node):
            continue
        a, b = _span(new, node)
        c, d = _span(base, old)
        out.append((f"the change to {name}", new[:a] + base[c:d] + new[b:]))
    return out


def _bound(tree: ast.AST) -> set[str]:
    names: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store | ast.Del):
            names.add(node.id)
        elif isinstance(node, ast.arg):
            names.add(node.arg)
        elif isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef):
            names.add(node.name)
        elif isinstance(node, ast.Import | ast.ImportFrom):
            names.update((a.asname or a.name).split(".")[0] for a in node.names)
        elif isinstance(node, ast.ExceptHandler) and node.name:
            names.add(node.name)
    return names


def standalone(variant: str) -> str:
    """Why the variant can't run as it is, or ""."""
    try:
        tree = ast.parse(variant)
        compile(tree, "variant.py", "exec")
    except SyntaxError as exc:
        return f"it doesn't compile ({exc.msg})"
    known = _bound(tree) | set(dir(builtins)) | {"__name__", "__file__", "__doc__"}
    missing = sorted(
        {
            n.id
            for n in ast.walk(tree)
            if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load) and n.id not in known
        }
    )
    return f"it uses {', '.join(missing[:3])}, which it no longer defines" if missing else ""


def python_parts(base: str, new: str) -> tuple[list[tuple[str, str]], list[str]]:
    """The parts that can each be switched off on their own, and the ones left out."""
    parts, skipped = [], []
    for label, variant in [*members(new), *changed_definitions(base, new)]:
        why = standalone(variant)
        if why:
            skipped.append(f"{label}: {why}")
        elif variant != new:
            parts.append((label, variant))
    if len(parts) > MAX_PARTS:
        skipped += [f"{label}: over the {MAX_PARTS}-part cap" for label, _ in parts[MAX_PARTS:]]
        parts = parts[:MAX_PARTS]
    return parts, skipped
