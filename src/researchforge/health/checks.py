"""The fast tier of ``researchforge health`` (roadmap 8.1): no AI, cached, wraps tools.

Each check returns a :class:`Check`: passed, failed (with findings, each a concrete task
with evidence) or skipped (with why). The score is the share of checks that decided
and passed (decision H-1: no weights yet). Sections:

- **Correctness:** the repo's tests, with ``ResourceWarning`` shown and grouped (an
  unclosed SQLite connection or file is a finding even when every test passes).
- **Eval integrity:** the score audit's grader-safety and split checks (``audit``).
- **Hygiene:** only the tools the repo already configures (ruff, mypy in
  ``pyproject.toml``); it never re-implements them.
- **Known-vulnerable dependencies:** the declared dependencies' installed versions,
  asked of OSV (osv.dev, free, no key).

Results are cached by the git tree: an unchanged tree costs nothing.
"""

from __future__ import annotations

import hashlib
import json
import re
import shlex
import shutil
import subprocess
import sys
import time
import tomllib
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

TEST_SECONDS = 900
TOOL_SECONDS = 180


@dataclass
class Check:
    name: str
    section: str
    status: str  # passed | failed | skipped
    summary: str
    findings: list[str] = field(default_factory=list)
    seconds: float = 0.0


@dataclass
class Report:
    root: str
    tree: str
    checks: list[Check]
    at: str

    @property
    def decided(self) -> list[Check]:
        return [c for c in self.checks if c.status in ("passed", "failed")]

    @property
    def score(self) -> int | None:
        d = self.decided
        return round(100 * sum(c.status == "passed" for c in d) / len(d)) if d else None


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def tree_id(root: Path) -> str:
    """The committed tree plus any uncommitted change: what the checks ran on."""

    def git(*args: str) -> str:
        r = subprocess.run(["git", "-C", str(root), *args], capture_output=True, text=True)
        return r.stdout.strip() if r.returncode == 0 else ""

    head = git("rev-parse", "HEAD^{tree}")
    dirty = git("diff", "HEAD")
    return head + ("+" + hashlib.sha256(dirty.encode()).hexdigest()[:12] if dirty else "")


def _pyproject(root: Path) -> dict[str, Any]:
    try:
        return tomllib.loads((root / "pyproject.toml").read_text(encoding="utf-8"))
    except (OSError, tomllib.TOMLDecodeError):
        return {}


def _run(
    cmd: list[str], root: Path, seconds: int, env: dict[str, str] | None = None
) -> tuple[int | None, str]:
    import os

    try:
        r = subprocess.run(
            cmd,
            cwd=root,
            capture_output=True,
            text=True,
            timeout=seconds,
            env={**os.environ, **(env or {})},
        )
    except subprocess.TimeoutExpired:
        return None, ""
    except OSError as exc:
        return 127, str(exc)
    return r.returncode, (r.stdout or "") + (r.stderr or "")


# ---------------------------------------------------------------------------
# Correctness
# ---------------------------------------------------------------------------

_WARNING = re.compile(r"ResourceWarning: (unclosed [a-z ]+?)(?: <|\s*$| \w+=)", re.M)
_COUNT = r"\d+ (?:failed|passed|errors?|skipped|warnings?|deselected|xfailed|xpassed)"
_SUMMARY = re.compile(rf"^=*\s*((?:{_COUNT}(?:, )?)+) in [\d.]+s", re.M)
_PYTEST_FAILED = re.compile(r"^FAILED (\S+)", re.M)


def test_command(root: Path) -> list[str] | None:
    """The repo's own test command: the contract's, else pytest when the repo uses it."""
    from researchforge.score_audit import repo

    spec, _ = repo.load_contract(root)
    cmd = spec.execution.test_command if spec is not None else None
    if cmd:
        return shlex.split(cmd)
    py = _pyproject(root)
    uses_pytest = "pytest" in json.dumps(py.get("tool", {})) or (root / "pytest.ini").exists()
    if uses_pytest or (root / "tests").is_dir():
        target = ["tests/unit"] if (root / "tests" / "unit").is_dir() else []
        return [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", *target]
    return None


def check_tests(root: Path, seconds: int = TEST_SECONDS) -> Check:
    cmd = test_command(root)
    if cmd is None:
        return Check("tests", "correctness", "skipped", "no test command found")
    if "pytest" in " ".join(cmd):
        cmd = [*cmd, "-W", "always::ResourceWarning"]
    t0 = time.time()
    code, out = _run(
        cmd, root, seconds, {"PYTHONPATH": str(root / "src")} if (root / "src").is_dir() else None
    )
    took = round(time.time() - t0, 1)
    if code is None:
        return Check(
            "tests", "correctness", "skipped", f"didn't finish within {seconds}s", seconds=took
        )
    findings: list[str] = []
    failed = _PYTEST_FAILED.findall(out)
    if code != 0:
        findings += [f"failing test: {t}" for t in failed[:10]] or [f"tests exited {code}"]
    kinds: dict[str, int] = {}
    for m in _WARNING.finditer(out):
        kind = re.sub(r"\s+in$", "", m.group(1).strip())
        kinds[kind] = kinds.get(kind, 0) + 1
    for kind, n in sorted(kinds.items(), key=lambda x: -x[1]):
        what = "SQLite connection" if "database" in kind else kind.removeprefix("unclosed ")
        findings.append(
            f"{n} ResourceWarning(s): {kind} — close every {what} (with a context manager)"
        )
    found = _SUMMARY.findall(out)
    counts = found[-1].strip(", ") if found else f"exit {code}"
    status = "failed" if findings else "passed"
    return Check("tests", "correctness", status, counts, findings, took)


# ---------------------------------------------------------------------------
# Eval integrity
# ---------------------------------------------------------------------------


def check_eval_integrity(root: Path) -> Check:
    from researchforge.score_audit.models import FindingStatus
    from researchforge.score_audit.run import run_audit

    t0 = time.time()
    report = run_audit(root)
    wanted = [
        f for f in report.findings if f.check in ("grader safety", "split code", "split data")
    ]
    decided = [f for f in wanted if f.status is not FindingStatus.UNKNOWN]
    took = round(time.time() - t0, 1)
    if not decided:
        why = "; ".join(f.title for f in wanted) or "nothing to check"
        return Check("eval integrity", "eval integrity", "skipped", why, seconds=took)
    bad = [f for f in decided if f.status in (FindingStatus.PROBLEM, FindingStatus.WARNING)]
    return Check(
        "eval integrity",
        "eval integrity",
        "failed" if bad else "passed",
        f"{len(decided) - len(bad)} of {len(decided)} audit checks clean",
        [f"{f.check}: {f.title}" for f in bad],
        took,
    )


# ---------------------------------------------------------------------------
# Hygiene: only what the repo configures
# ---------------------------------------------------------------------------


def configured_tools(root: Path) -> list[tuple[str, list[str]]]:
    tool = _pyproject(root).get("tool", {})
    out = []
    if "ruff" in tool or (root / "ruff.toml").exists() or (root / ".ruff.toml").exists():
        out.append(("ruff", ["ruff", "check", "."]))
    if "mypy" in tool or (root / "mypy.ini").exists():
        files = tool.get("mypy", {}).get("files")
        target = files if isinstance(files, list) else ["src"] if (root / "src").is_dir() else ["."]
        out.append(("mypy", ["mypy", *target]))
    return out


def _tool(name: str) -> str | None:
    here = Path(sys.executable).parent / name
    return str(here) if here.exists() else shutil.which(name)


def check_hygiene(root: Path, seconds: int = TOOL_SECONDS) -> list[Check]:
    out = []
    for name, cmd in configured_tools(root):
        exe = _tool(name)
        if exe is None:
            out.append(Check(name, "hygiene", "skipped", f"{name} is configured but not installed"))
            continue
        t0 = time.time()
        code, text = _run([exe, *cmd[1:]], root, seconds)
        took = round(time.time() - t0, 1)
        if code is None:
            out.append(
                Check(name, "hygiene", "skipped", f"didn't finish in {seconds}s", seconds=took)
            )
            continue
        lines = [ln for ln in text.splitlines() if ln.strip()]
        tail = lines[-1] if lines else ""
        if code == 0:
            out.append(Check(name, "hygiene", "passed", tail[:120] or "clean", seconds=took))
        else:
            issues = [ln for ln in lines if re.search(r":\d+:\d*:? ", ln)][:10]
            out.append(Check(name, "hygiene", "failed", tail[:120], issues or [tail[:200]], took))
    return out


# ---------------------------------------------------------------------------
# Known-vulnerable dependencies (OSV, free)
# ---------------------------------------------------------------------------

OSV = "https://api.osv.dev/v1/querybatch"


def declared_deps(root: Path) -> list[str]:
    deps = _pyproject(root).get("project", {}).get("dependencies", []) or []
    return [re.split(r"[<>=!~;\[ ]", d, maxsplit=1)[0].strip() for d in deps if d.strip()]


def check_vulnerable(root: Path) -> Check:
    from importlib import metadata

    names = declared_deps(root)
    if not names:
        return Check("vulnerable deps", "hygiene", "skipped", "no declared dependencies")
    pinned = []
    for n in names:
        try:
            pinned.append((n, metadata.version(n)))
        except metadata.PackageNotFoundError:
            continue
    if not pinned:
        return Check("vulnerable deps", "hygiene", "skipped", "dependencies aren't installed here")
    t0 = time.time()
    try:
        import httpx

        r = httpx.post(
            OSV,
            json={
                "queries": [
                    {"package": {"name": n, "ecosystem": "PyPI"}, "version": v} for n, v in pinned
                ]
            },
            timeout=30,
        )
        r.raise_for_status()
        results = r.json().get("results", [])
    except Exception as exc:  # offline or rate-limited: undecided, not a failure
        return Check("vulnerable deps", "hygiene", "skipped", f"OSV unreachable: {exc}"[:150])
    findings = []
    for (n, v), res in zip(pinned, results, strict=False):
        ids = [x.get("id") for x in (res or {}).get("vulns", []) if x.get("id")]
        if ids:
            findings.append(f"{n} {v}: {', '.join(ids[:5])}" + (" …" if len(ids) > 5 else ""))
    took = round(time.time() - t0, 1)
    return Check(
        "vulnerable deps",
        "hygiene",
        "failed" if findings else "passed",
        f"{len(pinned)} installed dependencies checked against OSV",
        findings,
        took,
    )


# ---------------------------------------------------------------------------
# All together, cached by tree
# ---------------------------------------------------------------------------


def run(root: Path, *, tests: bool = True, use_cache: bool = True) -> Report:
    """Every fast-tier check. Tests, tools and the OSV lookup are reused while the git
    tree is unchanged; the audit's integrity checks are cheap and always run."""
    from datetime import datetime

    root = root.resolve()
    tree = tree_id(root)
    cache = _load(root)
    cached = (
        {c["name"]: Check(**c) for c in cache.get("checks", [])}
        if use_cache and cache.get("tree") == tree
        else {}
    )

    def reuse(names: list[str], fn: Any) -> list[Check]:
        if names and all(n in cached for n in names):
            return [cached[n] for n in names]
        return list(fn())

    checks: list[Check] = []
    if tests:
        checks += reuse(["tests"], lambda: [check_tests(root)])
    checks.append(check_eval_integrity(root))
    checks += reuse([n for n, _ in configured_tools(root)], lambda: check_hygiene(root))
    checks += reuse(["vulnerable deps"], lambda: [check_vulnerable(root)])
    report = Report(str(root), tree, checks, datetime.now().isoformat(timespec="seconds"))
    _save(root, report)
    return report


def cache_dir(root: Path) -> Path:
    """Inside the git directory, so the cache never shows up as an untracked file."""
    r = subprocess.run(
        ["git", "-C", str(root), "rev-parse", "--absolute-git-dir"], capture_output=True, text=True
    )
    base = (
        Path(r.stdout.strip())
        if r.returncode == 0 and r.stdout.strip()
        else root / ".researchforge"
    )
    return base / "researchforge-health"


def _load(root: Path) -> dict[str, Any]:
    try:
        data = json.loads((cache_dir(root) / "last.json").read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def previous(root: Path) -> dict[str, Any]:
    """The run before the last one, for "since last pull" (history.jsonl)."""
    try:
        lines = (cache_dir(root) / "history.jsonl").read_text(encoding="utf-8").splitlines()
    except OSError:
        return {}
    data = json.loads(lines[-2]) if len(lines) >= 2 else {}
    return data if isinstance(data, dict) else {}


def _save(root: Path, report: Report) -> None:
    d = cache_dir(root)
    d.mkdir(parents=True, exist_ok=True)
    data = {
        "root": report.root,
        "tree": report.tree,
        "at": report.at,
        "score": report.score,
        "checks": [asdict(c) for c in report.checks],
    }
    (d / "last.json").write_text(json.dumps(data, indent=2), encoding="utf-8")
    summary = {
        "at": report.at,
        "tree": report.tree,
        "score": report.score,
        "findings": [f for c in report.checks for f in c.findings],
    }
    with (d / "history.jsonl").open("a", encoding="utf-8") as f:
        f.write(json.dumps(summary) + "\n")
