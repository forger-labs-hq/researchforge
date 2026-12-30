"""The deep tier of ``researchforge health`` (roadmap 8.4), part one: flaky tests.

``--deep`` re-runs tests, each on its own, ``reruns`` times (default 20):
- every test the fast tier saw fail;
- every test named with ``--flaky``.

A test that both passed and failed across those runs is **flaky**, and the finding gives
its pass rate. One that failed every time is broken, not flaky, and the fast tier
already says so. One that passed every time is reported as not flaky, with the run
count, so a suspicion can be cleared rather than left open.

Performance against the stored baseline and "what's new" in dependencies and papers
are the deep tier's other parts (to come).
"""

from __future__ import annotations

import time
from pathlib import Path

from researchforge.health.checks import Check, _run, test_command

RERUNS = 20
RERUN_SECONDS = 300  # per single run of one test


def _single(root: Path, node: str) -> list[str] | None:
    """The command that runs one test (pytest node id) on its own, or None."""
    base = test_command(root)
    if base is None or "pytest" not in " ".join(base):
        return None
    keep = [a for a in base if not a.startswith("tests") and a != "-x"]
    return [*keep, "-p", "no:randomly", node]


def check_flaky(
    root: Path, nodes: list[str], reruns: int = RERUNS, seconds: int = RERUN_SECONDS
) -> Check:
    """Re-run each test ``reruns`` times; flaky when it both passes and fails."""
    nodes = list(dict.fromkeys(n for n in nodes if n))
    if not nodes:
        return Check(
            "flaky tests",
            "correctness",
            "skipped",
            "no failing or named tests to re-run (name one with --flaky)",
        )
    env = {"PYTHONPATH": str(root / "src")} if (root / "src").is_dir() else None
    t0 = time.time()
    findings: list[str] = []
    lines: list[str] = []
    for node in nodes:
        cmd = _single(root, node)
        if cmd is None:
            return Check("flaky tests", "correctness", "skipped", "the tests aren't pytest")
        passed = failed = timed_out = 0
        for _ in range(reruns):
            code, _out = _run(cmd, root, seconds, env)
            if code is None:
                timed_out += 1
            elif code == 0:
                passed += 1
            elif code in (4, 5):  # pytest: no such test, or none collected
                return Check(
                    "flaky tests", "correctness", "skipped", f"{node}: no such test", seconds=0.0
                )
            else:
                failed += 1
        ran = passed + failed + timed_out
        rate = f"passed {passed} of {ran} runs"
        if timed_out:
            rate += f" ({timed_out} timed out after {seconds}s)"
        if passed and (failed or timed_out):
            findings.append(f"flaky test: {node} {rate} — make it deterministic or quarantine it")
        lines.append(
            f"{node}: {rate}"
            + (" — flaky" if passed and (failed or timed_out) else "")
            + (" — always fails (broken, not flaky)" if not passed else "")
            + (" — not flaky" if passed == ran else "")
        )
    took = round(time.time() - t0, 1)
    status = "failed" if findings else "passed"
    return Check("flaky tests", "correctness", status, "; ".join(lines), findings, took)


def failing_tests(checks: list[Check]) -> list[str]:
    """The tests the fast tier saw fail (from its findings)."""
    prefix = "failing test: "
    return [
        f.removeprefix(prefix)
        for c in checks
        if c.name == "tests"
        for f in c.findings
        if f.startswith(prefix)
    ]


# ---------------------------------------------------------------------------
# Performance against the stored baseline (8.4, part two)
# ---------------------------------------------------------------------------

PERF_RUNS = 3


def check_performance(root: Path, n_runs: int = PERF_RUNS) -> Check:
    """Measure HEAD with the contract's benchmark and compare it with the stored
    baseline. A regression counts only beyond the noise (1.4): two standard errors,
    paired when both runs kept per-row scores, else the baseline's floor and this
    measurement's own spread combined. The measurement is never stored as a baseline."""
    import math
    from contextlib import closing

    from researchforge.domain.contract import MetricDirection
    from researchforge.execution.baseline import BaselineBlockedError, run_baseline
    from researchforge.execution.experiments import _noise_floor
    from researchforge.execution.noise import compare
    from researchforge.storage.baseline_repository import get_latest_baseline
    from researchforge.storage.contract_repository import get_active_contract
    from researchforge.storage.db import open_project_db

    name, section = "performance", "performance"
    if not (root / ".researchforge" / "researchforge.db").is_file():
        return Check(
            name, section, "skipped", "not a ResearchForge project: no baseline to compare"
        )
    t0 = time.time()
    with closing(open_project_db(root)) as conn:
        stored = get_latest_baseline(conn)
        contract = get_active_contract(conn)
        if stored is None or stored.metrics is None or contract is None:
            return Check(name, section, "skipped", "no measured baseline to compare with")
        try:
            head = run_baseline(conn, n_runs=max(1, n_runs), ref="HEAD", record=False)
        except BaselineBlockedError as exc:
            return Check(name, section, "skipped", f"can't measure HEAD: {exc}")
    took = round(time.time() - t0, 1)
    if head.metrics is None:
        return Check(
            name, section, "skipped", f"HEAD didn't measure: {head.failure_reason}", seconds=took
        )
    metric = contract.spec.objective.primary_metric
    base, now = stored.metrics.primary_metric.value, head.metrics.primary_metric.value
    worse = now - base if metric.direction is MetricDirection.MINIMIZE else base - now
    paired = compare(head.results_path, stored.results_path, "baseline")
    margin: float | None
    if paired is not None:
        margin, source = paired.margin, paired.source
    else:
        sds = []
        floor = _noise_floor(stored)
        if floor is not None:
            sds.append(floor.sd)
        if head.repeats is not None and head.repeats.stdev and len(head.repeats.values) >= 2:
            sds.append(head.repeats.stdev)
        margin = 2 * math.sqrt(sum(s * s for s in sds)) if sds else None
        source = "baseline floor and this measurement's spread" if sds else "no noise measured"
    moved = f"{metric.name} {base:.6g} at the baseline, {now:.6g} at HEAD ({head.commit_sha[:12]})"
    if margin is None:
        return Check(
            name,
            section,
            "skipped",
            f"{moved}; no noise measured, so it isn't judged (run the baseline with --n-runs 3)",
            seconds=took,
        )
    if worse > margin:
        return Check(
            name,
            section,
            "failed",
            moved,
            [
                f"performance regression: {moved}, worse by {worse:.4g}, beyond two standard "
                f"errors ({margin:.4g}; {source}) — find the commit with `git bisect`"
            ],
            took,
        )
    verdict = "better" if worse < -margin else "within noise"
    return Check(name, section, "passed", f"{moved}: {verdict} ({margin:.4g}; {source})", [], took)


# ---------------------------------------------------------------------------
# What's new (8.4, part three): new major versions of the declared dependencies
# ---------------------------------------------------------------------------

PYPI_JSON = "https://pypi.org/pypi/{name}/json"


def _major(version: str) -> int | None:
    import re

    m = re.match(r"\s*(\d+)", version)
    return int(m.group(1)) if m else None


def check_new_majors(root: Path, fetch: object = None) -> Check:
    """Declared dependencies whose newest release on PyPI is a new major version.

    Asks PyPI's public JSON API (free, no key) for each package's latest release and
    compares its major number with the installed one. A new major usually means a
    breaking change worth reading about before it arrives by accident.
    """
    from importlib import metadata

    from researchforge.health.checks import declared_deps

    name, section = "new major versions", "what's new"
    installed = []
    for dep in declared_deps(root):
        try:
            installed.append((dep, metadata.version(dep)))
        except metadata.PackageNotFoundError:
            continue
    if not installed:
        return Check(name, section, "skipped", "no installed declared dependencies")
    t0 = time.time()

    def latest(pkg: str) -> str | None:
        if callable(fetch):
            return fetch(pkg)  # type: ignore[no-any-return]
        import httpx

        r = httpx.get(PYPI_JSON.format(name=pkg), timeout=15)
        r.raise_for_status()
        return str(r.json().get("info", {}).get("version") or "") or None

    findings: list[str] = []
    asked = 0
    for pkg, have in installed:
        try:
            newest = latest(pkg)
        except Exception:  # offline or rate-limited: that package stays undecided
            continue
        asked += 1
        mine, theirs = _major(have), _major(newest or "")
        if mine is not None and theirs is not None and theirs > mine:
            findings.append(
                f"{pkg} {have} installed; {newest} is out (major {mine} → {theirs}): read its "
                "changelog for breaking changes before upgrading"
            )
    took = round(time.time() - t0, 1)
    if not asked:
        return Check(name, section, "skipped", "PyPI unreachable", seconds=took)
    return Check(
        name,
        section,
        "failed" if findings else "passed",
        f"{asked} installed dependencies compared with PyPI's latest",
        findings,
        took,
    )
