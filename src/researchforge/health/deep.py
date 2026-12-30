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
