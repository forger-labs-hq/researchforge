"""What a run's own logs say about how it went, beyond its exit code.

Two questions are answered here, both from the stdout and stderr every stage
attempt already keeps:

- **Did a run that succeeded hide an error?** A patch that wraps its change in
  ``try/except`` and carries on without it exits 0 and measures its parent. On
  the Spooky benchmark, five experiments printed "… FAILED (CUDA out of memory)
  …; continuing WITHOUT …", scored exactly what their parent scored, and were
  recorded as improvements. An error kind the reference run (the parent, or the
  baseline) did not print as well counts; one it printed too is just how this
  benchmark talks.
- **Was a failed run the machine's fault rather than the idea's?** Running out
  of memory, a CUDA error, a killed process, a full disk or a dropped connection
  says nothing about the hypothesis. Two such crashes in under 90 seconds parked
  the winning idea on Spooky for most of the night.

Only the last few megabytes of each log are read, so a chatty benchmark cannot
make judging slow.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path

TAIL_BYTES = 4 * 1024 * 1024


@dataclass(frozen=True)
class LogSignal:
    """One kind of trouble a log showed, and the first line that showed it."""

    kind: str
    line: str

    def describe(self) -> str:
        return f"{_LABELS.get(self.kind, self.kind)}: {self.line}"


_LABELS = {
    "continued_without": "the run skipped part of its change",
    "out_of_memory": "ran out of memory",
    "cuda_error": "GPU error",
    "traceback": "an error was caught and the run carried on",
    "killed": "the process was killed",
    "disk_full": "the disk is full",
    "connection": "a connection failed",
}

_OUT_OF_MEMORY = re.compile(
    r"out of memory|OutOfMemoryError|\bMemoryError\b|Cannot allocate memory", re.IGNORECASE
)
_CUDA = re.compile(
    r"CUDA error|cuDNN error|NCCL error|CUDA driver|no CUDA-capable device", re.IGNORECASE
)

HIDDEN_ERROR_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("continued_without", re.compile(r"\bcontinu\w*\s+without\b", re.IGNORECASE)),
    ("out_of_memory", _OUT_OF_MEMORY),
    ("cuda_error", _CUDA),
    ("traceback", re.compile(r"^Traceback \(most recent call last\):")),
)

INFRASTRUCTURE_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("out_of_memory", _OUT_OF_MEMORY),
    ("cuda_error", _CUDA),
    (
        "killed",
        re.compile(r"^Killed\s*$|\bSIGKILL\b|exited (?:with code )?(?:-9|137)\b", re.IGNORECASE),
    ),
    ("disk_full", re.compile(r"No space left on device", re.IGNORECASE)),
    (
        "connection",
        re.compile(
            r"Connection (?:reset|refused|timed out)|\bConnectionError\b|"
            r"Temporary failure in name resolution|Remote end closed connection|"
            r"ssh: connect to host",
            re.IGNORECASE,
        ),
    ),
)


def read_tail(path: Path | str | None, limit: int = TAIL_BYTES) -> str:
    """The last `limit` bytes of a log, or "" when it is missing."""
    if not path:
        return ""
    try:
        with Path(path).open("rb") as handle:
            handle.seek(0, 2)
            size = handle.tell()
            handle.seek(max(0, size - limit))
            return handle.read().decode("utf-8", "replace")
    except OSError:
        return ""


def scan(texts: Iterable[str], patterns: Sequence[tuple[str, re.Pattern[str]]]) -> list[LogSignal]:
    """The first line of each kind of trouble, in pattern order."""
    found: dict[str, str] = {}
    for text in texts:
        for raw in text.splitlines():
            line = raw.strip()
            if not line:
                continue
            for kind, pattern in patterns:
                if kind not in found and pattern.search(line):
                    found[kind] = line[:300]
    return [LogSignal(kind, found[kind]) for kind, _ in patterns if kind in found]


def hidden_error(
    run_logs: Sequence[Path | str | None], reference_logs: Sequence[Path | str | None]
) -> LogSignal | None:
    """An error a successful run printed that its reference run did not, or None.

    With no reference logs to compare against, only the unambiguous signs count
    (a step skipped, out of memory, a GPU error), not a bare traceback.
    """
    run = scan((read_tail(p) for p in run_logs), HIDDEN_ERROR_PATTERNS)
    if not run:
        return None
    references = [read_tail(p) for p in reference_logs]
    if any(references):
        seen = {signal.kind for signal in scan(references, HIDDEN_ERROR_PATTERNS)}
        fresh = [signal for signal in run if signal.kind not in seen]
    else:
        fresh = [signal for signal in run if signal.kind != "traceback"]
    return fresh[0] if fresh else None


def infrastructure_failure(
    run_logs: Sequence[Path | str | None], failure_reason: str | None = None
) -> LogSignal | None:
    """Why a failed run failed, when the reason was the machine and not the idea."""
    texts = [read_tail(p) for p in run_logs]
    if failure_reason:
        texts.append(failure_reason)
    signals = scan(texts, INFRASTRUCTURE_PATTERNS)
    return signals[0] if signals else None
