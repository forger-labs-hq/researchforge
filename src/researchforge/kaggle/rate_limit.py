"""Back off when Kaggle says "429 Too Many Requests", machine-wide (0.4.76).

Every monitor on the machine calls Kaggle with the same account. One 429 means all of
them should slow down, so the wait lives in one file
(``~/.config/researchforge/kaggle_backoff.json``). The first 429 waits 2 minutes, the
next 4, then 8, up to 30. The first call that succeeds resets it. A call made while the
wait is on doesn't reach Kaggle; it says when the next try is.
"""

from __future__ import annotations

import re
import time
from pathlib import Path

from researchforge.kaggle.workspace import atomic_write_json, config_dir, read_json

FIRST_WAIT = 120.0
MAX_WAIT = 1800.0
_TOO_MANY = re.compile(r"\b429\b|too many requests", re.IGNORECASE)


def _path() -> Path:
    return config_dir() / "kaggle_backoff.json"


def is_rate_limit(text: str) -> bool:
    return bool(_TOO_MANY.search(text or ""))


def wait_left() -> float:
    """Seconds until Kaggle may be called again (0 when it may be now)."""
    state = read_json(_path(), {}) or {}
    until = state.get("until") if isinstance(state, dict) else None
    return max(0.0, float(until) - time.time()) if isinstance(until, int | float) else 0.0


def next_try() -> str:
    left = wait_left()
    return time.strftime("%H:%M", time.localtime(time.time() + left)) if left else "now"


def hit() -> float:
    """Kaggle said 429: wait twice as long as last time (from 2 to 30 min). Returns the wait."""
    state = read_json(_path(), {}) or {}
    last = float(state.get("wait") or 0.0) if isinstance(state, dict) else 0.0
    wait = min(MAX_WAIT, max(FIRST_WAIT, last * 2))
    atomic_write_json(_path(), {"wait": wait, "until": time.time() + wait})
    return wait


def ok() -> None:
    """A call went through: no more waiting."""
    if _path().exists():
        _path().unlink(missing_ok=True)
