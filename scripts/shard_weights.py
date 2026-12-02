"""Write tests/shard_weights.json from a CI log, so the shards stay balanced.

    gh run view <run-id> --log > ci.log
    python scripts/shard_weights.py ci.log "test (3.12, 1)" "test (3.12, 2)" ...

GitHub stamps every log line, and pytest prints one line per test file as the file
finishes, so the gap between two file lines is how long the second file took. Pass the
job names to read (all jobs of one Python version); a file seen in several jobs keeps
its longest time.
"""

from __future__ import annotations

import json
import re
import sys
from datetime import datetime
from pathlib import Path

OUT = Path(__file__).resolve().parents[1] / "tests" / "shard_weights.json"
_STAMP = re.compile(r"(\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d\.\d{6})\d*Z (.*)")
_FILE = re.compile(r"(tests/\S+\.py) ")


def weights(log: str, jobs: list[str]) -> dict[str, float]:
    out: dict[str, float] = {}
    for job in jobs:
        last: datetime | None = None
        current: str | None = None
        seen: dict[str, float] = {}
        for line in log.splitlines():
            if not line.startswith(job + "\t"):
                continue
            m = _STAMP.search(line)
            if not m:
                continue
            at, text = datetime.fromisoformat(m.group(1)), m.group(2)
            if "test session starts" in text:
                last = at
                continue
            f = _FILE.match(text)
            if last is None or not (f or re.match(r"^\.+[\sFEsx]*\[", text)):
                continue
            current = f.group(1) if f else current
            if current:
                seen[current] = seen.get(current, 0.0) + (at - last).total_seconds()
            last = at
        for name, secs in seen.items():
            out[name] = max(out.get(name, 0.0), round(secs, 1))
    return dict(sorted(out.items()))


def main(argv: list[str]) -> int:
    if len(argv) < 2:
        print(__doc__)
        return 2
    found = weights(Path(argv[0]).read_text(encoding="utf-8", errors="ignore"), argv[1:])
    if not found:
        print("no test files found for those jobs")
        return 1
    OUT.write_text(json.dumps(found, indent=1) + "\n", encoding="utf-8")
    print(f"wrote {len(found)} files, {sum(found.values()) / 60:.1f} min in all, to {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
