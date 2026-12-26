"""The health check after every pull (roadmap 8.2), and what happens below a threshold (8.3).

``researchforge hooks install`` adds a ``post-merge`` git hook. After a pull it starts
``researchforge health --hook`` detached, so the pull itself isn't slowed, and that run
prints "health 72 (−4 since last run): 2 new findings" to the terminal when it ends.
An existing hook is kept: ours is a marked block appended to it, and uninstall removes
only that block. Git doesn't share hooks, so each clone installs its own.

Below the threshold in ``.researchforge/health.yaml`` (8.3) the run writes a ranked
maintenance proposal and sends one notification for that drop. Nothing runs without a
yes: the proposal is a list of tasks, not a started loop.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path
from typing import Any

from researchforge.health import checks

BEGIN = "# >>> researchforge health >>>"
END = "# <<< researchforge health <<<"
SETTINGS = Path(".researchforge") / "health.yaml"
PROPOSAL = "maintenance.md"


def hooks_dir(root: Path) -> Path:
    r = subprocess.run(
        ["git", "-C", str(root), "rev-parse", "--git-path", "hooks"], capture_output=True, text=True
    )
    if r.returncode != 0:
        raise ValueError(f"{root} isn't a git repository")
    p = Path(r.stdout.strip())
    return p if p.is_absolute() else (root / p)


def _block(root: Path) -> str:
    cmd = f'"{sys.executable}" -m researchforge health "{root.resolve()}" --hook'
    return f"{BEGIN}\n( {cmd} >/dev/null 2>&1 & )\n{END}\n"


def install(root: Path) -> Path:
    """Add (or refresh) our block in the post-merge hook. Returns the hook's path."""
    hook = hooks_dir(root) / "post-merge"
    hook.parent.mkdir(parents=True, exist_ok=True)
    text = hook.read_text(encoding="utf-8") if hook.exists() else "#!/bin/sh\n"
    text = _strip(text)
    if not text.endswith("\n"):
        text += "\n"
    hook.write_text(text + _block(root), encoding="utf-8")
    hook.chmod(0o755)
    return hook


def uninstall(root: Path) -> bool:
    hook = hooks_dir(root) / "post-merge"
    if not hook.exists() or BEGIN not in hook.read_text(encoding="utf-8"):
        return False
    rest = _strip(hook.read_text(encoding="utf-8"))
    if rest.strip() in ("", "#!/bin/sh"):
        hook.unlink()
    else:
        hook.write_text(rest, encoding="utf-8")
    return True


def installed(root: Path) -> bool:
    hook = hooks_dir(root) / "post-merge"
    return hook.exists() and BEGIN in hook.read_text(encoding="utf-8")


def _strip(text: str) -> str:
    if BEGIN not in text:
        return text
    head, _, tail = text.partition(BEGIN)
    _, _, after = tail.partition(END)
    return head.rstrip("\n") + "\n" + after.lstrip("\n")


# ---------------------------------------------------------------------------
# 8.3: below the threshold
# ---------------------------------------------------------------------------

# Order of maintenance work: what breaks results first, cosmetics last.
RANK = {"correctness": 0.0, "eval integrity": 1.0, "hygiene": 3.0}


def threshold(root: Path) -> int | None:
    import yaml

    try:
        data = yaml.safe_load((root / SETTINGS).read_text(encoding="utf-8")) or {}
    except (OSError, yaml.YAMLError):
        return None
    value = data.get("threshold") if isinstance(data, dict) else None
    return int(value) if isinstance(value, (int, float)) else None


def tasks(report: checks.Report) -> list[dict[str, Any]]:
    """The maintenance tasks, ranked: failing tests, then resource leaks, eval integrity,
    vulnerable dependencies, then lint and types."""
    out: list[dict[str, Any]] = []
    for c in report.checks:
        if c.status != "failed":
            continue
        for f in c.findings:
            rank = RANK.get(c.section, 2.0)
            if c.name == "tests" and "ResourceWarning" in f:
                rank = 0.5
            if c.name == "vulnerable deps":
                rank = 2.0
            out.append({"rank": rank, "check": c.name, "task": f})
    out.sort(key=lambda t: float(t["rank"]))
    return out


def below_threshold(root: Path, report: checks.Report) -> str:
    """Write the maintenance proposal and notify once per drop. Returns what it did."""
    limit = threshold(root)
    if limit is None or report.score is None or report.score >= limit:
        return ""
    d = checks.cache_dir(root)
    d.mkdir(parents=True, exist_ok=True)
    marker = d / "proposed_for.txt"
    if marker.exists() and marker.read_text(encoding="utf-8").strip() == report.tree:
        return ""  # this tree already has its proposal
    ranked = tasks(report)
    lines = [
        f"# Maintenance proposal: health {report.score} is below {limit}",
        "",
        f"From `researchforge health` on tree {report.tree[:12]} ({report.at}). Nothing runs "
        "until you say so: each task is a fix to plan and benchmark like any experiment.",
        "",
    ]
    lines += [f"{i}. **{t['check']}**: {t['task']}" for i, t in enumerate(ranked, 1)]
    (d / PROPOSAL).write_text("\n".join(lines) + "\n", encoding="utf-8")
    marker.write_text(report.tree, encoding="utf-8")
    top = ranked[0]["task"] if ranked else "see the findings"
    _notify(
        f"Health {report.score} is below {limit} in {root.name}: top task: {top[:140]}. "
        f"The ranked list is in {d / PROPOSAL}."
    )
    return f"proposal written ({len(ranked)} tasks), one notification sent"


def _notify(message: str) -> None:
    try:
        from researchforge.notifications.service import Notification, send_notification

        send_notification(
            Notification(title="ResearchForge: repository health", message=message[:300])
        )
    except Exception:  # never let a notification stop the check
        pass
