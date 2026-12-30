"""Which background monitors run which code, and which should stop (0.4.60).

A monitor's launcher (``~/.local/share/researchforge/launchers/monitor_<slug>.py``) puts
folders first on ``sys.path``. Launchers written before 15 Dec put a development
checkout there, so those monitors kept running that checkout's code (0.4.28 on this
machine) whatever was installed: no news sensor, no retirement after the competition
ended. They can't fix themselves; the old code doesn't know how.

``plan()`` says, per monitor, what code it runs and what should happen to it:
``reinstall`` (rewrite the launcher for the installed copy and restart it), ``retire``
(the competition ended and nothing is left to score), ``remove`` (its project folder
is gone), or ``ok``. ``repair()`` does it, and only when asked: it restarts or stops
the person's background services.
"""

from __future__ import annotations

import re
import subprocess
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

LAUNCHERS = Path.home() / ".local" / "share" / "researchforge" / "launchers"
_INSERT = re.compile(r"sys\.path\.insert\(0,\s*['\"]([^'\"]+)['\"]\)")
_ART = re.compile(r"RESEARCHFORGE_OVERNIGHT_DIR'\]\s*=\s*['\"]([^'\"]+)['\"]")
_HOURS = re.compile(r"'--poll-hours',\s*'([0-9.]+)'")
_VERSION = re.compile(r'__version__\s*=\s*"([^"]+)"')


@dataclass
class Monitor:
    slug: str
    launcher: str
    artifacts_dir: str
    runs: str  # the ResearchForge version its launcher loads first
    from_checkout: str  # the development checkout it loads, or ""
    pid: int | None
    ended: str  # when the competition ended, or ""
    action: str  # ok | reinstall | retire | remove
    why: str
    poll_hours: str = ""


def _version_at(folder: Path) -> str:
    init = folder / "researchforge" / "__init__.py"
    try:
        m = _VERSION.search(init.read_text(encoding="utf-8"))
    except OSError:
        return ""
    return m.group(1) if m else ""


def _pid(slug: str) -> int | None:
    if sys.platform != "darwin":
        return None
    out = subprocess.run(
        ["launchctl", "list", f"com.researchforge.watcher.{slug}"],
        capture_output=True,
        text=True,
        check=False,
    ).stdout
    m = re.search(r'"PID"\s*=\s*(\d+);', out)
    return int(m.group(1)) if m else None


def _installed(slug: str) -> bool:
    """Whether a background service runs this monitor (a launchd job on macOS)."""
    if sys.platform != "darwin":
        return True  # systemd / Task Scheduler: scheduler-install rewrites them alike
    label = f"com.researchforge.watcher.{slug}"
    return (Path.home() / "Library" / "LaunchAgents" / f"{label}.plist").exists()


def inspect(launcher: Path, installed: str) -> Monitor:
    from researchforge.kaggle import control

    text = launcher.read_text(encoding="utf-8")
    slug = launcher.stem.removeprefix("monitor_")
    art_m = _ART.search(text)
    art = Path(art_m.group(1)) if art_m else Path()
    hours = _HOURS.search(text)
    runs, checkout = "", ""
    # Each insert(0, ...) goes in front of the last, so the last one listed wins.
    for folder in reversed(_INSERT.findall(text)):
        v = _version_at(Path(folder))
        if v:
            runs = v
            checkout = folder if "site-packages" not in folder else ""
            break
    mon = Monitor(
        slug=slug,
        launcher=str(launcher),
        artifacts_dir=str(art),
        runs=runs or installed,
        from_checkout=checkout,
        pid=_pid(slug),
        ended="",
        action="ok",
        why="runs the installed copy",
        poll_hours=hours.group(1) if hours else "",
    )
    if not art_m or not art.is_dir():
        mon.action, mon.why = "remove", "its project folder is gone"
        return mon
    ended = control.competition_ended(art)
    mon.ended = f"{ended:%Y-%m-%d}" if ended else ""
    gone = control.retired(art)
    if gone and not _installed(slug):
        mon.action, mon.why = "ok", f"retired {str(gone['at'])[:10]}: {gone.get('reason', '')}"
        return mon
    done = control.watcher_done(art) if ended else ""
    if done:
        mon.action, mon.why = "retire", done
    elif checkout and runs != installed and not _installed(slug):
        mon.action, mon.why = "ok", "not installed as a service; nothing to restart"
    elif checkout and runs != installed:
        mon.action = "reinstall"
        mon.why = f"its launcher loads {runs} from {checkout} first, not the installed {installed}"
    return mon


def plan() -> list[Monitor]:
    import researchforge

    if not LAUNCHERS.is_dir():
        return []
    return [inspect(p, researchforge.__version__) for p in sorted(LAUNCHERS.glob("monitor_*.py"))]


def repair(monitors: list[Monitor]) -> list[str]:
    """Carry out the plan. Restarts or stops background services: only on the person's
    say-so (`researchforge kaggle monitors --repair`)."""
    from researchforge.kaggle import control

    done: list[str] = []
    for m in monitors:
        if m.action == "retire":
            done.append(f"{m.slug}: {control.retire_watcher(Path(m.artifacts_dir), m.slug, m.why)}")
        elif m.action == "remove":
            label = f"com.researchforge.watcher.{m.slug}"
            if sys.platform == "darwin":
                plist = Path.home() / "Library" / "LaunchAgents" / f"{label}.plist"
                plist.unlink(missing_ok=True)
                subprocess.run(["launchctl", "remove", label], capture_output=True, check=False)
            Path(m.launcher).unlink(missing_ok=True)
            done.append(f"{m.slug}: removed {label} (project folder gone)")
        elif m.action == "reinstall":
            cmd = [sys.executable, "-m", "researchforge", "kaggle", "scheduler-install", m.slug]
            if m.poll_hours:
                cmd += ["--interval-hours", m.poll_hours]
            r = subprocess.run(
                cmd, capture_output=True, text=True, check=False, cwd=Path(m.artifacts_dir).parent
            )
            ok = r.returncode == 0
            done.append(
                f"{m.slug}: {'reinstalled on the installed copy' if ok else 'reinstall failed'}"
                + ("" if ok else f": {(r.stderr or r.stdout).strip()[-200:]}")
            )
    return done


def as_records(monitors: list[Monitor]) -> list[dict[str, Any]]:
    return [asdict(m) for m in monitors]
