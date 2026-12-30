"""Which code each background monitor runs, and which should stop (0.4.60).

On this machine (30 Dec) the plan read: Name That LLM, Squares and the gaming agent run
0.4.28 from the development checkout their launchers load first (no news sensor);
Enveda, Gemma and S6E11 ended with their scores in, so their monitors can retire.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from researchforge.kaggle import monitors

OLD = """import sys, os
sys.path.insert(0, '{site}')
sys.path.insert(0, '{checkout}')
os.environ['RESEARCHFORGE_OVERNIGHT_DIR'] = '{art}'
sys.argv = ['researchforge', 'kaggle', 'monitor', '{slug}', '--poll-hours', '6.0']
"""


def _copy(root: Path, version: str) -> Path:
    (root / "researchforge").mkdir(parents=True)
    (root / "researchforge" / "__init__.py").write_text(f'__version__ = "{version}"\n')
    return root


def _setup(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, slug: str, *, installed: bool) -> Path:
    launchers = tmp_path / "launchers"
    launchers.mkdir(exist_ok=True)
    art = tmp_path / slug / f".overnight_{slug}"
    art.mkdir(parents=True)
    (art / "competition_metadata.json").write_text(json.dumps({"deadline": "2099-01-01"}))
    site = (
        _copy(tmp_path / "site", "0.4.60")
        if not (tmp_path / "site").exists()
        else tmp_path / "site"
    )
    checkout = (
        _copy(tmp_path / "checkout", "0.4.28")
        if not (tmp_path / "checkout").exists()
        else tmp_path / "checkout"
    )
    (launchers / f"monitor_{slug}.py").write_text(
        OLD.format(site=site, checkout=checkout, art=art, slug=slug)
    )
    monkeypatch.setattr(monitors, "LAUNCHERS", launchers)
    monkeypatch.setattr(monitors, "_pid", lambda s: 123 if installed else None)
    monkeypatch.setattr(monitors, "_installed", lambda s: installed)
    return art


def test_an_old_launcher_runs_the_checkout_and_is_reinstalled(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _setup(tmp_path, monkeypatch, "name-that-llm", installed=True)
    [m] = [monitors.inspect(p, "0.4.60") for p in sorted(monitors.LAUNCHERS.glob("*.py"))]
    assert m.runs == "0.4.28" and m.from_checkout.endswith("checkout")
    assert m.action == "reinstall" and "loads 0.4.28" in m.why and m.poll_hours == "6.0"


def test_one_not_installed_is_left_alone_and_a_gone_project_removed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    art = _setup(tmp_path, monkeypatch, "titanic", installed=False)
    m = monitors.inspect(monitors.LAUNCHERS / "monitor_titanic.py", "0.4.60")
    assert m.action == "ok" and "not installed" in m.why
    import shutil

    shutil.rmtree(art)
    m = monitors.inspect(monitors.LAUNCHERS / "monitor_titanic.py", "0.4.60")
    assert m.action == "remove"


def test_an_ended_competition_with_its_scores_in_retires(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from researchforge.kaggle import control

    art = _setup(tmp_path, monkeypatch, "enveda", installed=True)
    monkeypatch.setattr(
        control, "watcher_done", lambda a: "the competition ended and its close report is written"
    )
    monkeypatch.setattr(
        control, "competition_ended", lambda a: __import__("datetime").datetime(2026, 12, 14)
    )
    m = monitors.inspect(monitors.LAUNCHERS / "monitor_enveda.py", "0.4.60")
    assert m.action == "retire" and m.ended == "2026-12-14"
    retired: list[str] = []
    monkeypatch.setattr(control, "retire_watcher", lambda a, s, why: retired.append(s) or "removed")
    assert monitors.repair([m]) == ["enveda: removed"] and retired == ["enveda"]
    assert art.exists()
    # Once retired, the check says so instead of proposing it again.
    (art / control.RETIRED_FILE).write_text('{"at": "2026-12-30T03:00:00", "reason": "ended"}')
    monkeypatch.setattr(monitors, "_installed", lambda s: False)
    again = monitors.inspect(monitors.LAUNCHERS / "monitor_enveda.py", "0.4.60")
    assert again.action == "ok" and again.why.startswith("retired 2026-12-30")
