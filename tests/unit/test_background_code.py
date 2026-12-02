"""Background jobs run the newest ResearchForge they can see, and move to a newer one.

On 2 Dec 2026 six Kaggle monitors on the author's Mac still ran 0.4.10 a day after
0.4.11 shipped: their launchers pinned a source checkout ahead of site-packages, so
`pip install -U researchforge` changed code they never loaded. These tests run the real
launcher lines in a fresh interpreter against two copies of a stand-in package, and the
real monitor restart check against a newer copy on disk.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

from researchforge import background_code as bg


def _copy(tmp_path: Path, name: str, version: str) -> str:
    root = tmp_path / name
    (root / "researchforge").mkdir(parents=True)
    (root / "researchforge" / "__init__.py").write_text(
        f'"""stand-in"""\n\n__version__ = "{version}"\nWHERE = {name!r}\n'
    )
    return str(root)


def _launch(lines: str, tmp_path: Path) -> list[str]:
    script = tmp_path / "launcher.py"
    script.write_text(
        "import sys, os\n"
        + lines
        + "import researchforge\n"
        + "print(researchforge.WHERE, researchforge.__version__,"
        + f" os.environ[{bg.LAUNCHED_ENV!r}])\n"
    )
    env = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", bg.LAUNCHED_ENV)}
    out = subprocess.run(
        [sys.executable, "-I", str(script)], capture_output=True, text=True, env=env, check=True
    )
    return out.stdout.split()


def test_the_launcher_runs_the_newer_copy_not_the_pinned_one(tmp_path: Path) -> None:
    checkout = _copy(tmp_path, "checkout", "0.4.10")
    site = _copy(tmp_path, "site", "0.4.13")
    assert _launch(bg.launcher_path_lines([checkout, site]), tmp_path) == ["site", "0.4.13", "1"]


def test_on_a_tie_or_a_missing_copy_the_pinned_one_still_wins(tmp_path: Path) -> None:
    checkout = _copy(tmp_path, "checkout", "0.4.12")
    site = _copy(tmp_path, "site", "0.4.12")
    assert _launch(bg.launcher_path_lines([checkout, site]), tmp_path)[:2] == [
        "checkout",
        "0.4.12",
    ]
    gone = str(tmp_path / "uninstalled")
    assert _launch(bg.launcher_path_lines([checkout, gone]), tmp_path)[0] == "checkout"


def test_the_launcher_and_the_monitor_order_versions_alike(tmp_path: Path) -> None:
    older = _copy(tmp_path, "older", "0.4.9")
    newer = _copy(tmp_path, "newer", "0.4.10")  # 10 > 9 as numbers, not as text
    assert _launch(bg.launcher_path_lines([older, newer]), tmp_path)[0] == "newer"
    assert bg.version_key("0.4.10") > bg.version_key("0.4.9")
    assert bg.version_at(newer) == "0.4.10"


class _Restarted(Exception):
    pass


@pytest.fixture
def newer_on_disk(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> list[list[str]]:
    import researchforge

    root = _copy(tmp_path, "site", "999.0.0")
    monkeypatch.setattr(
        bg, "candidate_roots", lambda: [str(Path(researchforge.__file__).parents[1]), root]
    )
    execs: list[list[str]] = []

    def execv(path: str, args: list[str]) -> None:
        execs.append(args)
        raise _Restarted

    monkeypatch.setattr(os, "execv", execv)
    monkeypatch.delenv(bg.RESTARTED_ENV, raising=False)
    from researchforge.kaggle import cli

    monkeypatch.setattr(cli, "_NEWER_COPY_REPORTED", set())
    return execs


def test_a_launched_monitor_restarts_once_for_a_newer_copy(
    newer_on_disk: list[list[str]],
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    from researchforge.kaggle.cli import _code_stamp, _reload_if_updated

    monkeypatch.setenv(bg.LAUNCHED_ENV, "1")
    with pytest.raises(_Restarted):
        _reload_if_updated(_code_stamp())
    assert len(newer_on_disk) == 1
    assert "Restarting on 999.0.0" in capsys.readouterr().out
    assert os.environ[bg.RESTARTED_ENV] == "999.0.0"
    _reload_if_updated(_code_stamp())  # the restart didn't take: no second try, no loop
    assert len(newer_on_disk) == 1


def test_a_monitor_started_by_hand_says_so_once_instead(
    newer_on_disk: list[list[str]],
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    from researchforge.kaggle.cli import _code_stamp, _reload_if_updated

    monkeypatch.delenv(bg.LAUNCHED_ENV, raising=False)
    _reload_if_updated(_code_stamp())
    _reload_if_updated(_code_stamp())
    assert newer_on_disk == []
    assert capsys.readouterr().out.count("ResearchForge 999.0.0 is installed at") == 1
