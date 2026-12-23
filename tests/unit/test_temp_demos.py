"""K-1: the dashboard finds a `researchforge demo` left in a temporary folder."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from researchforge.config import registry
from researchforge.config.registry import DEMO_MARKER, find_temporary_demos
from researchforge.kaggle import workspace


def _project(folder: Path, *, demo: bool = True) -> Path:
    (folder / ".researchforge").mkdir(parents=True)
    (folder / ".researchforge" / "researchforge.db").touch()
    if demo:
        (folder / ".researchforge" / DEMO_MARKER).write_text(json.dumps({"version": "x"}))
    return folder.resolve()


@pytest.fixture
def temp(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    base = tmp_path / "T"
    base.mkdir()
    monkeypatch.setattr(registry, "temporary_bases", lambda: [base.resolve()])
    monkeypatch.setattr(registry, "find_temporary_demos", find_temporary_demos)
    return base


def test_demos_one_and_two_folders_down_are_found_and_nothing_else(temp: Path) -> None:
    one = _project(temp / "researchforge-demo")  # researchforge demo $TMPDIR/researchforge-demo
    two = _project(temp / "tmp.ab12" / "researchforge-demo")  # cd $(mktemp -d) && … demo
    _project(temp / "a" / "b" / "too-deep")
    _project(temp / "not-a-demo", demo=False)  # a test project, a scratch init: never listed
    _project(temp / "pytest-of-me" / "demo")  # a test suite's own demo runs
    _project(temp / ".hidden" / "demo")
    assert find_temporary_demos() == sorted([one, two])


def test_a_missing_or_unreadable_temp_folder_finds_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(registry, "temporary_bases", lambda: [tmp_path / "gone"])
    assert find_temporary_demos() == []


def test_discovery_lists_the_demo_from_any_folder_unless_hidden(temp: Path, tmp_path: Path) -> None:
    demo = _project(temp / "tmp.x" / "researchforge-demo")
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()

    locs, report = workspace.discover_locations(elsewhere)
    [loc] = locs
    assert loc.root == demo and loc.repo_dir == demo / ".researchforge"
    assert loc.found_by == {"temp-demo"}
    assert report["temp_demos"] == [str(demo)]

    workspace.atomic_write_json(workspace.dashboard_config_path(), {"hidden_roots": [str(demo)]})
    locs, report = workspace.discover_locations(elsewhere)
    assert locs == [] and report["temp_demos"] == []
    assert report["hidden_roots"] == [str(demo)]


def test_the_temp_folders_are_scanned_at_most_once_a_minute(
    temp: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[int] = []

    def counting(depth: int = 2) -> list[Path]:
        calls.append(depth)
        return find_temporary_demos(depth)

    monkeypatch.setattr(registry, "find_temporary_demos", counting)
    demo = _project(temp / "researchforge-demo")
    assert workspace.temporary_demos() == [demo]
    assert workspace.temporary_demos() == [demo]
    assert len(calls) == 1
    # A demo deleted in between drops out at once, without waiting for the rescan.
    (demo / ".researchforge" / DEMO_MARKER).unlink()
    (demo / ".researchforge" / "researchforge.db").unlink()
    (demo / ".researchforge").rmdir()
    assert workspace.temporary_demos() == []
    assert len(calls) == 1
