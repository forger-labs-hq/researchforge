"""Pages show the logo bundled with the package, never a stale copy in the home folder."""

from __future__ import annotations

import struct
from pathlib import Path

from researchforge.static import logo_path


def test_the_package_ships_a_small_png_logo() -> None:
    path = logo_path()
    assert path is not None
    raw = path.read_bytes()
    assert raw[:8] == b"\x89PNG\r\n\x1a\n"
    width, height = struct.unpack(">II", raw[16:24])
    assert width == height == 128
    assert len(raw) < 100_000


def test_a_copy_in_the_home_folder_is_ignored(tmp_path: Path, monkeypatch) -> None:  # type: ignore[no-untyped-def]
    # One machine kept showing the old logo, with other companies' marks, from
    # ~/.researchforge/logo.png a week after the clean one shipped.
    home = tmp_path / "home"
    (home / ".researchforge").mkdir(parents=True)
    (home / ".researchforge" / "logo.png").write_bytes(b"old logo")
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: home))
    from researchforge.reporting.dashboard import _logo_html_inline
    from researchforge.server.hub import _logo_path

    assert _logo_path() == logo_path()
    assert "data:image/png;base64," in _logo_html_inline()
