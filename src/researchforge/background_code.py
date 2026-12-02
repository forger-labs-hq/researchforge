"""Which copy of ResearchForge a background job runs, and noticing a newer one.

A launcher used to pin the folder ResearchForge was imported from when the job was set
up, ahead of the interpreter's site-packages. When that folder was a source checkout,
or a user-site install, `pip install -U researchforge` updated a copy the job never
loaded: on 2 Dec 2026 six monitors on the author's Mac were still running 0.4.10 a day
after 0.4.11 shipped the fixes they needed. Launchers now put the newest copy they can
see first, and a running Kaggle monitor restarts itself when a newer copy appears.
"""

from __future__ import annotations

import re
import sysconfig
from pathlib import Path

LAUNCHED_ENV = "RESEARCHFORGE_LAUNCHED"
"""Set by a generated launcher, so a monitor knows a restart picks its copy afresh."""

RESTARTED_ENV = "RESEARCHFORGE_RESTARTED_FOR"
"""The version a monitor last restarted for, so a copy it can't load can't loop it."""

_VERSION = re.compile(r"""__version__\s*=\s*["']([^"']+)""")


def version_key(version: str) -> tuple[int, ...]:
    """Comparable form of a version string: "0.4.12" -> (0, 4, 12)."""
    return tuple(int(x) for x in re.findall(r"\d+", version))


def version_at(root: str | Path) -> str | None:
    """The ResearchForge version in ``root`` (a sys.path entry), without importing it."""
    try:
        text = (Path(root) / "researchforge" / "__init__.py").read_text(encoding="utf-8")
    except OSError:
        return None
    m = _VERSION.search(text)
    return m.group(1) if m else None


def candidate_roots() -> list[str]:
    """Where a launcher may find ResearchForge: the copy running now, then site-packages."""
    import researchforge

    here = str(Path(researchforge.__file__).resolve().parent.parent)
    return list(dict.fromkeys([here, sysconfig.get_paths()["purelib"]]))


def newer_copy() -> tuple[str, str] | None:
    """(version, root) of the newest copy that is newer than the one running, if any."""
    import researchforge

    running = version_key(researchforge.__version__)
    best: tuple[str, str] | None = None
    for root in candidate_roots():
        found = version_at(root)
        if not found or version_key(found) <= running:
            continue
        if best is None or version_key(found) > version_key(best[0]):
            best = (found, root)
    return best


# Launcher code: stdlib only, since it runs before ResearchForge can be imported. It must
# pick the same copy `newer_copy` would: the highest version, the first root on a tie.
_PICK = """\
import re as _re
_roots = __ROOTS__
def _rf_version(root):
    try:
        with open(os.path.join(root, 'researchforge', '__init__.py'), encoding='utf-8') as _f:
            _m = _re.search(r'''__version__\\s*=\\s*["']([^"']+)''', _f.read())
    except OSError:
        return ()
    return tuple(int(_x) for _x in _re.findall(r'\\d+', _m.group(1))) if _m else ()
_best = max(_roots, key=lambda _r: (_rf_version(_r), -_roots.index(_r)))
for _r in reversed(_roots):
    sys.path.insert(0, _r)
sys.path.insert(0, _best)
os.environ[__LAUNCHED__] = '1'
"""


def launcher_path_lines(roots: list[str] | None = None) -> str:
    """Launcher lines (after ``import sys, os``) that put the newest copy first."""
    picked = list(dict.fromkeys(roots if roots is not None else candidate_roots()))
    return _PICK.replace("__ROOTS__", repr(picked)).replace("__LAUNCHED__", repr(LAUNCHED_ENV))
