#!/usr/bin/env python3
"""Copy the packaged skills into the Claude Code plugin folder.

The skills live in the Python package (src/researchforge/claude/skills/), so
`pip install researchforge` carries them for `researchforge claude install`.
The Claude plugin directory accepts only Markdown, text, JSON, YAML and images
in a plugin folder, so the plugin is a separate folder, plugins/researchforge/,
holding a copy of each SKILL.md. Run this after editing a skill:

    python scripts/sync_plugin.py           # copy package skills -> plugin
    python scripts/sync_plugin.py --check   # exit 1 if the plugin is out of date

tests/unit/test_claude_plugin.py fails while the two differ.
"""

from __future__ import annotations

import shutil
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
PACKAGE_SKILLS = REPO_ROOT / "src" / "researchforge" / "claude" / "skills"
PLUGIN_SKILLS = REPO_ROOT / "plugins" / "researchforge" / "skills"


def packaged() -> dict[str, bytes]:
    return {p.parent.name: p.read_bytes() for p in sorted(PACKAGE_SKILLS.glob("*/SKILL.md"))}


def in_plugin() -> dict[str, bytes]:
    return {p.parent.name: p.read_bytes() for p in sorted(PLUGIN_SKILLS.glob("*/SKILL.md"))}


def differences() -> list[str]:
    want, have = packaged(), in_plugin()
    out = [f"missing in plugin: {n}" for n in sorted(want.keys() - have.keys())]
    out += [f"only in plugin: {n}" for n in sorted(have.keys() - want.keys())]
    out += [f"differs: {n}" for n in sorted(want.keys() & have.keys()) if want[n] != have[n]]
    if PLUGIN_SKILLS.is_dir():
        extra = [p for p in PLUGIN_SKILLS.rglob("*") if p.is_file() and p.name != "SKILL.md"]
        out += [f"extra file: {p.relative_to(REPO_ROOT)}" for p in sorted(extra)]
    return out


def sync() -> None:
    want = packaged()
    if PLUGIN_SKILLS.is_dir():
        for child in PLUGIN_SKILLS.iterdir():
            if child.name not in want:
                shutil.rmtree(child) if child.is_dir() else child.unlink()
    for name, data in want.items():
        folder = PLUGIN_SKILLS / name
        if folder.is_dir():
            for f in folder.iterdir():
                if f.name != "SKILL.md":
                    shutil.rmtree(f) if f.is_dir() else f.unlink()
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "SKILL.md").write_bytes(data)


def main(argv: list[str]) -> int:
    if "--check" in argv:
        diffs = differences()
        for line in diffs:
            print(line)
        print("plugin skills are up to date" if not diffs else "run: python scripts/sync_plugin.py")
        return 1 if diffs else 0
    sync()
    print(f"copied {len(packaged())} skills to {PLUGIN_SKILLS.relative_to(REPO_ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
