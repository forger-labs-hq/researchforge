#!/usr/bin/env python3
"""Copy the packaged skills into the Claude Code plugin folder.

The skills live in the Python package (src/researchforge/claude/skills/), so
`pip install researchforge` carries them for `researchforge claude install`.
The Claude plugin directory accepts only Markdown, text, JSON, YAML and images
in a plugin folder, so the plugin is a separate folder, plugins/researchforge/,
holding a copy of each SKILL.md.

The plugin is published on its own schedule (0.4.62): the Claude plugin directory
reviews every new plugin version, and bumping it with every package release (every
few hours) kept restarting that review. The package's skills move with each release;
the plugin's copy moves only when someone publishes it:

    python scripts/sync_plugin.py             # report how the plugin differs (changes nothing)
    python scripts/sync_plugin.py --check     # the same, exit 1 if it differs
    python scripts/sync_plugin.py --publish   # copy the skills, bump the plugin's version,
                                              # and record what was published

tests/unit/test_claude_plugin.py checks the plugin folder against that record, so a
hand edit to the plugin without --publish fails, and the package may run ahead.
"""

from __future__ import annotations

import hashlib
import json
import shutil
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
PACKAGE_SKILLS = REPO_ROOT / "src" / "researchforge" / "claude" / "skills"
PLUGIN_SKILLS = REPO_ROOT / "plugins" / "researchforge" / "skills"
MANIFEST = REPO_ROOT / "plugins" / "researchforge" / ".claude-plugin" / "plugin.json"
# What was last published, kept outside the plugin folder (the directory accepts only
# a few file types there).
RECORD = REPO_ROOT / "scripts" / "plugin_published.json"


def skills_digest(skills: dict[str, bytes]) -> str:
    h = hashlib.sha256()
    for name in sorted(skills):
        h.update(name.encode() + b"\0" + skills[name] + b"\0")
    return h.hexdigest()


def _bump(version: str) -> str:
    parts = [int(x) for x in version.split(".")]
    parts[-1] += 1
    return ".".join(str(x) for x in parts)


def publish() -> str:
    """Copy the skills into the plugin, bump its version, record both. Returns the version."""
    before = in_plugin()
    sync()
    after = in_plugin()
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    if after != before:
        manifest["version"] = _bump(str(manifest["version"]))
        MANIFEST.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    RECORD.write_text(
        json.dumps(
            {"version": manifest["version"], "skills_sha256": skills_digest(after)}, indent=2
        )
        + "\n",
        encoding="utf-8",
    )
    return str(manifest["version"])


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
    if "--publish" in argv:
        version = publish()
        print(
            f"plugin {version}: {len(packaged())} skills in {PLUGIN_SKILLS.relative_to(REPO_ROOT)}"
        )
        return 0
    diffs = differences()
    for line in diffs:
        print(line)
    print(
        "plugin skills match the package"
        if not diffs
        else "the plugin runs behind the package; publish it with --publish when it should move"
    )
    return 1 if diffs and "--check" in argv else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
