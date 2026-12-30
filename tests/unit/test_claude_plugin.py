"""The Claude Code plugin and its marketplace carry the packaged skills, in sync."""

import json
import struct
from pathlib import Path

from researchforge.claude.installer import list_packaged_skills

REPO_ROOT = Path(__file__).resolve().parents[2]
MARKETPLACE = REPO_ROOT / ".claude-plugin" / "marketplace.json"
PLUGIN_DIR = REPO_ROOT / "plugins" / "researchforge"

# What the Claude plugin directory accepts in a plugin folder from an unverified
# organization: Markdown, text, JSON, YAML and images (plus LICENSE).
ALLOWED_SUFFIXES = {
    ".md",
    ".txt",
    ".json",
    ".yaml",
    ".yml",
    ".png",
    ".jpg",
    ".jpeg",
    ".gif",
    ".webp",
}


def _marketplace() -> dict[str, object]:
    data: dict[str, object] = json.loads(MARKETPLACE.read_text())
    return data


def _plugin_root() -> Path:
    plugins = _marketplace()["plugins"]
    assert isinstance(plugins, list) and len(plugins) == 1
    source = plugins[0]["source"]
    assert source.startswith("./") and ".." not in source, source
    return REPO_ROOT / str(source)


class TestClaudePlugin:
    def test_marketplace_names_one_plugin_called_researchforge(self) -> None:
        data = _marketplace()
        assert data["name"] == "researchforge"
        assert isinstance(data["owner"], dict) and data["owner"]["name"]
        plugins = data["plugins"]
        assert isinstance(plugins, list)
        assert [p["name"] for p in plugins] == ["researchforge"]

    def test_plugin_source_is_the_plugin_folder(self) -> None:
        assert _plugin_root().resolve() == PLUGIN_DIR.resolve()

    def test_the_plugin_carries_every_packaged_skill(self) -> None:
        """The same skills by name; their text may run behind the package's until the
        plugin is published (scripts/sync_plugin.py --publish)."""
        on_disk = {p.parent.name for p in (PLUGIN_DIR / "skills").glob("*/SKILL.md")}
        assert on_disk == set(list_packaged_skills()), (
            "run: python scripts/sync_plugin.py --publish"
        )

    def test_the_plugin_folder_is_what_was_published(self) -> None:
        """A change to the plugin's skills moves its version, through --publish only."""
        import importlib.util

        spec = importlib.util.spec_from_file_location(
            "sync_plugin", REPO_ROOT / "scripts" / "sync_plugin.py"
        )
        assert spec and spec.loader
        sync = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(sync)
        record = json.loads((REPO_ROOT / "scripts" / "plugin_published.json").read_text())
        manifest = json.loads((PLUGIN_DIR / ".claude-plugin" / "plugin.json").read_text())
        assert record["skills_sha256"] == sync.skills_digest(sync.in_plugin()), (
            "the plugin's skills changed without a publish: python scripts/sync_plugin.py --publish"
        )
        assert record["version"] == manifest["version"]

    def test_plugin_folder_holds_only_files_the_directory_accepts(self) -> None:
        bad = [
            str(p.relative_to(PLUGIN_DIR))
            for p in PLUGIN_DIR.rglob("*")
            if p.is_file() and p.name != "LICENSE" and p.suffix.lower() not in ALLOWED_SUFFIXES
        ]
        assert not bad, bad
        assert (PLUGIN_DIR / "README.md").is_file()
        assert (PLUGIN_DIR / "LICENSE").is_file()

    def test_manifest_has_only_fields_the_directory_recognises(self) -> None:
        # The directory's scan warned "Unrecognized field in plugin.json" for displayName,
        # documentationUrl, supportUrl and termsOfServiceUrl (2 Dec 2026). The manifest
        # schema's fields, plus privacyPolicyUrl, the listing field the directory reads.
        known = {
            "$schema", "name", "version", "description", "author", "homepage", "repository",
            "license", "keywords", "commands", "agents", "skills", "hooks", "mcpServers",
            "lspServers", "outputStyles", "settings", "userConfig", "dependencies", "channels",
            "monitors", "themes", "privacyPolicyUrl",
        }  # fmt: skip
        manifest = json.loads((PLUGIN_DIR / ".claude-plugin" / "plugin.json").read_text())
        assert set(manifest) - known == set()

    def test_manifest_names_the_plugin(self) -> None:
        manifest = json.loads((PLUGIN_DIR / ".claude-plugin" / "plugin.json").read_text())
        assert manifest["name"] == "researchforge"

    def test_icon_is_a_square_png_the_directory_accepts(self) -> None:
        icon = PLUGIN_DIR / ".claude-plugin" / "icon.png"
        raw = icon.read_bytes()
        assert raw[:8] == b"\x89PNG\r\n\x1a\n"
        width, height = struct.unpack(">II", raw[16:24])
        assert width == height and 512 <= width <= 2048
        assert len(raw) < 2 * 1024 * 1024
