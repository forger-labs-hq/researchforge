# Claude Code assets

The ResearchForge Claude skills live **inside the Python package**, at
[`src/researchforge/claude/skills/`](../src/researchforge/claude/skills/),
so that `pip install researchforge` carries them and
`researchforge init --claude` (or `researchforge claude install`) can copy
them into a project's `.claude/skills/`.

The Claude Code plugin is a separate folder,
[`plugins/researchforge/`](../plugins/researchforge/), holding a copy of each
`SKILL.md`, its manifest
([`.claude-plugin/plugin.json`](../plugins/researchforge/.claude-plugin/plugin.json)),
README and license. The Claude plugin directory accepts only Markdown, text,
JSON, YAML and images in a plugin folder, so the plugin can't be the Python
package itself. After editing a skill, run `python scripts/sync_plugin.py`;
`tests/unit/test_claude_plugin.py` fails while the copies differ.

This repository is the plugin's marketplace
([`.claude-plugin/marketplace.json`](../.claude-plugin/marketplace.json)):

```text
/plugin install researchforge --marketplace forger-labs-hq/researchforge
```

On older Claude Code: `/plugin marketplace add forger-labs-hq/researchforge`,
then `/plugin install researchforge@researchforge`.

Plugin skills are namespaced (`/researchforge:overnight`). They drive the CLI,
so `pip install researchforge` is still needed. Use either the plugin or
`researchforge claude install`, not both, or every skill appears twice.

This directory exists only as a pointer for people who expect the spec's
`claude-plugin/` layout. What the skills may and may not do is enforced by the
engine, not by the skills; see
[Security & Isolation](../README.md#security--isolation--what-runs-where).

No hooks ship: skills are deliberately not a security boundary. Enforcement
lives in the Python engine.
