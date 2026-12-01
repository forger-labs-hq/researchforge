# ResearchForge plugin for Claude Code

Run ML experiments overnight and keep only what beats your baseline. This plugin adds the ResearchForge skills to Claude Code: `/researchforge:overnight` improves a Kaggle score round after round, and `/researchforge:researchforge-start` then `/researchforge:researchforge-autorun` improve your own repository against a frozen baseline. Nothing is submitted to Kaggle, shipped as a branch or opened as a pull request without your explicit yes.

## Requirements

The skills drive the open-source `researchforge` command-line tool, so install it first (Python 3.12+ and git):

```bash
pip install researchforge
```

Then, in Claude Code, install the plugin from this repository's marketplace:

```text
/plugin install researchforge --marketplace forger-labs-hq/researchforge
```

On Claude Code older than 2.1.275, add the marketplace first: `/plugin marketplace add forger-labs-hq/researchforge`, then `/plugin install researchforge@researchforge`.

Use either this plugin or `researchforge claude install --user`, not both, or every skill appears twice.

## Skills

| Skill | What it does |
|---|---|
| `overnight` | Set up and run the Kaggle loop for a competition URL |
| `researchforge-start` | Start or resume a project: improve a repository or explore a research idea |
| `researchforge-autorun` | Run the repository loop round after round in this chat |
| `researchforge-baseline` | Draft the experiment contract and measure the frozen baseline |
| `researchforge-plan`, `researchforge-run` | Plan experiment variants, then run an approved plan |
| `researchforge-results`, `researchforge-validate`, `researchforge-ship` | Summarise results, re-run finalists, rebuild a winner as a clean branch |
| `researchforge-papers`, `researchforge-landscape`, `researchforge-hypotheses`, `researchforge-paper` | arXiv search, research directions, testable hypotheses, a cited research package |
| `researchforge-doctor` | Check that git, Python and optional Docker are ready |

## What this plugin can change on your machine

Installing the plugin adds only these skill instructions. It installs no other plugin, marketplace, skills pack, hook or service. When you use it, the skills can change these things, and the ones marked *only on your yes* happen only after Claude has said what they change and you've agreed:

- **The `researchforge` Python package.** You install it yourself with `pip install researchforge`. The skills ask you to, and never run it for you without your yes.
- **Project folders.** `.researchforge/` in a repository you work on, or `.overnight_<competition>/` in the folder you start a Kaggle project in. Repository experiments run in separate git worktrees and don't modify your checkout. A winning change becomes a local branch only when you run `researchforge ship branch`.
- **A local dashboard** on `http://localhost:7842`, started by setup or `researchforge dashboard` and stopped with `researchforge kaggle dashboard --stop`.
- **A background service, only on your yes.** `/researchforge:overnight` asks before it runs `researchforge kaggle scheduler-install`, and the autorun skill asks before `researchforge auto-run service`. Each installs a launchd agent (macOS), a systemd user timer (Linux) or a Task Scheduler task (Windows) that keeps running until you remove it with `--uninstall`.
- **Google's Colab CLI, only on your yes.** If you pick Colab and the CLI is missing, the skill asks before installing `google-colab-cli` for your user with `uv tool install` or `pip install --user`.
- **Skill or rule files outside the plugin, only on your yes.** The plugin already provides the skills, so the doctor skill never runs `researchforge claude install` from the plugin. Outside the plugin, that command writes `.claude/skills/` (or `~/.claude/skills/` with `--user`), and the skill asks first.

## What runs, and what leaves your machine

The plugin itself contains only skill instructions: no hooks, no MCP servers and no code that runs on install. Everything happens through the `researchforge` CLI on your machine, which you can read at <https://github.com/forger-labs-hq/researchforge>.

- **Local files.** Project state lives in `.researchforge/` (repositories) or `.overnight_<competition>/` (Kaggle) in the folder you work in. Repository experiments run in separate git worktrees; your checkout is not modified.
- **Dashboard.** `researchforge dashboard` serves a page on `http://localhost:7842` only. It is not exposed to the network.
- **Services contacted only when you use or configure them:**
  - Kaggle (`kaggle.com`) with your own Kaggle token: competition data, public notebooks, notebook runs and, after your approval, submissions.
  - arXiv (`export.arxiv.org`): paper search.
  - The AI you choose to drive the loop: Claude Code or Cursor on your own plan, or an API key for Anthropic, OpenAI or Google Gemini, or a local Ollama model.
  - Compute you choose: Google Colab, your own SSH server, RunPod, Lambda or vast.ai, with your own credentials.
  - Notifications you set up: an ntfy topic (`ntfy.sh` or your own server) or a Telegram bot.
  - GitHub, only when you run `researchforge ship pr` to open a draft pull request.
- **No telemetry.** ResearchForge sends no usage data, analytics or crash reports anywhere.
- **Keys** are stored in a file only your user can read (set on the dashboard's Keys & accounts page) and are never printed back.

## Links

- Documentation: <https://www.researchforgehq.com/docs>
- Source and issues: <https://github.com/forger-labs-hq/researchforge>
- Privacy policy: <https://www.researchforgehq.com/privacy>
- License: Apache 2.0
