<div align="center">

<img src="https://raw.githubusercontent.com/forger-labs-hq/researchforge/main/assets/logo.png" alt="ResearchForge" width="130">

<h1>ResearchForge</h1>

<p><strong>A refereed overnight experiment loop for Kaggle competitions and your repositories.</strong><br>
It proposes experiments, runs them on the compute you pick, and keeps only the ones that hold up. Nothing is submitted or shipped without your yes.</p>

<p>No Kaggle competition open? <code>pip install researchforge &amp;&amp; researchforge demo</code> runs the whole loop on a toy project in a minute: no GPU, no API key, no Kaggle account.</p>

</div>

<h2>Your first two minutes</h2>

<b>1. Install</b> (Python 3.12+ and git): <code>pip install researchforge</code>

<b>2. Pick where you'll drive it from, and run its one command</b> in a folder for the competition:

<table>
<tr><th width="33%">Claude Code</th><th width="33%">Cursor</th><th width="33%">Terminal</th></tr>
<tr>
<td><code>researchforge claude install --user</code><br>then <code>/overnight &lt;competition-url&gt;</code><br><sub>or as a plugin: <code>/plugin marketplace add forger-labs-hq/researchforge</code>, <code>/plugin install researchforge@researchforge</code>, then <code>/researchforge:overnight &lt;url&gt;</code></sub></td>
<td><code>researchforge cursor install --user</code><br>then <code>@overnight &lt;competition-url&gt;</code></td>
<td>an API key (<code>ANTHROPIC_API_KEY</code>, <code>GEMINI_API_KEY</code> or <code>OPENAI_API_KEY</code>) or a local model with <a href="https://ollama.com">Ollama</a><br>then <code>researchforge kaggle overnight &lt;competition-url&gt;</code></td>
</tr>
</table>

It reads the competition and your machine, asks where to run (your GPU, Kaggle's, Colab, …) and for how long, measures a baseline, and starts.

<b>3. Watch it on the dashboard</b>: <code>researchforge dashboard</code>, then open http://localhost:7842. Each round appears with its score beside your best, the leaderboard and the vault, kept or rejected with the reason. When a round beats your best, a <b>Submit?</b> question waits for your yes.

<p align="center"><img src="https://raw.githubusercontent.com/forger-labs-hq/researchforge/main/assets/screenshots/readme-hero.png" alt="The ResearchForge dashboard on the demo project: from a 0.75 baseline, one change kept at 0.90 and two rejected; the selected one scored higher but broke the 200 ms latency budget (p95 432 ms), and the reason is recorded" width="820"><br><sub>One change kept, two rejected: the bigram idea raised F1 to 0.82 but broke the 200 ms latency rule (p95 432 ms), so ResearchForge stopped it at screening. From <code>researchforge demo</code>, offline.</sub></p>

<b>Questions people ask first</b>

- **Do I need an API key?** No, with Claude Code or Cursor: your plan is the AI. The terminal path needs a key, or none with a local Ollama model.
- **Does it submit for me?** Never without your yes. Every submission waits for you to click **Approve & submit**, and unattended runs can't approve one.
- **Does it touch my data?** Competition data stays on the compute you pick. On Kaggle or Colab it stays there, and only scores and logs come back to your machine.

<b>What makes it refereed</b>: <b>noise bars</b> on every score · a <b>vault</b> of held-back rows (a <b>holdout</b> for repos) · a <b>leak audit</b> of your validation split · <b>whose work</b> each score is (public notebook, blend or your own) · a <b>shake-up warning</b> before the deadline · suggested <b>final picks</b> · <b>every failed idea recorded</b> with its reason.

<div align="center">

<p><a href="https://github.com/forger-labs-hq/researchforge/discussions/126">Ask about your audit result</a> · <a href="https://www.researchforgehq.com/guides/kaggle-tools">How it compares with other Kaggle tools</a> · <a href="https://www.researchforgehq.com/blog/kaggle-standings-december-2026">Our Kaggle standings, December 2026</a> · <a href="https://www.researchforgehq.com/benchmarks">MLE-bench results, where plain Claude Code still leads</a></p>

<p>⭐ If it saves you a night of babysitting experiments, <a href="https://github.com/forger-labs-hq/researchforge">a star</a> helps other people find it. Built by a solo founder; inspired by <a href="https://github.com/karpathy/autoresearch">karpathy/autoresearch</a>.</p>

<p>
  <a href="https://pypi.org/project/researchforge/"><img src="https://img.shields.io/pypi/v/researchforge?color=7C3AED&label=PyPI" alt="PyPI"></a>
  <a href="https://pypi.org/project/researchforge/"><img src="https://img.shields.io/pypi/pyversions/researchforge?color=7C3AED" alt="Python 3.12+"></a>
  <a href="https://github.com/forger-labs-hq/researchforge/blob/main/LICENSE"><img src="https://img.shields.io/badge/license-Apache%202.0-F59E0B" alt="Apache 2.0"></a>
  <a href="https://github.com/forger-labs-hq/researchforge/stargazers"><img src="https://img.shields.io/github/stars/forger-labs-hq/researchforge?style=flat&color=7C3AED" alt="GitHub stars"></a>
</p>

<h3><a href="#try-it-tonight">🚀 Try it tonight</a> &nbsp;·&nbsp; <a href="#demo">▶ Watch the 60-second demo</a></h3>

<p><a href="#every-way-to-run-it">Every way to run it</a> · <a href="#walkthroughs">Walkthroughs</a> · <a href="#what-you-get">Features</a> · <a href="#the-dashboard">Dashboard</a> · <a href="#real-results">Results</a> · <a href="#faq">FAQ</a> · <a href="https://www.researchforgehq.com/docs">Docs</a></p>

</div>

<a id="demo"></a>

https://github.com/user-attachments/assets/4ac96b88-c16d-4332-a660-534ccc3bdec1

# Try it tonight

<a id="quickstart"></a>

### See it work first: one minute, no GPU, no API key, no Kaggle account

```bash
pip install researchforge
researchforge demo
```

<img src="https://raw.githubusercontent.com/forger-labs-hq/researchforge/main/assets/demo/quickstart.gif" alt="A real terminal run of pip install researchforge &amp;&amp; researchforge demo: it keeps one change (F1 0.75 to 0.90) and rejects two, one for breaking the 200 ms latency budget and one for making F1 worse" width="780">

It copies a small sentiment classifier into `./researchforge-demo`, approves its contract (raise F1, keep p95 latency at or under 200 ms), freezes the baseline, and tests three changes, each in its own git worktree. This is the real funnel a project uses, and the numbers are the same on every machine:

```text
Baseline (frozen)  f1 0.75 · p95 latency 72 ms

  ✓ kept      Normalize case and punctuation: f1 0.90 (+0.15)
  ✗ rejected  Read negations with bigrams
              hard constraint violated at screening: p95_latency_ms (432.0 <= 200.0 is false)
  ✗ rejected  Stricter positive threshold
              screening primary metric 0.5714 is 23.8% worse than the screening baseline 0.75 (> 10.0% margin)
```

Demos in a system temporary directory are not added to the hub automatically. To list one, run `researchforge hub` from inside its project directory. The dashboard still shows such a demo, from whatever folder you open it in, for as long as the folder exists: the demo leaves a marker in its own `.researchforge/` folder and writes nothing outside it, and the dashboard looks for that marker up to two folder levels down in the temporary folders.

A better F1 that breaks the latency budget is thrown out, and a change that makes things worse never gets near your code. Then, in `researchforge-demo`: `researchforge dashboard --open` to see every run, `researchforge validate run-001` to confirm the winner, and `researchforge ship branch` for the winning change as a clean git branch. Needs Python 3.12+ and git.

### 1. Install (one minute)

```bash
pip install researchforge
researchforge claude install --user     # using Cursor? researchforge cursor install --user
```

<img src="https://raw.githubusercontent.com/forger-labs-hq/researchforge/main/assets/screenshots/step1-install.png" alt="Terminal: researchforge claude install --user installs /overnight and the /researchforge-* skills into ~/.claude/skills" width="640">

### 2. Start, in Claude Code (in Cursor, type `@` instead of `/`)

**First, open Claude Code or Cursor in the folder you want to work in.** For a repository, that's the repository itself. For a Kaggle competition, use a new or empty folder. ResearchForge keeps everything for the project in that folder (`.researchforge/` for a repository, `.overnight_<competition>/` for Kaggle), and every command below runs there.

| To improve… | Type |
|---|---|
| a Kaggle score | `/overnight https://www.kaggle.com/competitions/titanic` (or any competition you've joined). It keeps your score up to date with the best public notebooks, then improves on them. Setup offers auto-run too. |
| your repository | `/researchforge-start` in a chat opened in your repo, then `/researchforge-autorun`: Claude runs the loop in the chat, round after round, with no API key |
| either, with nothing open | Auto-run: `researchforge kaggle auto-run <name> --on` for a competition, `researchforge auto-run settings --on --driver claude` for a repository ([how it works](#run-it-with-nothing-open)) |

> 📊 **Watch it live at [http://localhost:7842](http://localhost:7842).** `/overnight` opens the dashboard for you; for a repository, run `researchforge dashboard`.

<img src="https://raw.githubusercontent.com/forger-labs-hq/researchforge/main/assets/screenshots/step2-new-competition.webp" alt="Dashboard: ＋ New competition, the same setup as /overnight as a form" width="820">

<sub>No editor? <b>＋ New competition</b> in the dashboard runs the same setup as <code>/overnight</code>, as a form.</sub>

### 3. Go to sleep

It asks a few questions, then runs round after round. Nothing is submitted or shipped until you say yes. When it needs a decision, the question reaches you two ways:

- **On your phone:** install the free [ntfy](https://ntfy.sh) app and subscribe to your topic. Set it with `researchforge notify setup --topic <a-name-nobody-can-guess>`, or in the dashboard under **Run configs → Notifications**, which also has a **Send test alert** button. Failures and questions arrive at once; other updates are capped at 3 an hour per machine and the rest come as one digest, so a busy night can't use up ntfy's daily limit (`RESEARCHFORGE_PUSHES_PER_HOUR` changes it; 0 turns the cap off).
- **In the dashboard:** the 🔔 at the top and the **Questions for you** list on Home show every open question, grouped by competition with how many submissions Kaggle still allows today. Answer right there: **Approve & submit** or **Don't submit**, add a comment the next round will follow, or dismiss it with ✕. An answer marked ⚙ also changes the setting it names (say, compute → Kaggle GPU) in Run configs when you pick it.

<img src="https://raw.githubusercontent.com/forger-labs-hq/researchforge/main/assets/screenshots/step3-questions.webp" alt="Dashboard: the 🔔 questions grouped by competition, with submissions left today and ⚙ answers that change Run configs" width="820">

No Claude Code or Cursor? [Use an API key or a local model from the terminal](#every-way-to-run-it).

## What happens overnight

| When | What happens |
|---|---|
| **Tonight** | You give it a competition URL or open your repo, and answer a few questions: where to run, for how long, where to send alerts. |
| **Every hour (Kaggle)** | It checks the competition's public notebooks, re-runs included, and ranks them by the score they claim. The ones ahead of your best are adopted or merged into rounds on your compute, so your score keeps pace with the best public work. |
| **Every round** | The AI proposes one change → it runs on your chosen GPU, or in an isolated copy of your repo → it's scored against the baseline → kept, or rejected with the reason. |
| **When it needs you** | Your phone gets *"Submit R7 to Kaggle?"* or *"plan-003 waits for your approval"*. Answer from the dashboard. |
| **Morning** | A briefing: what improved, what failed and why. One click to submit to Kaggle; one command to ship a branch. |

# Every way to run it

Pick **what** you want to improve and **where** you'll drive it from. Each cell is the command that starts it. Run it from the folder the project lives in: your repository, or a folder for the competition.

| | **Claude Code** | **Cursor** | **Terminal only** |
|---|---|---|---|
| **A Kaggle competition** | `/overnight <competition-url>` | `@overnight <competition-url>` | `researchforge kaggle overnight <competition-url>`<br>then `researchforge kaggle run <slug>` |
| **Your repository** | `/researchforge-start`, then `/researchforge-autorun` | `@researchforge-start`, then `@researchforge-autorun` | [ten commands, below](#improve-a-repository) |
| **A research idea** | `/researchforge-start` | `@researchforge-start` | [four commands, below](#explore-a-research-idea) |
| **One-time setup** | `researchforge claude install --user` | `researchforge cursor install --user` | an API key: `export ANTHROPIC_API_KEY=…` (or `GEMINI_API_KEY`, `OPENAI_API_KEY`), or a local model: `export RESEARCHFORGE_LLM=ollama/qwen3:14b` |
| **Who proposes experiments** | Claude, in your chat | Cursor's agent, in your chat | the API model, or your local model |
| **API key needed** | No, your Claude plan | No, your Cursor plan | Yes, or none with [Ollama](https://ollama.com) |
| **Must stay open** | the chat | the chat | the terminal |

The three columns are independent: install for Claude Code and Cursor and set a key, and use whichever fits the moment. To keep going with **nothing** open, turn on [auto-run](#run-it-with-nothing-open).

**Lost at any point?** `researchforge status` prints the exact next command for the project you're in.

## Setup in two minutes

1. `pip install researchforge` (Python 3.12+ and git). `researchforge doctor` checks your machine.
2. Set up one or more ways to drive it, from the last row of the table above. `researchforge all install --user` sets up Claude Code and Cursor together.
3. For Kaggle: join the competition on kaggle.com and add your [Kaggle API token](https://www.kaggle.com/settings) to `~/.kaggle/`, or paste it into the dashboard's **Keys & accounts** page.
4. Optional: phone alerts with [ntfy](https://ntfy.sh): `researchforge notify setup --topic <a-name-nobody-can-guess>`.
5. Optional: the live dashboard: `researchforge dashboard` (http://localhost:7842).

# Walkthroughs

## Keep up with the Kaggle leaderboard, then improve on it

**You need:** a Kaggle account that has joined the competition, and its API token.

### In Claude Code or Cursor
1. Type `/overnight https://www.kaggle.com/competitions/<name>` (`@overnight` in Cursor).
2. It reads the competition (metric, data size, deadline, top public notebooks) and your machine, then asks a few questions: where to run (local GPU, Kaggle GPU, Colab, your SSH server or a cloud GPU, each with what it found and a recommendation), how long, phone alerts, and whether to keep going on its own.
3. **It keeps your score current.** Every hour it checks the competition's public notebooks and ranks them by the score they claim. The ones ahead of your best become rounds first, adopted as they are or merged with your best, so you keep pace with the leaders' public work.
4. **Then it improves on that.** It runs its own rounds on top: propose an experiment → run it on the compute you chose → score it against your best → keep or reject. Your directions on **Steer**, arXiv papers and the loop's own results feed the ideas. Every improved round that Kaggle could take raises a **Submit?** question.
5. Keep the chat open, or say yes to auto-run in step 2 so rounds continue with the chat closed.

### In a terminal (with an API key or a local model)

```bash
researchforge kaggle overnight https://www.kaggle.com/competitions/<name> --gpu kaggle --time-hours 8
researchforge kaggle run <name>          # the loop
researchforge kaggle finish <name>       # the morning report
```

### In the morning

A briefing on your phone, and the dashboard shows every round. To send a round to Kaggle, click **Approve & submit** on its question. It checks Kaggle's daily limit first and never sends the same round twice.

No editor at all? Open the dashboard, click **＋ New competition**, paste the URL and answer the same questions as a form.

## Improve a repository

**You need:** a git repository with its work committed, and a command that measures what you care about: a benchmark, an eval script or a test that prints a number (accuracy, F1, latency, …).

### In Claude Code or Cursor, opened in your repository
1. Type `/researchforge-start` (`@researchforge-start` in Cursor), choose **Improve a repository**, and give one sentence naming the metric: *"Raise F1 without slowing inference."*
2. It scans the repo, searches arXiv for related work and proposes testable hypotheses.
3. It drafts the **contract**, `researchforge.yaml`: the metric, hard limits (like latency), which files experiments may change and which are protected. **You read it and approve it** by typing.
4. It measures the **baseline** once and freezes it. Every experiment is compared to this number.
   If a full run is slow (over 10 minutes), it also sets up a quick **screen** that measures the same metric on a subset, checked by `researchforge baseline screen` and used only with your yes: variants that fail it never pay for a full run.
5. Type `/researchforge-autorun`. Each round it plans experiments, you approve the first batch, and they run in separate git worktrees (your checkout is never touched), get measured, and feed the next round's hypotheses.

### In a terminal (with an API key or a local model), from your repository

```bash
researchforge project create --mode improve_repository --objective "Raise F1 without slowing inference"
researchforge repo scan .
researchforge research search            # related papers from arXiv
researchforge research synthesize        # research directions and testable hypotheses
researchforge report build
researchforge contract generate          # drafts researchforge.yaml: read it and edit it
researchforge contract approve           # you type the approval
researchforge baseline run               # measured once, then frozen
researchforge autorun --target 0.85 --max-hours 8
researchforge results show               # in the morning: ranking, trade-offs, rejections
```

### In the morning
- `researchforge results show` ranks what ran, with each rejection's reason.
- `researchforge validate <run-id>` re-runs the winner to confirm it.
- `researchforge ship branch` rebuilds it as a clean local branch.
- `researchforge ship pr` pushes it as a draft PR, only if you run it.

## Explore a research idea

### In Claude Code or Cursor

Type `/researchforge-start` and choose **Explore a research idea**. It searches arXiv, groups the papers into directions, proposes ranked, testable hypotheses and writes a cited report. `/researchforge-paper` adds BibTeX and an evidence matrix.

### In a terminal

```bash
researchforge project create --mode explore_research_idea --objective "<your question>"
researchforge research search
researchforge research synthesize
researchforge report build
```

Attach a repository later and the same project can run experiments on those hypotheses.

## Run it with nothing open

Auto-run starts rounds on its own from a background service (launchd on macOS, a systemd timer on Linux, Task Scheduler on Windows). It drives headless Claude Code, the Cursor agent or your API key, whichever you pick. Save that tool's token or key on the dashboard's **Keys & accounts** page.

```bash
# a Kaggle competition
researchforge kaggle auto-run <name> --on
researchforge kaggle scheduler-install <name>

# a repository
researchforge auto-run settings --on --driver claude     # or cursor, or byok (your API key)
researchforge auto-run service
```

It stays inside daily limits and a time limit per launch, and waits out the driver's usage limit instead of failing. Submissions still wait for **Approve & submit**. Repository plans wait for **Approve plan**, unless you type a standing approval with `researchforge auto-run approval standing`. The machine running it has to stay on.

`researchforge kaggle cost <name>` (or `researchforge auto-run cost` in a repository) lists what each launch cost, with the total for a run (`--since`, `--until`, `--run-id`). With Claude Code on a Claude plan that figure is a **Max-quota estimate**: what the launch would cost at API prices, counted against your plan's quota, not money charged. A launch cut off at its time limit is counted too, from Claude Code's own record of the session.

# How it works

```mermaid
flowchart LR
  A[Your repo or competition] --> B[Frozen baseline]
  B --> C{Loop}
  C -->|propose| D[AI writes one experiment]
  D -->|run in isolation| E[Measure vs baseline]
  E -->|keep / reject, with the reason| C
  F[New ideas: papers · public notebooks · your notes] --> C
  G[You: steer · approve · answer] --> C
  C --> H[Morning report · phone · dashboard]
```

Winners become the starting point for the next round, independent wins are merged, and every failure is kept with its reason so it isn't tried again.

# What you get

| | |
|---|---|
| **[Your choice of AI](https://www.researchforgehq.com/docs/drivers)** | Claude Code or Cursor on your plan (no API key), an Anthropic, Gemini or OpenAI key, or a local Ollama model. |
| **[Compute & GPUs](https://www.researchforgehq.com/docs/compute)** | This machine (CUDA, Apple MPS or CPU), Kaggle GPU with a daily cap on runs, a Kaggle CPU notebook (`--gpu kaggle_cpu`) for code that needs no GPU, which leaves the account's few GPU sessions free, Google Colab through its CLI (Free to Pro+, T4 to H100), your SSH server, or RunPod and Lambda. Setup checks each option and recommends one, with the reason. Competition data stays on the compute you pick. |
| **[You approve what matters](https://www.researchforgehq.com/docs/submissions)** | **Approve & submit** sends a Kaggle round only after your click, checks Kaggle's daily limit first and never sends a round twice. Repository plans wait for **Approve plan**, where you type `approve`. Shipping a winner is `researchforge ship`. |
| **Steer it like a chat** | "Stop tuning LightGBM, try a transformer": a direction for the next round, the next few, or every round, with the proposer's reply under it. **Up next** is one numbered queue: your directions first (newest on top), then ideas you pin, then the engine's own ranking; move any of them with ↑/↓ or drag. A **Next round** banner says what #1 is and when it starts. The next round must follow #1 or say why it can't. Rounds that followed you are marked 🧭 on Runs, DAG and Hypotheses; each one that wrote a submission file gets a Submit? offer (approve it any time: if Kaggle can't take it yet, it's queued and sent as soon as Kaggle can), even if it did not beat the best, and those offers sit at the top of 🔔. Pause, resume, add an idea or rebuild the idea pool from the same page. |
| **Failed submissions fix themselves** | When Kaggle fails a submission (a timeout on the hidden test set, out of memory, a wrong file), a 🔧 fix round goes to the top of Up next with Kaggle's reason and the run log. It must print `FIX_CHECK: passed <evidence>` before it is offered for submission, first in 🔔. Two tries, then it asks you. |
| **[Questions & notifications](https://www.researchforgehq.com/docs/notifications)** | 🔔 has three tabs: **Needs you** (what the loop waits on), **Submit?** (offers, nothing sent without your yes) and **Updates** (every alert from each live competition, newest first, including the ones the phone's hourly limit held back). Home shows one row per live competition: its best score, what it is doing now, its latest news and what comes next; ended competitions and idle projects are folded away below. When the loop needs you, it asks on your phone (ntfy), in the dashboard's 🔔 and on Home. Questions are grouped by competition, and submission offers show how many submissions are left today. Each submission question also says how much of the test set the public leaderboard scores, quoted from the competition's own pages, or "unknown" when no page states it; it is never guessed. An answer that names a settings change (⚙) applies it to Run configs when you pick it, never on its own. Only the ideas a question names wait. Every answer takes a comment that the next proposal follows. A morning briefing sums up the night, until the competition ends. |
| **Runs with nothing open** | Auto-run for competitions and repositories: launches run back to back (the next within 10 minutes), up to 20 rounds a day by default, with a time limit per launch and a wait for the driver's usage limit to reset. Questions waiting for you never stop it. |
| **Background checks** | Public notebooks every hour (ranked by the score their author claims), new arXiv papers, your submissions being scored, stuck rounds, and your own shell checks. |
| **Keeps your Kaggle score current** | Public notebooks that claim a better score than yours are tried first: adopted or merged as measured rounds on your compute, then offered to you as submissions. Auto-run builds on them with your directions, arXiv papers and its own results. Nothing from a notebook runs on your machine, and nothing is submitted without **Approve & submit**. |
| **Knows the metric** | Reads the leaderboard to tell whether lower or higher is better, and says where that came from. When a score moves between evaluations (a seed, a verifier's salt), the round prints `SCORE_SPREAD: <sd>` and counts as better only by more than that. |
| **One place for keys** | Every key (Kaggle, AI providers, Claude Code and Cursor tokens, Colab, cloud GPUs) set and tested on one page, stored in a file only you can read, never shown again and never typed into a chat. |

# The dashboard

```bash
researchforge dashboard        # http://localhost:7842 — runs on your machine, nothing leaves it
```

Every competition and repository project on the machine, updating live.

![Dashboard home: tiles, what to do next and recent activity](https://raw.githubusercontent.com/forger-labs-hq/researchforge/main/assets/screenshots/dashboard-home.png)

| View | What it's for |
|---|---|
| **Home** | Every project at a glance, what to do next, and the questions waiting for you |
| **Steer** | Up next: your directions and pinned ideas in your order, the engine's next ideas, pause and resume |
| **Run configs** | Every setting (compute, AI, auto-run, budgets, metric direction, notifications), editable, with a change log |
| **Automation** | Background checks, the background service, and auto-run for competitions and repositories |
| **Runs** | Each round with its local score and its Kaggle LB score once submitted, the AI that proposed it, and its log; submit any finished round to Kaggle, archive and restore |
| **DAG** | The experiment graph: which round built on which, merges, the best one; submit a round from its details |
| **Hypotheses** | The idea pool, where each idea came from, what tested it, what was rejected and why |
| **Submissions** | What went to Kaggle, its scores, and how many submissions are left today |
| **Timeline** | Deadline countdown, runs, checks and notifications in order |
| **Insights** | Improvement rate, metric progression per project, and AI token use: input and output tokens per model (cached input shown), with the cost Claude Code reports for auto-run launches and sensor calls |
| **＋ New competition** | Paste a Kaggle URL, answer the setup questions as a form, start |
| **Keys & accounts** | Set and test every key and sign-in |

<table>
<tr>
<td width="50%"><img src="https://raw.githubusercontent.com/forger-labs-hq/researchforge/main/assets/screenshots/dashboard-dag.png" alt="Experiment DAG with the best node selected"><br><sub><b>DAG</b> — real parent links; click a node for its patch and reasoning.</sub></td>
<td width="50%"><img src="https://raw.githubusercontent.com/forger-labs-hq/researchforge/main/assets/screenshots/dashboard-hypotheses.png" alt="Hypothesis pool with sources and test status"><br><sub><b>Hypotheses</b> — where each idea came from and which run tested it.</sub></td>
</tr>
</table>

# Real results

**Kaggle:** our own submissions, with public leaderboard scores from the Kaggle API on **2026-11-15**.

| Competition | Status | Public LB (first → best) | Notes |
|---|---|---|---|
| [ARC Prize 2026 — ARC-AGI-3](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3) | Submissions closed 2 Nov; results 4 Dec | 0.08 → **32.51** | No medal claim before the final results |
| [Gemma 4 developer agent](https://www.kaggle.com/competitions/gemma-4-developer-agent) | Live run, open until 2 Dec | 0.05 → **0.17** | The public LB is noisy for this task; treat single scores with care |
| [Enveda CASMI 2026](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra) | Live run, open until 14 Dec | 0.136 → **0.479** | Rank 3,856 (5 Nov) → **1,421 of 5,305** (15 Nov). Our own rounds reached 0.213; adopting a top public notebook's pipeline as a round took it to 0.479 |

**Keeping up, then pulling ahead:** on Squares in Squares, rounds R40–R45 merged the notebooks the hourly check found, moving the local score from 22.1756 to 22.1580 (lower is better). So far the biggest gains come from keeping up with public work; our own ideas add smaller steps on top, like Enveda's 0.166 → 0.213.

**A repository:** [YOLOv5 on COCO128](https://github.com/forger-labs-hq/researchforge/blob/main/docs/demo.md). The most accurate variant reached mAP@0.5 **0.7683** against the 0.7395 baseline and was **rejected**, because it took 291 ms per image against a 200 ms budget. A tool that only looked at the main metric would have shipped it.

# FAQ

**Do I need an API key?** No, if you use Claude Code or Cursor: your plan is the AI. A key (or a local Ollama model) is for the terminal-only path and for auto-run's `byok` option.

**Does my computer have to stay on?** Yes, the machine running the loop does. With Kaggle GPU, Colab or a cloud GPU the experiments run there, but the loop that sends them runs on your machine and checks on them. While a round runs on Colab, ResearchForge keeps the machine from sleeping, but a closed lid on battery still sleeps it. The VM then keeps running, and using Colab units, with nothing checking on it, until 30 minutes past the round's time limit, when it releases itself. That round's output is lost, so keep the machine plugged in. Use an always-on machine if you want your laptop free.

**Will it submit to Kaggle or push code without me?** No. Kaggle submissions need **Approve & submit**, and code leaves your machine only when you run `researchforge ship pr`. Unattended runs can't submit, approve a plan, delete a round or ship.

**Can it break my repository?** Experiments run in separate git worktrees, so your checkout is never touched. `ship branch` creates a new local branch.

**What does it cost?** Your existing Claude or Cursor plan, or your API usage. Ollama, Kaggle GPU and Colab Free cost nothing. Paid Colab plans and cloud GPUs bill you directly.

**Where are my keys stored?** Kaggle's in `~/.kaggle/`, the rest in `~/.config/researchforge/auto_run.env`, readable only by you. They're never asked for in a chat and never passed to an experiment unless you list them in the contract.

**Will it ask me for anything?** Once. After the first round that beats your baseline, the CLI prints one line asking for a GitHub star, and the dashboard's Home shows a card you can dismiss. It never asks again. `RESEARCHFORGE_NO_STAR_PROMPT=1` turns the CLI line off. Nothing is sent anywhere: the star link just opens GitHub.

**Can I trust my local score?** Run `researchforge audit` in the folder (or `researchforge audit path/to/folder`). It needs no project and changes nothing. It reads the split code for a held-out answer left on the training side and says which split it makes: a group-aware one (GroupKFold) is ✅; a plain row split (`train_test_split`, KFold) is ❔, or ⚠️ when the code names an id column such as `patient_id`, because it is only safe if every row is independent. It compares local with leaderboard scores where a Kaggle project has both, says what is known about run-to-run noise, and checks whether an experiment could edit its own benchmark. Experiments can't: a change to `conftest.py`, `sitecustomize.py`, a `.pth` file or the script your benchmark command runs is rejected before anything runs, unless you list it under `permissions.unlocked_paths` and re-approve the contract, after which the baseline is measured again. A benchmark that writes a split manifest (`artifacts/split_manifest.json`, held-out and training ids and any group columns) also gets the split checked on its rows. For a Kaggle or Colab project the same check runs inside the round's notebook, so the rows stay on Kaggle: test rows against training rows (repeats, features that tell them apart, a target copied into a feature, test groups never seen in training), the vault's rows against the rest, and any manifest the round writes. Only counts and AUCs come back. Noise comes from repeats that already happened: baseline repeats, per-row scores a benchmark writes (`row_scores.json`), or the same code submitted to Kaggle more than once; a repository experiment that beats the baseline by less than two noise floors is now judged "within noise" instead of improved. It ends with a verdict on the local score: trusted, not trusted, or unknown. On a plain folder with no ResearchForge records, the leaderboard, noise and grader lines have nothing to read, so the verdict is usually unknown unless the code shows a leak. On our own Enveda project it found the leak that made 0.93 locally score 0.20 on Kaggle. A Kaggle project also checks this on its own: when a round's local and public scores differ far beyond leaderboard noise (or, over 3 or more rounds, a better local score stops meaning a better public one), auto-run pauses, puts fixing the local validation at #1 in Up next and sends one alert; you resume once it's fixed. Every Kaggle or Colab round also gets a vault score: inside the notebook or on the Colab VM, a fixed slice of the training rows (20% of small data, 15% typical, 10% of very large data; whole groups or the latest stretch of time when the competition calls for it) is held back from training, predicted like test rows and scored with the competition's metric, preferably Kaggle's own scoring code. Only that score and its noise come back, never the rows, and the Runs page shows it beside the local score. A competition scored exactly (Santa, puzzles) shows "exact score"; a blend of other submissions shows "not measured"; a round using attached models or other notebooks' outputs shows "contaminated". A round that beats the best locally but scores clearly worse on the vault (by more than its noise) isn't kept or offered, and a local-vs-vault gap that keeps growing over three rounds pauses auto-run, the way the calibration gate does. When a competition closes, the monitor writes a close report into the project folder: were the finals the best private picks, did public rank predict private, whose work the final score was, and how RF's own line did on both boards, with proposed lessons you can file. To commit to a plan before testing it, `researchforge kaggle diagnose <competition>` writes a fixed-format diagnosis from the project's records (where it stands and how it got there, ranked bottlenecks with estimated gains and how each was derived, at most two proposed changes with a kill criterion, the sources used) and prints its sha256; a version is never written over. The project's history, which `audit log` used to show, is now `researchforge trail log`.

<details>
<summary><b>All slash commands</b> (Claude Code; the same names work with <code>@</code> in Cursor)</summary>

| Command | When to use |
|---|---|
| `/overnight <competition-url>` | Improve a Kaggle score overnight |
| `/researchforge-start` | Start or resume any project |
| `/researchforge-baseline` | Set up the contract and measure the baseline |
| `/researchforge-papers` | Search arXiv for relevant papers |
| `/researchforge-landscape` | Group the papers into research directions |
| `/researchforge-hypotheses` | Generate hypotheses |
| `/researchforge-plan` | Plan experiment variants |
| `/researchforge-run` | Run approved experiments |
| `/researchforge-autorun` | Drive the loop round after round |
| `/researchforge-results` | Summarise results |
| `/researchforge-validate` | Re-run the winners to confirm them |
| `/researchforge-ship` | Ship as a branch and optional PR |
| `/researchforge-paper` | Build a paper with BibTeX citations |
| `/researchforge-doctor` | Check dependencies |

Claude Code can also install these as a plugin: `/plugin marketplace add forger-labs-hq/researchforge`, then `/plugin install researchforge@researchforge`. Plugin commands carry a prefix (`/researchforge:overnight`). Use the plugin or `claude install`, not both.
</details>

# Safe by design

- **The AI writes patches; the engine enforces the rules.** Each change is checked against the contract you approved. Protected paths, resource limits and approval gates can't be bypassed.
- **Your checkout is never touched.** Repository experiments run in separate git worktrees, and Docker mode can also block the network.
- **Everything is inspectable** in `.researchforge/` and `.overnight_<name>/`.

This protects your checkout from a bad patch. It is not a sandbox for hostile code: use Docker mode for code you didn't write.

# Plugins

Installed packages can add commands, dashboard pages, dashboard API routes and monitor hooks
through the `researchforge.plugins` entry point. `researchforge plugins` lists what is
installed. With no plugin installed, nothing changes. See
[writing a plugin](https://github.com/forger-labs-hq/researchforge/blob/main/docs/plugins.md).

# Contributors

Thank you to [@Gamttae](https://github.com/Gamttae), our first outside contributor: demos in a temporary folder no longer stay on the hub ([#74](https://github.com/forger-labs-hq/researchforge/pull/74)), and `gather-facts` no longer guesses a 30-hour Kaggle GPU quota ([#75](https://github.com/forger-labs-hq/researchforge/pull/75)). Both shipped in 0.4.15. Want to be next? Issues labelled [good first issue](https://github.com/forger-labs-hq/researchforge/labels/good%20first%20issue) are a good place to start.

# Learn more

- [Docs](https://www.researchforgehq.com/docs): [Kaggle overnight](https://www.researchforgehq.com/docs/kaggle-overnight) · [Repository & research loop](https://www.researchforgehq.com/docs/research-loop) · [Dashboard](https://www.researchforgehq.com/docs/dashboard) · [Compute](https://www.researchforgehq.com/docs/compute) · [Drivers](https://www.researchforgehq.com/docs/drivers) · [Submissions](https://www.researchforgehq.com/docs/submissions) · [Notifications](https://www.researchforgehq.com/docs/notifications) · [CLI reference](https://www.researchforgehq.com/docs/reference)
- In this repository: [demo walkthrough](https://github.com/forger-labs-hq/researchforge/blob/main/docs/demo.md) · [research mode](https://github.com/forger-labs-hq/researchforge/blob/main/docs/research-mode.md) · [experiment mode](https://github.com/forger-labs-hq/researchforge/blob/main/docs/experiment-mode.md) · [architecture](https://github.com/forger-labs-hq/researchforge/blob/main/docs/architecture.md) · [changelog](https://github.com/forger-labs-hq/researchforge/blob/main/CHANGELOG.md)
- [Enterprise](https://www.researchforgehq.com/enterprise) · [License: Apache 2.0](https://github.com/forger-labs-hq/researchforge/blob/main/LICENSE)

---

<div align="center">

## Ready to try it?

```bash
pip install researchforge && researchforge claude install --user
```

Then `/overnight <competition-url>` or `/researchforge-start`, and go to sleep.

**[⭐ Star on GitHub](https://github.com/forger-labs-hq/researchforge)** to hear about new releases · **[Read the docs](https://www.researchforgehq.com/docs)** · **[Report an issue](https://github.com/forger-labs-hq/researchforge/issues)**

</div>
