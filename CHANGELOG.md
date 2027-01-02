# Changelog

## Unreleased

## 0.4.85 — Kaggle's queue isn't a run's time (2027-01-02)

- **Time in Kaggle's queue no longer counts against a run's time limit.** Kaggle queues a
  notebook until a machine is free. On a busy GPU day (2 Jan) two notebooks waited 100
  and 190 min before running for about 40 min, and a wait that counted from the push gave
  up on them while they were still queued. The limit now counts from when Kaggle starts
  the notebook, and the queue has its own allowance.
  - **`kaggle replay-round`** (and a replay you say yes to): a replay that queued past its
    limit was recorded "not complete" even though it then finished. Now it waits up to
    12 h in the queue, then its own minutes. `replays.json` records the run's minutes
    and the queue's minutes separately, and one that never started says so.
  - **`kaggle execute-round`:** a queued round is still never lost (the monitor collects it
    when it finishes), but it said "still running" when it hadn't started. It now waits
    the round's time limit once the notebook starts, plus the same again for the queue,
    and says which it was. A round's recorded time is its run, so a replay offer's
    minutes estimate no longer includes a queue.

## 0.4.84 — An unjudged ablation says so (2027-01-01)

- **An ablation with no noise measured no longer reads as a finding.** Its one-line
  summary said "No single part of exp-019 carries its score beyond the noise" when no
  noise had been measured, so nothing had been judged (Spooky exp-019, 1 Jan). It now
  says no part could be judged, and how to measure the noise:
  `researchforge baseline run --n-runs 3`, then report again.

## 0.4.83 — health --deep: deprecations and papers (2027-01-01)

- **`researchforge health --deep` lists what's new: deprecations and papers.** This
  finishes the deep tier, which already had flaky tests, performance against the
  baseline and new major versions of dependencies.
  - **Deprecations:** the tests run once more with deprecation warnings shown
    (`DeprecationWarning`, `PendingDeprecationWarning`, `FutureWarning`). A deprecated
    API the repo's own code calls is a finding and a task, because it breaks when the
    dependency removes it. A warning raised inside a dependency is listed for
    information only.
  - **Papers:** new arXiv papers on the repo's topic since the last look (30 days the
    first time), at most 5, as titles and links to read. They're never scored and
    never become tasks. The topic comes from `papers:` in `.researchforge/health.yaml`,
    else the package keywords, the contract's objective or the package description.
    The summary names the search words and where they came from. A paper is kept only
    when its title or abstract has every search word, because arXiv's own match is
    loose. It uses arXiv's free API, with no key and no AI.

## 0.4.82 — Ablation reads parts from the code (2027-01-01)

- **Ablation reads the parts from the code when the hunks can't divide a change.** A
  winner that rewrites one file is often one or two hunks: Spooky seed1's exp-019 was
  2, with almost all its new code in the first, so `experiment ablate` could only
  compare "everything" with "nothing". When the change is one Python file with fewer
  than 3 hunks, or one hunk holding almost all of it, the parts now are:
  - each member of a list or tuple a function returns, when it has 3 or more (an
    ensemble's members: exp-019's seven stack bases);
  - each function, class or constant the baseline also has and the winner changed,
    switched off by putting the baseline's version back.

  Each variant must compile and use no name it no longer defines before it is
  planned. A part that can't run on its own is left out, and `experiment ablate` names
  it and says why. At most 12 parts.
## 0.4.81 — Wait for private scores, then ask once (2027-01-01)

- **After the deadline, RF waits for the private scores, then asks once.** A
  competition ends three times: the deadline, the private scores (hours to days later
  in a code competition while Kaggle reruns notebooks, weeks to months in a forecasting
  one) and the final ranks. The watcher used to stop 3 days after the deadline, so
  private scores that came later were never read and the close report was never
  written.
  - **At the deadline:** one quiet line. The private scores aren't out yet; RF checks
    Kaggle once a day for up to 30 days, and nothing else runs.
    `researchforge kaggle replay-offer <competition> --wait-days N` changes the wait.
  - **When they land:** one notification with the close report, its proposed lessons
    and a one-time replay offer naming the exact rounds, minutes and compute.
  - **If they never come:** after the wait, one last notice, and the same offer without
    lessons (there is nothing to learn from yet).
- **The replay offer runs nothing without your yes.** "No", no answer or closing the
  card means nothing ever runs, and there is no reminder. An AI driver's "yes" is
  refused: only you can start replays, on the dashboard or in your terminal. A yes
  covers exactly the rounds listed, each on the Kaggle CPU or GPU it needs (never Colab
  or paid), one at a time. Each replay waits while a live competition's round is
  running, so it never takes that round's notebook slot or GPU. It is the one question
  that stays open after the end; every other one still closes.
- **`researchforge lessons proposed <project>`: keep or drop each proposed lesson.**
  The close report and the replays propose lessons; nothing reaches the ledger without
  this. `--keep 1,3` (or `--keep-all`) files them with the next `L-NNN` id, still
  "proposed" (advice from one project) until outcomes confirm them; `--drop 2` removes
  one for good. A close report rewritten when more private scores arrive never brings
  a decided lesson back. A replay's idea arrives labelled "an idea from the vault, not
  proven".
- **Help text no longer shows internal roadmap tags** such as "(roadmap 3.3)" or
  "(M-E acceptance)".

## 0.4.80 — Replay an ended competition's round with the vault (2026-12-31)

- **`researchforge kaggle replay-round <competition> <round>`: measure an ended
  competition's recorded round again (M-E acceptance, route A).** Features built after a
  competition ended (the vault's error groups, 3.2) can now be measured on its real
  rounds. The round's recorded code runs again in a private Kaggle notebook, wrapped in
  the vault, and the vault's worst error group becomes one idea. Kaggle CPU by default;
  `--gpu` keeps the round's recorded GPU machine. `--collect <ref>` picks up a replay
  notebook already pushed (after a timeout or a sleep).
  - Ended competitions only. An open one is refused: real rounds use `execute-round`,
    whose "ended" guard is unchanged.
  - Nothing is submitted, offered or queued. Only the notebook's log is downloaded, read
    for the vault's line (scores and group sizes, no rows) and deleted, so no
    competition data stays on this machine.
  - The result goes to `replays.json`; the round's own records, the idea pool and the
    round outputs stay as they were. It is an idea from the vault's errors, not a
    score claim.
- **The vault reads zipped tables.** Older competitions on Kaggle (Spooky) ship
  `train.zip`, `test.zip` and `sample_submission.zip`, so the vault said "the training
  data isn't one table". A zip holding one CSV now counts as a table, unless a plain
  table has its name (a `test.zip` of images next to `test.csv` changes nothing).
- **A competition's metric is found when its notebook has another name.** Enveda's
  metric is listed as "CASMI: Mean Average Precision"; Kaggle's scoring notebook is
  `metric/casmi-mean-reciprocal-rank` (one correct structure per molecule, so the two
  are the same number). When the exact name has no notebook, the vault takes the one
  metric notebook named for the competition's prefix ("CASMI"), only if there is
  exactly one.

## 0.4.79 — A send recorded from Kaggle counts on Kaggle's day (2026-12-31)

- **A send recorded from Kaggle's list counts on the day Kaggle took it.** 0.4.78
  recorded R66 as sent on 31 Dec, from Kaggle's list; Kaggle had taken it on 30 Dec.
  Today's count used the day of the record, so after R58, R64, R56 and R48 it said all
  5 of the 31st's submissions were used, and held R41 although Kaggle listed only 4.
  Such a record now carries Kaggle's time (older ones read it from the reply), and
  counts on that day.

## 0.4.78 — Network failures wait; nothing is sent blind (2026-12-31)

- **A night without DNS no longer closes approved submissions.** On 30–31 Dec this
  Mac lost DNS for hours. Each queued S6E12 send failed with "NameResolutionError" and
  was marked refused, which closed it and reopened its question: R58, R64, R56, R48 and
  R41, all approved. A network failure (DNS, a dropped connection, a timeout) is now a
  wait, retried at the next check, and the approval stays.
- **Nothing is sent without reading Kaggle's list first.** 0.4.75 checked Kaggle's list
  before sending, but sent anyway when the list couldn't be read, unless the same
  attempt had found an abandoned lock. The first wait removed that lock, so the next
  attempt skipped the check: R66, already on Kaggle, was then marked "refused: left no
  submission file". Now an unreadable list always means wait. A 429 on that check feeds
  the shared back-off.
- **Refused rounds that Kaggle has anyway are recorded as sent.** Once per round, the
  monitor looks up rounds refused in the last two days that aren't in the send log. One
  found on Kaggle becomes "sent", with its Kaggle ref (R66), and one notice says so.
- **Approvals the network closed are restored.** A round refused only because the
  network failed, and not on Kaggle, goes back in the queue with the person's yes, if
  its question is still as RF left it ("Not submitted: …"). A question the person has
  answered since stays as they left it. One notice says which rounds went back.

- **An approved round waiting in the queue is checked every 5 minutes, not 15.** A
  monitor sent the queue one round per submission check, and only a submission Kaggle
  was still scoring made those checks come every 5 minutes. On S6E12 that meant 15
  minutes between queued sends on its last day. A queued approval now counts as pending
  too (sends stay at least 2 minutes apart).

## 0.4.77 — Per-row scores are kept for benchmarks that run here (2026-12-30)

- **Per-row scores are kept for benchmarks that run on this machine** (3.1-A, option 3,
  the person's default). Each run keeps its `row_scores.json` next to its result, so
  later runs are compared with it row by row (0.4.66's paired noise), and the baseline's
  row-level floor (1.4) now works as designed: before, it was lost with the worktree. A
  command that hands the benchmark to Colab, Kaggle or another host (`colab_run`,
  `kaggle`, `ssh`, cloud CLIs) keeps nothing per-row. Its rows stay where they were
  scored, and only a `paired` block it writes itself comes back. In a test, a change
  0.002 better on every row is now kept; the old unpaired floor (about 2 × 0.007) would
  have rejected it as noise.
- **RF's own stop test can't leave a process running.** One of its launch children,
  which ignores SIGTERM on purpose, outlived a test run from 1 Dec to 30 Dec. Now every
  child's process group is killed at teardown, whether the test passes or fails.

## 0.4.76 — Queued submissions are paced; RF backs off on 429 (2026-12-30)

- **Queued submissions are paced, and RF backs off when Kaggle says "too many
  requests".** At the person's suggestion (30 Dec, after S6E12's queue filled up):
  - two queued sends for one competition go out at least 2 minutes apart;
  - a "429 Too Many Requests" from Kaggle, on a submission or on the notebook listing
    every monitor makes, pauses Kaggle calls machine-wide, so all the monitors slow down
    together: 2 minutes, then 4, 8, up to 30, reset by the next call that succeeds;
  - when today's submissions are used up, the queued rounds keep their order and go out
    after the reset. One notice says which ones wait, and there's nothing to approve
    again;
  - a round found on Kaggle's list is recorded and the list refreshed, so today's count
    includes it.

## 0.4.75 — A submission is never sent twice (2026-12-30)

- **A submission is never sent twice.** On 30 Dec the dashboard restarted itself onto
  new code 5 seconds after the person approved S6E12's R66. Its `kaggle` child finished
  the send, and Kaggle accepted R66 (0.83881), but the process that would have recorded
  it was gone. Nothing was logged and the lock stayed. Fifteen minutes later the old rule
  would have taken the lock for a crash's leftover and sent R66 again. (It was stopped
  by hand before that.) Now:
  - the lock names its process, and counts as left over only once that process is gone;
  - before any send, Kaggle's own list is checked for "RF R<n>: ...", and a round already
    there is recorded instead of sent;
  - after an interrupted send, nothing is sent while that list can't be read;
  - neither the dashboard nor a monitor restarts itself while it is sending.

## 0.4.74 — health --auto: the repo loop on the top tasks, within a budget (2026-12-30)

- **`researchforge health --auto --max-rounds N`** (roadmap 8.5). Below the
  threshold, proposing stays the default. `--auto` adds the top three tasks to the
  project as hypotheses (each with its finding as evidence), turns on repository
  auto-run with at most N rounds today, and starts one launch through the usual
  gates. It refuses without `--max-rounds`. The approval mode is never changed: with
  "ask", the default, every plan still waits for Approve plan. Each fix is judged like
  any experiment, and a human merges. Not yet run end to end on RF's pre-#79 commit or
  networkx: those acceptance runs need the person's yes.

## 0.4.73 — The demo keeps its closing bracket (2026-12-30)

- **Two of RF's own tests no longer depend on luck.** The ablation (0.4.70) and
  performance (0.4.71) integration tests added random noise to every benchmark run and
  judged it against a spread measured from three runs, so now and then a 0.0001
  change landed outside the noise (CI shard 4 on #144). Their benchmarks now take a
  fixed run-to-run spread from a counter outside the worktree, so the verdicts are the
  same every run.

- **The demo's stricter-threshold line keeps its closing bracket.** Since 0.4.66 the
  screen's reason reads "(> 10.0% margin; no measured screening noise)", and the demo
  cut every reason at its first ";", so it printed "(> 10.0% margin" with no ")". It
  now cuts only at a ";" outside brackets. Found by the videos chat's release check.

## 0.4.72 — health --deep: new major versions (2026-12-30)

- **`researchforge health --deep`: new major versions** (roadmap 8.4, "what's new").
  Each declared dependency's installed version is compared with its newest release on
  PyPI (public JSON API, free, no key). A new major is a finding to read about before
  it arrives by accident. On RF's own development environment, it found `anthropic`
  1.0.0 installed with 2.25.0 out, and `google-genai` 2.19.0 with 3.12.0 out. When PyPI
  is unreachable the check is skipped, not failed. Deprecated APIs and newer methods
  from papers (through the AI driver) are still to come.

## 0.4.71 — health --deep: flaky tests and performance (2026-12-30)

- **`researchforge health --deep`: flaky tests and performance** (roadmap 8.4). Every test
  the fast tier saw fail, and every test named with `--flaky <node>`, is re-run on its
  own `--reruns` times (default 20). A test that both passes and fails is flaky, and
  the finding gives its pass rate. One that always fails is broken, not flaky. One that
  always passes is cleared as "not flaky", with its run count. On RF's own suspect,
  `test_auto_run_stop.py::test_a_launch_that_ignores_the_stop_is_killed_and_recorded`,
  50 re-runs passed 50 times: it is not flaky, and no stray process was left behind.
  In a ResearchForge project, `--deep` also measures HEAD three times with the
  contract's benchmark and compares it with the stored baseline. A regression counts
  only beyond two standard errors (paired when both kept per-row scores, else the
  baseline's floor and the new spread combined). That measurement is never stored as a
  baseline (`run_baseline(..., ref=, record=False)`). "What's new" in dependencies and
  papers comes next.

## 0.4.70 — Why does it work? experiment ablate (2026-12-30)

- **Why does it work? `researchforge experiment ablate <exp>`** (roadmap 2.4). It
  writes and imports an ordinary plan:
  - the winner's whole change against the baseline (ancestors included), re-measured
    as the control;
  - one variant per changed file, or per hunk for a one-file change, with that part
    taken out.

  Approve and run it like any plan. `researchforge experiment ablation <plan>` then
  says, part by part, how much worse the score is without it. A part "carries the
  score" when taking it out hurts by more than two standard errors: paired when both
  runs kept per-row scores, else the baseline's measured floor. With no noise
  measured, a part says so instead of guessing. The finding and the principle it
  suggests ("the score comes from src/model.py; src/extra.py can go without loss")
  are saved in `.researchforge/ablations/<plan>.json`. Not yet run on real data: the
  Spooky seed1 acceptance (MLE-bench grader) needs a compute yes.

## 0.4.69 — Ideas from where the model is wrong (2026-12-30)

- **Ideas from where the model is wrong** (roadmap 3.2). Inside the Kaggle notebook,
  the vault now scores its held-back rows group by group: each value of a column with
  few values, and the quartiles of numeric columns and of text lengths. Only a table
  comes back with the vault's line (column, group, size, score, impact). No rows, ids
  or predictions leave the notebook. After each measured round, the monitor turns the
  group that costs the most into one idea for the pool, with its numbers as evidence:
  "rows with `genre` = gothic (190 rows, 31% of the vault) score 0.52 log_loss against
  0.41 overall". Nothing is proposed when no group is worse than the whole vault by
  more than its noise. Not yet run on a real competition: that is the Enveda/Spooky
  acceptance run, which needs a free Kaggle GPU or CPU session.

## 0.4.68 — SQLite connections are closed, not only committed (2026-12-30)

- **SQLite connections are closed, not only committed.** `with sqlite3.connect(...)`
  commits on exit but never closes the connection, the cause of #79's "Too many open
  files". The final-picks reminder (`kaggle/final_picks.py`) read the experiment log
  that way on every monitor cycle, and the test suite did it in 36 places. All now
  close their connection (`with closing(sqlite3.connect(...)) as conn, conn:`). The
  whole suite had 114 "unclosed database" warnings; 94 traced to these sites, and the
  changed test files now show none. The other 20 had no traceable source and are
  still to be found.

## 0.4.67 — Successive halving on the screen, off by default (2026-12-30)

- **Successive halving on the screen, off by default** (roadmap 3.1, part B). With
  `"screening_halving": true` in `.researchforge/config.json`, a plan with 3 or more
  variants and a screen screens every variant first. Only the top third of those that
  passed get a full run (`screening_keep_fraction`, default 1/3). A variant whose screen
  is within two paired standard errors of the last one kept goes on too, and so does
  any variant the screen doesn't apply to. The others are rejected with their rank
  ("screen halving: ranked 3 of 4 …"). It is off because, on Spooky seed1 and seed3's
  recorded screens, keeping the top third loses the run's best full result in 2 of the
  3 runs that screened several variants. In seed3 that variant (exp-029) is the parent
  of the seed's eventual best. Turn it on only where the screen ranks variants like
  the full run (`researchforge audit` shows the agreement) and the benchmark writes
  per-row scores.

## 0.4.66 — A child is judged against its parent on the same rows (2026-12-30)

- **A child is judged against its parent on the same rows** (roadmap 3.1, part A).
  The noise floor RF used was unpaired: how much a score moves on a different draw of
  rows. On Spooky that floor (2 × 0.011 log loss) called 18 of 19 child-vs-parent
  steps noise, including every step of seed3's winning line. When a run and its
  reference both kept per-row scores (`row_scores.json` next to the result file), RF now
  uses the paired standard error of their per-row differences, which is usually far
  tighter. A child that beats its parent only within that is "within noise of its
  parent". A benchmark whose rows must stay remote can instead write a `paired` block
  (`reference`, `n`, `mean_diff`, `se`) into its result file. Without either, the
  decisions are unchanged.
- **The screen's reject margin is the measured noise.** A screen is rejected when it
  is worse than the screening baseline by more than two (paired, else the baseline's
  own) standard errors. The fixed 10% margin applies only when no screening noise was
  measured, and the reason now says so. Replaying Spooky seed1 and seed3's recorded
  results still promotes each seed's best (exp-019, exp-036). It saves 0 of 9.6 and
  8.1 full-run hours, because neither run kept per-row scores; keeping them is next.

## 0.4.65 — kaggle novelty: has someone already done this? (2026-12-30)

- **`researchforge kaggle novelty`: has someone already done this?** (roadmap 3.3)
  An idea is checked against what was public, and what we had tried, before it ran.
  The verdict is `public_rerun` (runs a public notebook's code; copy budget),
  `published` (a notebook run before it names the idea, or its credit cites one:
  allowed and credited), `tried` (one of our own earlier rounds, with its result) or
  `novel`. A notebook counts only when the monitor saw it run before the round, and
  every flag names the notebook it matched. `--replay 62-87` checks recorded rounds as
  of when each started. On Enveda, R184 is flagged as cosmorin's notebook, and of R62–R87
  (26 rounds) 9 are re-runs, 7 published, 1 tried and 9 novel. R81's "evidence-gated" overlay
  matches kozykappa's earlier notebook, which its credit doesn't name. Reads the
  project's files only.

## 0.4.64 — Background services hold no keys (2026-12-30)

- **Background services hold no keys.** `researchforge kaggle scheduler-install`
  used to copy API keys from the terminal (Anthropic, Gemini, OpenAI, Kaggle,
  Telegram, the ntfy topic) into the launchd plist (mode 644) on macOS, or into the
  launcher script on Linux and Windows. Now a service file holds settings only and is
  written mode 600 (plists, systemd units). A key set only in the terminal is saved
  to the auto-run env file (mode 600), or left to Kaggle's own files under
  `~/.kaggle`, and the monitor reads it from there when it starts. After the upgrade,
  the first command moves keys out of service files older versions wrote, once, and
  says which names it moved (never the values). A running monitor keeps going.

## 0.4.63 — The audit says when it shortened a list (2026-12-30)

- **The audit says when it shortened a list.** Enveda's audit read "7 of 7 rounds"
  and listed 6, with nothing to show a seventh existed. Every evidence list the audit
  cuts at 6 lines now ends with "… and N more".

## 0.4.62 — The overnight skill describes today's flows; the plugin publishes on its own schedule (2026-12-30)

- **The overnight skill describes today's flows.** An approved submission is queued
  and sent (since 0.4.57), not sent inside the approval, and a refusal shows in the
  queue with its question reopened. A new troubleshooting row points to
  `researchforge kaggle monitors` when a background check never runs or a monitor
  outlives its competition, and says `--repair` needs the user's yes. `pip install -U
  researchforge` and `researchforge claude install` carry it.
- **The Claude Code plugin is published on its own schedule.** The plugin directory
  reviews every new plugin version, and the plugin's version moved with every package
  release (every few hours), which kept restarting that review. Now
  `scripts/sync_plugin.py` only reports how the plugin's copy differs from the
  package. `--publish` copies the skills, bumps the plugin's own version and records
  it, and the tests check the plugin folder against that record. This release leaves
  the plugin as it was (0.4.61).

## 0.4.61 — kaggle monitors shows a retired monitor as retired (2026-12-30)

- **`researchforge kaggle monitors` shows a retired monitor as retired.** After
  `--repair` stopped Enveda's, Gemma's and S6E11's monitors, the check still proposed
  retiring them, because their launcher files remain. It now reads the retirement
  record: "ok: retired 2026-12-30: the competition ended …".

## 0.4.60 — arXiv searches fit each competition, and monitors run current code (2026-12-30)

- **arXiv searches fit each competition.** Every project searched arXiv for
  "classification score machine learning" (662,669 papers), so Santa, a puzzle, found
  nothing new.
  - Root cause: setup read the competition from its public page, a script-built app
    that holds only its title. So every project got task "classification", metric
    "score" and a slug for a title.
  - Setup now reads Kaggle's API instead: the full title, the one-line description,
    Kaggle's metric name and the tags.
  - Existing projects get the same facts once, on their monitor's next cycle. The
    metric RF scores with and its direction are left alone.
  - The search is built from the description's content words, e.g. Santa "arithmetic
    programs target numbers" (11 papers, integer arithmetic puzzles among them) and
    S6E12 "employee attrition".
  - `researchforge kaggle settings <slug> --arxiv-query '…'` sets a sharper one, and
    the overnight skill asks the driver to write one at setup.
- **Discussion topics voted up after they were first seen now become ideas.** The news
  sensor judged a topic only when it first saw it, when every topic has 0 votes. So
  "0 idea(s) added" on every run was wrong. Quantum's "RezOps Briefing: an invsqrt carry
  edit lifts the public best" and S6E12's EDA notes never made it. Every listed topic is
  now judged on its current votes, and each becomes an idea once.
- **`researchforge kaggle monitors` shows which code each background monitor runs,
  and which should stop.** Launchers written before 15 Dec load a development checkout
  first, so those monitors kept that checkout's code. On this machine that was 0.4.28,
  with no news sensor and no stop after the competition ended. That is why Name That
  LLM and Squares never ran the news sensor, and why Enveda's, Gemma's and S6E11's
  monitors were still alive. Without options the command only looks. `--repair`
  rewrites those launchers for the installed copy and restarts them, retires monitors
  whose competition ended with its scores in, and removes ones whose project folder is
  gone. A monitor that isn't installed as a service is left alone.

## 0.4.59 — The audit says which split the code makes (2026-12-30)

- **`researchforge audit` no longer says ✅ for a split it didn't see.** On a plain
  folder whose `train.py` did `train_test_split(X, y)` on rows sharing a `patient_id`,
  the split-code line read "✅ No held-out group left on the training side". The check
  only knew one leak pattern, so it called everything else fine. Now it says which split
  the code makes:
  - ✅ only for a group-aware or time-ordered split (GroupKFold, GroupShuffleSplit,
    `groups=`, TimeSeriesSplit, or a hand-written hold-out of whole groups);
  - ❔ for a plain row split (`train_test_split`, KFold, StratifiedKFold), with the
    advice to use GroupKFold if rows share an id;
  - ⚠️ when the code also names an id column such as `patient_id`, `user_id` or
    `inchikey14` (a row's own `id` / `row_id` doesn't count);
  - ❔ when no split is recognised.

  The help text and README now say what a plain folder gets: the split code is read,
  but leaderboard, noise and grader lines need a ResearchForge project, so the verdict
  is usually unknown unless the code shows a leak. On the user's projects: Enveda still
  ❌ (the `inchikey14` leak), S6E12 ❔ (StratifiedKFold rows), Santa ❔ with its verdict
  still trusted (exact score).

## 0.4.58 — Recommended answers, and Enter in a question's comment box sends (2026-12-30)

- **A question can say which answer RF recommends, and Enter in its comment box does
  something.** You typed "whichever is best" on S6E12's OOF-bank question, pressed Enter,
  and nothing was sent: a comment only travelled with a clicked answer.
  - The asker now records its pick and why: `researchforge kaggle ask ... --recommend
    "<answer>" --why "<one line>"`. The overnight skill tells the driver to always give
    both.
  - The dashboard tags that answer **Recommended** and shows the reason under the
    buttons, in the Needs you panel and on Home's card alike.
  - Enter in the comment box sends the recommended answer with your comment. With no
    recommendation it keeps your text, moves to the answers and says so. Keys 1–9 then
    pick an answer.
  - A comment that leaves the choice to RF ("whichever is best", "your call") resolves
    to the recommended answer in `kaggle respond` too. A question with no
    recommendation (every one asked before 0.4.58) shows no tag, and nothing is guessed.

## 0.4.57 — Approving a submission is saved at once; a refresh can't lose it (2026-12-30)

- **Approving a submission on the dashboard is saved at once; a refresh can't lose it.**
  You approved S6E12's R64 and R66, refreshed, and both offers were back with nothing
  queued or sent. An approval was saved only after Kaggle had taken the file, which
  happened inside the click. A refresh mid-upload, or a refusal shown only in a toast,
  left no trace.
  - Now the yes is recorded and the round queued first. The page says "R66 is approved
    and queued: RF is sending it to Kaggle now" and the queue sends it in the
    background.
  - After a refresh the round shows in the submission queue, not as an offer, until it
    is sent. Then it is listed under sent.
  - If Kaggle (or a check before it) refuses it, the queue lists it as not submitted
    with the reason, newest first. The offer opens again with "Approved earlier, then:
    Not submitted: …", so it can be approved once that's fixed.
  - If the dashboard stops mid-upload, the round stays queued and the monitor's next
    pass sends it.
  - `kaggle respond` in a terminal still waits for Kaggle's reply and prints it.
  - The same applies to every competition's queue.

## 0.4.56 — The diagnosis says which best each line is about (2026-12-29)

- **The diagnosis says which "best" each line is about.** Santa's sealed v1 showed two:
  "Best: R44, 123,606" (the best round in the records, scored locally) and, under it,
  the credit split's "Best 123,872 public (R22)" (the best score Kaggle scored). The
  first now reads "Best in the records: R44, 123,606 locally", and the second "Credit
  split, on the best public score (R22; R44 was never scored on Kaggle)". Reported by
  the support chat when it sealed Santa v1; v1 stays sealed as it was.

## 0.4.55 — Ideas from the internet, with credit and a replay cutoff (2026-12-27)

- **Ideas from the internet, not just arXiv (roadmap 3.4).** The driver searches with
  its own web tools (past winners' write-ups, discussion threads, docs, Q&A). It adds
  what it finds with `researchforge kaggle idea-add <comp> "<idea>" --url --author
  --date --source`, which keeps the URL, author and date for credit ("idea from X,
  implemented by ResearchForge") and refuses duplicates in the pool. `researchforge
  kaggle github-ideas <comp> "<query>"` searches GitHub issues and pull requests through
  the free public API. A replay of a closed competition (`replay_cutoff` in its setup)
  refuses any source dated after the cutoff, and any undated one, so it can't read the
  winners' write-ups. GitHub results are cut off the same way. From #79's symptom, with
  #79's date as the cutoff, GitHub returns python/cpython#109234 and #135333. Both
  document that sqlite3's context manager doesn't close the connection, the real root
  cause of #79. The overnight skill says when and how to search.

## 0.4.54 — Practice on closed competitions, lesson outcomes and the experience log (2026-12-27)

- **The "without" arm of the does-it-learn test (5.9).** `RESEARCHFORGE_NO_LESSONS=1`
  runs a project with lessons and family priors switched off (proposals say so, and
  nothing is recorded as shown), so the same closed competitions can be run with and
  without what RF learned. The paired runs themselves need compute and are not part of
  this release.

- **The experience log and priors on idea families (roadmap 5.7–5.8).**
  `~/.researchforge/experience.db` keeps one row per finished round of every project.
  Each row holds its tags, an idea family named the same way everywhere ("fix
  validation", "public notebook", "external data", "ensemble", "tuning",
  "postprocess", "features", "model"), the lessons it acted on, and its reward. The
  reward is the step over its parent on the most trusted score both have (private,
  vault, public, then local), recorded as trusted or local only, with its private
  score. The close report records a project's rows when it closes; `researchforge
  lessons experience --project <folder>` records them by hand. A new project's
  proposals then see which families held up in projects with the same platform and
  data shape, ordered by a Thompson draw over the trusted rows; with no matching rows,
  nothing changes. On Enveda's records: 36 finished rounds; of R62–R87, 6 steps are
  measured on the private score (0.201–0.208) and 7 are local only. "External data" held
  on 1 of its 5 trusted steps.

- **Lesson-driven rounds are labelled, and their outcomes move confidence (roadmap
  5.5–5.6).** A round that acts on a lesson names it in its description ("from L-001:
  ..."). The dashboard marks it "idea from L-001", and the lesson's applied log records
  the round with its outcome. The outcome is the reviewer's verdict: kept means the
  lesson held; rejected as a leak, a tampered grader or a lucky seed means it was
  contradicted; noise is no evidence either way. Rounds only shown a lesson never move
  it. Confidence is computed from these rows (projects in its evidence, +1 per held, −1
  per contradicted). Two contradictions retire a lesson and send one notification. A
  proposed lesson with nothing new for 60 days fades to stale and leaves the prompts.
  This runs before each proposal; `researchforge lessons update --project <folder>`
  runs it by hand.

- **Practice on closed competitions (roadmap 5.4): `researchforge kaggle practice
  <competition>`.** Once Kaggle shows private scores, it grades RF's judgement against
  them from the records alone (no runs, no submissions). It covers the pick rule's
  suggestion against the best private score and against simply taking the best public
  one. It also covers each reviewer verdict on a submitted step against whether the
  gain held privately. On Enveda: the pick rule chose R184, the best private score
  (0.370, rank 1 of 45); the reviewer was right on 5 of 6 submitted steps, and the miss
  is listed (it rejected R75, whose private score rose by 0.003).

## 0.4.53 — No future answers, a fresh holdout before ship, and the lessons ledger (2026-12-27)

- **The lessons ledger (roadmap 5.1).** What ResearchForge learned across projects now
  lives in `~/.researchforge/lessons.db`, with `~/.researchforge/lessons.md` as the view
  you edit: change a claim, set `status: retired` to veto a lesson or `confirmed` to
  confirm one, and your edits win on the next sync. `researchforge lessons import
  <file>` reads the seed format (the hand-written `lessons-seed.md`: all 9 lessons
  import with their evidence and the L-002 erratum); `lessons list`, `show` and `sync`
  do the rest. Evidence is copied into each lesson, so it survives a deleted project.
- **Lessons that fit reach every proposal (5.2).** Matching is by tags: platform and
  data shape must agree, task type, metric and compute must agree when known. "Split by
  the group key" goes only to a project whose leak scan or vault found a repeated group
  column. At most 5 lessons go into a proposal, confirmed ones first; lessons already
  fixed in code are listed but never prompted. Kaggle proposals get a "Lessons from
  other projects" section, repo plans a `lessons` list, and each Kaggle round records
  which lessons it was shown. `lessons list --project <folder>` shows a project's tags
  and what it gets.

- **A fresh holdout before `ship` (roadmap 4.4).** A contract can name a
  `holdout_command`: the benchmark on data the search never sees (for example
  `python bench.py --split holdout`). Search never runs it, and its files are guarded
  like the scorer's, so no round can edit them. `ship` runs it once, on the baseline and
  on the change, and reports both beside the search score: "search score 0.85
  (baseline 0.8), holdout 0.83 (baseline 0.78)". The line goes into the ship output, the
  commit message and the pull request. It reports, it doesn't block. On Kaggle this
  check is the vault on the final picks (1.7). On Spooky (0.4.14, seed2) the gap it
  measures was 0.0092: RF's best search score at ship time was 0.25601, the grader's
  held-out test score 0.24684.

- **No future answers (roadmap 4.3): a run can't read the fix from git history.** The
  worktrees experiments run in used to share the repository's whole object store, so
  code in a worktree for an older baseline could `git log --all` or `git show` a later
  fix. Now, when the repository holds any commit outside the baseline's history, the
  worktree comes from a history cut: a bare copy under `.researchforge/history-cut/`
  holding only the baseline and its ancestors, made once per baseline. On
  ResearchForge's own repository, a worktree at the commit before #79 sees 226 commits
  and neither `git log --all` nor `git show` finds #79; at today's main it is there.
  Shipping keeps the full history, because it commits back into your repository.
- **The grader can't be changed while a run is going (4.3, decision G4-E).** The
  protected paths, and the files the evaluation commands run, are read-only during
  every evaluation (in Docker also mounted read-only) and checked afterwards. A run
  that changed, removed or added a code file there gets no score: "The run changed
  protected files while it ran (changed: tools/grade.py), so the grader's result can't
  be trusted". The grader's own caches and output files don't count.

## 0.4.52 — The vault scores Yes/No labels; no-training-data competitions say so (2026-12-27)

- **The vault scores Yes/No labels.** A binary target written as text ("Yes"/"No",
  "True"/"False") is scored with the later of its two labels as the positive class, as
  scikit-learn does, in ROC AUC and binary log loss. Before, S6E12's vault failed with
  "could not convert string to float: 'Yes'".
- **A competition without training data says so instead of "no vault".** With no
  training files there are no rows to hold back: the round records "no vault needed"
  rather than "unavailable". The dashboard labels it "exact score" when Kaggle scores the
  submitted rounds exactly as ResearchForge does (Santa), else "no training data" with a
  note that the leaderboard noise still applies (Quantum, whose public scores differ from
  the local ones). Santa's earlier rounds are relabelled too; Quantum's earlier records
  can't be told apart from a competition with several training tables, so they keep
  "no vault" until its next round.

## 0.4.51 — The credit sentence names the rounds it can't split (2026-12-27)

- **The credit sentence names the rounds it can't split.** Gains from rounds that mixed
  public outputs with RF's own change, and have no recorded split, now read "Earlier on
  the line, rounds that mixed public outputs with RF's own change (R55, R59, R78, R84 and
  1 more) added +0.0016, split unknown". Before, "rounds that also refreshed public
  outputs +0.0016" read as if it belonged to the best round's own step (Squares R339).
  The diagnosis's "New bests" show a recorded split as "split: public …, own …" instead
  of "mixed". Both reported by the Kaggle chat after it recorded Squares' splits.

## 0.4.50 — A reviewer tries to explain each gain away before it is offered (2026-12-27)

- **The reviewer (roadmap 4.1): before a round is offered for submission, it tries to
  explain the gain away.** The gain survives only if no explanation holds up on what
  ResearchForge already measured:
  - a tampered grader (the vault saw the round read its held-back rows);
  - a leak (the local score stopped predicting the leaderboard, and the leaderboard or
    the vault doesn't show the gain beyond its noise);
  - noise (the gain is within 2 sd of the measured noise, scaled to the gain's score
    level);
  - a lucky seed (repeats spread wider than the gain).

  Missing evidence doesn't reject, with one exception: when the local score is known to
  be unreliable, a local gain counts only once the leaderboard or the vault confirms it.
  The verdict and the check go into the round's record and the Runs detail.
  `researchforge kaggle review <competition> [round]` prints them. On real records:
  - Enveda's own line (R62–R87, 0.92 → 0.936 locally, flat 0.20 public) is rejected.
  - S6E12's 0.8366 → 0.8379 (R8) is kept.
  - ARC's big jumps are kept and its late public gains are noise. One of them, 22.91 →
    32.51, scored 25.02 on the private board.
  - Not caught: Quantum R8, whose salt noise shows only in a later round's
    competition-specific log lines.
- **Attribution reads the round's own split when its log prints one.** Santa's rounds
  print what each public program pool filled ("source …: improved/filled N puzzles")
  and what their own search saved ("… saved N"). Each round's side now comes from those
  numbers. Without them, a credit naming "pools by …" counts as at least mixed, because
  public pools are read again every round and improve in between. Santa's own searches
  all saved 0 (R6, R9, R11, R12, R14): its gain is now 100% public work, in the
  diagnosis and the credit split alike. Reported by the Kaggle chat from the kernel
  logs; 0.4.45's diagnosis and 0.4.47's split had credited RF with 4 and 2 of those
  instructions.
- **A round's split can be recorded exactly, and it wins over every rule.**
  `researchforge kaggle split <competition> <round> --public X --own Y` records it, or a
  round prints `RF_SPLIT {"public": …, "own": …}`. A mixed round adds each part to the
  right total. This is for rounds whose split lives only in notes. Checked on a copy of
  Squares' records with the Kaggle chat's split for R313–R339: public 0.00354 and own
  6.0e-5, against the rules' guess of own 3.3e-5. Credit text can't tell "Merge Hopper
  08318" (the merge added 0; RF's hop won 2.75e-5) from a merge that gained.
- **An open-source tool run on our own targets is our search.** Ross Wade's sq_engine
  (CC BY 4.0) counts as a tool, like a library. Someone's code run unchanged, or
  re-run, is still public work.

## 0.4.49 — researchforge health: score a repository on what's lacking, after every pull (2026-12-27)

- **`researchforge health` (roadmap 8.1): score a repository on what's lacking.** No
  AI. It checks:
  - **Tests:** the repo's own test command, with every `ResourceWarning` shown and
    grouped. An unclosed SQLite connection or file is a finding with its fix, even
    when every test passes.
  - **Eval integrity:** the score audit's grader-safety and split checks.
  - **Hygiene:** only the tools the repo already configures (ruff and mypy in
    `pyproject.toml`). It never re-implements them.
  - **Known-vulnerable dependencies:** the installed versions of the declared
    dependencies, looked up in OSV (osv.dev, free, no key).

  Each check passes, fails with concrete findings, or is skipped with the reason.
  The score is the share of decided checks that pass (no weights yet). Results are
  cached by the git tree, inside the git directory, so they never show up as
  untracked files. Everything but a large test suite takes seconds, and an unchanged
  tree costs nothing. `--json` prints it all; `--no-tests` and `--fresh` do what they
  say. The output also shows the change since the last run.
- **`researchforge hooks install` (roadmap 8.2): health after every pull.** A
  `post-merge` git hook starts `researchforge health` detached, so the pull isn't
  slowed. When it ends, it prints "ResearchForge health 72 (−4 since last run): 2 new
  finding(s)" to the terminal, and to a log when there's no terminal. An existing hook
  is kept: ours is a marked block, and `researchforge hooks uninstall` removes only that.
  `researchforge hooks status` shows the last line.
- **Below a threshold (roadmap 8.3), a ranked maintenance proposal.** Set
  `threshold: 80` in `.researchforge/health.yaml`. A run below it writes a ranked task
  list (failing tests, then resource leaks, eval integrity, vulnerable dependencies,
  then lint and types) and sends one notification for that drop. Nothing runs without
  a yes.

## 0.4.48 — Re-running a public notebook is rationed and earned (copy budget) (2026-12-27)

- **The copy budget (roadmap 2.3): re-running a public notebook is rationed and
  earned.** `propose-from-kernel` checks three things first:
  - **Ahead by more than the noise.** The notebook's claimed leaderboard score must
    beat our best public score by more than the noise. One that is ahead by less goes
    on a "learn from" list (`copy_learn_from.json`): take one idea from it and build it
    on our best as an own change.
  - **The last copy was climbed on.** Once a re-run is our best, the next rounds build
    on it with RF's own changes before another copy.
  - **The budget has room.** Re-runs stay at most 20% of the rounds run; the first one
    is always allowed.

  The noise is the leaderboard's measured noise, else the shake-up meter's estimate,
  else `noise` in `copy_budget.json`, which also holds `share`. With none, only the
  budget applies, and the refusal or approval says so. Home shows "copies: N of M
  rounds (limit 20%)" and how many notebooks are on the learn-from list. Replayed on
  Enveda's real 188 rounds with the post-mortem's 0.02 noise:
  - the early adoptions to ~0.48 are allowed;
  - 35 of the late 0.50 → 0.532 re-runs are refused as inside the noise (the rest by
    the climb rule or for claiming no score);
  - the 20% budget refuses what's left.

  This trades some leaderboard rank for RF's own ideas and learning, as decided.

## 0.4.47 — One sentence says whose work the best score is (credit split) (2026-12-27)

- **The credit split (roadmap 2.2): one sentence says whose work the best score is.**
  ResearchForge takes the best trusted score (a private score once Kaggle shows them,
  else the vault's, else the public score with its noise) and walks that round's line
  back through its parents. Each step is public work, RF's own change, or mixed. RF's
  own part is the sum of its own steps that beat the noise. The sentence goes on the
  dashboard (an "ⓘ whose work?" under Best), into the close report and into the
  diagnosis. It is the only wording used for this (decision G2-B). On the real projects:
  - Enveda: "Best 0.3700 private (R184): public work. RF's own changes on its line
    added +0.0000."
  - Santa: own +2 (R11's closure model), and +2 from rounds that also refreshed public
    pools (R12, R14).
  - Squares: an exact score, public work except +2.7e-06 from RF's own hop rounds and
    +0.0016 from rounds that mixed public outputs with them.

  "RF's best own change" is the own round that added most over its parent, not the best
  absolute score: every own round on Squares sits on public packings, so its absolute
  score mostly measures the public base.
- **Sharper attribution, shared with the diagnosis.** A credit that leads with "own" or
  "our" is RF's own change; its "pools by …" and "built on R1 …" parts are what every
  round inherits. Newer outputs of public work already used ("pre-pulled Hopper LB
  22.08321") are public work, and outside code under a licence ("sq_engine, CC BY 4.0")
  is too. Santa's diagnosis now credits R11 alone as own (+2), with R12 and R14 mixed;
  R6 (an LNS idea credited to a public notebook) and R9 (a public C++ solver) are public.

## 0.4.46 — Ended competitions stop, a close report button, a news sensor, clickable links (2026-12-27)

- **Ended competitions stop for real.** Weeks after their deadlines, Enveda and Gemma
  still said "Scheduler: running, next sensor cycle in 1h" and "2 question(s) wait for
  your answer". Now:
  - After the deadline every open question closes, each with its reason ("the
    competition ended …, so the answer would change nothing"), not only submission
    offers.
  - The background watcher stops for good once nothing is left to score (the close
    report is written, or 3 days have passed with no submission being scored). It
    records why and removes its launchd job; `scheduler-install` starts it again.
  - Ended cards say "finishing" or "stopped", never "running", and show no next
    cycle.
  - A copy folder that holds only watcher state says where the project is, instead
    of "no overnight_setup.json".
- **A Close report button** on each ended card opens the report in the dashboard, with
  its proposed lessons.
- **Suggested finals** is a highlighted card at the top of each competition's
  submissions.
- **"Shake-up" explains itself:** an "ⓘ what's this?" beside it says, in plain words,
  how much the leaderboard order may change on the private board and how to read "top
  10 within 0.0015".
- **Everything clickable looks clickable:** links in accent colour (muted ones read as
  plain text before), underline on hover, a pointer, and hover states on buttons, the
  bell and expandable cards. "all updates →" is bold.
- **The dashboard shows what the watchers find.** New public notebooks, ideas taken
  from them, and arXiv ideas go to Updates and the card's Latest even when the
  notification level keeps them off your phone. At the default level they were never
  logged, so Santa showed only its morning briefing while its watcher found 8 new
  notebooks and 8 ideas.
- **The arXiv sensor reports what a scan added.** It returned the first five arXiv
  ideas ever pooled, so every day said "5 arXiv ideas" and repeated the same five. Its
  detail now shows the search it ran, and a new Run configs setting, "arXiv search",
  replaces the default built from the competition's task and metric. For Santa that
  default was "classification score machine learning".
- **A new competition's round budget is 70** (was 20). Existing projects keep theirs.
- **A news sensor.** Every monitor cycle, for each live competition, it reads the
  competition's Kaggle discussion topics (through Kaggle's own API, the account
  ResearchForge already uses) and matching Hacker News stories (its free public
  search). New items go to Updates. A pinned host announcement also reaches your phone.
  A method thread that people voted up becomes a candidate idea in the pool, credited to
  its author and linked; team-up, rules and help threads are skipped. On first look,
  Santa's 20 open topics gave 3 ideas (among them "What did NOT move the frontier:
  measured null results") and S6E12's gave 1 ("Stacking saturates"). A failing source
  (rate limit, network) is reported in the sensor's detail and tried again next cycle,
  and the sensor stops with the competition. Only titles, authors, counts and links are
  read: no competition data. It shows on Automation with the other sensors.

## 0.4.45 — A sealed diagnosis to commit to a plan before testing it (2026-12-27)

- **A sealed diagnosis to commit to a plan before testing it.** `researchforge kaggle
  diagnose <competition>` writes `diagnosis-vN.md` and `.json` into the project folder
  from ResearchForge's own records. It prints the sha256 of the .md and appends it to
  `diagnoses.jsonl`. A version is never written over; running it again makes the next
  one. Share the hash first and the file later, and anyone can check it with
  `shasum -a 256`. It has four parts:
  - **Starting point:** the best score and how it was reached, plus the gain split
    between public work and RF's own changes. A round counts as public work only when
    it brings in a notebook none of its ancestors used: a credit that names the base
    notebook ("Built on R1 …") is lineage. A round that refreshes or merges public
    outputs it already had alongside its own change counts as "mixed", shown apart:
    one round's gain can't be split between the two.
  - **3–5 bottlenecks:** each with an estimated gain (point and range), how it was
    derived, a confidence, and whether a fix is a new capability or more of the same.
    Estimates come from the leaderboard (what others reached), the project's per-round
    yield over the rounds left before the deadline, public notebooks ahead of it, and
    bounds its rounds printed, citing the log and round.
  - **At most 2 proposed changes:** from RF's ranked idea pool, skipping ideas a later
    round took up or whose promised score is already passed. Each has a cheapest
    decisive experiment, a budget and a kill criterion.
  - **The sources used.**

  Only derived records are read (the experiment log read-only); no competition rows.
  On Santa 2026's records, it finds 253,546 of the gain came from public work, 4 from
  RF's own changes (R6, R9, R11) and 2 from mixed rounds (R12, R14). The search-depth estimate traces to the logged slack: 97,424
  over a floor of 26,898, p90 174 per puzzle. The printed hash matches the file.

## 0.4.44 — Remote competitions get the split checked on their data, inside the notebook (2026-12-27)

- **The leak scan checks remote competitions on their data, inside the notebook
  (roadmap 1.2b, the user's yes on 27 Dec).** Until now `researchforge audit` on a
  Kaggle project said "split data: unknown". Nothing writes a split manifest there, and
  the rows aren't on this machine (the user's rule, 25 Dec). Every Kaggle and Colab
  round now runs the same data check in its notebook, after the round's own code. It
  prints one `RF_LEAKSCAN` line of counts, shares, AUCs and column names; no ids, group
  values or rows come back. It checks three things, each when it exists:
  - **Kaggle's own split:** test rows that repeat a training row (against how often
    training rows repeat each other), features that tell test rows from training rows,
    a feature that copies the target, and test groups that never appear in training.
    This runs until one round has measured it.
  - **The vault's split:** vault rows that repeat a training row, against the test
    rows' rate. If the vault's is far higher, the vault is easier than the leaderboard.
  - **A manifest the round's code writes:** every manifest check, as for a local
    benchmark.

  The audit turns these into findings. On a competition that holds out whole groups
  (Enveda's molecules), a vault split by rows gets a warning that names the column to
  set as the vault's `group_column`. The scan reads Kaggle's own files past the vault's
  redirect, and it never fails a round.

## 0.4.43 — A queued submission goes only while its offer says yes (2026-12-27)

- **The submission queue sends a round only while its offer says yes.** On 27 Dec,
  S6E12's R14 was submitted to Kaggle 2.5 minutes after its offer had been cleared to
  "no", and R15, which was approved, was never sent. Two approvals had landed in the
  same second, and nothing kept their writes apart. Each one read the queue and the
  questions, added its own change and wrote them back, so the second write dropped the
  first: R15's queue item and R14's recorded yes were lost. The queue then never looked
  at R14's offer again before sending it. Now:
  - Answers, offers and the queue are changed under one project lock (threads and
    processes). Two approvals in the same moment both land.
  - Before sending, the queue checks that the round's offer is answered yes. A round
    whose offer is open, answered no, dismissed or missing is taken out unsent, with an
    alert saying why and to approve it again.
  - A "no", or clearing old offers, takes the round out of the queue at once.

## 0.4.42 — Every round says whether it was copied, blended or our own (2026-12-27)

- **Provenance (roadmap 2.1).** Until now, where a round came from was free text the
  proposer wrote (`source_credit`). Only a script outside ResearchForge read it.
  ResearchForge now records it itself, from the path that made the round:
  - `public_rerun` for a public notebook run through `propose-from-kernel`;
  - `public_blend` for a round that attaches other public notebooks' outputs;
  - `own_change` for everything else.
  This applies to `execute-round`, `run-parallel` and the autonomous loop. Each round
  also gets a lineage: clean own, or building on public work through any parent or a
  round it names ("on R128"). A hand-written patch whose credit names a public
  notebook still counts as building on it.
- **Older rounds are tagged from their credit text.** These are the rules benchmarks
  corrected on real logs in early December, moved into ResearchForge. Replayed
  read-only on all 11 projects in the workspace, they give that script's numbers
  exactly. Enveda: 188 rounds, 161 credit public work directly, 181 build on it, 7 are
  clean own. Squares: 339 / 271 / 339 / 0. R184 is a copy of cosmorin's notebook; R62
  is an own change on public lineage.
- **On the dashboard,** each round in Runs carries a badge: `copied`, `blend`,
  `credits public`, `own · on public` or `own`. The round's detail spells it out and
  says whether it was recorded when the round was made or read from older credit text.
  Text can't tell a copy from an adaptation, so backfilled rounds say "credits public".
- **Repository mode: outside code and its licence go in the PR.** A plan entry can set
  `source:` (a PR, a library, a paper's code) and `licence:` (or `license:`). A source
  without a licence is refused at import; write `unknown` when the licence isn't
  stated. An experiment that edits an evaluation file the contract unlocked (4.2) is
  recorded as a `validation_fix`. `ship` adds a "Where the change came from" section
  to the PR body for the winner and every experiment it builds on.

## 0.4.41 — A bare list of hypotheses from a local model is taken as the list (2026-12-26)

- **One more shape a small local model writes.** On the own-knowledge path (no papers,
  no API key), qwen3:8b answered with the list of hypotheses itself
  (`- hypothesis_id: …`) instead of `hypotheses:` above it. The reply was refused with
  "hypotheses YAML must be a mapping at the top level" (benchmarks, 26 Dec). A list of
  mappings is now taken as that list, on both synthesis paths. Prose or anything else
  is still refused with the same message.

## 0.4.40 — Unquoted arXiv ids no longer block a local model's hypotheses (2026-12-26)

- **Paper ids stay exactly as written.** With 0.4.38's colon fix in place, benchmarks'
  real qwen3:8b run (26 Dec) parsed the YAML but still imported no hypotheses. The
  model wrote arXiv ids unquoted (`1907.02046`), so YAML read them as numbers and
  `supporting_paper_ids` refused them. That happened on both the grounded
  (`synthesize --from-results`) and the own-knowledge paths, so 0 rounds ran.
  Converting the number back can't work: `2401.00010` would come back as
  `2401.0001`. Now the values under `paper_id`, `paper_ids`, `supporting_paper_ids`,
  `contradicting_paper_ids` and `arxiv_id` are read as the text written, trailing zeros
  and version suffixes included. This applies to the model's replies and to every
  imported artifact. Every other field keeps YAML's own types.

## 0.4.39 — A round can't change how its results are judged (2026-12-26)

- **Guarded evals (roadmap 4.2).** A repository experiment that edits the files that
  judge it is rejected before anything runs, even when its contract leaves everything
  else editable.
  - **Always guarded, in any folder:** `conftest.py`, `sitecustomize.py`,
    `usercustomize.py`, `pytest.ini` and `.pth` files, because each one runs before or
    around the tests. The published BenchJack exploit is a `conftest.py` whose hook
    marks every test as passed. Before this release, on ResearchForge's own repo as
    its scan suggests, it could sit in `src/` (editable) and pass the guard. Now it's
    rejected.
  - **The files the evaluation commands run are guarded too:** `python bench.py` →
    `bench.py`, `python -m tools.score` → `tools/score.py`, `pytest tests/test_x.py` →
    `tests/test_x.py`. The exception is a file the contract names as editable: there
    the command runs the code being improved. Spooky's `python train.py` is one,
    since every round edits `train.py`.
  - **The approved way to change validation.** List the file under the contract's new
    `permissions.unlocked_paths` and re-approve the contract. Rounds can then change
    it, but experiments wait for a fresh baseline (`researchforge baseline run`), so the
    old score never stands in for the new validation. Rounds can never edit the
    contract itself.
  - **No false alarms.** All 2,102 patches in the 13 Spooky benchmark projects (2,213
    changed files) replay without one hit. The Enveda project's `benchmark.py` is
    rejected for an idea round and goes through only once unlocked.
  - **Kaggle notebook rounds:** the scorer a round can't edit is the vault (0.4.31,
    Kaggle's own metric code). Run-time tampering, such as writing into the grader's
    folder while a round runs, is roadmap 4.3.

## 0.4.38 — A local model's hypotheses no longer fail on one unquoted colon (2026-12-26)

- **Small local models can drive a round.** In YAML, a plain value can't contain
  ": ". Large models quote such values; 8–14B local models often don't. On a free
  Kaggle run with `RESEARCHFORGE_LLM=ollama/qwen3:8b`, the model wrote
  `rationale: From the model's own knowledge, not a retrieved paper: Quantization
  reduces …` unquoted. The strict parser rejected the whole batch, so the round got
  no hypotheses (found by benchmarks, 26 Dec). The colon was ResearchForge's own: the
  prompt asks every idea without a paper to start with that label.
  - **The fix.** The model's YAML for the landscape, the hypotheses and experiment
    plans is still parsed strictly first. Only if that fails, every plain `key: value`
    line whose value holds a ": " (or a " #", which YAML reads as a comment) is quoted,
    and the YAML is parsed again. Anything it can't repair fails with the original
    error.

## 0.4.37 — A final-pick assistant suggests which two submissions to select (2026-12-25)

- **Which two submissions to select as finals (roadmap 1.7).** Kaggle scores the
  finals on the private set, and the public best is often a lucky draw. Our ARC-AGI-3
  finals were picked by public score: 32.51 public, 25.02 private. Every new public
  best after a baseline reproduction (21.06 public, 29.18 private) had beaten the
  previous one by less than the leaderboard's own noise, which was sd 4.27 from the
  same configuration submitted five times.
  - **Pick 1, best first:**
    1. the best vault score, keeping the least tuned among ties within the vault's
       noise;
    2. otherwise, with the leaderboard's noise known (repeat submissions, or the
       shake-up meter's vault-scaled measure), the last new public best whose gain
       beat that noise; every later "best" is flagged as a public-only gain;
    3. otherwise the best public score, saying the noise isn't measured.
  - **Pick 2** is the same choice among the other families (a round's lineage in the
    experiment log, else the description's version tag or words), so one wrong idea
    can't sink both finals. When every submission is one family, it says there is
    nothing to hedge with.
  - **Where it shows:** the Submissions page (Suggested finals), the new
    `researchforge kaggle final-picks <competition>` command, and one alert 48 hours
    before the deadline. It only suggests: you select the finals on Kaggle.
  - **Replayed on real submissions lists:**
    - **ARC:** pick 1 is the baseline reproduction, 29.18 private (the real finals:
      25.02). The four later bests, 22.91 to 32.51, are flagged as luck.
    - **Enveda:** with a noise of 0.01–0.02 (the roadmap's estimate is ~0.02), the
      picks are R80 and R184. That's 0.370 for the finals and 0.367 for the hedge:
      the hedge costs 0.003.
    - **Enveda, smaller noise:** at 0.005 the 0.509 to 0.524 jump counts as real, and
      the hedge (R172) costs 0.006.
    - **Enveda, historical data:** it has no noise measure (no repeats, no vault), so
      the rule falls back to the public best and says so.

## 0.4.36 — A shake-up meter for each live competition (2026-12-25)

- **A clear fix when Python can't make virtual environments.** On Debian, Ubuntu
  or WSL without the `python3.X-venv` package, `python -m venv` fails with "ensurepip
  is not available". `researchforge demo`, the first command new users run, then
  stopped at the baseline with only "see venv_create_stderr.log". That was found by
  benchmarks on a stock image. Now the failure says `sudo apt install python3.X-venv`
  for the Python in use, and `researchforge doctor` checks for it up front (a new
  required `venv` check).
- **Colab rounds download the data with a current `kaggle`.** A fresh Colab VM can
  carry an old `kaggle` (2.0.2 on 25 Dec) that Kaggle's current download service
  refuses (401), and the round installed it without upgrading. It now installs
  `kaggle>=2.2`. Found by benchmarks' real free-Colab run of the 0.4.34 vault, which
  passed: vault 0.8362 ± 0.0015 on 104,574 held-back rows (Kaggle's own ROC AUC code),
  against the round's CV of 0.8338; the submission had exactly the 299,867 test rows;
  the competition files came back byte-identical (md5 before and after); nothing left
  the VM.
- **A shake-up meter for each live competition (roadmap 1.6).** The public leaderboard
  scores only part of the test set, and the private board decides the competition.
  When the top teams sit closer together than a public score's own noise, their order
  is mostly chance. The meter reads the public board's top entries (team names and
  scores, nothing else) every 12 hours. It shows on Home under Best and on the
  Submissions page, for example: "top 10 within 0.0007, lead 0.0000, noise ≥ 0.0009:
  expect movement at the private reveal".
  - **Where the noise comes from**, best first: the same round submitted more than
    once; the vault's measured noise scaled to the public board's size; or, for a
    0–1 score, the most it can vary on the public rows.
  - **Honest about what it can't know.** Kaggle's pages often don't state the public
    share (none of S6E12, Name-that-LLM or Enveda do). The vault then gives only a
    floor: the least the noise can be. A spread inside it means movement is coming
    whatever the share, but the meter never claims "the order will hold" from a
    floor. With no measure at all, it shows the spreads and says the noise isn't
    measurable yet.
  - **No split, no shake-up:** for a competition like Santa, the public order is the
    final one.
  - Checked against the live boards: S6E12's top 10 sit within 0.0007. Its vault
    noise from the 0.4.31 acceptance kernel (0.0015 on 105,388 rows, 299,867 test
    rows) puts a public score's noise at 0.0009 or more: expect movement.

## 0.4.35 — No local copy of a submission once Kaggle has scored it (2026-12-25)

- **No local copy of a submission once Kaggle has scored it.** A submission file
  holds our predictions and the test set's row ids. On the user's yes (25 Dec), the
  monitor now deletes a round's file as soon as Kaggle has a public score for it. The
  round keeps its score, the file's path and when it was deleted.
  - **Code competitions keep no copy at all.** Kaggle submits the notebook version
    itself, and only the file's name is needed, so the file is deleted the moment a
    round is collected. The round stays submittable.
  - **Rounds never submitted keep their file**, so they can still be offered.
  - On the user's machine this clears 237 files (2.3 GB, 2.15 GB of it quantum's
    zipped submissions) on the first monitor cycle after the upgrade. 55 unsubmitted
    rounds keep theirs.

## 0.4.34 — Colab rounds get the vault score too (2026-12-25)

- **Colab rounds get a vault score (roadmap 1.5c).** Since 0.4.31 only Kaggle notebook
  rounds had one. A Colab round downloads the competition into `/content/rf_data` on
  the VM and runs there, reading files by name.
  - **How it works there.** The vault moves the competition's own train, test and
    sample files aside, out of the round's folder, and puts its versions in their
    place: the training file without the vault rows, and the test file with them,
    without labels. However the round reads the files, it gets the vault's versions.
    Afterwards the vault rows come out of the submission, are scored, and the
    originals go back. Only the score line leaves the VM, as on Kaggle.
  - **The same rules as Kaggle rounds:** the same seed, so the same rows are held back
    whichever compute a round runs on; the same metric routes; the same "didn't hold"
    keep rule and gap pause. A round that reads the set-aside originals is marked
    "contaminated" and decides nothing.
  - **Safety.** If a Colab round crashes, the vault rows still come out of its
    submission and the originals still go back.
  - Tested with the real Colab wrapper over made-up data in a local process (only the
    VM replaced). A run on a real Colab VM is still to do: it spends Colab units, so
    it waits for the user's yes.

## 0.4.33 — The loop's decisions use the vault score (2026-12-25)

- **A new best has to hold up on the vault (roadmap 1.5b).** Since 0.4.31 every Kaggle
  round gets a vault score: training rows no round trained on, scored inside the
  notebook. Now the loop acts on it.
  - **Not kept when the vault contradicts it.** Say a round beats the current best
    round locally, but its vault score is lower than that round's by more than the
    noise. Then its gain didn't hold. The round isn't kept, can't become the best
    round, and isn't offered for submission. The dashboard shows "didn't hold" next
    to its vault score, with the numbers.
  - **A tie is not a contradiction.** A gain too small for the vault to tell apart is
    kept on its local score, marked "within vault noise". Otherwise a competition
    where gains are a few ten-thousandths (S6E12) could never move.
  - **The loop pauses when the gap grows.** Say the gap between the local and vault
    scores grows over the last three rounds measured on the vault, by more than twice
    the vault's noise in all. Then the local validation is drifting. Auto-run pauses,
    "fix the local validation" goes to #1 in Up next with the numbers, and one alert
    is sent. It's the vault's counterpart of the calibration gate, without spending a
    submission to find out.
  - A contaminated or unmeasured vault never drives any of these decisions.
  - Checked on copies of the user's 7 Kaggle projects: with no vault history yet, the
    best round is identical to 0.4.32's in every one, and the gap gate stays quiet.

## 0.4.32 — Public notebooks' outputs stay on Kaggle (2026-12-25)

- **Public notebooks' outputs stay on Kaggle.** `pull-kernel`, which the loop uses to
  read or port a public notebook, downloaded the notebook's whole output folder by
  default, whatever the compute. Those folders held Python packages the notebooks
  installed, caches, and copies of competition files: 55 GB across the projects,
  53 GB for Enveda alone, with 30 copies of a `test.parquet`. Nothing in
  ResearchForge reads them, because a round built on a notebook attaches its outputs
  on Kaggle. Now `pull-kernel` gets the notebook's code and metadata only, unless the
  project computes locally and its data policy allows local copies. `--outputs`
  doesn't override that for Kaggle or Colab compute, and a project without a data
  policy counts as remote. The existing output folders were deleted on the user's
  machine.

## 0.4.31 — Every Kaggle round gets a vault score, measured inside the notebook (2026-12-25)

- **Every Kaggle round gets a vault score (roadmap 1.5, first part).** The loop tries
  hundreds of changes against its own validation, so over time a better local score
  stops meaning a better model: Name-that-LLM's R91 scored 0.735 locally and 0.46 on
  Kaggle. The vault is a fixed slice of the training rows that no round trains on.
  - **Inside the notebook, never on your machine.** Each round's script is wrapped.
    Before it runs, the vault rows leave the training file and their features join the
    test file without labels. The round trains and predicts unchanged. Afterwards the
    vault rows are taken out of the submission again and scored. Only the score, its
    noise (a bootstrap spread) and how it was measured come back in the log: not the
    rows, the ids or the predictions. The same rows are held back in every round,
    chosen from each row's id and a seed kept in the project's `vault.json`.
  - **The competition's shape.** Whole groups when a group column is set, the latest
    stretch of time when the test set comes after the training set, random rows
    otherwise. 20% of the rows under 10,000, 10% over a million, 15% between.
  - **The competition's metric.** Kaggle's own scoring code first: the "Kaggle
    Competition Metrics" notebook of the same name, code only (S6E12 uses
    `metric/roc-auc-score`). Then a standard metric of that name, then one written by
    ResearchForge from the evaluation text, marked with * on the dashboard.
  - **What each round shows**, in a new Vault column on Runs, in the round's details
    and under Best on Home: the score ± noise; "exact score" for a competition with no
    labels to hold back (Santa, Squares, quantum circuits); "not measured" for a blend
    of other submissions; "contaminated" (struck through, never used for decisions) for
    a round that attaches other notebooks' outputs or Kaggle Models, or that read the
    original training file.
  - **Safe for submissions.** If the vault rows can't be told apart in a file (ids
    rewritten, say 123 as 123.0), that file is removed, so it can never be submitted.
    When Kaggle reruns a code competition's notebook on its hidden test set, the vault
    switches itself off.
  - **Checked on a real Kaggle notebook** (S6E12, a quick generic model): vault
    0.8333 ± 0.0015 on 105,388 held-back rows (15% of 699,689), scored with Kaggle's
    own ROC AUC code, against the round's CV score of 0.8285. The round trained on
    594,301 rows. Only the log and the submission came back, and the submission had
    exactly the 299,867 test rows.
  - Next: the keep rule, the loop's pause and submission offers use the vault score;
    agent competitions get held-out seeds; Colab rounds get the vault too.

## 0.4.30 — A paused loop says why and offers Resume where you start it (2026-12-25)

- **A paused loop offers Resume where you start it.** Resume was only on the Steer
  page. On Automation, Start now answered just "not starting: the loop is paused",
  and Home said "Paused" with no way to continue. On 25 Dec, name-that-llm (paused by
  the calibration gate) and the gaming agent (held since 3 Dec) could not be started
  from either page. Now the Automation card opens with why the loop is paused, since
  when, and a Resume button. The auto-run panel shows Resume in place of Start now, and
  the Home row has Resume under the reason.
- **The refusal says why and how to resume.** "Not starting" now gives the pause
  reason, and says to press Resume on the dashboard or run
  `researchforge kaggle resume <competition>`.

## 0.4.29 — Home shows what each live competition is doing; the bell shows every competition's updates (2026-12-25)

- **Home has one row per live competition.** Home used to open with five counters, a
  long "what to do next" list, recent activity and a card for every project, copies
  and finished demos included. Now each live competition gets one row: its best score
  (and the last submission), what it is doing now (running a round, paused and why,
  waiting for your answer, or watching Kaggle), its latest news, and what comes next.
  Questions, the submission queue and offers stay above. Recent activity, idle
  projects and ended competitions are folded away below.
- **The bell has an Updates tab.** Every alert the watchers send (a better public
  notebook, a scored submission, a stopped auto-run) now shows there, grouped by
  competition with the newest first. The bell used to list only questions, so a
  competition with none, such as Santa or Squares in Squares, never showed its news.
  The tab also says how many alerts reached only the page, because the phone gets a
  few an hour at most. "New" counts only updates from the last day.
- **Ended competitions are marked "ended".** Enveda and Gemma closed in December but
  still showed among the live competitions as "paused". They are now in their own
  "Ended" group in the project list and in a folded section on Home, and their
  questions stay off the bell.
- **An ended competition stops sending a daily briefing.** After the deadline the
  watcher also stops the morning briefing and the idea gathering (the idea pool and
  arXiv checks). S6E11, Enveda and Gemma had sent "0 experiments, 0 improved" every
  morning. The close report still announces itself once.

## 0.4.28 — Repository projects check the quick screen against the full benchmark; an update no longer knocks out the dashboard (2026-12-25)

- **An update no longer knocks out the dashboard.** At the 0.4.27 upgrade, the monitors
  saw a 0.4.26 dashboard running older code and stopped it, while it was already
  restarting itself. Several monitors did this at once, and no dashboard came back up.
  Now only a dashboard from before 0.4.26 is restarted from outside, because those can't
  restart themselves. Any dashboard that reports a version restarts on its own, and a
  lock lets one process at a time restart it.
- **Repository projects check that the quick screen ranks experiments like the full
  benchmark.** Every variant is screened first, and the clearly worse are rejected before
  a full run. That throws away good variants if the screen orders them the other way.
  This is the repository side of the calibration gate (roadmap 1.3).
  - **`researchforge audit`:** a "screening vs full" check reports the Spearman rank
    agreement over the experiments that ran both (3 or more). It's a warning when they
    disagree, because the full score itself isn't wrong. Your insurance demo's screen
    agrees: 0.88 over 8 experiments.
  - **Repository auto-run** pauses, with one alert, when the screen ranks variants the
    opposite way (agreement 0 or below over 3 or more experiments). Only you resume it,
    and it fires again only on new experiments.
- **The audit no longer counts identical repeats as a noise measurement.** A baseline
  that scores exactly the same every run (a fixed seed) shows a spread of 0. That's
  noise not measured, not no noise. The audit had counted it as measured and called the
  insurance demo "trusted". It now says so and points to `row_scores.json`.

## 0.4.27 — A dashboard restarted by a monitor runs that monitor's code (2026-12-25)

- **A dashboard restarted by a monitor runs that monitor's code.** A monitor that runs a
  checkout puts it on its own Python path, which a child process doesn't inherit. So when
  0.4.26's monitors restarted the user's 2 Dec dashboard, the new one loaded the installed
  copy, 0.4.25. A second monitor then corrected it, about two minutes later. A background
  dashboard now starts with the starter's own ResearchForge first on its path.

## 0.4.26 — The dashboard restarts on its own when ResearchForge is updated (2026-12-25)

- **The dashboard restarts on its own when ResearchForge is updated.** The background
  dashboard runs for weeks, and Python keeps the code a process started with, while the
  page itself is read fresh from disk. So after an upgrade the page was new but the server
  behind it was old. On 25 Dec, a dashboard started on 2 Dec answered a submission approval
  with the old "another submission is being sent; wait for it to finish". 0.4.25 queues
  that approval instead.
  - **Now:** the dashboard checks every 30 seconds whether ResearchForge's files changed.
    If they did, it finishes open requests, frees its port and starts again in place on
    the new code. The page reloads itself when the server restarts.
  - **Dashboards started before this release** can't notice an update themselves. So the
    first new code that runs after an upgrade restarts them: a monitor restarting on new
    code, or `researchforge dashboard`. It restarts an older background dashboard in the
    folder it ran in. One started in a terminal is left alone, with a note to restart it.
  - The dashboard's health check now reports its version.

## 0.4.25 — Approve a submission any time and RF sends it when Kaggle can; clearer notifications (2026-12-24)

- **Approve a submission any time: RF sends it when Kaggle can take it.** Kaggle takes a
  submission only when today's limit has room, nothing else is being sent, and, on
  competitions that score one at a time, the last one has its score. Approving at the wrong
  moment used to fail and leave the question open, so you had to come back and approve
  again. Now such an approval goes into a per-competition queue and the question closes.
  - **The monitor sends queued rounds** in the order you approved them, one at a time, as
    soon as Kaggle is ready. Daily-limit and still-scoring waits are checked without
    calling Kaggle.
  - **A refusal that waiting won't fix** takes the round out of the queue, and the alert
    says why. The rounds behind it stay queued.
  - **When the competition ends,** what's left is cancelled, with an alert.
  - **Only your own "yes" puts a round in the queue.** Cancel one before it's sent from the
    dashboard, or with `researchforge kaggle queue <slug> --cancel R`.
- **Notifications are easier to act on.**
  - The dashboard's Home and the For you panel's Submit? tab show the queue: each round's
    place and what it's waiting for, plus the last results.
  - An error toast now stays until you close it, and its text can be selected and copied.
    It used to vanish after 9 seconds while you were reading Kaggle's reason.
  - A competition with several offers older than 7 days gets one button to decline them
    all, as "Don't submit" would.
  - The approve and wait texts now say that an approval queues rather than fails.

## 0.4.24 — Offers Kaggle would refuse for their datasets are withdrawn, with a fix round; answered cards leave the panel (2026-12-24)

- **Submission offers that Kaggle would refuse for their datasets are withdrawn, with a fix
  round.** Some public datasets hold only a pointer to files kept elsewhere. Name That LLM's
  `jamesliebel/glm53-*-mirror` datasets are a 98-byte README each: their owner turned them
  into pointers on 30 Nov and deleted the earlier version. Kaggle calls these
  "non-versioned" and refuses a code-competition submission from any notebook that uses
  one. Pinning a version can't help, and nothing in Kaggle's API marks them beforehand.
  - **What happened:** rounds using them were accepted up to 30 Nov 09:06 UTC (R138, R149).
    Since 14:33 that day Kaggle refused them 23 times (R157–R178), each time on an approval,
    while the offers stayed open.
  - **Now:** RF learns the datasets from Kaggle's refusal, which names each one, including
    refusals recorded before this release. Then it:
    - withdraws every open offer whose round attaches one, saying why;
    - queues one fix round at #1 in Up next, to make the same notebook without them
      (offered only after a passing `FIX_CHECK`);
    - refuses up front, sending nothing, if such a round is approved anyway;
    - tells every later round not to attach them.
  - **On Name That LLM's real files:** all 14 open offers use them and are withdrawn, and a
    fix for R159 is queued. A round that uses none of them keeps its offer.
- **Answering in the dashboard's For you panel no longer leaves the card behind.** Enter in
  a card's comment box sends the card's default answer ("Don't submit" on a submission
  offer). But the cursor stayed in the box, and the panel never redraws while you type, so
  the answered card stayed. A second Enter then failed with "no open question". The answer
  now takes the cursor out of the box so the panel redraws. A question already answered or
  withdrawn elsewhere now says so and refreshes, with no error.

## 0.4.23 — A finished Kaggle competition gets a close report (2026-12-24)

- **A finished competition gets a close report.** Once a Kaggle competition has ended and
  shows private scores, the monitor writes `close_report.md` into the project folder. It
  answers five questions from `submissions.json` and the experiment log (read-only):
  1. Were the finals the best private picks?
  2. Did public rank predict private rank, overall and within the crowded top (the best
     40%; read only with 8 or more)?
  3. Which kinds of rounds held up?
  4. Whose work was the final score?
  5. How did RF's own line do on both boards, against its local score?

  Proposed lessons go in `proposed_lessons.yaml`, in the ledger's format, all
  `status: proposed`; nothing is filed without your yes. It sends one alert, and it's
  rewritten quietly when more private scores arrive. `researchforge kaggle close-report
  <slug>` writes it on demand.
  - **Who counts as having done a round:** the first item of its credit. An RF round, or
    RF's own notebook with a parent, is RF's change even when it lists public work as an
    ingredient. Someone else's notebook is public work, even with a parent round. "Fix
    R161: rerun …" takes R161's side.
  - **Competitions that closed earlier get theirs too**, written before the monitor's
    after-the-end cut-off.
  - **Enveda (closed 14 Dec), reproduced from its two files to match the hand
    post-mortem:**
    - both finals 0.532 public → 0.370 private, the best private of all, and both public
      work;
    - public/private Spearman 0.812 over 47, and 0.174 within the best 18;
    - RF's own line, R62–R87 (8 rounds): 0.206 public, 0.205 private, about 0.93 locally,
      never above 0.208 private;
    - the gate point is R87, the first own submission Kaggle received (19 Nov 09:56 UTC),
      not R61, which was never submitted.
  - **Gemma (closed 2 Dec):** RF's own work made the final (0.170 private). Its own line
    scored about 0.45 locally against 0.146 public and 0.136 private. With 4
    submissions, its top is too small to read.

## 0.4.22 — Noise bars: a gain must clear two noise floors to count (2026-12-24)

- **Noise bars: a gain must clear two noise floors to count.** 0.4.17 made a Kaggle round
  that prints `SCORE_SPREAD:` count only gains beyond its spread. This takes the rule to
  the rest:
  - **Repository experiments:** one that beats the baseline by no more than two noise
    floors is now "within noise" (flag `within_noise`), not kept. With the metric gate
    off, it's kept for validation, as before. The floor is the larger of:
    - the baseline repeats' spread (`baseline run --n-runs 3`);
    - the standard error over eval rows, when the benchmark writes `row_scores.json`
      next to its result (one score per row; the metric is their mean). That's what a
      bootstrap over the rows estimates, and it's nonzero even when a fixed seed makes
      every repeat identical.

    With neither measured, judging is unchanged.
    - **Spooky's baseline, run three times on Kaggle CPU by the benchmarks chat:** 0.35722
      each time (a fixed seed), so the repeats give a spread of 0.
    - Its `row_scores.json` (3,916 held-out rows) gives a floor of 0.0110.
    - So a Spooky change must beat the baseline by more than 0.022 log loss to count.
  - **The leaderboard:** `researchforge audit` measures Kaggle's own noise from repeat
    submissions already made: the same round submitted again, or the same version tag
    ("v5"). It takes the widest spread of any configuration submitted 3 or more times,
    and labels each later new public best as within or beyond two of those. Nothing is
    ever submitted to measure noise.
    - **ARC-AGI-3:** v5's five public scores (31.66, 21.75, 32.51, 27.26, 28.24) give a
      spread of 4.27.
    - Every new best at that level from 4 Oct on is noise. That includes v5's own first
      jump, 23.97 to 31.66 (private 36.30 to 24.65), and 30 Oct's 32.51 (private 25.02).
    - The 1 Oct jump from 3.86 is at a level the repeats never measured, so it isn't
      judged.
    - Pooling with v6's quieter repeats would have given 3.6, which is why the widest
      spread is used instead.
  - The baseline skill asks a benchmark whose metric is a mean over rows to write
    `row_scores.json`.

## 0.4.21 — A Kaggle loop pauses when its local scores stop predicting the leaderboard (2026-12-24)

- **A Kaggle project stops planning ideas when its local scores stop predicting the
  leaderboard.** Every idea round is kept or dropped on its local score; when that
  score measures something Kaggle doesn't, every later decision is noise. Enveda's first
  own rounds read 0.931–0.936 locally and 0.200–0.208 publicly, and the loop went on
  planning against the local score for weeks. Now the monitor checks the rounds that
  have both scores, every few minutes with the submission checks, and the calibration
  gate fires on:
  - **a level gap, from the first such round:** local and public differ by more than
    leaderboard noise could explain (over 0.15 on a 0–1 score, three times the widest
    error bar on a public set of 100 rows or more; 10% of the score otherwise);
  - **rank disagreement, from 3 rounds on:** a better local score didn't mean a better
    public one (Spearman 0 or below), unless the local scores barely differ.

  It pauses auto-run (only you resume it), puts "fix the local validation" at #1 in Up
  next with the numbers and what to check (`researchforge audit` first), and sends one
  alert. While the loop stays paused, more disagreeing rounds are only recorded; after
  you resume, only a round it hasn't seen fires it again. Replaying Enveda's records in
  submission order, it fires on the very first own submission (R87, 19 Nov 09:56 UTC:
  0.9364 locally, 0.2000 public) with one alert for the whole batch of four. On the live
  projects it fires for Gemma (R14: 0.40 locally, 0.17 public; 5 of 6 rounds) and Name
  That LLM (R91: 0.7351 locally, 0.4600 public; 3 of 7), and not for Santa, Quantum or
  S6E12.

## 0.4.20 — The leak scan checks the split on its rows, from a split manifest (2026-12-23)

- **`researchforge audit` checks the split on its rows, from a split manifest.** Reading
  the code finds the pattern; the manifest counts it. A benchmark that writes
  `artifacts/split_manifest.json` (held-out and training ids, any group columns, and
  optionally the table they come from; `researchforge.split_manifest` writes it, or
  write the same JSON by hand) gets a "split data" check:
  - **group overlap:** the share of held-out groups that also have training rows.
    Enveda's split code, run on the competition's synthetic training file: 100 of 100
    held-out structures still in the library; with whole structures held out, 0.
  - **the same row on both sides.**
  - with the table (CSV; Parquet when pandas is installed): **near-duplicates**, compared
    with how often training rows repeat each other; **a target copied into a feature**;
    and **a feature that tells the two sides apart** (AUC 0.75 or more is a warning).
  - nomad2018's training file repeats lattice features with different targets: 62.1%
    of held-out rows repeat a training row, as do 61.5% of training rows among
    themselves, so it passes. Spooky passes with nothing in common across its split.

  The baseline skill now asks a benchmark that holds data out to hold out whole groups
  and to write the manifest. `--manifest PATH` points the audit at another file.

## 0.4.19 — researchforge audit: can the local score be trusted? The event trail is now researchforge trail (2026-12-23)

- **`researchforge audit`: can this folder's local score be trusted?** Point it at a
  folder (`researchforge audit path/to/folder`, or run it inside one). It needs no
  project, reads a project's records read-only if there is one, and changes nothing.
  Four checks, each saying what it found and how it knows:
  - **Split code.** It reads the Python split code for a held-out row per group (one
    spectrum per molecule, one visit per patient) whose group keeps its other rows on
    the training side. When the score also compares each guess with that group key,
    the held-out answer can simply be looked up. On our own Enveda project it points at
    `benchmark.py` line 56 (`groupby("inchikey14").head(1)`), line 58
    (`pool_mask = ~val_mask`) and line 80 (scored against `inchikey14`). A split by
    group passes. It reads code, not data, so it can't rule out every leak.
  - **Local vs leaderboard.** For each round with both a local score and a public
    one, a gap over 0.15 on a 0–1 score (three times the widest error bar on a public
    set of 100 rows or more) means the local score measures something Kaggle doesn't.
    Enveda: all 7 such rounds, from R87's 0.9364 locally against 0.200 publicly.
    Santa, Quantum and S6E12 agree; Gemma and Name That LLM don't.
  - **Noise.** The run-to-run spread from baseline repeats and validation re-runs
    already recorded, or "not measured".
  - **Grader safety.** Whether the contract lets an experiment change its benchmark
    script, its result file or its tests.

  It ends with a verdict on the local score: not trusted when any check finds a
  problem, trusted when the leaderboard agrees on 3 or more rounds (or, for a
  repository, when the split, the grader and the noise all check out), and unknown
  otherwise. The repository checks are a preview until they're tried on an outside
  repository. `--json` gives the same report as data.
- **The project's history is now `researchforge trail`.** `trail log` and `trail export`
  are what `audit log` and `audit export` were. The old names still work in this
  release and print where they moved.

## 0.4.18 — Temp-folder demos on the dashboard, the public-leaderboard share in submission questions (2026-12-23)

- **The dashboard no longer opens empty after a demo in a temporary folder.** Run
  `researchforge demo` in a temporary folder (`cd $(mktemp -d) && researchforge demo`),
  open the dashboard from any other folder, and it listed nothing: temporary folders are
  never added to the project registry (#67), and the demo writes nothing outside its own
  folder. The demo now leaves a marker in its own `.researchforge/` folder, and the
  dashboard looks for it up to two folder levels down in the system's temporary folders
  (rescanned at most once a minute, about 75 ms on a Mac with 16,800 files there). The
  demo is listed with its runs and a note saying it is in a temporary folder that the
  system deletes sooner or later; it disappears with the folder, so nothing goes stale as
  in #67. `hidden_roots` hides it like any project. An empty dashboard now says where it
  looked and why a project can be missing, instead of a page of zeros.
- **A submission question says how much of the test set the public leaderboard scores.**
  How far a public score predicts the final one depends on how much of the test set it
  covers (on Enveda, the public order of the 18 best submissions said almost nothing about
  their private order: Spearman 0.17). Kaggle's API doesn't give participants the share, so "Submit R21 to Kaggle?" now quotes the sentence from the competition's own
  pages that states it, naming the page, or says "unknown" when no page does. It is never
  guessed. Of the ten competitions running here on 23 Dec, two state it: Gemma 4
  Developer Agent ("evenly divided between the public and private splits") and Santa 2026
  ("There is no public/private leaderboard split"); the other eight say "unknown". The
  pages are read once per competition and kept for a week.

## 0.4.17 — Gains inside the noise don't count, Kaggle CPU rounds, a per-run cost ledger, Colab stops after sleep (2026-12-23)

- **A Kaggle gain inside the score's own noise no longer counts as an improvement.** A
  round was kept, and offered for submission, if it beat the reference by any amount. The
  quantum-circuit project scored every round under one fixed verifier salt, while Kaggle
  scores under secret salts: R8 looked better than R7 locally and was worse on Kaggle
  (33.64306 against 33.64340). A round whose score moves between evaluations now scores
  itself several times and prints `SCORE_SPREAD: <standard deviation>` under the score. It
  then counts as an improvement, and as the new best to offer, only by more than that
  spread; a gain inside it is reported as "within noise". Rounds that print no spread are
  judged as before. A notebook's own "± 0.002" is not read as the spread: that is usually its
  fold-to-fold spread, much wider than the noise in the mean, and would hide real small gains.
- **Kaggle CPU: Kaggle rounds that need no GPU no longer take a GPU session.** Kaggle runs
  only two GPU notebooks per account at a time, and every Kaggle round asked for a GPU, so
  Santa's optimizer and the quantum verifier held sessions they never used, and Playground
  R19 and quantum R3 were refused. `--gpu kaggle_cpu` (or `kaggle compute <slug>
  kaggle_cpu`, or the dashboard) runs rounds as Kaggle notebooks without a GPU, with the
  data still on Kaggle. They never count against the Kaggle GPU daily cap, the weekly quota
  pause or the wait for a free GPU session. A round that ports a public notebook naming a GPU
  machine keeps its GPU. Code competitions accept it, since a CPU notebook can submit too.
- **What an unattended run cost, in one place.** The launch history kept only the last 20
  launches, and a Kaggle launch stopped before it replied recorded no usage at all, so a
  benchmark run's total Claude spend could not be added up anywhere. Every auto-run launch,
  Kaggle or repository, now appends a line to `launch_ledger.jsonl`: start and end (UTC too),
  status, rounds, compute failures, minutes the computer slept, the ResearchForge and Claude
  Code versions, the model, and `RESEARCHFORGE_RUN_ID` when a harness sets it. The dollars
  are stored under what they are: `max_quota_estimate_usd` on a Claude plan (what the launch
  would cost at API prices, counted against the plan's quota, not money charged) or
  `billed_usd` with an API key; never a bare cost, and `null` with a reason when unknown. A
  launch with a call that recorded no cost is marked a lower bound.
  `researchforge kaggle cost <slug>` and `researchforge auto-run cost` list the launches with
  totals (`--since`, `--until`, `--run-id`, `--json`) and, for a time window, every metered AI
  call, including those of a launch killed before it wrote its line. A Kaggle launch cut off
  at its time limit is metered from Claude Code's own record of the session. Checked against
  the Spooky benchmark's 0.4.14 runs: ResearchForge's own metering sums each run to within the
  benchmark harness's one setup call (attempts 2 to 6 and seed3: $75.14 against the
  harness's $76.78).
- **A Colab VM no longer runs on for hours because the Mac fell asleep.** Two changes:
  - **Stop on waking.** The round's time limit was measured on a clock that stops while
    the Mac sleeps, so after waking the round had its whole remaining budget again, on paid
    Colab units. It is now also kept in wall-clock time: the first check after waking stops
    the round and says the VM ran on past the limit while nothing was checking.
  - **The VM releases itself.** A sleeping Mac can't stop anything, so each Colab VM now
    sets its own release timer when the round starts. 30 minutes after the round's time
    limit, measured on the VM's own clock, it asks Colab's runtime service on the VM to
    release it, as `google.colab.runtime.unassign()` does. The 30 minutes leave an awake Mac
    time to fetch the output first. A round ended this way has no output, says why, and is
    not run again, since that would spend the units the release saved. Tested on a free CPU
    VM: the session was gone within a minute, with nothing sent from the Mac. The call is
    the same for GPU VMs, but releasing a paid L4 this way hasn't been checked yet.

## 0.4.16 — Auto-run stops paying for a broken machine, measured Kaggle baselines, monitors stop crashing (2026-12-21)

- **Kaggle monitors no longer crash with "Too many open files".** Each read of a
  project's experiment log left its database file open: the code used
  `with sqlite3.connect(...)`, which saves changes but doesn't close the connection. On
  Python 3.14 an unclosed connection stays open until the garbage collector happens to run,
  which a mostly idle monitor rarely triggers. The open files built up to the 256 that
  launchd allows a background job, and the monitor crashed and was restarted, cutting that
  cycle's checks short. One monitor held its log open 96 times; the oldest crashed more than
  50 times since early December. Every database connection is now closed when its read or
  write ends, at all 33 places that opened one this way, plus the dashboard's two read-only
  reads. A new test reads a real experiment log 60 cycles in a row with the garbage
  collector off: before the fix it ended with 180 more files open, now with none.
- **Repository auto-run stops paying for ideas a broken machine cannot run.** Each round
  first re-runs your unchanged code (the screening baseline). When the remote machine had gone
  away, that run failed, nothing ran, and the loop logged "No improvement", left the plan
  "running" and its experiments "approved" for good, and paid the AI to plan the next idea. In
  two 12-hour benchmark runs this happened in 89 of 101 runs and 43 of 52; the run whose
  machine stayed up had none. Now:
  - the round says so: "did not run: Screening baseline failed (…)", and "this is the machine,
    not the idea", without counting it against the idea;
  - the plan stays approved and the next round runs that same plan again instead of paying for
    a new one, so its idea runs once the machine is back;
  - after 3 rounds in a row like that, across launches too, auto-run pauses and sends one
    high-priority alert. Nothing more launches until you check the machine and press Resume on
    the dashboard (or run `researchforge auto-run resume`).
  Replayed on those two runs' records, it pauses at run 15 of 101 and run 11 of 52, before the
  86 and 41 runs that followed; the healthy run never pauses. A round whose AI can't be reached
  at all ("Can't reach the API server … ENOTFOUND") counts the same way, not as a failed idea.
  A plan that never ran and can no longer run (planned against an older baseline) is dropped,
  and its idea can be planned again.
- **An auto-run launch says when the computer slept.** In the same benchmark, runs that seemed
  to hang for hours were a laptop with its lid closed: while it sleeps, its connection to a
  remote machine drops and nothing on it runs, so the log just went quiet. A launch now
  measures how long the computer slept and says so in its log, its summary and any alert
  ("This Mac slept 110 min during the launch.").
- **A Kaggle-compute project's baseline is measured, not read off a notebook's title.** With
  Kaggle compute, setup never ran the starting notebook: it took the number in a public
  notebook's title and showed it as the "Baseline CV score", which every round then had to
  beat. On playground-series-s6e12 that was 0.83906, from a title, where the notebook the
  project started from measured 0.836606. Now setup says the baseline isn't measured yet,
  shows a title's number only as what the title claims, and sets no target. The next round is
  asked to run the starting notebook unchanged, and its score becomes the baseline and sets
  the target, whether the round finishes at once or is collected later.

## 0.4.15 — Lost Kaggle outputs recovered, ended competitions stop, no guessed GPU quota (2026-12-14)

- **`ship branch` without a git name and email says how to set them, before doing any work.**
  It used to re-run the full pre-ship benchmark first and then stop with a long traceback,
  right after the demo suggests running it. Now it checks first and prints the two `git config`
  commands to run.
- **A Kaggle notebook round whose output download failed is no longer lost.** When a notebook
  ran to the end but downloading its output hit Kaggle's rate limit (HTTP 429), the round was
  closed as "no metric found in output files" and never looked at again, and its submission
  couldn't be offered. On Enveda, R172's valid `submission.csv` sat on Kaggle that way. Now:
  - a finished run whose output doesn't come back at all stays pending, and the monitor
    collects it again each cycle, for up to 48 hours, before closing it as Kaggle's failure;
  - before refusing to offer a notebook round for submission, ResearchForge looks in its Kaggle
    output for the submission file. If Kaggle can't be read just then, it says so instead of
    concluding there's nothing to submit.

- **Ended Kaggle competitions stop working on Kaggle and show as Ended.** Each project stores
  Kaggle's deadline, but nothing read it, so after a competition closed (Gemma 4 on 2 Dec) its
  monitor kept checking submissions every 15 minutes, watching public notebooks and launching
  auto-run, and the dashboard still offered Submit. Now, once the deadline has passed:
  - the notebook watcher and auto-run stop;
  - submission checks continue only while a last submission is still being scored, for up to 3
    days;
  - open submission questions are withdrawn with the reason;
  - `execute-round` refuses;
  - the dashboard marks the competition Ended, keeps its history read-only, and offers no
    Submit or Steer.
- **Kaggle auto-run waits for a free GPU session instead of pushing into a full slot.** Kaggle
  lets an account run only a few GPU notebooks at once and refuses the rest with "Maximum batch
  GPU session count of 2 reached" (Enveda: three refusals in 81 minutes on 7 Dec). After that
  refusal, auto-run and `execute-round` wait 30 minutes. Meanwhile they name this project's own
  notebooks still running, which the monitor collects as they finish, so nobody is asked
  whether sessions are stuck.

- **After `researchforge demo`, "What to do next" says to validate the winner.** It said
  `researchforge experiment run plan-001`, a step the demo had just done. Once a plan has run,
  the next step now follows from what it found: validate the run with a winner, or plan again
  when nothing beat the baseline.
- **`researchforge demo` leaves your Claude skills alone.** Run from a throwaway environment, it
  updated the skills in `~/.claude/skills`. The demo now touches nothing outside its own folder;
  your other ResearchForge commands still keep installed skills current.
- **Report and hub pages show the logo that ships with ResearchForge.** They read a copy in
  `~/.researchforge/`, which no install ever updated, so one machine kept showing the old logo
  with other companies' marks a week after the clean one shipped. The package now carries a
  small copy of the clean logo, and pages use it.
- **A demo run in a temporary folder no longer stays on the dashboard after the folder is
  gone.** Every command run inside a project added it to the hub's list, so a `researchforge
  demo` in a system temporary folder (a throwaway environment, a CI job) stayed listed after
  the folder was deleted. Projects under the system temporary folder are no longer added
  automatically; to list one, run `researchforge hub` from inside it. Projects anywhere else are
  listed as before. Thanks to @Gamttae, our first outside contributor (#74, fixing #67).
- **`gather-facts` no longer guesses your Kaggle GPU quota.** It reported "~30h/week" for every
  account, but Kaggle's weekly GPU quota varies by account and Kaggle doesn't publish what's
  left. Now the remaining quota is unknown (`quota_hours_remaining` is null), the reason points
  at kaggle.com/me/account, and when a round of this project was refused with "Maximum weekly
  GPU quota of N hours reached", it names that limit. On the dashboard's compute choice, Kaggle
  shows "GPU quota per account (see kaggle.com/me/account) · data stays on Kaggle" instead of a
  number of hours. Thanks to @Gamttae (#75, fixing #69).

## 0.4.14 — Auto-run builds on its best result, ideas beyond the papers, a GPU-quota pause (2026-12-09)

- **Repository auto-run builds on its best result.** In a 12-hour benchmark run (Spooky author
  identification, 0.4.12), the best result came in round 10 of 17 and nothing after it built on
  it. Instead the loop proposed 13 merges, none of which worked (the same pair 7 times), and
  spent its rounds on weaker branches, one of them an experiment it had rejected. Four fixes:
  - **When every idea on record has been tried on the best result, auto-run asks for new
    ideas for it** instead of going back to an older, weaker branch. (One more try of the best
    result's own idea, next to it, still comes first: that is how this run found its best.) If
    no new ideas come, it says so, carries on below, and doesn't ask again for that result
    until the idea list changes.
  - **Merges combine two different ideas only.** Two versions of the same idea, or a pair whose
    ideas some result already combines, are no longer proposed. A merge that fails is
    remembered, across auto-run restarts, and not proposed again.
  - **When two branches need the AI to combine them, it sees each one's whole change from the
    baseline.** It used to get each experiment's own step, written against its parent, so two
    deep branches were "diffs of different files" it could not combine. A branch too large to
    send whole is refused instead of being cut off mid-diff.
  - **Auto-run never builds on a rejected experiment.** One rejected as worse than its parent
    used to keep its score and could still be picked as the next starting point. You can still
    branch on one by hand.
- **Hypotheses can come from the model's own knowledge, not only from the papers it found.**
  In the Spooky benchmark rerun, setup's search returned only classic text-classification
  papers, so in 12 hours no hypothesis ever suggested a pretrained transformer, the idea that
  had won the run before. Now synthesis may also propose an established technique for the task
  that no retrieved paper covers. Such an idea cites no paper, is marked unsupported, and its
  rationale starts "From the model's own knowledge, not a retrieved paper:". Re-run on that same
  project's papers, it proposed "Fine-tuned pretrained transformer as an additional stack
  member" first. A project with no papers at all (arXiv refused the search, say) now gets
  hypotheses from the model instead of none. It's on by default; set
  `"ideas_from_model_knowledge": false` in `.researchforge/config.json` to keep hypotheses to
  what a retrieved paper supports.
- **Kaggle auto-run waits out a used-up weekly GPU quota instead of paying to find out.** When
  Kaggle refuses a round with "Maximum weekly GPU quota … reached", every later launch was
  refused the same way. Each launch still started an AI session that read the project and
  stopped: on the author's Mac that was three projects for two days, and about $3 on one of
  them for 0 rounds. Now a project whose last round got that refusal starts no launches until
  the quota resets (Saturday 00:00 UTC, as Kaggle users report it; a refusal on a Saturday
  tries again six hours later). `execute-round` refuses GPU rounds until then without starting
  or counting a round, and the status names the reset time. Rounds on CPU, Colab or your own
  machine aren't affected.
- **The README opens with the one-minute demo, recorded from a real run.** Its first screen now
  shows a fresh environment running `pip install researchforge && researchforge demo`, as it
  printed: one change kept (F1 0.75 → 0.90), one rejected for breaking the latency budget, one
  for making F1 worse. `scripts/record_demo_gif.py` re-records it, and the raw recording sits
  next to the GIF so the two can be checked against each other. The star ask moved under it as
  one line.
- **Kaggle rounds are linked to the idea they tried, and Kaggle's failures no longer count
  against the idea.** This is the groundwork for ranking ideas by how each source has really
  done. A round was linked to its pool idea only when 60 characters of text matched, so a
  round that ran a public notebook never linked: it names the notebook by ref. And every failed
  round counted as "failed", including notebooks Kaggle refused to create and rounds its weekly
  GPU quota turned away. Now a round links by the idea's id (prepare-round lists one for each
  idea, and the overnight skill puts it in the proposal), then by notebook ref, then by text.
  A failure caused by Kaggle or the machine is labelled `infrastructure`, and one still running
  on Kaggle `pending`. `researchforge kaggle relink <competition>` reports, without writing
  anything, what this changes for rounds already run. On Name That LLM: 105 of 195 rounds link
  to a pool idea (92 before), 77 ran a whole public notebook, and 89 failures were Kaggle's.
- **A refused arXiv search is waited out, and a project left with no papers says so.** arXiv's
  export API turns callers away with HTTP 403 or 429 while it rate-limits (for about 2.5 hours
  during a 2 Dec benchmark run). ResearchForge gave up on the first refusal, and a repository
  project left with no papers idled at every launch without a word. Now a refusal is retried for
  a few minutes, as its `Retry-After` asks when it gives one. If the scheduled paper scan still
  fails with no papers stored, you get one push, the scan retries every hour instead of every
  day, and auto-run carries on with ideas from the model's own knowledge.
- **When several rounds share your best leaderboard score, the dashboard credits all of them.**
  On 25 Nov Enveda's R129 (kchuang's E295) and R128 (ozertuu's Dual-Neural) both scored 0.509,
  four minutes apart, and the dashboard credited R128 alone, only because Kaggle lists newest
  first. Now the best score lists every round that reached it, earliest submission first, each
  with the public notebook it credits (`our_best_lb.tied` in `/api/state`), and the dashboard
  shows them beside "vs our best LB".
- **The dashboard lists your projects, not your home folder and every old experiment under it.**
  Started from the home folder (as launchd and a fresh terminal do), it listed the home folder
  itself as a project, because `~/.researchforge` (ResearchForge's own registry and hub files)
  has the same name as a project's data folder, and it walked the whole home folder, listing old
  August experiments nobody had registered. Now ResearchForge's own folder is never a project, a
  `.researchforge` folder counts only with its database or a contract next to it, and the home
  folder isn't walked: registered projects and the scan roots you configured still show.
- **The ResearchForge logo no longer carries other companies' marks.** The README logo and
  `assets/logo.jpeg` showed marks resembling GitHub's, OpenAI's and X's around the red panda.
  Both are now the clean version of the same logo. The Claude plugin keeps its plain "RF" icon.
- **The Claude plugin's manifest has only fields the directory recognises.** Its scan warned
  about four unrecognised `plugin.json` fields (`displayName`, `documentationUrl`, `supportUrl`,
  `termsOfServiceUrl`); they are gone. `privacyPolicyUrl`, a listing field the directory reads,
  stays, and so do the homepage and repository links.

## 0.4.13 — Refused Kaggle pushes fail fast, monitors follow upgrades, a plain plugin icon (2026-12-02)

- **A Kaggle round whose push Kaggle refuses now fails at once, with Kaggle's reason.** The
  `kaggle` command exits normally when Kaggle refuses a push and only prints the reason, so
  ResearchForge took a refused push for a sent one: the round waited its whole time budget on a
  notebook that was never created, then ended as "Kaggle no longer has the notebook (404)". On
  this machine that was 155 rounds across four projects (86 on Name That LLM, 52 on Enveda, 16 on
  Gemma): every push whose reply named no version, and none of the 229 whose reply did. Now a
  push counts only when Kaggle says it was pushed. Otherwise the round ends right away with
  "Push failed: Kaggle refused the push …" and the reason Kaggle gave, and nothing is left for
  the monitor to wait on.
- **Background monitors run the ResearchForge you upgraded to.** A monitor's launcher pinned the
  copy of ResearchForge it was set up from ahead of the interpreter's own packages. When that
  copy was a source checkout or a user-site install, `pip install -U researchforge` changed code
  the monitors never loaded: on the author's Mac six Kaggle monitors still ran 0.4.10 a day
  after 0.4.11 shipped the fixes they needed (and kept sending "0 rounds ran" pushes). Launchers
  now start whichever copy is newest, and a running Kaggle monitor that sees a newer copy
  installed restarts onto it, once per version (a monitor started by hand says so in its log
  instead). Launchers written by earlier versions still pin the old copy: run
  `researchforge kaggle scheduler-install <slug>` (or `researchforge auto-run service` for a
  repository) once after upgrading to rewrite them.
- **Kaggle setup's arXiv ideas now search for your competition.** When a Kaggle project
  gathered its first ideas, the arXiv step looked for a module that never existed, then fell
  back to a bare search for "<task type> kaggle competition". It ignored Claude's query and
  your metric, so papers were often off-topic. It didn't wait between requests or retry, so a
  rate-limited request silently added no arXiv ideas to `idea_sources.json`, and on Python
  builds without system certificates (python.org's macOS installer) it failed every time
  without a word. That step now uses the same arXiv client as
  `researchforge research search`, with the query Claude writes from your task and metric (or
  the task and metric themselves without Claude), throttling and retries included. The daily
  arXiv background check was not affected.
- **Plain icon for the Claude plugin directory.** The directory turned the plugin down again
  because its icon showed a mark it read as another company's logo. The plugin's icon is now
  just "RF" and "ResearchForge" on a dark square. The ResearchForge logo in the README, the
  site and the dashboard is unchanged.
- **Contributors: CI answers in about 20 minutes instead of an hour.** The suite ran in one
  job per Python version (50 to 66 minutes). It now runs as four shards per version, split by
  file from the times CI measured (`tests/shard_weights.json`; `pytest --shard K/N` runs one
  locally), with lint and type checks in their own job and coverage combined across the shards
  at the end. `scripts/shard_weights.py` refreshes the times from a CI log.

## 0.4.12 — A quick screen for slow benchmarks, dashboard settings that stick (2026-12-02)

- **A slow benchmark gets a quick screen, set up by ResearchForge itself.** On the Spooky
  MLE-bench task the contract had no screening step, so every variant paid for a full run (8 to
  222 minutes), including ones a few minutes of screening would have thrown out.
  - `researchforge baseline screen --command "<cmd>" [--patch quick.patch]` checks a proposed
    screen at the frozen baseline. It passes only if it reports the contract's primary metric
    and takes at most 20% of a full run (the baseline's time or, when slower, the median of
    recent variants', since on Spooky the baseline took 3 minutes and the variants hours).
  - `--patch` adds a quick mode the benchmark doesn't have (a subsample, one fold, fewer
    epochs), off by default. It is applied **only to screening runs**: merged three ways into
    each variant's code, never into full runs and never committed to your branch, so the frozen
    baseline stays valid. A variant that changes the same lines as the quick mode skips the
    screen and runs in full, with the reason recorded. The contract records the patch's SHA-256,
    so approving it covers its exact text, and a changed patch blocks runs.
  - `--adopt-check <id>` writes the screen into `researchforge.yaml` (keeping your comments);
    approving that contract version is still yours. Plans already approved stay valid when only
    the screen changed.
  - Unattended auto-run does this itself once full runs pass 10 minutes: it asks its AI for a
    screen (two tries, the second told why the first was refused), has the engine check it, and
    asks you, or, under a standing approval, adopts it and sends a push saying so. One proposal
    per contract version and baseline, so a project with no good screen isn't asked on every
    launch.
  - The baseline and autorun skills walk Claude through the same steps with you.
- **Dashboard settings keep what you type.** The dashboard redraws every few seconds, and the
  repository auto-run fields (ntfy topic, model, rounds per launch, daily cap, time limit,
  monitor interval, merge winners, record every result) kept their text only in the page, so a
  redraw reset them under your typing and Save sent the old value. On the Spooky benchmark a
  typed ntfy topic was saved as empty while the page said "Topic saved". Every such field now
  keeps its unsaved value until Save succeeds, and an unsaved field is outlined in amber. The
  same holds for the competition driver's model and sensors box, its auto-run limits, the
  scheduler interval, a custom sensor, a note for proposals and how long a direction applies.
  Save now names the topic it saved.
- **Enter sends answers in question cards.** Enter in "Your answer" sends it. A comment never
  goes alone: Enter in the comment box sends it with the card's default answer, or, when there
  is none, moves you to the answers and says "Pick an answer below; your comment goes with it."
  Cards with answer buttons now say so under the comment box. Keyboard focus also survives the
  redraw, so a focused answer button stays focused.

## 0.4.11 — Results judged against their parent, a one-minute demo, quieter auto-run (2026-12-01)

- **Nothing changes your machine for good without asking first.** The Claude plugin directory
  turned down 0.4.10 because a skill could make a standing change without saying so. Now every
  step that leaves something behind says what it changes and runs only on your yes:
  - the background service (`kaggle scheduler-install`, `auto-run service`) names the launchd
    agent, systemd timer or Task Scheduler task it adds, and how to remove it;
  - the `/overnight` question now defaults to **no**, and so does the terminal's own offer
    (`[y/N]`; pressing Enter used to install it);
  - installing Google's Colab CLI names the package and how it's installed;
  - the doctor skill never runs `researchforge claude install` from inside the plugin, which
    already provides the skills; elsewhere it asks first and says it writes `~/.claude/skills`.

  The plugin's README has a new section, "What this plugin can change on your machine". The
  plugin icon no longer has the ribbon seal, which could read as a verified badge.
- **`researchforge demo`: see it work in under a minute, with nothing to set up.** No GPU, no API
  key, no Kaggle account. It copies a small sentiment classifier into `./researchforge-demo`,
  approves its contract (raise F1, keep p95 latency at or under 200 ms), freezes the baseline,
  and runs three changes through the real funnel, each in its own git worktree: one is kept
  (F1 0.75 → 0.90), one is rejected for breaking the latency budget, and one is rejected for
  making F1 worse. The folder is a real project afterwards, so `validate`, `dashboard` and
  `ship branch` work from it. It's now the first step of the README quickstart. The example ships
  inside the wheel, so it works from a plain `pip install`.
- **Repository projects now ask for a star once, too.** 0.4.10's one-time GitHub star line only
  appeared after a Kaggle round; now `experiment run`, `autorun` and `researchforge demo` show it
  the first time an experiment beats the baseline on your machine (on stderr, once,
  `RESEARCHFORGE_NO_STAR_PROMPT=1` turns it off). Not with `--json`, where a program reads the
  output and nobody would see it.
- **Phone pushes no longer use up ntfy's daily limit.** ntfy.sh counts messages per machine
  (per IP), across every topic. On 30 Nov–1 Dec ResearchForge tried 535 pushes in 24 hours,
  ntfy started refusing them, and other alerts on the same machine were lost with them. Now
  failures, questions and approvals still go at once, but other updates are capped at 3 an
  hour per machine; the rest wait and arrive as one digest with the next push, or within
  minutes once the hour has room (the monitors send it). Every update still arrives, in its
  own words. Replaying that day's real pushes (with B8's empty-launch pushes gone): 89
  messages instead of 535, carrying all 160 updates. `RESEARCHFORGE_PUSHES_PER_HOUR` changes
  the cap; 0 turns it off.
- **"ResearchForge for teams: book a pilot" in the dashboard.** The sidebar now has this link
  under "Star ResearchForge on GitHub", and `researchforge claude install --user` ends with the
  same link (on stderr). It opens the website's pilot page in a new tab and sends nothing.
- **Kaggle auto-run stops relaunching when there's nothing to run.** With back-to-back
  launches on, a launch that ran 0 rounds was followed by another about 5 minutes later, all
  day. On 1 Dec that was 100 Claude sessions on one project (about $65) and 135 on another
  (about $47). Each one correctly found nothing worth running. Now a launch that runs nothing
  records what it was waiting on, and the next one waits until something it could use changes:
  a new or answered question, a scored submission, a finished round, a new top idea, your
  steering or settings. Even then it waits at least 30 minutes. If nothing changes, it waits an
  hour, doubling up to six. The dashboard says why it is waiting, in the agent's own words, and
  when it will try next. Replaying that day's real timelines, the 100 and 135 launches become
  10 and 6.
- **Auto-run respects the experiment budget.** When the setup's `max_experiments` is used up,
  auto-run doesn't launch. It says so on the dashboard and in one push, and you can raise the
  budget in Run configs. Before, the budget was shown (as low as −136) but never enforced.
- **No more "0 round(s) ran" pushes, and no repeats.** A launch that ran nothing no longer
  pushes anything, in Kaggle and repository auto-run alike. No project pushes the same message
  twice in a row within a day. The "0 round(s) ran" messages had used up ntfy's daily quota for
  the whole machine, so that day's other messages never arrived.
- **A result counts only when it beats what it was built on.** Before, every experiment was
  judged against the baseline alone, so every child of a good parent was "promising". On the
  Spooky benchmark that included five runs whose change never ran (they hit an error, printed
  "continuing WITHOUT …" and measured their parent), and the search built its next round on
  one of them. Now a child must beat both the baseline and its parent. A child that beats only
  the baseline is rejected as worse than its parent. A score identical to the parent's is
  rejected as "no effect". A run that exited cleanly but logged an error its parent didn't
  (out of memory, a step skipped) is rejected for that error, and the reason quotes the line.
  The search never builds on either. The planner is also told never to swallow the change it
  is testing.
- **Auto-run tries every idea once before going deep on any.** It used to run hypotheses in
  the order they were written, each with a full plan of 3-4 variants. On Spooky the winning
  idea, transformer fine-tuning, waited 9 hours behind three ideas that gained under 0.004
  each. Now:
  - each idea's first plan is a single variant, the most direct test;
  - more variants of an idea come only once that single try beats its parent;
  - untried ideas go first, ordered by the expected gain the synthesis step now records,
    then by effort;
  - once 2 variants of an idea fail to beat their parent, the rest of its plan is cancelled
    ("plateau").
  Replaying the Spooky run's real hypotheses and outcomes, the winning idea is tried 5th
  instead of 12th and produces its winner 6th instead of 21st.
- **A crash the machine caused isn't held against the idea.** Running out of memory, a GPU
  error, a killed process, a full disk or a dropped connection now marks the run as an
  infrastructure failure. The stage is retried once as it is. If it fails again, the idea
  gets one more plan written to need less (smaller batch, gradient accumulation, shorter
  inputs) before it counts as tried. On Spooky, two 35-second out-of-memory crashes, caused by
  other processes holding the GPU, had parked the winning idea for most of the night.
- **A warning when there's no quick screening step.** `baseline run` warns, and `contract
  approve` warns once a baseline has been timed, when the full benchmark takes over 15 minutes
  and the contract has no `screening_command`: every variant then pays for a full run. The
  baseline skill now proposes a screening command for slow benchmarks.
- **`auto-run stop` stops, and says so only once it has.** Before, it sent the stop signal and
  returned. A launch that got it while writing a plan logged "planning failed:" and carried on
  to its next round and its next paid AI call, because the stop was an ordinary error the loop
  is built to survive. Now the stop can't be caught that way, `auto-run stop` (and the Kaggle
  and dashboard Stop) waits up to a minute for the launch to finish, kills it if it doesn't,
  and ends any AI call or benchmark command it left running. The message says which happened.
- **One monitor per project, and it ends by itself.** `researchforge auto-run monitor` used to
  run until killed, even after auto-run was turned off or the project was deleted. A monitor
  left over in a reused folder kept scanning papers and sending briefings there, and could
  start launches, beside the new one. Now a second monitor on
  the same project refuses to start, and a monitor exits once the project is gone or auto-run,
  the paper scan and the briefing are all off.
- **An older ResearchForge no longer rewrites your Claude skills.** With two versions on one
  machine (say, a pinned one in a benchmark or project environment), every command from each
  printed "Updated ResearchForge Claude skills … overnight" and swapped `~/.claude/skills` to
  its own copy, so the older one kept downgrading them. Installed skills now record the version
  that wrote them, and the automatic refresh never replaces them from an older version. It also
  no longer brings back a skill you deleted when it updates another one. Versions before this
  one still don't know to hold back: set `RESEARCHFORGE_NO_SKILL_REFRESH=1` in those
  environments.
- **Contributors: CI and your checkout use the same linters again.** The `dev` extra now pins
  `ruff>=0.17.6,<0.18` and `mypy>=2.4.1,<2.5`. Before, it asked only for `ruff>=0.4`, so CI
  picked up a newer ruff that also formats Python blocks in Markdown and failed on
  `docs/plugins.md`, while older local installs passed. Run `pip install -e ".[dev]"` to match.

## 0.4.10 — One star ask, Colab rounds survive a sleeping laptop, fixed items retire (2026-12-01)

- **One polite star ask, once.** ResearchForge is free, and GitHub stars are how other people find
  it, but nothing in the product ever said so. Now, after the first round that beats your
  baseline:
  - the CLI prints one line with the GitHub link (on stderr, so `execute-round`'s JSON stays
    clean) and never again on that machine (`RESEARCHFORGE_NO_STAR_PROMPT=1` turns it off);
  - the dashboard's Home shows a card that goes away for good once you star or click
    **Not now**;
  - the sidebar keeps a small "Star ResearchForge on GitHub" link.

  Nothing is sent anywhere: the link only opens GitHub.
- **Colab rounds survive a sleeping laptop, or say why they did not.** Before, a Colab round
  could fail with nothing useful on the Runs page. On Generalist Gaming Agent, R9 got an L4
  and started. Then the lid was closed on battery, nothing checked on the VM, and Colab shut it
  down within half an hour. The next morning the round was logged as 12 hours with a cut-off
  CLI message. Now:
  - the machine is kept awake while a round runs on Colab (`caffeinate`);
  - a round starting on battery sends a phone alert to plug the machine in or keep the lid
    open;
  - a VM Colab has shut down ends the round at the next check (it used to wait for 15
    failed checks), and the reason names the hours this machine slept when that is why.
- **Colab failures read as causes.** The Runs page and the round's error no longer show
  the CLI's update notice and error frame ("Colab exit None: │ ╰──"). They show, for example:
  - "Colab has no H100 free right now";
  - "Colab refused another VM … Running on this account now: rfb-spooky4 (L4)", which names
    the VMs already running so you can stop the one you no longer need;
  - "the Colab VM no longer exists".

  Old rounds show the same wording.
- **The Kaggle token stays out of the Colab CLI's history.** It went to the VM as
  `colab exec --env`, which the CLI saves in plain text in
  `~/.config/colab-cli/history/*.jsonl`. It now goes up as a file that the VM reads and
  deletes.
- **A fix item leaves Up next once a later round has fixed it.** The loop runs rounds back
  to back, so a round can fix a failed submission before its fix item reaches the queue. A
  later round counts as the fix when it names the failed round (Rn) and prints a passing
  `FIX_CHECK`: the item is marked done, the round is offered as that fix, and no retry is
  queued. Before, every following round declined the item as already done. A fix round
  Kaggle fails again is retried only once.
- **`kaggle ask --options` separates answers with `|`.** The agent's docs now say so, and
  the command prints the answers it parsed. "Sessions freed, retry the L4 round" had become
  two buttons.

## 0.4.9 — Needs you vs Submit?, skip notebooks below our LB, Kaggle's refusal reasons, plugins (2026-11-26)

- **Plugins.** Installed packages can now extend ResearchForge through the
  `researchforge.plugins` entry point. A plugin can add CLI commands, entries in the live
  dashboard's nav showing its own pages, HTTP routes under `/plugins/<name>/` (with the same
  localhost and token checks as the dashboard's own routes), and a hook that runs after every
  Kaggle and repository monitor cycle and shows as a sensor. `researchforge plugins` lists
  installed plugins, what each adds and any that failed to load. A broken plugin is skipped
  and never breaks a command; `RESEARCHFORGE_NO_PLUGINS=1` switches them all off.
  `researchforge.plugins.facade` gives plugins a stable API for projects, 🔔 questions, plan
  approval and steering. The dashboard's bell and **Approve plan** use the same functions.
  See `docs/plugins.md`.
- **🔔 separates what needs you from submission offers.** The bell has two tabs, **Needs you**
  (questions the loop or its ideas wait for, such as raising a limit) and **Submit?** (offers);
  it opens on Needs you, and its badge counts those in red. Home shows a red **⛔ Needs you**
  card first and folds the offers below it. With 15 offers open, a "raise the rounds"
  question used to look like one more offer and get lost.
- **Notebooks claiming less than our leaderboard score leave the queue.** A public notebook
  whose claimed LB score is below our best submission can at best reproduce a worse score, so
  the ranking (every loop's) now skips it; Hypotheses marks it **below our LB · skipped**, and
  pinning it still runs it. Ideas you added yourself are never skipped. On Name that LLM (best
  LB 0.711) this drops 47 notebooks claiming 0.70 or less, including the one at the top.
- **A submission refused because Kaggle is still scoring the last one says so.** Some
  competitions rerun each submission for hours (Gemma's take 12 or more) and refuse a new one
  until the last is scored, while "1 of 1 left today" said one was free. Gemma's R70 was
  refused three times, and R45 twice, while R65, R37 or R36 were still scoring; the error
  just said "400, no reason given". Now the refusal names the submission still scoring, and
  submission offers warn while one is pending. File uploads, like notebooks, also go through
  Kaggle's API now, so any reason Kaggle gives is kept.
- **A refused notebook submission says Kaggle's reason.** The `kaggle` CLI printed only
  "400 Client Error" (Enveda R53, four times). Notebook submissions now go through Kaggle's API
  in the same single request, which keeps the reason Kaggle gives; the CLI is the fallback.
- **Offers for notebooks that wrote no submission file are withdrawn even when Kaggle
  rate-limits the check.** Enveda's R49 and R52 stayed offered because listing their large
  outputs kept failing (429); the round's own record, written when it was collected, now
  settles it.

## 0.4.8 — Failed submissions become fix rounds, and watchers update themselves (2026-11-20)

- **A submission Kaggle fails becomes a fix round, first in Up next.** When Kaggle fails one
  of our submissions (out of time on the hidden test set, out of memory, a wrong file…), the
  monitor queues a 🔧 fix item at the top of Up next within minutes. It quotes Kaggle's
  reason, names older rounds that failed the same way (one fix per distinct error, for
  failures in the last 7 days), points at the failed round's run log, and carries the
  direction or pinned idea that round followed. The round that follows it prints
  `FIX_CHECK: passed <evidence>` (or `failed <why>`); only a passing fix is offered for
  submission, first in 🔔 and labelled "fixes R37 (timed out on Kaggle); check: …". A fix
  that does not pass is tried once more, then 🔔 asks whether to try another. Nothing is
  submitted without your yes.
- **Watchers update themselves.** A watcher kept the code it started with until someone
  restarted it, so 0.4.7's reading of Kaggle's error text never reached Gemma's watcher and
  R37 stayed "scoring…" after Kaggle had timed it out. A watcher now restarts itself on the
  new code when ResearchForge is updated under it.
- **A submission still scoring is checked every 5 minutes** instead of 15, so its score (or
  its failure, and the fix round that follows) reaches the dashboard sooner.

## 0.4.7 — Kaggle's scores on every round, steered rounds first, Submit any round (2026-11-19)

- **Kaggle's score sits on the round it scored, and the next proposal reads it.** Every
  submission's public leaderboard score is matched to its round ("RF R25: …", or "round_14" in
  older descriptions). Runs has a **Kaggle LB** column and the DAG node shows "LB 0.13 (local
  0.40)"; a round Kaggle is still scoring says so, and one Kaggle finished without a score
  (usually a notebook that failed or ran out of time there) shows **no score**. `prepare-round`
  gives the agent a `leaderboard` table (local metric vs LB, newest first) and the API-key loop
  gets the same as a context section, with the rule to trust the LB where the two disagree.
  Enveda's rounds score about 0.93 locally but 0.10–0.47 on the LB; until now no proposal knew.
- **A submission Kaggle failed says why, and the next round is told to fix it.** Kaggle lists
  a notebook that ran out of time on the hidden test set as "complete" with no score; only its
  API says "exceeded the allowed runtime". The submissions listing now carries that reason, so
  Gemma's R24 and R26 read **timed out** (with Kaggle's text) in Runs, the DAG and
  Submissions instead of "no score", the failure push includes it, and the `leaderboard`
  table gives proposals `lb_error` with the rule to remove the cause (a shorter run, fewer
  calls, a time guard) before building on such a round.
- **A round whose Kaggle notebook is gone stops waiting.** Gemma's R27 and R33 had been
  "collected when it finishes" since their notebooks outlived the round's wait, but Kaggle no
  longer has those notebooks (404), so they never finished. A pending round whose notebook
  Kaggle reports missing for more than 12 hours is now closed as failed, with the reason.
- **A steered offer's own words no longer end up in Kaggle's description.** The submit step
  took the round's title from the offer's text up to its last apostrophe, so a note like
  "didn't beat" ran into the description (R37). The title now comes from the experiment log.
- **Submission offers for your steered rounds come first.** In 🔔, an offer for a round that
  followed one of your directions or pinned ideas now sits at the top of its project, marked
  🧭 with an amber edge and the direction it followed. It used to sort by age, so with dozens of
  newer offers (Enveda had 32) the RL round you asked for was buried. The project's row in 🔔
  says how many offers were steered by you.
- **Steered rounds are offered even when they don't beat the best.** A round that followed
  your direction or pinned idea and wrote a submission file now gets a Submit? offer, labelled
  with what it followed and, when it fell short, by how much ("followed your direction; didn't
  beat the best: 0.4000 vs 0.6000 (R45)"). You asked for that work, so you judge it. Gemma's RL
  rounds R36 and R37 tied the best of the time and were never offered before. Failed rounds,
  rounds already asked about and the conservative submission policy are left alone.
- **Submit any round from Runs or the DAG.** Every finished round that left something Kaggle
  takes has a **Submit** button in Runs and in its DAG node detail; it asks once, then sends the
  round (reusing its open offer if it has one). Rounds already sent show **submitted ✓**.
  If Kaggle refuses, nothing is used and the offer stays in 🔔.
- **A round is offered for submission once.** The engine and the agent driving an auto-run
  launch both offer improved rounds, seconds apart, so a round could show up twice in 🔔
  (Name that LLM's R11 did). Offering a round that already has an open offer now returns that
  offer instead of asking again.

## 0.4.6 — Token metering that counts, and kernel ideas through Claude (2026-11-19)

- **Kernel-idea extraction works through the Claude driver.** The prompt (a list of notebook
  titles, one "- " per line) was passed as an argument, which Claude Code read as an unknown
  option, so every extraction failed within a second and was logged as a 0-token call. The
  prompt now goes on stdin.
- **Insights counts the tokens auto-run actually uses.** Claude launches ran with text
  output, so the rounds themselves were never metered. They now ask Claude Code for its JSON
  reply: the log still gets the reply's text, and `token_usage.jsonl` gets one `auto_run` row
  per model the launch used, with cached input counted (it was dropped, so a call showed
  about 2 input tokens) and Claude Code's own reported cost. The launch record carries
  `cost_usd`. Sensor calls are logged under the model that answered instead of "default".
- **Insights says which tokens are which.** The tile reads **Tokens in / out**. The summary
  says what input and output mean, how much input came from cache, and which part of the cost
  was reported by Claude Code (the API-equivalent price; on a subscription it counts toward
  your plan's limits) and which was estimated from list prices. The per-model table adds
  "of which cached" and Cost columns. Rounds you drive from your own Claude Code chat still
  can't be metered, and the page says so.

## 0.4.5 — Up next: steer the queue, and auto-run keeps going (2026-11-18)

- **Auto-run keeps experimenting.** Launches now run back to back: when one ends, the next
  starts within 10 minutes instead of at the next 6-hour monitor cycle (`back_to_back` in Run
  configs; off goes back to one launch per cycle). The default daily limit is 20 rounds, up
  from 6, which is what stopped Enveda by mid-afternoon. Open questions and submission offers
  never stop it; only a pause, a question marked hold, the daily limit, the Kaggle GPU cap or the
  driver's usage limit do. The project badge for open questions reads "questions for you"
  instead of "waiting for you", which looked like the loop had stopped.
- **Up next: one numbered queue, and what the next round does.** The Steer page opens with
  **Next round R…**: what it will do (your direction, a pinned idea or the engine's top idea)
  and when it starts, or what is stopping it. Below it one list numbered 1, 2, 3…: your
  directions (the newest on top), then the ideas you pinned, then the engine's top 10. Every row
  has ↑/↓ (or drag); moving one of the engine's ideas up pins it, moving the last pinned idea
  down unpins it. Pin from **📌 Pin** on Hypotheses too (`researchforge kaggle pin`). The same
  Up next card sits at the top of Runs and Hypotheses. Pinned ideas go before the engine's
  ranking in every loop.
- **Hypotheses: the filters act on what you see first.** The idea list now comes before the
  public-notebook table, which starts folded; it used to fill the screen above the list, so a
  filter seemed to do nothing.
- **The top of Up next is followed, not just read.** A round's proposal names the item it
  follows (`"follows"`) or says why it cannot (`"declines"`); `execute-round` and
  `run-parallel` refuse a proposal that does neither, and the API-key loop is told once, then
  refused. A declined item stays at the top with the reason shown under it. The API-key loop
  now sees your directions at all; it did not before.
- **A next-round direction stays until a round follows it.** It used to close after the next
  round read it, whatever that round did. It can now ask for several rounds
  (`kaggle steer --rounds N`, or "for the next 3 rounds" on the page), and once done it stays
  on the Steer page for a day with the rounds that followed it and the agent's reply, instead
  of disappearing behind "Show applied".
- **🧭 What your steering led to is marked.** Rounds that followed one of your directions or
  pinned ideas get a 🧭 badge and an amber edge on Runs, an amber ring on the DAG, and a
  **Steered by** line in the round's details, with the direction it followed (or the reason it
  declined). Runs has a **Steered by you** filter, and Hypotheses a **🧭 Yours** filter for
  your pinned ideas and the ideas steered rounds tested. Each round's record is kept in
  `steered_rounds.json`.
- **Submissions left today counts every submission.** Kaggle's reply does not always include
  how many remain; the count used to come from an earlier reply and miss the later ones (it
  showed 3 of 5 left with 1 left). It now subtracts the submissions made after that reply,
  and never shows more than the daily limit less today's submissions.
- **A refused submission is recorded and names its round**, in `submissions_refused.jsonl`
  with Kaggle's full reply, so a bare 400 can be traced afterwards.

## 0.4.4 — Only notebooks that wrote a submission are offered (2026-11-18)

- **A notebook round is offered for submission only when it wrote a submission file.** Any
  finished Kaggle notebook used to count, so a notebook that ran out of time and wrote no
  `submission.csv` was offered, and approving it got a bare 400 Bad Request from Kaggle.
  Approving such a round now looks in the notebook's Kaggle output first (older rounds kept no
  copy): it submits when the file is there and otherwise says the notebook wrote none, without
  calling Kaggle. The monitor withdraws open offers whose notebook output has no submission
  file, and keeps them when Kaggle's output listing could not be read in full.

## 0.4.3 — A ported notebook brings everything it attaches (2026-11-16)

- **Rounds attach other notebooks' outputs, Kaggle Models, a Docker image and a GPU type**, not
  only datasets. Top public notebooks build on all of these; a round used to attach the datasets
  alone, so such a notebook stopped at its first missing input and spent Kaggle GPU quota for
  nothing. `propose-from-kernel` now copies every input the notebook declares into
  `proposal.json` (`dataset_sources`, `kernel_sources`, `model_sources`, `docker_image`,
  `machine_shape`), `pull-kernel` lists them, and `execute-round` and `run-parallel` push them
  with the round's notebook. A proposal written by hand can name them with the same keys.

## 0.4.2 — Code competitions run the full loop (2026-11-16)

- **A code competition now gets the experiment loop, on Kaggle GPU.** Setup used to send every
  code competition to the ideation path, which writes a list of ideas and never creates the
  loop, so `/overnight`, `kaggle overnight` and **＋ New competition** stopped there and no
  round could run. Code competitions now take the full setup with Kaggle GPU — rounds run as
  Kaggle notebooks, the only way such a competition accepts submissions — and choosing other
  compute stops setup with the reason. Data larger than the free disk still gets the ideation
  plan.

## 0.4.1 — Projects that need you are no longer listed as Idle (2026-11-16)

- **Dashboard: projects that need you are no longer listed as Idle.** The project picker now
  groups projects as **Needs you** (questions waiting, paused, or a run stalled), **Active**
  (running or watched) and **Idle**. Before, a competition with a question waiting was filed
  under Idle even though its watcher kept running.

## 0.4.0 — Kaggle overnight, background sensors and a live dashboard (2026-11-15)

0.3.0 was never published to PyPI; this is the first release that carries it.

### Answering from the dashboard

- **An answer can change a setting.** A question may tie an answer to Run configs changes
  (`kaggle ask … --action "<answer> => compute:kaggle, max_experiments:40"`). Picking that answer
  applies them through the same setters as Run configs, logged as "answer to q-…"; a refused
  value keeps the question open with the reason. Only the person can pick such an answer: an
  unattended run is refused. Before this, "switch compute to kaggle" only recorded the words, so
  auto-run found compute unchanged and asked again. Auto-run and `/overnight` now attach the
  change to such answers instead of asking the person to edit Run configs by hand.
- **The 🔔 groups questions by competition**, one collapsible section each with its count of
  questions and submission offers; the sections you open are remembered.
- **Submissions left today** shows on every submission offer and each competition's section:
  Kaggle's reply to today's last submission, else the competition's daily limit (read once from
  Kaggle's API) minus today's submissions. A used-up day is refused before calling Kaggle.

### Kaggle overnight

- **`/overnight <competition-url>`** skill and **`researchforge kaggle overnight`**: reads the
  competition, finds starter kernels, asks five setup questions, then runs a propose → run →
  measure → keep loop on the compute you pick — Kaggle GPU, this machine, Colab, an SSH server
  (`kaggle ssh-setup`) or a RunPod / Lambda Labs GPU (`kaggle cloud-gpu-setup`). Competition data
  never downloads locally when the compute policy forbids it.
- **Claude drives the DAG**: `kaggle prepare-round` (DAG state, merge opportunity, ranked
  hypothesis pool, next batch ready), `kaggle execute-round`, `kaggle run-parallel`,
  `kaggle resynthesize` every five rounds, `kaggle propose-hypothesis`, `kaggle finish`.
  Proposals name the hypothesis they test, and that hypothesis is marked tested with the round
  and its outcome.
- **Human-gated submissions**: `experiment submission-candidates` ranks candidates by evidence;
  `experiment submit <id>` asks for confirmation and records the public LB back into the DAG.

### Background sensors

- **`researchforge kaggle monitor`** runs every sensor in one cycle: new public kernels → ideas,
  submission status, hypothesis-pool growth, hung-experiment heartbeat, arXiv scan and a morning
  briefing. Each sensor's last result is recorded in `monitor_state.json`.
- **`researchforge kaggle sensors <slug>`** turns sensors on/off and adds custom sensors (any shell
  command; exit 0 = healthy), stored in `scheduler_config.json`.
- **`kaggle scheduler-install`** runs the monitor under launchd with the base interpreter and logs
  under `~/.local/share/researchforge/logs/`, so macOS privacy controls on `~/Desktop` no longer
  stop it (exit 78).

### Live dashboard

- **`researchforge dashboard`** (or `kaggle dashboard --open/--daemon/--stop`) serves one live page
  for every competition and repository project on this machine — nested repos, worktrees and
  backups included. Home, Automation, Runs, DAG, Hypotheses, Submissions, Timeline and Insights
  read one versioned state payload, polled with ETags; refreshes keep your view.
- DAG edges come from recorded parents; nodes show their patch, rationale and linked hypothesis;
  merge candidates are drawn dashed using the engines' own merge rules.
- Projects show running / waiting for you / stalled / watching / idle, deadline countdowns, a
  run gantt, launchd state with the real error line, and token usage per model, purpose and round.
- The old static report is `researchforge dashboard --legacy`.

### Set up, sign in and steer from the dashboard

- **＋ New competition**: paste a Kaggle URL; the dashboard gathers the facts and asks the
  `/overnight` questions as a form, then runs the same setup commands, showing each step's output.
  The answers are a draft (`setup_draft.json`, `kaggle draft <slug>`) that `/overnight` in Claude
  Code or Cursor picks up, and a chat can hand to the page (`kaggle draft <slug> --start`).
- **Keys & accounts**: one page and `kaggle keys status|open|wait|set|test|remove` for Kaggle,
  Anthropic/Gemini/OpenAI, the Claude Code and Cursor tokens, Colab, RunPod, Lambda, vast.ai and
  AWS. A value is saved once and never shown again. `/overnight` asks which accounts you want and
  opens the page for the missing ones instead of asking for a key in the chat. Cloud GPU rounds
  read their provider key from the same file, so a background monitor can use it.
- **Steer**: directions for the next round or every round (`kaggle steer`), handed to the
  proposer by `prepare-round` (`directions`) and auto-run's prompt, and answered on the page.
  Pause, resume, re-synthesize and add an idea from the same page.

### Colab rounds, the round time limit and phone alerts

- **Colab rounds survive a dropped connection.** `colab run` held one connection whose access
  token expires after about 30 minutes, so every longer round died with "Connection was lost".
  A round now starts in the background on the VM (`colab new`, `upload`), is checked every
  minute with short `colab exec` calls that renew the token, and its output and submission
  file are downloaded before the VM is released (`colab stop`, always). The kept file makes
  the round eligible for a submission offer.
- **Colab only means Colab.** `prepare-round` gives the proposer `compute`: where the round
  runs, its time limit and its rules. On Colab, `execute-round` and `run-parallel` refuse a
  round that pushes a Kaggle notebook.
- **Round time limit** (Run configs → Budget, `round_time_limit_minutes`): how long one round's
  full run may take, 30 minutes by default, instead of a fixed 30 minutes.
- **Alerts reach your topic.** Questions, approvals and submission offers ignored the
  machine-wide topic (`researchforge notify setup`) and a topic given as a setup answer, so
  they were never sent. Now: `NTFY_TOPIC`, then the competition's topic (`kaggle settings
  <slug> --ntfy-topic`), then the machine-wide one. With no topic, nothing is sent: the shared
  `researchforge-overnight` fallback, readable by anyone, is gone.
- **Run configs → Notifications**: where alerts go, how to subscribe, what each level sends,
  **New topic** and **Send test alert**; the machine-wide topic is editable there too.
- Tests no longer send real alerts or add projects to your dashboard.
- `kaggle ask --options` keeps commas inside brackets or quotes in one answer (or separate
  with `|`); an answer like "Switch to local (…, which …)" was split in two.
- A failed run shows no score on the Runs page instead of 0.0000.

### Unattended auto-run for repository projects

- **`researchforge auto-run`** runs a repository project's loop with no terminal open. A
  background monitor (`auto-run service`: launchd, systemd timer or Task Scheduler) runs a
  cycle every 15 minutes and starts a launch when its checks pass. A launch runs the plans you
  approved, then rounds of the real `autorun` engine.
- **Drivers:** Claude Code, Cursor (through their CLIs, every tool off) or an API key, chosen
  per project. Keys come from the same `auto_run.env` as competitions.
- **Approval:** each plan waits for **Approve plan** and sends a phone alert; or the person types a
  standing approval (`auto-run approval standing`), the consent `autorun` already asks for.
  Unattended runs cannot give it.
- **Kaggle-side controls carried over:** pause and resume, rounds per launch and per day,
  launch time limit, waiting out a driver's usage limit, alerts to the project's own ntfy topic,
  a daily summary, and a daily scan for new arXiv papers.
- **Dashboard:** the Automation page's repo card has the service switch, driver, settings,
  Start now / Stop, Pause, approval mode, topic and each check's status.
- `autorun`'s engine gains `ask_every_plan`, and `resolve_provider` a scoped override, so the
  engine plans with the project's driver.

### Unscored notebook rounds, real submission questions and the notebook board

- **A round with no local score but a submission is kept and offered.** A public notebook for
  a hidden test set prints no score, so these rounds were marked failed and dropped their
  output; Enveda's 0.480–0.500 notebook rounds (R7, R8, R21, R22) were never offered. They are
  now recorded *unscored* (purple in Runs and the DAG), keep their notebook or file, and get a
  submission question: Kaggle's score is the only measure of them.
- **"Submit R21's output?" asked by an agent is now that round's submission question**, so your
  yes submits it. Before, it was a plain question: two yeses on Enveda submitted nothing. A
  submit question about a round with nothing to submit is refused. Agents use
  `researchforge kaggle offer-submission <slug> <round> --note "…"`.
- **Kaggle's daily submission limit is checked before submitting.** Kaggle's reply to each
  submission says how many are left today; with 0 left, an approval is refused with the reset
  time (00:00 UTC) and the question stays open. Before, R7, R8 and R21 on Enveda went to Kaggle
  and came back as an unreadable "400 Bad Request". The allowance shows on each approval and
  the Submissions page, and the "outdated kaggle" warning is no longer shown as the error.
- **A round is never submitted twice, and one competition sends one submission at a time.**
  Enveda's R26 was sent twice at 14:51 and 14:52, spending a submission.
- **Improvements count without a baseline score.** A round the loop marked improved is shown as
  improved when it beat every earlier round; the cards said "0 improved" on every project.
- **Public notebooks are checked every hour** (`monitor --kernel-minutes`, default 60), not every
  6 hours, including notebooks *re-run* since they were last seen. Each check rebuilds
  `kernel_board.json`: every notebook with its claimed LB, Kaggle's best-score order, when it
  last ran and our rounds that ran it, ranked by claimed LB. The dashboard's Hypotheses page
  shows it per project, and `prepare-round` gives the proposer `public_notebooks_ahead`.
- **"Better notebook" alerts compare with our best leaderboard score.** They compared with the
  setup baseline, which no project had, so none was ever sent.
- **The idea pool ranks notebooks claiming more than our best LB first**, highest claim first,
  ahead of local measurability and relevance. A local benchmark can miss the leaderboard
  entirely (Enveda: local 0.915, LB 0.21, public notebooks 0.49+). The Hypotheses page sorts by
  claim by default.

### Loop and notifications

- `autorun --no-metric-gate` records every result instead of auto-rejecting (for when the local
  metric is not the real score); `experiment plan --merge a,b` combines two independent winners.
- `researchforge notify setup --topic <topic>` persists ntfy settings for every process; every
  experiment result, merge opportunity and briefing is pushed, and logged to
  `~/.config/researchforge/notification_log.jsonl`.
- Producers write to one resolved `.overnight_<slug>` directory per competition instead of
  whichever folder a command ran from, and JSON state is written atomically.

### Steer a running loop without stopping it

- **`kaggle status | pause | resume | respond | compute | add-hypothesis | settings`**, and the
  same verbs as `/overnight status`, `/overnight pause`, … in the skill. A pause stops
  `prepare-round`, `execute-round` and `run-parallel` from starting new rounds; a round already
  running finishes and sensors keep going.
- **Questions never block the loop.** Mid-loop questions and submission offers are recorded in
  `pending_interaction.json`; the loop keeps working on anything they do not block, and
  `kaggle respond` answers them (domain answers flow into the next proposals).
- **Notification level** (`verbose` / `balanced` / `minimal`) and **submission policy**
  (`aggressive` / `balanced` / `conservative`) per competition. Nothing is ever submitted
  automatically — a submission offer records your decision only.
- **Daily Kaggle GPU cap** (`kaggle settings --kaggle-gpu-daily-cap N`): `execute-round` refuses
  on Kaggle compute once today's cap is reached.
- **Kernel-watcher ideas are tagged by relevance** — builds on the best path, repeats a failure,
  or a new direction — and `prepare-round` ranks them that way, with your own ideas first.
- **`autorun --kaggle`** records every result, tags how far each local metric can be trusted, marks
  what is worth Kaggle GPU time, and lists submission candidates at the end. **`autorun
  --judgment`** asks per experiment instead (a prompt, or a queued question answered with
  `experiment judge <id> yes|no|skip`). Evidence goes to `.researchforge/kaggle_evidence.json`.
- **More compute:** vast.ai (`VAST_API_KEY`) and AWS EC2 (through the `aws` CLI) alongside RunPod and
  Lambda; `scheduler-install` now also installs a systemd user timer on Linux and a Task Scheduler
  task on Windows.
- Fixed: "no improvement" round notifications were never sent (an invalid format string raised
  inside the notifier and was swallowed).

### Auto-run, questions and run configs

- **Auto-run** (`kaggle auto-run <slug> --on`, off by default): `auto_run_sensor` starts rounds on
  untested ideas with no chat open, driven by headless Claude Code (`claude -p`, allowed only
  `researchforge kaggle …` commands and edits inside the project), the Cursor agent
  (`cursor-agent -p`) or your API key (`kaggle run --rounds N`). A launch starts only when setup is
  done, the loop isn't paused, no question holds it, no round is running, and the daily limit and
  Kaggle GPU cap allow it; `--max-minutes` stops a long launch. It never submits.
  With no flag it shows its status; also `--dry-run`, `--now` and `--stop`.
- **One driver per project, switchable any time** (`kaggle driver <slug> <driver>`). The driver also
  does the sensors' AI work through one-shot, tool-less calls (`--no-sensors` keeps them on a
  key), and every round records which driver ran it. `kaggle driver-login <claude|cursor|byok|colab>`
  signs a driver in from your own terminal; tokens and keys go to
  `~/.config/researchforge/auto_run.env` (mode 600). `kaggle auto-run-key <NAME>` stores one value.
- **Questions come to you**: `kaggle ask <slug> "…" --options a,b --blocks "<idea>" [--hold]` pushes
  to your phone and the dashboard's 🔔 and Home; only the ideas it names wait.
  `kaggle respond <slug> <id> --dismiss` closes one unanswered and its ideas run again. A
  standalone repository project's plans waiting for approval are listed too: **Approve plan** asks
  you to type `approve`, as `researchforge experiment approve` does; unattended runs never approve
  plans. A repo project beside a competition gets no plan approvals.
- **Run configs** in the dashboard: every setting for a competition, editable on the fly through the
  same setters as the CLI, with a change log.
- **Metric direction is measured**: read from the leaderboard's order, with its source recorded and a
  guess flagged; lower-is-better is handled everywhere. `kaggle settings --metric-direction` fixes it.
- **Every compute option is offered at setup**; `--gpu` accepts local, kaggle, colab, ssh, cloud and
  competition, and an unknown or unconfigured target stops setup.
- **Colab without clicking Run all**, through Google's Colab CLI: each round rents a fresh VM with
  the GPU your plan allows (T4, L4, G4, A100, H100, optional high-RAM), downloads the data there
  with your Kaggle key, runs and releases the VM. `kaggle colab-setup <slug> --plan pro --gpu L4`
  and `kaggle driver-login colab`; without a sign-in, rounds wait. Used on a real Colab account
  (a T4 VM up in about 15 s, Titanic data downloaded on the VM, score read back, VM released);
  Colab Enterprise is not supported yet.
- **One history per competition**: the Kaggle loop is a competition's only engine, and auto-run
  always continues it. A repo project beside it is folded in (`kaggle merge-history`, also run by
  the monitor each cycle): its finished experiments appear in the same graph, dotted and marked
  imported, and never count as best or as a parent; its untested hypotheses join the pool. With
  no baseline, a round must beat the best earlier round to count as improved or be offered for
  submission.
- **Notebook score claims**: notebook ideas carry the LB score their author claims and its gap to
  your best public score, ranked by it but never treated as a measurement.
- **`kaggle archive <slug> R7`** (reversible) and **`kaggle delete-round`** (confirmed, not
  available to unattended runs); **`kaggle pull-kernel <slug> <owner/notebook>`** downloads a
  public notebook into `reference_kernels/`.
- Fixed: a round whose process died left a lock that blocked every later round — the lock is now
  released and the round recorded as interrupted; the monitor runs a cycle missed while the Mac
  slept within a minute of waking.
- Fixed: running `/overnight` again on a set-up project redid setup — it now resumes (`--refresh`
  starts over).

### Install and models

- **Claude Code plugin.** The repository is a plugin marketplace:
  `/plugin marketplace add forger-labs-hq/researchforge`, then
  `/plugin install researchforge@researchforge`. It ships the same skills as
  `researchforge claude install`, namespaced as `/researchforge:overnight` and so on.
- **Local models through Ollama.** `RESEARCHFORGE_LLM=ollama/<model>` (server at `OLLAMA_HOST`,
  default `http://localhost:11434`) uses Ollama's native API: no key and no SDK. Calls are recorded
  as `ollama/<model>`, and their tokens are priced at zero. Kaggle Overnight runs headless on it
  (`ai_provider_mode: ollama`), and background services now pass on `RESEARCHFORGE_LLM` and
  `OLLAMA_HOST`. They also pass on `TELEGRAM_BOT_TOKEN` and `TELEGRAM_CHAT_ID`; before this,
  Telegram alerts stopped under the scheduler. The previously documented `http://localhost:11434/api` URL now reaches Ollama;
  it used to be sent to an OpenAI client that cannot talk to that endpoint.
- **`researchforge --version`.**
- Fixed: setup claimed API-key mode lets "the laptop be off". The loop always runs on the
  machine where it starts. A key or a local model removes the need for the editor, not for the
  machine.

## 0.3.0 — What it costs, and running it from your editor (2026-09-01)

Two gaps 0.2.0 left open: the loop needed an API key even when you were already
paying for one inside your editor, and nothing anywhere said what a run cost.

### The loop without an API key

- **`autorun --dry-run`** answers "where would you go next?" — which node the
  frontier would expand and which hypotheses it ranked there — without planning,
  running, or calling a provider. An agent driving the loop by hand gets
  ResearchForge's search instead of re-deriving one by eye from a results table.
  `--json` for programmatic use.
- **`experiment plan --parent exp-NNN`** compounds onto a measured winner from
  the handshake path: the exported repository files are the ones that experiment
  leaves behind, so the change is written against what it already won. Unknown
  ids fail before any AI call or file write.
- **Provider resolution is lazy** in `plan_all_hypotheses`. A round with nothing
  to plan no longer demands a key it was never going to use, which is what
  blocked keyless execution-only rounds.
- **`researchforge-autorun`** skill and Cursor rule drive the loop from the
  editor: dry-run for the next move, plan and import it, run it, repeat.
- **`init --cursor` installs the workflow rules**, not only the gateway —
  matching what `--claude` has always done.

### What a run costs

- **Time economics** on the dashboard: compute split by stage and *by how each
  experiment ended*, so what the failures cost is visible rather than only what
  the winner gained; how many full benchmarks never ran because screening or the
  stall rule stopped them first; and which changes a hard limit caught.
- **Work avoided is shown as its arithmetic** — skipped runs times this
  project's own measured average full benchmark, with both halves on screen. A
  project with no completed benchmark to average reports no figure rather than
  zero.
- **No counterfactual claims.** There is deliberately no "this would have taken
  a human N hours": that number cannot be checked, and one unfalsifiable claim
  discredits the measured ones next to it. A test fails the build if the phrase
  reappears in the dashboard.
- **The hub shows compute and token spend per project**, so you can see which
  project has been running rather than only thinking; the monitor's overview tab
  carries the same summary, and the full breakdown stays on its dashboard tab.

### Token accounting

- **Every provider now reports usage.** Anthropic, Gemini and OpenAI all
  returned token counts that were being discarded on the line that extracted the
  text. Providers file them into a context-local ledger rather than changing
  `generate()`'s signature, so callers that want the numbers opt in and the rest
  are unaffected. Usage is recorded even when a call raises — a request that
  failed after the prompt was read still cost money.
- **Calls are attributed to what asked for them** — planning, synthesis,
  observation, evaluation, merge, queries, dockerfile — and stored per project.
- **Prices live in `.researchforge/config.json`** under `model_prices`, dollars
  per million tokens matched by longest model-name prefix, so `gpt-4o-mini` is
  not billed at `gpt-4o`'s rate and a dated release is priced by its family.
  Defaults ship for common models and are overridable for negotiated rates.
- **A model with no rate is named, not billed at zero.** The dashboard says the
  dollar figure is a floor and lists the unpriced models; the hub omits the
  dollar pill entirely. A zero meaning "unknown" reads as "free".
- **Benchmark compute converts to dollars only if you say what an hour costs**
  (`local_compute_usd_per_hour`), since an owned laptop has no marginal hourly
  cost and a rented GPU has an invoice.
- **IDE-driven planning is sized, not metered.** When Claude Code or Cursor
  makes the call, ResearchForge never sees the response — so it records the size
  of the exchange it *can* see: context handed over, plan and patches returned.
  These are stored flagged as estimates, kept out of the metered total, never
  priced, and rendered with a tilde everywhere they appear.

**Compatibility:** schema 8 adds `ai_calls` and its `estimated` column;
migration is automatic on the first write. Projects that have not been written
to since upgrading report no model calls, which is accurate — usage is captured
as calls happen and cannot be reconstructed for runs that already finished.

## 0.2.0 — Phase 2: standalone AI and the autonomous loop (2026-08-30)

0.1.0 needed a human at every step and Claude Code to think. This release
removes both: ResearchForge runs from a plain API key, and `autorun` searches
for hours unattended without giving up the gates, constraints, or records that
make a result worth trusting.

### Standalone — no IDE required

- **Built-in AI providers**: Anthropic, Google Gemini and OpenAI ship as core
  dependencies with auto-detection from whichever key is set, `--provider` to
  choose explicitly, `RESEARCHFORGE_LLM` to override the model, and Ollama for
  local inference. Every step that previously required an IDE now has a CLI
  path; the Claude Code and Cursor integrations remain, as one option of three.
- **`research synthesize` / `hypotheses generate`**: landscape and hypotheses
  generated directly from retrieved papers, validated against the same schemas
  as the IDE path before import.
- **`generate eval-script`**: writes `benchmarks/evaluate.py` and a tunable
  `src/config.py` for a repo that has no benchmark, and commits them — an
  uncommitted eval script is invisible to the worktrees experiments run in.
  `--existing` adopts a script you already have.
- **`generate dockerfile`**: heuristic by default (no key needed), AI-tailored
  with `--provider`.
- **`experiment plan --synthesize`**: plan and patches authored in one command.

### `researchforge autorun` — the loop

- **Unattended rounds**: plan, run, record, re-synthesize from measured results,
  repeat. Stopping conditions are per-plan `--stall`, loop-wide
  `--global-stall`, `--max-rounds`, `--max-hours` and `--target`; `--resume`
  continues an interrupted loop with the same counters and budget.
- **Human gates survive autonomy**: the contract and the first batch are still
  typed by a human. `--yes` skips only the per-round confirmations after that,
  and hard constraints are enforced at 3am exactly as they are by hand.
- **Experiments became a DAG**: `parent_experiment_ids` replaces the single
  parent, so a round can build on any earlier winner and two independent
  winners can be merged into one experiment to test whether their gains add.
  Parent patches compose in topological order; conflicts are caught at import.
- **Graph search, not a queue drain**: the unit of work is a *(hypothesis,
  node)* pair — the same idea on a different ancestor is a different
  measurement — bounded by trying each pair once and never applying a
  hypothesis on top of itself. Re-synthesis fires on exhaustion rather than
  round number, so a second `autorun` on an explored graph starts working
  instead of exiting.
- **Node selection is UCB1** (`--explore`): 0 always expands the current best,
  higher values revisit under-explored branches so a stalled leader cannot trap
  the loop.
- **`--observe`**: the AI reads each run's own `stdout.log` and writes a short
  observation, so a failure that failed for an interesting reason leaves
  something readable rather than only a status code.
- **Results-grounded re-synthesis**: new hypotheses account for what improved,
  what violated a constraint and what failed. They are added rather than
  replacing the set, and near-duplicates of tested ideas are dropped.

### Patches are written from the source

- The contract's `editable_paths` are exported **in full** — real contents read
  from git, prioritized by the hypothesis's wording when the budget cannot fit
  everything, with the remainder listed by name.
- The AI returns the **complete new content** of each file it changes and
  ResearchForge computes the diff with git, which cannot produce a diff that
  fails to apply to the state it came from. This replaced a long tail of
  `corrupt patch` and `No such file or directory` plan rejections.
- A compounding plan sees its **parent's** files, not the baseline's: the
  lineage is replayed in a scratch worktree and the prompt names which
  experiments are already baked into what the model is reading.

### Honesty and legibility

- **`NO CHANGE` badge**: every percentage is measured against the frozen
  baseline, which is what makes two cards comparable — but it means a child that
  changed nothing still wears its parent's gain. A node measuring exactly what
  its ancestors measured is now badged, with a tooltip saying the number is
  inherited.
- **Derived audit trail**: `audit log` / `audit export` reconstruct project
  history from the records the workflow already writes, and report *gate
  findings* — plans that executed without a recorded approval. There is
  deliberately no separate audit log file; a second write path can drift from
  what it describes.
- **Readable experiment graph**: sibling edges share a trunk, parents are
  centred on their children, and layers too tall to stack wrap into sub-columns
  with edges routed over a rail, so wide runs grow sideways rather than downward.
- **Nothing runs silently**: planning shows its phase and a clock and then
  states the plan's shape; execution reports worktree setup, patch application,
  screening and the full benchmark, and every finished experiment leaves a
  permanent one-line verdict. Rounds narrate which node they are expanding and
  why.

### Shipping

- **`ship pr` asks where the pull request should go** and pins that repository
  for every `gh` call instead of relying on `gh`'s base-repo inference, which
  can silently prefer `upstream` over your own fork. `--remote` and `--repo-url`
  choose non-interactively.
- **Replay by default**: the winning change is replayed as a single commit on
  the target's base branch, so the PR carries the change rather than the
  baseline history it was measured on. `--as-measured` pushes the shipped commit
  instead, and diverging files are reported before anything is pushed.
- **Opening a PR on a repository you cannot push to always requires a typed
  confirmation**, which `--yes` cannot bypass.

### Setup that recovers itself

- `baseline run` diagnoses setup failures instead of reporting them: it reads
  stderr and retries against a rule set covering flat-layout `pyproject.toml`,
  stale pip, missing compilers, CUDA mismatches, resolver conflicts, network and
  disk failures, and a benchmark script missing from git.
- When every venv fix fails and Docker is available, it can generate a
  Dockerfile, switch the contract to Docker mode, re-approve, and retry there.

### Also

- **`baseline run --n-runs N`** freezes the *mean* of N runs and records the
  spread, so a noisy benchmark's improvements are not measured against one lucky
  run. **`baseline reset`** refuses without `--force` once experiments have been
  measured against the baseline, and never rewrites their records.
- **`validate --n` / `--stdev-max`** refuse a finalist whose repeats spread too
  wide, however good the average.
- **`hypotheses review/approve/reject`** as an optional gate — rejection is the
  half with teeth, and the refusal names the command that undoes it.
- **`papers export` / `import`** move a literature set between projects without
  re-querying arXiv; **`research search --since`** filters inside the query so
  the candidate budget is not spent on papers that get discarded.
- **`env_overrides`** in a plan change configuration without a patch file. Note
  the asymmetry, which silently breaks compounding if you don't know it: patches
  compose down a lineage, `env_overrides` do not.
- **`researchforge run <plan.yaml>`** and **`baseline status`** aliases;
  `--help` groups commands into named panels.
- **`examples/yolov5-detection`**: a real ML target — YOLOv5su on COCO128, mAP as
  the objective, per-image latency as a hard constraint — rather than a
  deterministic toy.

**Compatibility:** existing single-parent experiment records migrate
automatically. Contracts from 0.1.0 remain valid; `stall`, `mode: auto` and
`target_value` are optional additions.

## 0.1.0 — Phase 1 open-source beta (2026-07-24)

The complete local pipeline, Claude-first.

- **Research intelligence**: arXiv discovery (dedup + deterministic
  ranking), the Claude↔CLI synthesis handshake (landscape + hypotheses with
  graded evidence), citation-backed research report.
- **Experiment contract**: `researchforge.yaml` wizard, 14 semantic
  validation rules, typed approval into immutable versions with drift
  detection.
- **Isolated execution**: detached git worktrees per attempt, Docker
  (locked-down defaults) and `.venv` runners, path guard with run-time
  re-check, process-group timeouts, secrets redaction.
- **Experiment funnel**: Claude-authored patch variants through screening →
  full benchmark → repeated validation; hard constraints; Pareto ranking
  with honesty caveats; rejected/failed experiments preserved.
- **Shipping**: clean branch reconstructed from the frozen baseline
  (pre-ship re-validation, post-conditions asserted), opt-in draft PR via
  gh, engineering report, research package (BibTeX, outline,
  reproducibility bundle).
- **Claude Code experience**: 12 installable project skills
  (`researchforge init --claude`), manifest-based installer that never
  clobbers user edits.
- **Beta tooling**: tested launch-demo examples, opt-in local-only
  analytics, security notes.
