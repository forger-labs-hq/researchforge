"""`researchforge demo`: the whole experiment funnel in under a minute, offline.

No GPU, no API key, no Kaggle account. It copies a tiny standard-library
sentiment classifier into a new folder, makes it a git repository, approves its
contract (raise F1, keep p95 latency at or under 200 ms), freezes the baseline,
and runs three ready-made changes through the real funnel, each in its own git
worktree:

- normalize case and punctuation: F1 0.75 → 0.90, kept;
- read negations with bigrams: better F1, but p95 latency 432 ms breaks the
  contract, rejected at screening;
- a stricter positive threshold: F1 falls to 0.57, rejected.

Every step goes through the same CLI commands a real project uses, so what you
see is what ResearchForge does, measured on your machine. The numbers are
deterministic: they match the README everywhere.
"""

from __future__ import annotations

import contextlib
import io
import json
import os
import shutil
import subprocess
from collections.abc import Iterator
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated, Any

import typer

OBJECTIVE = "Improve sentiment classification F1 without exceeding the latency budget"
DEFAULT_DIR = "researchforge-demo"

_CONFIG_HEAD = '''\
diff --git a/src/config.py b/src/config.py
--- a/src/config.py
+++ b/src/config.py
@@ -1,4 +1,4 @@
 """Tunable classifier settings — experiments patch this file."""

'''


@dataclass(frozen=True)
class Change:
    key: str
    title: str
    summary: str
    patch: str


CHANGES = (
    Change(
        "normalize",
        "Normalize case and punctuation",
        "Lowercase tokens and strip punctuation before matching keywords.",
        _CONFIG_HEAD + "-NORMALIZE = False\n+NORMALIZE = True\n NGRAM_EXPANSION = False\n",
    ),
    Change(
        "bigrams",
        "Read negations with bigrams",
        'Score word pairs such as "not bad" as well as single words.',
        _CONFIG_HEAD + " NORMALIZE = False\n-NGRAM_EXPANSION = False\n+NGRAM_EXPANSION = True\n",
    ),
    Change(
        "stricter",
        "Stricter positive threshold",
        "Call a review positive only when its keyword score is above 1.",
        """\
diff --git a/src/classifier.py b/src/classifier.py
--- a/src/classifier.py
+++ b/src/classifier.py
@@ -55,7 +55,7 @@ def score(text: str) -> int:


 def predict(text: str) -> str:
-    return "pos" if score(text) > 0 else "neg"
+    return "pos" if score(text) > 1 else "neg"


 def cost_units(text: str) -> int:
""",
    ),
)


_PACKAGED = "researchforge_demo/simple-python"  # where the wheel installs the example


class DemoError(RuntimeError):
    """A step failed; the message says which, with that step's own output."""


def template_dir() -> Path:
    """The example repository: installed beside the package, or examples/ in a checkout."""
    from importlib.metadata import PackageNotFoundError, distribution

    with contextlib.suppress(PackageNotFoundError):
        packaged = Path(str(distribution("researchforge").locate_file(_PACKAGED)))
        if packaged.is_dir():
            return packaged
    checkout = Path(__file__).resolve().parents[2] / "examples" / "simple-python"
    if checkout.is_dir():
        return checkout
    raise DemoError("The demo repository is missing from this installation.")


IN_DEMO = "RESEARCHFORGE_IN_DEMO"
"""Set while the demo's own steps run: nothing outside the demo folder is touched."""


def _cli(*args: str) -> str:
    """Run one real `researchforge` command in this process; its output, or DemoError."""
    from typer.main import get_command

    from researchforge.cli import app

    out = io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(out):
        try:
            code = get_command(app).main(
                args=list(args), prog_name="researchforge", standalone_mode=False
            )
        except (typer.Exit, SystemExit) as exc:
            code = getattr(exc, "exit_code", getattr(exc, "code", 1))
        except Exception as exc:  # a crash in a step is the demo's failure to report
            raise DemoError(
                f"`researchforge {' '.join(args)}` failed: {exc}\n{out.getvalue()}"
            ) from exc
    if code not in (0, None):
        raise DemoError(f"`researchforge {' '.join(args)}` failed:\n{out.getvalue()}")
    return out.getvalue()


def _git(repo: Path, *args: str) -> None:
    subprocess.run(
        ["git", "-c", "user.name=ResearchForge demo", "-c", "user.email=demo@researchforge.invalid"]
        + list(args),
        cwd=repo,
        check=True,
        capture_output=True,
    )


def create_repository(target: Path) -> None:
    """Copy the example into `target` and commit it as the baseline."""
    if target.exists() and any(target.iterdir()):
        raise DemoError(
            f"{target} already exists and is not empty. "
            "Pass another folder: researchforge demo <new-folder>"
        )
    if shutil.which("git") is None:
        raise DemoError("git is not installed; ResearchForge needs it to isolate experiments.")
    shutil.copytree(
        template_dir(),
        target,
        dirs_exist_ok=True,
        ignore=shutil.ignore_patterns("__pycache__", "artifacts", "*.pyc"),
    )
    shutil.copy(target / "researchforge.example.yaml", target / "researchforge.yaml")
    (target / ".gitignore").write_text(".researchforge/\nartifacts/\n__pycache__/\n")
    _git(target, "init", "-q", "-b", "main")
    _git(target, "add", ".")
    _git(target, "commit", "-q", "-m", "Baseline: keyword sentiment classifier")


def _add_hypothesis() -> None:
    """The idea the three changes test, written in, so no AI key is needed."""
    from researchforge.domain.hypothesis import Hypothesis, Level, NoveltyConfidence
    from researchforge.storage.db import open_project_db
    from researchforge.storage.hypothesis_repository import replace_hypotheses
    from researchforge.storage.project_repository import get_project

    hypothesis = Hypothesis(
        hypothesis_id="hyp-001",
        title="The classifier misses keywords it should catch",
        claim="Matching more of the review's words raises F1.",
        rationale="It matches exact lowercase tokens only and reads words one at a time.",
        feasibility=Level.HIGH,
        estimated_effort=Level.LOW,
        novelty_confidence=NoveltyConfidence.UNKNOWN,
        proposed_experiment="Normalize tokens, read bigrams, or move the threshold; benchmark.",
    )
    with closing(open_project_db()) as conn:
        project = get_project(conn)
        if project is None:
            raise DemoError("The demo project was not created.")
        replace_hypotheses(conn, project.id, [hypothesis])


def _write_plan(repo: Path) -> Path:
    staging = repo / ".researchforge" / "experiments"
    (staging / "patches").mkdir(parents=True, exist_ok=True)
    lines = [
        "hypothesis_id: hyp-001",
        "approach_summary: Three small changes to the keyword classifier.",
        "experiments:",
    ]
    for change in CHANGES:
        (staging / "patches" / f"{change.key}.patch").write_text(change.patch, encoding="utf-8")
        lines += [
            f"  - key: {change.key}",
            f"    title: {change.title}",
            f"    change_summary: {json.dumps(change.summary)}",
            f"    patch_file: patches/{change.key}.patch",
        ]
    plan = staging / "plan.yaml"
    plan.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return plan


@contextlib.contextmanager
def _star_line_held() -> Iterator[None]:
    """The steps run quietly, so the one-time star line waits for the demo's own summary.

    They also leave the user's Claude skills alone (``IN_DEMO``): each step goes through
    the CLI's root callback, which otherwise offers or refreshes ``~/.claude/skills``.
    """
    keys = ("RESEARCHFORGE_NO_STAR_PROMPT", IN_DEMO)
    before = {key: os.environ.get(key) for key in keys}
    os.environ.update(dict.fromkeys(keys, "1"))
    try:
        yield
    finally:
        for key, value in before.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


def run_demo(target: Path) -> dict[str, Any]:
    """Build the demo project in `target` and run it; the results report as a dict."""
    target = target.resolve()
    create_repository(target)
    with contextlib.chdir(target), _star_line_held():
        _cli("init")
        _cli("project", "create", "--mode", "improve_repository", "--objective", OBJECTIVE)
        _cli("repo", "scan", ".")
        _cli("contract", "approve", "--yes")
        _add_hypothesis()
        baseline = json.loads(_cli("baseline", "run", "--json"))
        _cli("experiment", "import", str(_write_plan(target)))
        _cli("experiment", "approve", "plan-001", "--yes")
        _cli("experiment", "run", "plan-001", "--no-monitor")
        report: dict[str, Any] = json.loads(_cli("results", "show", "run-001", "--json"))
    _mark_as_demo(target)
    report["baseline"] = baseline
    return report


def _mark_as_demo(target: Path) -> None:
    """Leave a marker inside the demo's own project folder.

    A demo in a temporary folder is never added to the machine-wide registry, and the
    demo writes nothing outside its folder, so the dashboard, opened from anywhere
    else, finds it by this marker instead of showing an empty page.
    """
    from datetime import UTC, datetime

    from researchforge import __version__
    from researchforge.config.registry import DEMO_MARKER

    marker = {
        "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "version": __version__,
    }
    (target / ".researchforge" / DEMO_MARKER).write_text(
        json.dumps(marker, indent=2) + "\n", encoding="utf-8"
    )


def _reason(row: dict[str, Any]) -> str:
    """The reason's first clause: up to the first ";" outside parentheses, so a
    bracketed aside such as "(> 10.0% margin; no measured screening noise)" stays whole."""
    reason = str((row.get("decision") or {}).get("reason") or row.get("status") or "")
    depth = 0
    for i, ch in enumerate(reason):
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth = max(0, depth - 1)
        elif ch == ";" and depth == 0:
            return reason[:i]
    return reason


def demo_command(
    directory: Annotated[
        Path, typer.Argument(help="Where to create the demo project (a new or empty folder).")
    ] = Path(DEFAULT_DIR),
) -> None:
    """See ResearchForge work in under a minute: offline, no GPU, no API key, no Kaggle."""
    from researchforge.utils.star_prompt import echo_star_prompt

    typer.echo("ResearchForge demo: offline, no GPU, no API key, no Kaggle account.\n")
    typer.echo(f"A small sentiment classifier, copied to {directory}/ as a git repository.")
    typer.echo("The contract: raise F1; p95 latency must stay at or under 200 ms.")
    typer.echo("Freezing the baseline, then testing three changes, each in its own git worktree…")
    try:
        report = run_demo(directory)
    except DemoError as exc:
        typer.secho(f"\nThe demo stopped: {exc}", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=1) from exc

    metrics = report["baseline"]["metrics"]
    f1 = metrics["primary_metric"]["value"]
    latency = metrics["secondary_metrics"]["p95_latency_ms"]
    typer.echo(f"\nBaseline (frozen)  f1 {f1:.2f} · p95 latency {latency:.0f} ms\n")
    for row in report.get("candidates", []):
        delta = row.get("primary_delta") or 0.0
        typer.secho(
            f"  ✓ kept      {row['title']}: f1 {row['primary_value']:.2f} ({delta:+.2f})",
            fg=typer.colors.GREEN,
        )
    for row in report.get("rejected", []):
        typer.echo(f"  ✗ rejected  {row['title']}\n              {_reason(row)}")
    typer.echo(
        "\nThe winner is one controlled run, not yet validated. Next, from the demo folder:\n"
        f"  cd {directory}\n"
        "  researchforge dashboard --open    every run, side by side\n"
        "  researchforge validate run-001    re-run the winner to confirm it\n"
        "  researchforge ship branch         the winning change as a clean git branch\n"
        "\nOn your own repository: open it in Claude Code and run /researchforge-start,\n"
        "or see https://github.com/forger-labs-hq/researchforge#quickstart"
    )
    if report.get("candidates"):
        echo_star_prompt()
