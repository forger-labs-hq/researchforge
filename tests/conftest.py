import subprocess
from collections.abc import Callable, Iterator
from datetime import UTC, datetime
from pathlib import Path

import httpx
import pytest
from typer.testing import CliRunner

from researchforge.domain.project import Project
from researchforge.research.arxiv_client import ArxivClient

ARXIV_FIXTURES = Path(__file__).parent / "fixtures" / "arxiv"

RepoFactory = Callable[..., Path]


def pytest_addoption(parser: pytest.Parser) -> None:
    parser.addoption(
        "--shard",
        default=None,
        metavar="K/N",
        help="Run only shard K of N, split by file from tests/shard_weights.json (CI).",
    )


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    spec = config.getoption("--shard")
    if not spec:
        return
    from shard_plan import load_weights, parse, plan

    shard, total = parse(spec)
    root = Path(str(config.rootpath))

    def rel(item: pytest.Item) -> str:
        return Path(str(item.path)).resolve().relative_to(root.resolve()).as_posix()

    mine = set(plan([rel(i) for i in items], total, load_weights())[shard - 1])
    keep = [i for i in items if rel(i) in mine]
    config.hook.pytest_deselected(items=[i for i in items if rel(i) not in mine])
    items[:] = keep


@pytest.fixture(autouse=True)
def _isolated_researchforge_home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep the global registry/hub out of the real home dir and never
    auto-spawn hub server processes from tests. HOME is not redirected here,
    so the automatic skill refresh must not touch the real ~/.claude either."""
    monkeypatch.setenv("RESEARCHFORGE_HOME", str(tmp_path / "rf-home"))
    monkeypatch.setenv("RESEARCHFORGE_NO_HUB", "1")
    monkeypatch.setenv("RESEARCHFORGE_NO_SKILL_REFRESH", "1")
    # Nor may the upgrade step rewrite the person's real background-service files.
    monkeypatch.setenv("RESEARCHFORGE_NO_SERVICE_SCRUB", "1")
    # The vault's metric lookup asks Kaggle and the AI driver: never from tests.
    monkeypatch.setenv("RESEARCHFORGE_VAULT_OFFLINE", "1")
    # Alerts from tests must never reach the person's phone or their alert history.
    from researchforge.notifications import service

    monkeypatch.delenv("NTFY_TOPIC", raising=False)
    monkeypatch.setattr(service, "_NOTIFY_CONFIG_PATH", tmp_path / "rf-notify" / "notify.json")
    monkeypatch.setattr(service, "_NOTIFICATION_LOG", tmp_path / "rf-notify" / "log.jsonl")
    monkeypatch.setattr(service, "_send_ntfy", lambda notif: True)
    monkeypatch.setattr(service, "_send_telegram", lambda notif: True)
    # Projects a test registers must not appear on the person's dashboard.
    from researchforge.kaggle import workspace

    registry = tmp_path / "rf-config" / "overnight_registry.json"
    monkeypatch.setattr(workspace, "registry_path", lambda: registry)
    # Nor may a `researchforge demo` left in the machine's real temporary folder
    # appear in a test's discovery; tests that need one pass their own folders.
    from researchforge.config import registry as core_registry

    monkeypatch.setattr(core_registry, "find_temporary_demos", lambda depth=2: [])
    monkeypatch.setattr(workspace, "_temp_demo_cache", None)
    # Never ask Kaggle's API about a competition from a test.
    from researchforge.kaggle import kernel_watcher

    monkeypatch.setattr(kernel_watcher, "_max_daily", lambda artifacts_dir: None)
    # Nor read Kaggle's submission list before a send (0.4.75): nothing is listed.
    from researchforge.kaggle import submission as _submission

    monkeypatch.setattr(_submission, "on_kaggle", lambda slug, round_num: [])
    # Kaggle's machine-wide 429 back-off (0.4.76) lives in a temporary file, never the
    # person's, which their monitors read.
    from researchforge.kaggle import rate_limit

    monkeypatch.setattr(rate_limit, "_path", lambda: tmp_path / "rf-config" / "kaggle_backoff.json")
    # Queued sends are spaced 2 min apart in use; tests that check other waits send at once.
    from researchforge.kaggle import submit_queue as _submit_queue

    monkeypatch.setattr(_submit_queue, "MIN_GAP_SECONDS", 0)
    # Nor read its pages for the public-leaderboard share a submission question names.
    from researchforge.kaggle import public_share

    monkeypatch.setattr(public_share, "_read_pages", lambda slug: None)
    # Plugins installed in the dev environment must not change what tests see.
    from researchforge import plugins

    monkeypatch.setattr(plugins, "_loaded", [])


@pytest.fixture
def cli_runner() -> CliRunner:
    return CliRunner()


@pytest.fixture
def isolated_project_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Path]:
    """Run a test with `cwd` set to an isolated temp directory."""
    monkeypatch.chdir(tmp_path)
    yield tmp_path


@pytest.fixture
def sample_project() -> Project:
    now = datetime.now(UTC)
    return Project(id="abc123", name="sample-project", created_at=now, updated_at=now)


@pytest.fixture
def repo_factory(tmp_path_factory: pytest.TempPathFactory) -> RepoFactory:
    """Build a throwaway repository directory with configurable traits."""

    def _build(
        *,
        git: bool = True,
        pyproject: bool = False,
        requirements: bool = False,
        tests_dir: bool = False,
        benchmarks_dir: bool = False,
        dockerfile: bool = False,
        readme: str | None = None,
        eval_script: str | None = None,
    ) -> Path:
        repo = tmp_path_factory.mktemp("repo")
        if pyproject:
            (repo / "pyproject.toml").write_text(
                '[project]\nname = "demo-pkg"\nrequires-python = ">=3.12"\n'
                'dependencies = ["numpy>=1.26", "scikit-learn"]\n',
                encoding="utf-8",
            )
        if requirements:
            (repo / "requirements.txt").write_text("requests\n", encoding="utf-8")
        if tests_dir:
            (repo / "tests").mkdir()
            (repo / "tests" / ".keep").write_text("", encoding="utf-8")
        if benchmarks_dir:
            (repo / "benchmarks").mkdir()
            (repo / "benchmarks" / ".keep").write_text("", encoding="utf-8")
        if eval_script is not None:
            (repo / "benchmarks").mkdir(exist_ok=True)
            (repo / "benchmarks" / "evaluate.py").write_text(eval_script, encoding="utf-8")
        if dockerfile:
            (repo / "Dockerfile").write_text("FROM python:3.12\n", encoding="utf-8")
        if readme is not None:
            (repo / "README.md").write_text(readme, encoding="utf-8")
        if git:
            subprocess.run(["git", "init", "-q", "-b", "main"], cwd=repo, check=True)
            subprocess.run(
                ["git", "-C", str(repo), "config", "user.email", "t@example.com"], check=True
            )
            subprocess.run(["git", "-C", str(repo), "config", "user.name", "Test"], check=True)
            (repo / ".keep").write_text("", encoding="utf-8")
            subprocess.run(["git", "-C", str(repo), "add", "."], check=True)
            subprocess.run(["git", "-C", str(repo), "commit", "-qm", "init"], check=True)
        return repo

    return _build


@pytest.fixture
def improve_project(
    cli_runner: CliRunner, isolated_project_dir: Path, repo_factory: RepoFactory
) -> Path:
    """Improve-mode project with a scanned, ready fixture repository.

    Returns the fixture repo path; the project db lives in the isolated cwd.
    """
    from researchforge.cli import app

    repo = repo_factory(pyproject=True, tests_dir=True, benchmarks_dir=True)
    result = cli_runner.invoke(
        app,
        [
            "project",
            "create",
            "--mode",
            "improve_repository",
            "--objective",
            "Improve classification F1 without increasing latency",
        ],
    )
    assert result.exit_code == 0, result.output
    scan = cli_runner.invoke(app, ["repo", "scan", str(repo)])
    assert scan.exit_code == 0, scan.output
    return repo


EVAL_SCRIPTS = Path(__file__).parent / "fixtures" / "eval_scripts"

CONTRACT_TEMPLATE = """\
version: 1
project:
  name: {name}
  mode: improve_repository
objective:
  description: "Improve classification F1 without increasing latency"
  primary_metric:
    name: f1
    direction: maximize
  hard_constraints: []
  secondary_metrics:
    - p95_latency_ms
repository:
  baseline_ref: main
execution:
  mode: auto
  trusted_repository: true
  setup_command: null
  full_command: "python benchmarks/evaluate.py"
  result_file: artifacts/results.json
  timeout_minutes: 5
  cpu_limit: 1
  memory_mb: 1024
  max_experiments: 4
permissions:
  editable_paths:
    - src/
  protected_paths:
    - benchmarks/
network:
  mode: none
secrets:
  forward_environment_variables: []
validation:
  repeat_finalists: 2
  require_existing_tests: false
shipping:
  allow_branch_creation: true
  allow_draft_pr: false
"""


@pytest.fixture
def contracted_project(
    cli_runner: CliRunner,
    isolated_project_dir: Path,
    repo_factory: RepoFactory,
) -> Path:
    """Improve-mode project with a scanned repo, eval script, and approved contract.

    Returns the fixture repo path. The repo has no Dockerfile, so the auto
    resolver deterministically lands on venv (trusted, python via requirements).
    """
    from researchforge.cli import app

    repo = repo_factory(
        requirements=True,
        eval_script=(EVAL_SCRIPTS / "good.py").read_text(encoding="utf-8"),
    )
    (repo / "src").mkdir(exist_ok=True)
    result = cli_runner.invoke(
        app,
        [
            "project",
            "create",
            "--mode",
            "improve_repository",
            "--objective",
            "Improve classification F1 without increasing latency",
        ],
    )
    assert result.exit_code == 0, result.output
    assert cli_runner.invoke(app, ["repo", "scan", str(repo)]).exit_code == 0

    contract_file = repo / "researchforge.yaml"
    contract_file.write_text(CONTRACT_TEMPLATE.format(name=repo.name), encoding="utf-8")
    approve = cli_runner.invoke(app, ["contract", "approve", "--yes"])
    assert approve.exit_code == 0, approve.output
    return repo


FUNNEL_CONTRACT_TEMPLATE = """\
version: 1
project:
  name: {name}
  mode: improve_repository
objective:
  description: "Improve classification F1 without increasing latency"
  primary_metric:
    name: f1
    direction: maximize
  hard_constraints:
    - name: p95_latency_ms
      operator: "<="
      value: 200
  secondary_metrics:
    - p95_latency_ms
repository:
  baseline_ref: main
execution:
  mode: auto
  trusted_repository: true
  setup_command: null
  screening_command: "python benchmarks/evaluate.py --quick"
  full_command: "python benchmarks/evaluate.py"
  result_file: artifacts/results.json
  timeout_minutes: 5
  cpu_limit: 1
  memory_mb: 1024
  max_experiments: 6
permissions:
  editable_paths:
    - src/
  protected_paths:
    - benchmarks/
network:
  mode: none
secrets:
  forward_environment_variables: []
validation:
  repeat_finalists: 2
  require_existing_tests: false
shipping:
  allow_branch_creation: true
  allow_draft_pr: false
"""


@pytest.fixture
def funnel_project(
    cli_runner: CliRunner,
    isolated_project_dir: Path,
    repo_factory: RepoFactory,
) -> Path:
    """Baselined project wired for the experiment funnel: knob-driven
    deterministic evaluator, screening command, and a latency hard constraint.

    Returns the fixture repo path.
    """
    from contextlib import closing

    from researchforge.cli import app
    from researchforge.domain.hypothesis import Hypothesis, Level, NoveltyConfidence
    from researchforge.storage.db import open_project_db
    from researchforge.storage.hypothesis_repository import replace_hypotheses
    from researchforge.storage.project_repository import get_project

    repo = repo_factory(
        requirements=True,
        eval_script=(EVAL_SCRIPTS / "knobs.py").read_text(encoding="utf-8"),
    )
    result = cli_runner.invoke(
        app,
        [
            "project",
            "create",
            "--mode",
            "improve_repository",
            "--objective",
            "Improve classification F1 without increasing latency",
        ],
    )
    assert result.exit_code == 0, result.output
    assert cli_runner.invoke(app, ["repo", "scan", str(repo)]).exit_code == 0

    (repo / "researchforge.yaml").write_text(
        FUNNEL_CONTRACT_TEMPLATE.format(name=repo.name), encoding="utf-8"
    )
    approve = cli_runner.invoke(app, ["contract", "approve", "--yes"])
    assert approve.exit_code == 0, approve.output

    hypothesis = Hypothesis(
        hypothesis_id="hyp-001",
        title="Caching improves F1 cheaply",
        claim="Memoizing hot paths improves F1 without latency cost.",
        rationale="Fixture rationale.",
        feasibility=Level.HIGH,
        estimated_effort=Level.LOW,
        novelty_confidence=NoveltyConfidence.UNKNOWN,
        proposed_experiment="Apply caching variants and benchmark.",
    )
    with closing(open_project_db()) as conn:
        project = get_project(conn)
        assert project is not None
        replace_hypotheses(conn, project.id, [hypothesis])

    baseline = cli_runner.invoke(app, ["baseline", "run"])
    assert baseline.exit_code == 0, baseline.output
    return repo


@pytest.fixture
def baselined_project(cli_runner: CliRunner, contracted_project: Path) -> Path:
    """Contracted project with a stored hypothesis and a successful venv baseline.

    Returns the fixture repo path (cwd holds the project db and staging dirs).
    """
    from contextlib import closing
    from datetime import UTC as _UTC
    from datetime import datetime as _datetime

    from researchforge.cli import app
    from researchforge.domain.hypothesis import (
        Hypothesis,
        Level,
        NoveltyConfidence,
    )
    from researchforge.storage.db import open_project_db
    from researchforge.storage.hypothesis_repository import replace_hypotheses
    from researchforge.storage.project_repository import get_project

    _ = _datetime.now(_UTC)
    hypothesis = Hypothesis(
        hypothesis_id="hyp-001",
        title="Caching improves F1 cheaply",
        claim="Memoizing hot paths improves F1 without latency cost.",
        rationale="Fixture rationale.",
        feasibility=Level.HIGH,
        estimated_effort=Level.LOW,
        novelty_confidence=NoveltyConfidence.UNKNOWN,
        proposed_experiment="Apply caching variants and benchmark.",
    )
    with closing(open_project_db()) as conn:
        project = get_project(conn)
        assert project is not None
        replace_hypotheses(conn, project.id, [hypothesis])

    result = cli_runner.invoke(app, ["baseline", "run"])
    assert result.exit_code == 0, result.output
    return contracted_project


KNOB_PATCH_TEMPLATE = """\
diff --git a/src/algo.py b/src/algo.py
new file mode 100644
--- /dev/null
+++ b/src/algo.py
@@ -0,0 +1,2 @@
+IMPROVEMENT = {improvement}
+LATENCY = {latency}
"""


def stage_experiment_plan(base: Path, entries: list[tuple[str, str]]) -> Path:
    """Write plan.yaml + patches into the handshake staging dir."""
    staging = base / ".researchforge" / "experiments"
    patches = staging / "patches"
    patches.mkdir(parents=True, exist_ok=True)
    lines = [
        "hypothesis_id: hyp-001",
        "approach_summary: Knob variants.",
        "experiments:",
    ]
    for key, patch_text in entries:
        (patches / f"{key}.patch").write_text(patch_text, encoding="utf-8")
        lines += [
            f"  - key: {key}",
            f"    title: Variant {key}",
            f"    change_summary: Set knobs for {key}.",
            f"    patch_file: patches/{key}.patch",
        ]
    plan = staging / "plan.yaml"
    plan.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return plan


@pytest.fixture
def validated_project(
    cli_runner: CliRunner, funnel_project: Path, isolated_project_dir: Path
) -> Path:
    """Funnel project with a VALIDATED winner (exp-001) and a rejected loser
    (exp-002, latency violator). Returns the fixture repo path."""
    from researchforge.cli import app

    plan = stage_experiment_plan(
        isolated_project_dir,
        [
            ("improve", KNOB_PATCH_TEMPLATE.format(improvement=5, latency=150.0)),
            ("hot", KNOB_PATCH_TEMPLATE.format(improvement=6, latency=250.0)),
        ],
    )
    assert cli_runner.invoke(app, ["experiment", "import", str(plan)]).exit_code == 0
    assert cli_runner.invoke(app, ["experiment", "approve", "plan-001", "--yes"]).exit_code == 0
    assert cli_runner.invoke(app, ["experiment", "run", "plan-001"]).exit_code == 0
    validate = cli_runner.invoke(app, ["validate", "run-001", "--yes"])
    assert validate.exit_code == 0, validate.output
    return funnel_project


def _fixture_arxiv_client(**kwargs: object) -> ArxivClient:
    """Client serving fixture pages (page1 for start=0, page2 otherwise), no sleeping."""

    def handler(request: httpx.Request) -> httpx.Response:
        page = "search_page1.xml" if request.url.params["start"] == "0" else "search_page2.xml"
        return httpx.Response(200, text=(ARXIV_FIXTURES / page).read_text(encoding="utf-8"))

    return ArxivClient(
        client=httpx.Client(transport=httpx.MockTransport(handler)), sleep=lambda s: None
    )


@pytest.fixture
def patched_arxiv(monkeypatch: pytest.MonkeyPatch) -> None:
    import researchforge.research.cli as research_cli

    monkeypatch.setattr(research_cli, "ArxivClient", _fixture_arxiv_client)


@pytest.fixture
def initialized_project(cli_runner: CliRunner, isolated_project_dir: Path) -> Path:
    """An isolated cwd with a defined explore-mode project."""
    from researchforge.cli import app

    result = cli_runner.invoke(
        app,
        [
            "project",
            "create",
            "--mode",
            "explore_research_idea",
            "--objective",
            "Can uncertainty-aware routing outperform fixed routing?",
        ],
    )
    assert result.exit_code == 0, result.output
    return isolated_project_dir
