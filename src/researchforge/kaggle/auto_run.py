"""The project's driver, and auto-run: rounds on untested ideas with no chat open.

The *driver* is one per-project choice — ``claude``, ``cursor`` or ``byok`` —
stored in ``auto_run.json`` and switchable at any time (``kaggle driver``, the
dashboard, ``/overnight driver …``). Everything unattended reads it: auto-run
launches, and, with ``route_sensors`` on, the AI calls the sensors make (notebook
ideas, arXiv scans, re-synthesis) through :func:`project_provider`. A switch takes
effect at the next launch or sensor call; a launch already running finishes on
the driver it started with unless it is stopped.

The watchers only fill ``pending_hypotheses.json``. Without this, a round runs only
when someone opens a chat (Claude Code or Cursor) or runs ``kaggle run`` by hand.
The ``auto_run_sensor`` closes that gap: each monitor cycle — and, with
``back_to_back`` on (the default), every few minutes between cycles — it checks the
gates below and, if they all pass, starts one *launch*: up to ``rounds_per_launch``
rounds driven by one of three drivers, unattended. So launches follow each other
until a gate stops them, instead of one every few hours:

* ``claude`` — headless Claude Code (``claude -p``) following the overnight skill,
  allowed only ``researchforge kaggle …`` commands and file edits in the project;
* ``cursor`` — the Cursor agent CLI (``cursor-agent -p``) with the same prompt;
* ``byok``   — ``researchforge kaggle run`` with an AI API key (no chat agent).

Gates, all required: setup done, loop not paused, no question that holds the loop
(``ask --hold``; submission offers and other questions never stop it), no round
already running, untested ideas in the pool, today's round count under
``max_rounds_per_day``, the Kaggle GPU cap not reached, Kaggle's weekly GPU quota
not used up (for GPU rounds), and the driver ready (binary found and signed in,
or its key present).

The sensor never waits on a launch. It spawns a detached child
(``python -m researchforge.kaggle.auto_run_child <artifacts_dir> <slug>``) that runs the
driver with a time limit, records the outcome in ``auto_run_state.json`` and
sends a notification. Nothing here submits to Kaggle.

Unattended processes (launchd) see no shell profile, so keys and tokens come
from ``~/.config/researchforge/auto_run.env`` (``KEY=value`` lines, readable only
by you, mode 600): ``CLAUDE_CODE_OAUTH_TOKEN`` from ``claude setup-token``,
``CURSOR_API_KEY``, or ``ANTHROPIC_API_KEY`` / ``GEMINI_API_KEY`` /
``OPENAI_API_KEY`` for ``byok``. They are passed to the driver only.
"""

from __future__ import annotations

import contextlib
import json
import os
import re
import shutil
import signal
import sqlite3
import stat
import subprocess
import sys
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

from researchforge.kaggle.workspace import atomic_write_json, read_json
from researchforge.storage.db import db_connection

SENSOR = "auto_run_sensor"
CONFIG_FILE = "auto_run.json"
STATE_FILE = "auto_run_state.json"
LOG_FILE = "auto_run.log"
DRIVERS = ("claude", "cursor", "byok")
BYOK_KEYS = ("ANTHROPIC_API_KEY", "GEMINI_API_KEY", "GOOGLE_API_KEY", "OPENAI_API_KEY")


# What detect_host reads: a process started on someone else's behalf (the dashboard's
# setup wizard) drops these, so setup does not claim it ran inside an agent.
HOST_MARKERS = ("CLAUDECODE", "AI_AGENT", "CURSOR_AGENT", "CURSOR_TRACE_ID")


def detect_host(env: dict[str, str] | None = None) -> tuple[str, str]:
    """The coding agent this process runs inside: ("claude" | "cursor" | "", why).

    Claude Code marks its shells with ``CLAUDECODE=1`` and ``AI_AGENT=claude-code_…``;
    Cursor's agent shells set ``CURSOR_AGENT`` (or an ``AI_AGENT`` naming Cursor) and
    its terminal ``CURSOR_TRACE_ID``.
    """
    env = dict(os.environ) if env is None else env
    agent = env.get("AI_AGENT", "").lower()
    if env.get("CLAUDECODE") == "1" or agent.startswith("claude"):
        return "claude", "you are running this from Claude Code"
    if env.get("CURSOR_AGENT") or agent.startswith("cursor") or env.get("CURSOR_TRACE_ID"):
        return "cursor", "you are running this from Cursor"
    return "", ""


def suggested_driver(artifacts_dir: Path, env: dict[str, str] | None = None) -> tuple[str, str]:
    """The driver that matches how this project already runs, and why.

    Setup's own choice wins: a project set up headless on an API key keeps using
    it. Otherwise the agent setup ran inside, then the agent running this now.
    """
    setup = read_json(artifacts_dir / "overnight_setup.json", {}) or {}
    mode = str(setup.get("ai_provider_mode") or "claude_code")
    if mode != "claude_code":
        return "byok", f"setup runs this project headless on your {mode} key"
    host = str(setup.get("agent_host") or "")
    if host in ("claude", "cursor"):
        name = "Claude Code" if host == "claude" else "Cursor"
        if setup.get("agent_host_source") == "picked":
            return host, f"you picked {name} for this project"
        return host, f"setup ran inside {name}"
    host, why = detect_host(env)
    if host:
        return host, why
    return "claude", "no agent or API key detected; Claude Code is the default"


def env_file() -> Path:
    return Path.home() / ".config" / "researchforge" / "auto_run.env"


@dataclass
class AutoRunConfig:
    driver: str = "claude"
    rounds_per_launch: int = 2
    max_rounds_per_day: int = 20
    back_to_back: bool = True  # next launch within minutes of the last, not next cycle
    max_minutes: int = 240  # a launch still running after this is stopped
    model: str = ""  # optional model id for the claude / cursor driver
    cli_path: str = ""  # optional explicit path to the claude / cursor-agent binary
    route_sensors: bool = True  # sensors' AI calls go through this driver too

    def save(self, artifacts_dir: Path) -> None:
        atomic_write_json(artifacts_dir / CONFIG_FILE, asdict(self))

    @classmethod
    def load(cls, artifacts_dir: Path) -> AutoRunConfig:
        raw = read_json(artifacts_dir / CONFIG_FILE, None)
        if not isinstance(raw, dict):  # never configured: match how the project runs
            raw = {"driver": suggested_driver(artifacts_dir)[0]}
        known = set(cls.__dataclass_fields__)
        cfg = cls(**{k: v for k, v in raw.items() if k in known})
        if cfg.driver not in DRIVERS:
            cfg.driver = "claude"
        cfg.rounds_per_launch = max(1, min(int(cfg.rounds_per_launch), 20))
        cfg.max_rounds_per_day = max(1, min(int(cfg.max_rounds_per_day), 100))
        cfg.max_minutes = max(10, min(int(cfg.max_minutes), 24 * 60))
        return cfg


def set_driver(
    artifacts_dir: Path,
    driver: str,
    *,
    model: str | None = None,
    route_sensors: bool | None = None,
) -> AutoRunConfig:
    """Switch the project's driver. Takes effect at the next launch or sensor call.

    The setup file is updated to match, so status output and later suggestions
    describe how the project now runs.
    """
    if driver not in DRIVERS:
        raise ValueError(f"driver must be one of {', '.join(DRIVERS)}")
    from researchforge.kaggle.run_config import record_change

    cfg = AutoRunConfig.load(artifacts_dir)
    record_change(artifacts_dir, "driver", cfg.driver, driver)
    if route_sensors is not None:
        record_change(artifacts_dir, "sensors_use_driver", cfg.route_sensors, route_sensors)
    if driver != cfg.driver:
        cfg.model = ""  # a model id belongs to one driver
    cfg.driver = driver
    if model is not None:
        cfg.model = model
    if route_sensors is not None:
        cfg.route_sensors = route_sensors
    cfg.save(artifacts_dir)
    setup_path = artifacts_dir / "overnight_setup.json"
    setup = read_json(setup_path, None)
    if isinstance(setup, dict):
        if driver == "byok":
            provider = api_provider()
            if provider is not None:
                setup["ai_provider_mode"] = provider.name.split("/")[0]
            setup["agent_host"] = ""
        else:
            setup["ai_provider_mode"] = "claude_code"  # an agent drives the loop
            setup["agent_host"] = driver
            setup["agent_host_source"] = "picked"  # chosen, not where setup happened to run
        atomic_write_json(setup_path, setup)
    return AutoRunConfig.load(artifacts_dir)


def setup_steps(driver: str) -> list[str]:
    """What a person does once so this driver can run unattended: copy-paste commands."""
    if driver == "claude":
        binary = find_binary("claude")
        return [
            "Get a token with `claude setup-token` (a browser opens once) and paste it in the "
            "dashboard's Keys & accounts — or in your own terminal run:  "
            "researchforge kaggle driver-login claude",
            "Claude Code found: "
            + (binary or "not installed — npm i -g @anthropic-ai/claude-code"),
            "Limits: only `researchforge kaggle …` commands and file edits inside the project",
        ]
    if driver == "cursor":
        binary = find_binary("cursor")
        return [
            "Install the Cursor agent CLI if needed:  curl https://cursor.com/install -fsS | bash"
            if not binary
            else f"Cursor agent CLI found: {binary}",
            "Paste a Cursor API key in the dashboard's Keys & accounts — or in your own "
            "terminal run:  researchforge kaggle driver-login cursor",
            "Limits: instructions only — headless Cursor needs --force, which allows any command",
        ]
    return [
        "Paste an Anthropic, Gemini or OpenAI key in the dashboard's Keys & accounts — or in "
        "your own terminal run:  researchforge kaggle driver-login byok",
        "Or use a local model: RESEARCHFORGE_LLM=ollama/<model>",
        "Billed per token by the provider; no chat agent involved",
    ]


@dataclass
class Readiness:
    ready: bool
    detail: str
    binary: str = ""
    fix: str = ""
    keys: list[str] = field(default_factory=list)  # names only, never values


# ---------------------------------------------------------------------------
# Keys and binaries
# ---------------------------------------------------------------------------


def load_env_file(path: Path | None = None) -> tuple[dict[str, str], str]:
    """``KEY=value`` pairs from the auto-run env file, and a problem if it is unsafe."""
    path = path or env_file()
    if not path.is_file():
        return {}, ""
    mode = stat.S_IMODE(path.stat().st_mode)
    if mode & 0o077:
        return {}, f"{path} is readable by others (mode {oct(mode)}); run: chmod 600 {path}"
    values: dict[str, str] = {}
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.removeprefix("export ").partition("=")
        values[key.strip()] = value.strip().strip("'\"")
    return values, ""


_LOGIN_FIX = (
    "dashboard → Keys & accounts, or in your own terminal: researchforge kaggle driver-login {}"
)
CLOUD_KEYS = ("RUNPOD_API_KEY", "LAMBDA_API_KEY", "VAST_API_KEY")
STORABLE_KEYS = ("CLAUDE_CODE_OAUTH_TOKEN", "CURSOR_API_KEY", *BYOK_KEYS, *CLOUD_KEYS)


def store_key(name: str, value: str, path: Path | None = None) -> Path:
    """Write or replace one ``KEY=value`` line in the env file, kept at mode 600."""
    if name not in STORABLE_KEYS:
        raise ValueError(f"key must be one of {', '.join(STORABLE_KEYS)}")
    if not value or "\n" in value:
        raise ValueError("the value must be one non-empty line")
    path = path or env_file()
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = path.read_text().splitlines() if path.is_file() else []
    kept = [ln for ln in lines if ln.strip().removeprefix("export ").partition("=")[0] != name]
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w") as fh:
        fh.write("\n".join([*kept, f"{name}={value}"]) + "\n")
    path.chmod(0o600)
    return path


def _newest(paths: list[Path]) -> Path | None:
    files = [p for p in paths if p.is_file() and os.access(p, os.X_OK)]
    return max(files, key=lambda p: p.stat().st_mtime) if files else None


def find_binary(driver: str, override: str = "") -> str:
    """The claude / cursor-agent executable, or "" if none is installed."""
    if override:
        return override if Path(override).is_file() else ""
    home = Path.home()
    if driver == "claude":
        # Inside Claude Code, the binary running right now.
        running = os.environ.get("CLAUDE_CODE_EXECPATH", "")
        if running and Path(running).is_file():
            return running
        on_path = shutil.which("claude")
        if on_path:
            return on_path
        fixed = [
            home / ".claude" / "local" / "claude",
            home / ".local" / "bin" / "claude",
            Path("/opt/homebrew/bin/claude"),
            Path("/usr/local/bin/claude"),
        ]
        hit = next((p for p in fixed if p.is_file()), None)
        if hit:
            return str(hit)
        # The Claude desktop app bundles one; its folder changes with each update.
        bundled = (home / "Library" / "Application Support" / "Claude" / "claude-code").glob(
            "*/*/claude.app/Contents/MacOS/claude"
        )
        newest = _newest(list(bundled))
        return str(newest) if newest else ""
    if driver == "cursor":
        on_path = shutil.which("cursor-agent")
        if on_path:
            return on_path
        fixed = [
            home / ".local" / "bin" / "cursor-agent",
            home / ".cursor" / "bin" / "cursor-agent",
        ]
        hit = next((p for p in fixed if p.is_file()), None)
        return str(hit) if hit else ""
    return ""


def readiness(cfg: AutoRunConfig, *, check_login: bool = True) -> Readiness:
    """Whether the configured driver can run unattended right now."""
    env, env_problem = load_env_file()
    if env_problem:
        return Readiness(False, env_problem, fix=f"chmod 600 {env_file()}")
    keys = sorted(k for k in env if env[k])
    if cfg.driver == "byok":
        have = [k for k in BYOK_KEYS if os.environ.get(k) or env.get(k)]
        local = os.environ.get("RESEARCHFORGE_LLM") or env.get("RESEARCHFORGE_LLM")
        if have or local:
            return Readiness(
                True, f"API key found: {', '.join(have) or 'RESEARCHFORGE_LLM'}", keys=keys
            )
        return Readiness(
            False,
            "no AI API key reaches the background monitor",
            fix=_LOGIN_FIX.format("byok"),
            keys=keys,
        )
    binary = find_binary(cfg.driver, cfg.cli_path)
    if cfg.driver == "claude":
        if not binary:
            return Readiness(
                False,
                "Claude Code CLI not found",
                fix="install it (npm i -g @anthropic-ai/claude-code) or set --cli-path",
            )
        if env.get("CLAUDE_CODE_OAUTH_TOKEN") or env.get("ANTHROPIC_API_KEY"):
            return Readiness(True, "token in the auto-run env file", binary, keys=keys)
        if not check_login:
            return Readiness(True, "binary found (sign-in not checked)", binary, keys=keys)
        try:
            out = subprocess.run(
                [binary, "auth", "status"], capture_output=True, text=True, timeout=20, check=False
            ).stdout
            logged_in = bool(json.loads(out or "{}").get("loggedIn"))
        except (OSError, subprocess.TimeoutExpired, ValueError):
            logged_in = False
        if logged_in:
            return Readiness(True, "signed in", binary, keys=keys)
        return Readiness(
            False,
            "Claude Code CLI is not signed in for unattended use",
            binary,
            fix=_LOGIN_FIX.format("claude"),
            keys=keys,
        )
    # cursor
    if not binary:
        return Readiness(
            False,
            "Cursor agent CLI (cursor-agent) not found",
            fix="install it: curl https://cursor.com/install -fsS | bash",
        )
    if env.get("CURSOR_API_KEY"):
        return Readiness(True, "CURSOR_API_KEY in the auto-run env file", binary, keys=keys)
    if not check_login:
        return Readiness(True, "binary found (sign-in not checked)", binary, keys=keys)
    try:
        proc = subprocess.run(
            [binary, "status"], capture_output=True, text=True, timeout=20, check=False
        )
        text = (proc.stdout + proc.stderr).lower()
        logged_in = proc.returncode == 0 and "not logged in" not in text
    except (OSError, subprocess.TimeoutExpired):
        logged_in = False
    if logged_in:
        return Readiness(True, "signed in", binary, keys=keys)
    return Readiness(
        False,
        "cursor-agent is not signed in",
        binary,
        fix=_LOGIN_FIX.format("cursor"),
        keys=keys,
    )


# ---------------------------------------------------------------------------
# AI calls through the driver (sensors, re-synthesis, the API-key loop)
# ---------------------------------------------------------------------------


@contextlib.contextmanager
def _env_file_applied() -> Any:
    """Keys from the auto-run env file, visible to provider construction only."""
    values, problem = load_env_file()
    added = {k: v for k, v in values.items() if v and not os.environ.get(k)} if not problem else {}
    os.environ.update(added)
    try:
        yield
    finally:
        for k in added:
            os.environ.pop(k, None)


def api_provider() -> Any:
    """An API-key provider from the environment or the auto-run env file, or None."""
    from researchforge.ai.providers import get_provider

    with _env_file_applied():
        try:
            return get_provider()
        except RuntimeError:
            return None


def _claude_json(stdout: str) -> dict[str, Any] | None:
    """Claude Code's ``--output-format json`` reply, or None if it printed something else."""
    try:
        out = json.loads(stdout)
    except ValueError:
        return None
    return out if isinstance(out, dict) else None


def claude_usage(out: dict[str, Any]) -> list[tuple[str, Any]]:
    """(model, Usage) per model from a Claude Code JSON reply, cached prompt tokens included.

    ``modelUsage`` covers the whole session (every turn, every model a launch used);
    the top-level ``usage`` is the fallback for replies without it.
    """
    from researchforge.ai.usage import Usage

    def n(v: Any) -> int:
        return int(v) if isinstance(v, (int, float)) and v > 0 else 0

    rows: list[tuple[str, Any]] = []
    for model, m in (out.get("modelUsage") or {}).items():
        if not isinstance(m, dict):
            continue
        read, write = n(m.get("cacheReadInputTokens")), n(m.get("cacheCreationInputTokens"))
        cost = m.get("costUSD")
        rows.append(
            (
                str(model),
                Usage(
                    input_tokens=n(m.get("inputTokens")) + read + write,
                    output_tokens=n(m.get("outputTokens")),
                    cache_read_tokens=read,
                    cache_write_tokens=write,
                    cost_usd=float(cost) if isinstance(cost, (int, float)) else None,
                ),
            )
        )
    if rows:
        return rows
    u = out.get("usage") or {}
    if not isinstance(u, dict) or not u:
        return []
    read, write = n(u.get("cache_read_input_tokens")), n(u.get("cache_creation_input_tokens"))
    cost = out.get("total_cost_usd")
    return [
        (
            "",
            Usage(
                input_tokens=n(u.get("input_tokens")) + read + write,
                output_tokens=n(u.get("output_tokens")),
                cache_read_tokens=read,
                cache_write_tokens=write,
                cost_usd=float(cost) if isinstance(cost, (int, float)) else None,
            ),
        )
    ]


def _sum_usage(usages: list[Any]) -> Any:
    from researchforge.ai.usage import Usage

    costs = [u.cost_usd for u in usages if u.cost_usd is not None]
    return Usage(
        input_tokens=sum(u.input_tokens for u in usages),
        output_tokens=sum(u.output_tokens for u in usages),
        cache_read_tokens=sum(u.cache_read_tokens for u in usages),
        cache_write_tokens=sum(u.cache_write_tokens for u in usages),
        cost_usd=sum(costs) if costs else None,
    )


class AgentCLIProvider:
    """One-shot text generation through a coding agent's CLI, with every tool off.

    Lets sensors use the project's Claude Code or Cursor driver instead of an API
    key. Claude Code reports tokens and cost in its JSON output, so these calls are
    metered like API calls; Cursor's are recorded with zero tokens.
    """

    def __init__(self, driver: str, binary: str, model: str = "", timeout: int = 600) -> None:
        self.driver, self.binary, self.model, self.timeout = driver, binary, model, timeout

    @property
    def name(self) -> str:
        return f"{self.driver}-cli/{self.model or 'default'}"

    def generate(self, system: str, user: str, *, max_tokens: int = 8192) -> str:
        from researchforge.ai.providers import _metered

        prompt_in: str | None = None
        if self.driver == "claude":
            # The prompt goes on stdin: as an argument, one starting with "-" (a list of
            # notebook titles) is read as an option and the call fails before it starts.
            prompt_in = user
            cmd = [
                self.binary,
                "-p",
                "--system-prompt",
                system,
                "--tools",
                "",
                "--strict-mcp-config",
                "--no-session-persistence",
                "--output-format",
                "json",
            ]
        else:  # cursor: no --force, so it cannot write files or run commands
            cmd = [self.binary, "-p", f"{system}\n\n{user}", "--output-format", "text"]
        if self.model:
            cmd += ["--model", self.model]
        env = dict(os.environ)
        env.update(load_env_file()[0])
        with _metered(self.name) as meter:
            proc = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=self.timeout,
                env=env,
                input=prompt_in,
                stdin=None if prompt_in is not None else subprocess.DEVNULL,
                check=False,
            )
            out = _claude_json(proc.stdout) if self.driver == "claude" else None
            if out is not None:
                rows = claude_usage(out)
                if rows:
                    meter.model = max(rows, key=lambda r: r[1].cost_usd or 0.0)[0]
                    meter.usage = _sum_usage([u for _, u in rows])
            if proc.returncode != 0:
                raise RuntimeError(
                    f"{self.driver} exited {proc.returncode}: {(proc.stderr or proc.stdout)[-300:]}"
                )
            if out is None:
                return proc.stdout.strip()
            if out.get("is_error"):
                raise RuntimeError(f"claude: {str(out.get('result'))[:300]}")
            return str(out.get("result") or "")


def project_provider(artifacts_dir: Path, purpose: str, *, sensor: bool = True) -> Any:
    """The AI a project's unattended work should use, metered — or None.

    ``sensor=True`` (watcher ideas, arXiv, re-synthesis): the project's Claude Code
    or Cursor driver when ``route_sensors`` is on and it is ready, else an API key.
    ``sensor=False`` (the API-key loop's proposals): an API key only.
    """
    from researchforge.kaggle.token_log import metered

    cfg = AutoRunConfig.load(artifacts_dir)
    # Inside that same agent (a chat, or an auto-run launch) the agent does the work
    # itself; calling its CLI again would start a second agent inside the first.
    inside = detect_host()[0] == cfg.driver
    if sensor and cfg.route_sensors and cfg.driver in ("claude", "cursor") and not inside:
        ready = readiness(cfg)
        if ready.ready and ready.binary:
            agent = AgentCLIProvider(cfg.driver, ready.binary, cfg.model)
            return metered(agent, artifacts_dir, purpose)
    return metered(api_provider(), artifacts_dir, purpose)


# ---------------------------------------------------------------------------
# Which driver ran each round
# ---------------------------------------------------------------------------

ROUND_DRIVERS_FILE = "round_drivers.json"


def record_round_driver(artifacts_dir: Path, round_num: int, driver: str = "") -> str:
    """Note which driver ran a round: auto-run's, the agent in use, or "byok"."""
    driver = driver or os.environ.get("RESEARCHFORGE_DRIVER", "") or detect_host()[0] or "manual"
    data = read_json(artifacts_dir / ROUND_DRIVERS_FILE, {}) or {}
    if not isinstance(data, dict):
        data = {}
    data[str(round_num)] = {
        "driver": driver,
        "auto_run": os.environ.get("RESEARCHFORGE_AUTO_RUN") == "1",
        "at": datetime.now().isoformat(timespec="seconds"),
    }
    with contextlib.suppress(OSError):
        atomic_write_json(artifacts_dir / ROUND_DRIVERS_FILE, data)
    return driver


def round_drivers(artifacts_dir: Path) -> dict[str, dict[str, Any]]:
    data = read_json(artifacts_dir / ROUND_DRIVERS_FILE, {}) or {}
    return {k: v for k, v in data.items() if isinstance(v, dict)} if isinstance(data, dict) else {}


# ---------------------------------------------------------------------------
# Gates
# ---------------------------------------------------------------------------


def rounds_today(artifacts_dir: Path) -> int:
    db = artifacts_dir / "experiment_log.db"
    if not db.is_file():
        return 0
    today = datetime.now().date().isoformat()
    try:
        with db_connection(f"file:{db}?mode=ro", uri=True) as conn:
            row = conn.execute(
                "SELECT COUNT(*) FROM experiments WHERE started_at LIKE ?", (today + "%",)
            ).fetchone()
    except sqlite3.Error:
        return 0
    return int(row[0]) if row else 0


def rounds_total(artifacts_dir: Path) -> int:
    from researchforge.kaggle.experiment_loop import load_rounds

    return len(load_rounds(artifacts_dir / "experiment_log.db", include_archived=True))


def _pid_alive(pid: Any) -> bool:
    try:
        os.kill(int(pid), 0)
    except (ProcessLookupError, ValueError, TypeError):
        return False
    except PermissionError:
        return True
    return True


def round_in_flight(artifacts_dir: Path) -> bool:
    from researchforge.kaggle.experiment_loop import recover_interrupted_round

    recover_interrupted_round(artifacts_dir)  # a dead process's lock must not block forever
    if (artifacts_dir / "execute_round.lock").exists():
        return True
    inflight = read_json(artifacts_dir / "inflight_rounds.json", {}) or {}
    return (
        any(isinstance(v, dict) and _pid_alive(v.get("pid")) for v in inflight.values())
        if isinstance(inflight, dict)
        else False
    )


EMPTY_LAUNCH_MIN_GAP_MINUTES = 30
"""After a launch that ran nothing, the shortest wait even when something changed."""

EMPTY_LAUNCH_COOLDOWN_MINUTES = (60, 360)
"""After a launch that ran nothing and nothing changed since: the first wait, and the
longest. It doubles with each empty launch in a row."""


def situation(artifacts_dir: Path) -> str:
    """A fingerprint of everything that could make a round worth running now.

    The ideas at the top of the pool, the questions and their answers, the scored
    submissions, the rounds, your steering and the settings. A launch that ran
    nothing records it, and the next launch waits until it changes. Before this,
    back-to-back launches re-started every ~5 minutes all day: each Claude session
    concluded, correctly, that nothing was worth running, and cost about $0.50.
    """
    import hashlib

    from researchforge.kaggle import control
    from researchforge.kaggle.hypothesis_pool import idea_key, rank_untested, setup_direction

    def safe(read: Any) -> Any:
        try:
            return read()
        except Exception:
            return None

    snap = read_json(artifacts_dir / "submissions.json", {}) or {}
    scored = [
        (s.get("ref") or s.get("date"), s.get("publicscore", s.get("publicScore")))
        for s in (snap.get("submissions", []) if isinstance(snap, dict) else [])
        if isinstance(s, dict) and s.get("publicscore", s.get("publicScore")) not in (None, "")
    ]
    parts = {
        "top_ideas": safe(
            lambda: [
                idea_key(str(h.get("idea") or ""))
                for h in rank_untested(artifacts_dir, setup_direction(artifacts_dir))[:5]
            ]
        ),
        "questions": safe(
            lambda: sorted((i.id, i.status) for i in control.load_interactions(artifacts_dir))
        ),
        "scored": sorted(map(str, scored)),
        "rounds": safe(lambda: rounds_total(artifacts_dir)),
        "control": read_json(artifacts_dir / "loop_control.json", None),
        "steering": read_json(artifacts_dir / "steering.json", None),
        "pins": read_json(artifacts_dir / "pinned_ideas.json", None),
        "setup_budget": (read_json(artifacts_dir / "overnight_setup.json", {}) or {}).get(
            "max_experiments"
        ),
        "config": read_json(artifacts_dir / CONFIG_FILE, None),
    }
    blob = json.dumps(parts, sort_keys=True, default=str)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()[:16]


def _empty_streak(state: dict[str, Any]) -> int:
    streak = 0
    for record in reversed([h for h in state.get("history", []) if isinstance(h, dict)]):
        if record.get("status") == "finished" and not record.get("rounds_run"):
            streak += 1
        else:
            break
    return streak


def empty_launch_wait(
    artifacts_dir: Path, now: datetime | None = None
) -> tuple[datetime, bool, str] | None:
    """When the next launch may start after one that ran nothing, or None if it may now.

    Returns (not before, whether anything changed since, what the last launch said).
    """
    state = load_state(artifacts_dir)
    last = state.get("last")
    if not isinstance(last, dict) or last.get("status") != "finished" or last.get("rounds_run"):
        return None
    try:
        finished = datetime.fromisoformat(str(last.get("finished_at")))
    except ValueError:
        return None
    now = now or datetime.now()
    changed = last.get("situation") != situation(artifacts_dir)
    until = next_launch_after_empty(finished, changed, _empty_streak(state))
    if now >= until:
        return None
    return until, changed, str(last.get("summary") or "")


def next_launch_after_empty(finished: datetime, changed: bool, streak: int) -> datetime:
    """The earliest next launch after `streak` launches in a row that ran nothing.

    Something changed: a short gap. Nothing changed: an hour, doubling with each
    empty launch in a row, up to six.
    """
    from datetime import timedelta

    first, longest = EMPTY_LAUNCH_COOLDOWN_MINUTES
    if changed:
        minutes = EMPTY_LAUNCH_MIN_GAP_MINUTES
    else:
        minutes = min(first * 2 ** max(streak - 1, 0), longest)
    return finished + timedelta(minutes=minutes)


def budget_left(artifacts_dir: Path) -> tuple[int, int] | None:
    """(experiments left, the setup's max_experiments), or None when no budget is set.

    The same count prepare-round reports as ``experiments_remaining``.
    """
    setup = read_json(artifacts_dir / "overnight_setup.json", {}) or {}
    try:
        cap = int(setup.get("max_experiments") or 0)
    except (TypeError, ValueError):
        return None
    if cap <= 0:
        return None
    db = artifacts_dir / "experiment_log.db"
    last_round = 0
    if db.is_file():
        try:
            with db_connection(f"file:{db}?mode=ro", uri=True) as conn:
                row = conn.execute("SELECT MAX(round_num) FROM experiments").fetchone()
            last_round = int(row[0] or 0)
        except sqlite3.Error:
            pass
    return cap - last_round, cap


def gates(artifacts_dir: Path, cfg: AutoRunConfig) -> list[str]:
    """Reasons not to start a launch now; empty means go."""
    from researchforge.kaggle import control
    from researchforge.kaggle.hypothesis_pool import rank_untested, setup_direction

    reasons: list[str] = []
    setup = read_json(artifacts_dir / "overnight_setup.json", None)
    if not isinstance(setup, dict):
        return ["setup not done — run researchforge kaggle overnight first"]
    ctl = control.LoopControl.load(artifacts_dir)
    if ctl.paused:
        # Why, and how to resume: the bare "the loop is paused" left people stuck on a
        # page with no Resume button.
        slug = artifacts_dir.name.removeprefix(".overnight_")
        reason = ctl.pause_reason
        if len(reason) > 160:
            reason = reason[:159].rsplit(" ", 1)[0] + "…"
        why = f" ({reason})" if reason else ""
        reasons.append(
            f"the loop is paused{why}; press Resume on the dashboard or run "
            f"researchforge kaggle resume {slug}"
        )
    # Only a question that holds the loop stops launches; one that blocks a few
    # ideas just takes them out of the pool until it is answered.
    holding = control.holding_questions(artifacts_dir)
    if holding:
        reasons.append(f"{len(holding)} question(s) put the loop on hold until you answer")
    if round_in_flight(artifacts_dir):
        reasons.append("a round is already running")
    limited = usage_limited_until(artifacts_dir)
    if limited and limited[1] == cfg.driver:
        reasons.append(
            f"the {limited[1]} driver hit its usage limit; it resets {limited[0]:%a %H:%M} "
            "(or switch driver in Run configs)"
        )
    if not rank_untested(artifacts_dir, setup_direction(artifacts_dir)):
        reasons.append("no untested ideas in the pool")
    budget = budget_left(artifacts_dir)
    if budget is not None and budget[0] <= 0:
        reasons.append(
            f"the experiment budget is used up ({budget[1] - budget[0]} rounds of "
            f"{budget[1]}) — raise max_experiments in Run configs to keep going"
        )
    waiting = empty_launch_wait(artifacts_dir)
    if waiting is not None:
        until, changed, said = waiting
        why = (
            "something changed since, so it waits a short while"
            if changed
            else "nothing it could use has changed since"
        )
        reasons.append(
            f"the last launch ran 0 rounds and {why}; next try at {until:%H:%M}"
            + (f" (it said: {said})" if said else "")
        )
    if str(setup.get("selected_gpu") or "") == "colab_gpu":
        from researchforge.kaggle import colab

        ok, detail, _fix = colab.ready()
        if not ok:
            reasons.append(f"Colab is not ready: {detail} — set it up in Run configs")
    done = rounds_today(artifacts_dir)
    if done >= cfg.max_rounds_per_day:
        reasons.append(f"{done} rounds today reaches the daily limit of {cfg.max_rounds_per_day}")
    target = str(setup.get("selected_gpu") or "cpu")
    if control.kaggle_gpu_cap_reached(artifacts_dir, target):
        reasons.append("today's Kaggle GPU cap is reached")
    # A launch now would only be refused again: on 2-3 Dec every launch after a
    # quota refusal started a Claude session that read the project and stopped,
    # about $3 on Name That LLM for 0 rounds. No launch, no spend.
    quota = control.gpu_quota_pause(artifacts_dir, target)
    if quota is not None:
        reasons.append(quota.describe())
    sessions = control.gpu_session_wait(artifacts_dir, target)
    if sessions:
        reasons.append(sessions)
    ended = control.competition_ended(artifacts_dir)
    if ended is not None:
        reasons.append(f"the competition ended {ended.astimezone():%d %b %Y}")
    return reasons


# ---------------------------------------------------------------------------
# Commands
# ---------------------------------------------------------------------------


def agent_prompt(slug: str, rounds: int) -> str:
    return (
        f"Continue the ResearchForge overnight loop for the Kaggle competition {slug} in this "
        f"folder, unattended, for at most {rounds} round(s), then stop.\n"
        "Use the overnight skill's loop (THE FULL LOOP, Phase 3 onwards): run "
        f"`researchforge kaggle prepare-round {slug}`, write the proposal file it asks for, run "
        f"`researchforge kaggle execute-round {slug}`, read the result, repeat.\n"
        "Write each round for the compute in prepare-round's `compute`: where the code runs, "
        "its time limit and its rules. On Colab the whole experiment runs on the Colab VM; "
        "never push or wait on a Kaggle notebook from a round.\n"
        "A round can take 30 minutes or more: run execute-round in the foreground and wait for "
        "it to return. Never run it in the background or start a second one while it runs. On "
        "Kaggle compute, a Kaggle kernel still running when execute-round stops waiting is not "
        "a failure: the monitor collects its score when it finishes, so do not re-run that "
        "round.\n"
        "A round that writes its submission anywhere other than ./submission.csv (or "
        "submission.zip) must print `SUBMISSION_FILE: <path>` on its own line, so the round "
        "keeps that file and the person can approve submitting it.\n"
        "When Kaggle fails a submission (it ran out of time on the hidden test set, ran out "
        "of memory, wrote the wrong shape…), a 🔧 fix item goes to the top of Up next with "
        "Kaggle's reason and where the failed round's run log is. Follow it: read that log, "
        "change the cause, and have the round print `FIX_CHECK: passed <evidence the error "
        "cannot happen again>` (or `FIX_CHECK: failed <why>`). Only a passing fix is offered "
        "for submission; prepare-round's `leaderboard` shows how earlier submissions did.\n"
        "prepare-round's `public_notebooks_ahead` lists public notebooks that claim a better "
        "leaderboard score than our best submission. If our local score keeps rising while "
        "the leaderboard does not, run the leading one as a round. A round with no local "
        "score but a submission is kept and offered for submission by itself; to ask about "
        f"one, use `researchforge kaggle offer-submission {slug} <round> --note "
        "'<its LB claim>'`, never `kaggle ask`: only that question submits on a yes.\n"
        "To read a public notebook (or its outputs) the pool points at, run "
        f"`researchforge kaggle pull-kernel {slug} <owner/notebook>`; do not ask the person "
        "to fetch it. To run a public notebook as a round, use "
        f'`researchforge kaggle propose-from-kernel {slug} <owner/notebook> --title "…"` '
        "(add `--append <file>` for scoring code you wrote); it writes the proposal with "
        "everything the notebook attaches: datasets, other notebooks' outputs, Kaggle Models, "
        "its Docker image and GPU type.\n"
        "Never ask the person to run a command, script or install on their computer: rounds run "
        "on the competition's chosen compute, never here. If an idea needs a step you cannot "
        "do with `researchforge kaggle` commands, skip it with "
        f'`researchforge kaggle skip-idea {slug} "<exact pool idea>" --reason "<why>"` and '
        "move on to the next idea.\n"
        "Nobody is watching, so never wait for a reply:\n"
        "- If you need a decision from the person, ask it with "
        f'`researchforge kaggle ask {slug} "<question>" --options "<a>|<b>"` '
        "(answers separated by `|`) and add "
        '`--blocks "<exact pool idea>"` for each idea that must wait for the answer; then '
        "carry on with ideas it does not block. Use `--hold` only when no round should run "
        "until they answer, and then stop.\n"
        "- If an answer means changing a setting (compute, the experiment budget, the time "
        "budget, the round time limit, the Kaggle GPU cap, the Colab plan or GPU, the metric "
        'direction), attach it: `--action "<answer> => compute:kaggle, max_experiments:40"`. '
        "Picking that answer then changes Run configs. Never ask the person to change a "
        "setting by hand.\n"
        "- If the loop is paused or a question holds it, stop.\n"
        "- Never submit to Kaggle, never run setup again (no `kaggle overnight`, no --refresh), "
        "never change settings, compute or the metric direction, and never archive or delete "
        "rounds.\n"
        "- Only edit files inside this project folder.\n"
        "- The person's queue comes first: prepare-round's `up_next` lists their next-round "
        "directions, then the ideas they pinned. Follow its head (put its id in the "
        'proposal\'s "follows"; for a pinned idea also set "hypothesis" to it) or decline it '
        'with the reason this round cannot ("declines": {"<id>": "<why>"}); execute-round '
        "refuses a proposal that does neither. After it, prefer the top-ranked untested idea "
        "unless results rule it out. Answer each direction with reply_needed once, with "
        f'`researchforge kaggle steer {slug} --reply <id> "<what you will do>"`.\n'
        "End with one line: how many rounds ran and the best score."
    )


def build_command(
    artifacts_dir: Path, slug: str, cfg: AutoRunConfig, session_id: str = ""
) -> list[str]:
    """The argv for one launch (also shown by ``auto-run --dry-run``).

    ``session_id`` names the Claude Code session, so a launch stopped before it
    replied can still be metered from its transcript (see ``session_usage``).
    """
    from researchforge.kaggle.control import person_notes

    prompt = agent_prompt(slug, cfg.rounds_per_launch)
    notes = person_notes(artifacts_dir)
    if notes:
        prompt += (
            "\n\nThe person's standing directions and Up next queue (in order), then their "
            "recent comments (newest first) — follow them; they outrank the idea ranking:\n"
            + "\n".join(f"- {n}" for n in notes)
        )
    if cfg.driver == "claude":
        cmd = [
            find_binary("claude", cfg.cli_path) or "claude",
            "-p",
            prompt,
            "--permission-mode",
            "dontAsk",
            "--allowedTools",
            "Bash(researchforge kaggle:*)",
            "Read",
            "Glob",
            "Grep",
            "Edit(./**)",  # Edit rules cover every file-editing tool, Write included
            "--disallowedTools",
            "Bash(researchforge experiment approve:*)",  # approvals are the person's
            "Bash(researchforge kaggle respond:*)",  # so are answers (a yes submits)
            "--output-format",
            "json",  # run_child writes the reply's text to the log and meters its tokens
        ]
        if session_id:
            cmd += ["--session-id", session_id]
        return cmd + (["--model", cfg.model] if cfg.model else [])
    if cfg.driver == "cursor":
        cmd = [
            find_binary("cursor", cfg.cli_path) or "cursor-agent",
            "-p",
            prompt,
            "--output-format",
            "text",
            "--force",  # headless file writes and commands; the prompt sets the limits
        ]
        return cmd + (["--model", cfg.model] if cfg.model else [])
    return [
        sys.executable,
        "-m",
        "researchforge",
        "kaggle",
        "run",
        slug,
        "--rounds",
        str(cfg.rounds_per_launch),
    ]


def _shim_dir() -> Path:
    """A ``researchforge`` on PATH that runs *this* code, for the agent's shell commands."""
    d = Path.home() / ".local" / "share" / "researchforge" / "auto_run_bin"
    d.mkdir(parents=True, exist_ok=True)
    src = Path(__file__).resolve().parents[2]  # .../src
    shim = d / "researchforge"
    body = (
        "#!/bin/sh\n"
        f'PYTHONPATH="{src}${{PYTHONPATH:+:$PYTHONPATH}}" '
        f'exec "{sys.executable}" -m researchforge "$@"\n'
    )
    if not shim.is_file() or shim.read_text() != body:
        shim.write_text(body)
        shim.chmod(0o755)
    return d


def child_env(artifacts_dir: Path, driver: str = "") -> dict[str, str]:
    env = dict(os.environ)
    values, _problem = load_env_file()
    env.update(values)
    env["PATH"] = os.pathsep.join([str(_shim_dir()), env.get("PATH", "/usr/bin:/bin")])
    env["RESEARCHFORGE_OVERNIGHT_DIR"] = str(artifacts_dir)
    env["RESEARCHFORGE_NO_DASHBOARD"] = "1"
    env["RESEARCHFORGE_AUTO_RUN"] = "1"
    if driver:
        env["RESEARCHFORGE_DRIVER"] = driver
    if driver == "claude":
        # Claude Code stops a shell command after 10 minutes by default; a full round
        # runs longer, and stopping it mid-round is what once froze a loop.
        limit_ms = str(AutoRunConfig.load(artifacts_dir).max_minutes * 60 * 1000)
        env["BASH_DEFAULT_TIMEOUT_MS"] = limit_ms
        env["BASH_MAX_TIMEOUT_MS"] = limit_ms
    return env


# ---------------------------------------------------------------------------
# State, launch and the sensor
# ---------------------------------------------------------------------------


def load_state(artifacts_dir: Path) -> dict[str, Any]:
    state = read_json(artifacts_dir / STATE_FILE, {}) or {}
    return state if isinstance(state, dict) else {}


def _save_state(artifacts_dir: Path, state: dict[str, Any]) -> None:
    atomic_write_json(artifacts_dir / STATE_FILE, state)


def current_launch(artifacts_dir: Path) -> dict[str, Any] | None:
    """The launch still running, if any."""
    last = load_state(artifacts_dir).get("current")
    if isinstance(last, dict) and _pid_alive(last.get("pid")) and _running(int(last["pid"])):
        return last  # an exited child its parent hasn't reaped yet is not running
    return None


def launch(artifacts_dir: Path, slug: str, cfg: AutoRunConfig) -> dict[str, Any]:
    """Spawn the detached child that runs one launch. Returns its record."""
    log = (artifacts_dir / LOG_FILE).open("a")
    proc = subprocess.Popen(
        [sys.executable, "-m", "researchforge.kaggle.auto_run_child", str(artifacts_dir), slug],
        cwd=str(artifacts_dir.parent),
        env={**os.environ, "PYTHONPATH": str(Path(__file__).resolve().parents[2])},
        stdout=log,
        stderr=subprocess.STDOUT,
        stdin=subprocess.DEVNULL,
        start_new_session=True,
    )
    record = {
        "pid": proc.pid,
        "driver": cfg.driver,
        "rounds_requested": cfg.rounds_per_launch,
        "started_at": datetime.now().isoformat(timespec="seconds"),
        "status": "running",
    }
    state = load_state(artifacts_dir)
    state["current"] = record
    _save_state(artifacts_dir, state)
    return record


def _tell_once_about_budget(artifacts_dir: Path, blockers: list[str]) -> None:
    """One push when the experiment budget stops auto-run, not one per check."""
    from researchforge.kaggle import control

    used_up = next((b for b in blockers if b.startswith("the experiment budget")), None)
    state = load_state(artifacts_dir)
    budget = budget_left(artifacts_dir)
    told = state.get("budget_told")
    if used_up is None or budget is None:
        if told is not None:
            state.pop("budget_told", None)
            _save_state(artifacts_dir, state)
        return
    if told == budget[1]:
        return
    control.notify(artifacts_dir, "alert", f"Auto-run stopped: {used_up}.")
    state["budget_told"] = budget[1]
    _save_state(artifacts_dir, state)


def sensor_check(artifacts_dir: Path, slug: str) -> tuple[str, str]:
    """One monitor cycle of ``auto_run_sensor``: report, or start a launch."""
    cfg = AutoRunConfig.load(artifacts_dir)
    running = current_launch(artifacts_dir)
    if running:
        return "ok", f"{running['driver']} launch running since {running['started_at']}"
    blockers = gates(artifacts_dir, cfg)
    if blockers:
        _tell_once_about_budget(artifacts_dir, blockers)
        return "skipped", "; ".join(blockers)
    ready = readiness(cfg)
    if not ready.ready:
        # Waiting on the person, not broken: say what to do instead of failing each cycle.
        return "skipped", f"waiting for the {cfg.driver} driver: {ready.detail} — fix: {ready.fix}"
    rec = launch(artifacts_dir, slug, cfg)
    return (
        "ok",
        f"started {cfg.driver} for up to {cfg.rounds_per_launch} round(s), pid {rec['pid']}",
    )


def _finish(artifacts_dir: Path, slug: str, outcome: dict[str, Any]) -> None:
    from researchforge.kaggle import control

    state = load_state(artifacts_dir)
    record = {**(state.get("current") or {}), **outcome}
    if record.get("status") == "finished" and not record.get("rounds_run"):
        # What the next launch must see change before it is worth paying for.
        with contextlib.suppress(Exception):
            record["situation"] = situation(artifacts_dir)
    history = [h for h in state.get("history", []) if isinstance(h, dict)][-19:]
    state["history"] = [*history, record]
    from researchforge.kaggle import launch_ledger

    launch_ledger.append(artifacts_dir, record)
    state["current"] = None
    state["last"] = record
    _save_state(artifacts_dir, state)
    ran = record.get("rounds_run", 0)
    if record.get("status") == "finished" and not ran:
        # A launch that ran nothing is not news: it used to push "0 round(s) ran"
        # every 5 minutes, until ntfy refused the whole machine's messages.
        return
    if record.get("status") in ("finished", "stopped"):
        how = "" if record.get("status") == "finished" else ", then stopped on request"
        msg = f"Auto-run ({record.get('driver')}): {ran} round(s) ran{how}."
        control.notify(artifacts_dir, "briefing", msg)
    elif record.get("status") == "usage_limit":
        msg = f"Auto-run paused: {record.get('error', '')}"
        control.notify(artifacts_dir, "alert", msg[:300])
    else:
        msg = f"Auto-run ({record.get('driver')}) {record.get('status')}: {record.get('error', '')}"
        control.notify(artifacts_dir, "alert", msg[:300], priority="high")


class _StopRequested(BaseException):
    """SIGTERM reached the launch child: someone asked to stop this launch.

    A BaseException, like KeyboardInterrupt, so that the `except Exception`
    handlers a launch passes through (a plan that fails, a merge that fails) can
    never swallow it. As an Exception it was: a stop that arrived while a plan
    was being written was logged as "planning failed:" with an empty message,
    and the launch went on to its next round and its next paid AI call.
    """


def _on_sigterm(signum: int, frame: Any) -> None:
    raise _StopRequested


STOP_WAIT_SECONDS = 60
"""How long `stop_launch` waits for a launch to wrap up before it is killed."""


def _running(pid: int) -> bool:
    """Whether `pid` is still a live process (an exited, unreaped one is not)."""
    if not _pid_alive(pid):
        return False
    try:
        code = subprocess.run(
            ["ps", "-o", "stat=", "-p", str(pid)],
            capture_output=True,
            text=True,
            timeout=5,
        ).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return True  # can't tell (no ps): trust the signal check
    return bool(code) and not code.startswith("Z")


def _wait_gone(pid: int, seconds: float) -> bool:
    deadline = time.monotonic() + seconds
    while _running(pid):
        if time.monotonic() >= deadline:
            return False
        time.sleep(0.2)
    return True


def _end_group(pgid: int) -> None:
    """End whatever is left in a launch's process group.

    Launches start in a session of their own, so their pid is their group id,
    and the AI calls and benchmark commands they started are in that group.
    Without this, a call already under way when the launch stopped ran on, and
    kept spending, after the launch itself was gone.
    """
    if not hasattr(os, "killpg") or pgid == os.getpgrp():
        return  # never our own group
    for sig in (signal.SIGTERM, signal.SIGKILL):
        try:
            os.killpg(pgid, sig)
        except (ProcessLookupError, PermissionError):
            return  # the group is empty: nothing left over
        time.sleep(2)


def request_stop(artifacts_dir: Path) -> dict[str, Any] | None:
    """Send the running launch the stop signal and return at once, or None."""
    running = current_launch(artifacts_dir)
    if running is None:
        return None
    with contextlib.suppress(ProcessLookupError, PermissionError):
        os.kill(int(running["pid"]), signal.SIGTERM)
    return running


def stop_launch(
    artifacts_dir: Path, wait_seconds: float = STOP_WAIT_SECONDS
) -> dict[str, Any] | None:
    """Stop the running launch, and wait until it really has. None if none runs.

    The launch gets the stop signal and `wait_seconds` to record what it
    finished. One still running after that is killed and recorded as stopped
    here. Either way, anything it left behind in its process group (an AI call,
    a benchmark command) is ended too. The returned record says which happened:
    `forced` is True when the launch had to be killed.
    """
    running = request_stop(artifacts_dir)
    if running is None:
        return None
    pid = int(running["pid"])
    started = time.monotonic()
    exited = _wait_gone(pid, wait_seconds)
    if not exited:
        with contextlib.suppress(ProcessLookupError, PermissionError):
            os.kill(pid, signal.SIGKILL)
        _wait_gone(pid, 10)
        state = load_state(artifacts_dir)
        if (state.get("current") or {}).get("pid") == pid:
            record = {
                **running,
                "status": "stopped",
                "error": f"did not stop within {wait_seconds:.0f} s of the request; killed",
                "finished_at": datetime.now().isoformat(timespec="seconds"),
            }
            state["history"] = [*(state.get("history") or []), record]
            state["current"] = None
            state["last"] = record
            _save_state(artifacts_dir, state)
    _end_group(pid)
    return {
        **running,
        "forced": not exited,
        "waited_seconds": round(time.monotonic() - started, 1),
    }


def _stop(proc: subprocess.Popen[bytes]) -> None:
    """Stop the driver and everything it started (its own process group)."""
    for sig in (signal.SIGTERM, signal.SIGKILL):
        with contextlib.suppress(ProcessLookupError, PermissionError):
            os.killpg(proc.pid, sig)
        try:
            proc.wait(timeout=10)
            return
        except subprocess.TimeoutExpired:
            continue


_LIMIT_RE = re.compile(
    r"(hit your (?:weekly|daily|usage|session) limit|usage limit (?:reached|exceeded)|"
    r"rate limit(?:ed| reached| exceeded)|out of (?:credits|usage)|quota exceeded)",
    re.IGNORECASE,
)
_RESET_RE = re.compile(
    r"resets?\s+(?:on\s+|at\s+)?([A-Za-z]{3}\s+\d{1,2}\s+at\s+)?(\d{1,2})(?::(\d{2}))?\s*(am|pm)",
    re.I,
)


def usage_limit_in(text: str, now: datetime | None = None) -> tuple[str, datetime] | None:
    """A driver's "you've hit your limit" message, and when it resets (best effort).

    Returns (message, resets_at). Without a readable reset time it assumes six hours.
    """
    from datetime import timedelta

    hit = _LIMIT_RE.search(text)
    if not hit:
        return None
    now = now or datetime.now()
    line = next((ln.strip() for ln in text.splitlines() if hit.group(0) in ln), hit.group(0))
    resets = now + timedelta(hours=6)
    m = _RESET_RE.search(line)
    if m:
        hour = int(m.group(2)) % 12 + (12 if m.group(4).lower() == "pm" else 0)
        at = now.replace(hour=hour, minute=int(m.group(3) or 0), second=0, microsecond=0)
        while at <= now:
            at += timedelta(days=1)
        resets = at
    return line[:200], resets


def usage_limited_until(artifacts_dir: Path) -> tuple[datetime, str] | None:
    """When the driver's usage limit lifts, if a launch hit one that has not lifted yet."""
    hit = load_state(artifacts_dir).get("usage_limit")
    if not isinstance(hit, dict):
        return None
    try:
        until = datetime.fromisoformat(str(hit.get("until")))
    except ValueError:
        return None
    if until <= datetime.now():
        return None
    return until, str(hit.get("driver") or "")


def _record_launch_reply(
    artifacts_dir: Path, reply: str, outcome: dict[str, Any], seconds: float
) -> None:
    """Write a Claude launch's reply text to the log and its tokens to token_usage.jsonl."""
    from researchforge.kaggle.token_log import log_usage

    out = _claude_json(reply)
    said = str(out.get("result") or "") if out is not None else reply.rstrip()
    print(said, flush=True)
    first = next((line.strip() for line in said.splitlines() if line.strip()), "")
    if first:
        outcome["summary"] = first[:200]
    if out is None:
        return
    rows = claude_usage(out)
    for i, (model, usage) in enumerate(rows):
        log_usage(
            artifacts_dir,
            purpose="auto_run",
            provider="claude-cli",
            model=model or "default",
            usage=usage,
            duration_seconds=seconds if i == 0 else 0.0,  # one launch, timed once
            rounds=outcome.get("rounds_run", 0),
        )
    cost = _sum_usage([u for _, u in rows]).cost_usd if rows else None
    if cost is not None:
        outcome["cost_usd"] = round(cost, 4)


def launch_facts(
    driver: str, model: str, env: dict[str, str], claude_version: str = ""
) -> dict[str, Any]:
    """What a ledger line needs to be read later: versions, the run, the cost's basis."""
    from researchforge import __version__
    from researchforge.kaggle import launch_ledger

    facts: dict[str, Any] = {
        "run_id": launch_ledger.run_id(),
        "model": model,
        "researchforge_version": __version__,
        "cost_basis": launch_ledger.cost_basis(env, driver),
    }
    if claude_version:
        facts["claude_code_version"] = claude_version
    return facts


def claude_code_version(binary: str, env: dict[str, str]) -> str:
    """``claude --version``'s number, or "" when it cannot be read."""
    try:
        out = subprocess.run(
            [binary, "--version"], capture_output=True, text=True, timeout=10, env=env, check=False
        ).stdout
    except (OSError, subprocess.SubprocessError):
        return ""
    m = re.search(r"\d+\.\d+\.\d+", out or "")
    return m.group(0) if m else ""


def _transcript(session_id: str) -> Path | None:
    """Claude Code's transcript of one session, wherever its project folder is."""
    root = Path(os.environ.get("CLAUDE_CONFIG_DIR") or Path.home() / ".claude") / "projects"
    found = sorted(root.glob(f"*/{session_id}.jsonl")) if root.is_dir() else []
    return found[0] if found else None


def session_version(session_id: str) -> str:
    """The Claude Code version a session's transcript was written by, or ""."""
    path = _transcript(session_id)
    if path is None:
        return ""
    with contextlib.suppress(OSError), path.open(encoding="utf-8", errors="replace") as fh:
        for line in fh:
            m = re.search(r'"version":\s*"(\d+\.\d+\.\d+)"', line)
            if m:
                return m.group(1)
    return ""


def session_usage(session_id: str) -> tuple[list[tuple[str, Any]], str]:
    """(model, Usage) rows a Claude Code session spent, read from its transcript.

    Claude Code writes a ``cost-state`` line with the session's per-model usage and
    cost, the same shape as a JSON reply's ``modelUsage``; the last one counts. A
    session stopped before writing one still has its assistant messages, each with
    its token usage (one message can span several lines: counted once); those rows
    carry no cost, and the dashboard prices them from list prices.
    Returns ([], "") when there is no transcript.
    """
    from researchforge.ai.usage import Usage

    path = _transcript(session_id)
    if path is None:
        return [], ""
    cost_state: dict[str, Any] | None = None
    messages: dict[str, tuple[str, dict[str, Any]]] = {}
    try:
        with path.open(encoding="utf-8", errors="replace") as fh:
            for line in fh:
                try:
                    row = json.loads(line)
                except ValueError:
                    continue
                if not isinstance(row, dict):
                    continue
                if row.get("type") == "cost-state" and isinstance(row.get("modelUsage"), dict):
                    cost_state = row
                elif row.get("type") == "assistant" and isinstance(row.get("message"), dict):
                    msg = row["message"]
                    usage = msg.get("usage")
                    if isinstance(usage, dict):
                        key = str(msg.get("id") or row.get("requestId") or len(messages))
                        messages[key] = (str(msg.get("model") or ""), usage)
    except OSError:
        return [], ""
    if cost_state is not None:
        return claude_usage({"modelUsage": cost_state["modelUsage"]}), "cost-state"

    def n(v: Any) -> int:
        return int(v) if isinstance(v, (int, float)) and v > 0 else 0

    totals: dict[str, list[int]] = {}
    for model, u in messages.values():
        t = totals.setdefault(model, [0, 0, 0, 0])
        t[0] += n(u.get("input_tokens"))
        t[1] += n(u.get("output_tokens"))
        t[2] += n(u.get("cache_read_input_tokens"))
        t[3] += n(u.get("cache_creation_input_tokens"))
    rows = [
        (
            model,
            Usage(
                input_tokens=i + read + write,
                output_tokens=o,
                cache_read_tokens=read,
                cache_write_tokens=write,
            ),
        )
        for model, (i, o, read, write) in totals.items()
    ]
    return rows, "messages" if rows else ""


def _record_session_usage(
    artifacts_dir: Path, session_id: str, outcome: dict[str, Any], seconds: float
) -> None:
    """Meter a launch that never replied, from its session transcript."""
    from researchforge.kaggle.token_log import log_usage

    rows, source = session_usage(session_id)
    for i, (model, usage) in enumerate(rows):
        log_usage(
            artifacts_dir,
            purpose="auto_run",
            provider="claude-cli",
            model=model or "default",
            usage=usage,
            duration_seconds=seconds if i == 0 else 0.0,
            rounds=outcome.get("rounds_run", 0),
        )
    if rows:
        outcome["metered_from"] = "transcript"
    cost = _sum_usage([u for _, u in rows]).cost_usd if source == "cost-state" else None
    if cost is not None:
        outcome["cost_usd"] = round(cost, 4)
    elif rows:
        outcome["tokens"] = sum(u.input_tokens + u.output_tokens for _, u in rows)


def run_child(artifacts_dir: Path, slug: str) -> int:
    """Run one launch in the foreground with its time limit. Entry point of the child."""
    cfg = AutoRunConfig.load(artifacts_dir)
    before = rounds_total(artifacts_dir)
    log_path = artifacts_dir / LOG_FILE
    log_start = log_path.stat().st_size if log_path.exists() else 0
    import uuid

    session_id = str(uuid.uuid4()) if cfg.driver == "claude" else ""
    cmd = build_command(artifacts_dir, slug, cfg, session_id)
    print(
        f"[{datetime.now().isoformat(timespec='seconds')}] auto-run {cfg.driver}: "
        f"{cmd[0]} … ({cfg.rounds_per_launch} round(s), limit {cfg.max_minutes} min)",
        flush=True,
    )
    outcome: dict[str, Any] = {}
    started = time.monotonic()
    reply = ""
    try:
        proc = subprocess.Popen(
            cmd,
            cwd=str(artifacts_dir.parent),
            env=child_env(artifacts_dir, cfg.driver),
            stdin=subprocess.DEVNULL,
            # Claude's JSON reply is read here, not streamed into the log; the rest
            # inherit this process's stdout, which is the log.
            stdout=subprocess.PIPE if cfg.driver == "claude" else None,
            start_new_session=True,
        )
    except OSError as exc:
        proc = None
        outcome = {"status": "failed", "error": f"could not start {cmd[0]}: {exc}"}
    if proc is not None:
        signal.signal(signal.SIGTERM, _on_sigterm)
        try:
            out, _ = proc.communicate(timeout=cfg.max_minutes * 60)
            reply = out.decode("utf-8", "replace") if out else ""
            code = proc.returncode
            outcome = {"status": "finished" if code == 0 else "failed", "exit_code": code}
            if code != 0:
                outcome["error"] = f"{cfg.driver} exited with code {code}; see {LOG_FILE}"
        except subprocess.TimeoutExpired:
            _stop(proc)
            outcome = {"status": "timed_out", "error": f"stopped after {cfg.max_minutes} min"}
        except _StopRequested:
            signal.signal(signal.SIGTERM, signal.SIG_DFL)
            _stop(proc)
            outcome = {"status": "stopped", "error": "stopped on request"}
    outcome["rounds_run"] = max(0, rounds_total(artifacts_dir) - before)
    outcome["finished_at"] = datetime.now().isoformat(timespec="seconds")
    if reply:
        _record_launch_reply(artifacts_dir, reply, outcome, time.monotonic() - started)
    elif session_id:
        # Stopped at its time limit, on request, or crashed: no JSON reply, but every
        # turn it took is in its transcript, and those tokens were spent all the same.
        _record_session_usage(artifacts_dir, session_id, outcome, time.monotonic() - started)
    outcome.update(
        launch_facts(
            cfg.driver,
            cfg.model,
            child_env(artifacts_dir, cfg.driver),
            session_version(session_id) if session_id else "",
        )
    )
    # A usage limit is not a crash: say so, and wait for the reset instead of retrying.
    try:
        with log_path.open("rb") as fh:
            fh.seek(log_start)
            said = fh.read().decode("utf-8", "replace")
    except OSError:
        said = ""
    limit = usage_limit_in(said) if outcome.get("status") != "finished" else None
    if limit is not None:
        message, until = limit
        outcome["status"] = "usage_limit"
        outcome["error"] = f"{message} — auto-run waits until {until:%a %H:%M}"
        state = load_state(artifacts_dir)
        state["usage_limit"] = {
            "driver": cfg.driver,
            "message": message,
            "until": until.isoformat(timespec="minutes"),
        }
        _save_state(artifacts_dir, state)
    _finish(artifacts_dir, slug, outcome)
    print(
        f"[{outcome['finished_at']}] auto-run {outcome['status']}: "
        f"{outcome['rounds_run']} round(s)",
        flush=True,
    )
    return 0 if outcome["status"] == "finished" else 1
