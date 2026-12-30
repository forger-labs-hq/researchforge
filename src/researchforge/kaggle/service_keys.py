"""Keys stay out of background-service files (0.4.64).

Before 0.4.64, ``scheduler-install`` copied API keys from the terminal's environment
into the service it wrote: on macOS into the launchd plist in ~/Library/LaunchAgents
(mode 644; ~/Library itself is 700, so the copy was the owner's, but a second plain
copy that backups and ``launchctl`` carry); on Linux and Windows into the launcher
script. Now no service file holds a key:

* keys live in their mode-600 homes: Kaggle's files under ``~/.kaggle``, everything
  else in the auto-run env file (``~/.config/researchforge/auto_run.env``);
* a monitor reads them from there when it starts (``apply_saved_keys``);
* service files are written mode 600;
* after an upgrade, ``scrub`` moves keys out of service files older versions wrote,
  once per version, and tells the person what it moved (names only, never values).
"""

from __future__ import annotations

import ast
import os
import plistlib
import re
import sys
from pathlib import Path

SECRET_ENV = (
    "KAGGLE_USERNAME",
    "KAGGLE_KEY",
    "KAGGLE_API_TOKEN",
    "ANTHROPIC_API_KEY",
    "GEMINI_API_KEY",
    "GOOGLE_API_KEY",
    "OPENAI_API_KEY",
    "TELEGRAM_BOT_TOKEN",
    "TELEGRAM_CHAT_ID",
    "NTFY_TOPIC",  # anyone who knows the topic can read the alerts
)
"""What a service used to be handed from the environment and now reads from a file."""

PLAIN_ENV = ("PATH", "HOME", "NTFY_SERVER", "RESEARCHFORGE_LLM", "OLLAMA_HOST")
"""What a service is still handed: settings, not secrets."""

_KAGGLE_ENV = ("KAGGLE_USERNAME", "KAGGLE_KEY", "KAGGLE_API_TOKEN")
_SECRET_NAME = re.compile(r"KEY|TOKEN|SECRET|PASSWORD|CHAT_ID", re.IGNORECASE)
_ENV_UPDATE = re.compile(r"^os\.environ\.update\((\{.*\})\)$", re.MULTILINE)
_OUR_PLISTS = ("com.researchforge.watcher.", "com.researchforge.repo.")
SCRUB_ENV = "RESEARCHFORGE_NO_SERVICE_SCRUB"


def is_secret(name: str) -> bool:
    return name in SECRET_ENV or bool(_SECRET_NAME.search(name))


def plain(env: dict[str, str]) -> dict[str, str]:
    """The settings from ``env`` a service file may hold."""
    return {k: v for k, v in env.items() if k in PLAIN_ENV and v}


def _kaggle_files_ready() -> bool:
    kaggle = Path.home() / ".kaggle"
    token = kaggle / "access_token"
    try:
        if token.is_file() and token.read_text().strip():
            return True
        import json

        legacy = json.loads((kaggle / "kaggle.json").read_text())
    except (OSError, ValueError):
        return False
    return isinstance(legacy, dict) and bool(legacy.get("username") and legacy.get("key"))


def save_secrets(values: dict[str, str]) -> tuple[list[str], list[str]]:
    """Put secrets a service needs in the auto-run env file (mode 600).

    Returns (saved, kept): names written now, and names left alone because their home
    already has one (the env file's line, or Kaggle's own files). Never a value.
    """
    from researchforge.kaggle.auto_run import env_file, load_env_file

    path = env_file()
    existing, _problem = load_env_file(path)
    if _problem:  # readable by others: read the names anyway, the write fixes the mode
        existing = {
            ln.strip().removeprefix("export ").partition("=")[0].strip(): "x"
            for ln in path.read_text().splitlines()
            if "=" in ln and not ln.strip().startswith("#")
        }
    kaggle_ready = _kaggle_files_ready()
    saved: list[str] = []
    kept: list[str] = []
    for name, value in values.items():
        if not value or "\n" in value or not is_secret(name):
            continue
        if existing.get(name) or (name in _KAGGLE_ENV and kaggle_ready):
            kept.append(name)
        else:
            saved.append(name)
    if saved or (_problem and path.is_file()):
        path.parent.mkdir(parents=True, exist_ok=True)
        lines = path.read_text().splitlines() if path.is_file() else []
        lines += [f"{name}={values[name]}" for name in saved]
        fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        with os.fdopen(fd, "w") as fh:
            fh.write("\n".join(lines) + "\n")
        path.chmod(0o600)
    return saved, kept


def apply_saved_keys() -> str:
    """Give this process the keys a service used to be handed (when it lacks them).

    The monitor calls this as it starts. Returns a problem to log, or "".
    """
    from researchforge.kaggle.auto_run import load_env_file

    values, problem = load_env_file()
    if problem:
        return problem
    for name in SECRET_ENV:
        if values.get(name) and not os.environ.get(name):
            os.environ[name] = values[name]
    return ""


def write_private(path: Path, text: str) -> None:
    """Write a service file only its owner can read."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as fh:
        fh.write(text)
    path.chmod(0o600)


# ---------------------------------------------------------------------------
# After an upgrade: service files older versions wrote
# ---------------------------------------------------------------------------


def _scrub_plist(path: Path) -> list[str]:
    try:
        data = plistlib.loads(path.read_bytes())
    except (OSError, plistlib.InvalidFileException, ValueError):
        return []
    env = data.get("EnvironmentVariables")
    moved: list[str] = []
    if isinstance(env, dict):
        secrets = {k: str(v) for k, v in env.items() if is_secret(k)}
        if secrets:
            save_secrets(secrets)
            data["EnvironmentVariables"] = {k: v for k, v in env.items() if k not in secrets}
            moved = sorted(secrets)
    if moved:
        fd = os.open(path, os.O_WRONLY | os.O_TRUNC, 0o600)
        with os.fdopen(fd, "wb") as fh:
            plistlib.dump(data, fh)
    path.chmod(0o600)
    return moved


def _scrub_launcher(path: Path) -> list[str]:
    try:
        text = path.read_text(encoding="utf-8")
    except OSError:
        return []
    m = _ENV_UPDATE.search(text)
    if not m:
        return []
    try:
        env = ast.literal_eval(m.group(1))
    except (ValueError, SyntaxError):
        return []
    if not isinstance(env, dict):
        return []
    secrets = {str(k): str(v) for k, v in env.items() if is_secret(str(k))}
    if not secrets:
        return []
    save_secrets(secrets)
    rest = {k: v for k, v in env.items() if k not in secrets}
    path.write_text(
        text[: m.start()] + f"os.environ.update({rest!r})" + text[m.end() :], encoding="utf-8"
    )
    path.chmod(0o700)
    return sorted(secrets)


def _plists() -> list[Path]:
    agents = Path.home() / "Library" / "LaunchAgents"
    if not agents.is_dir():
        return []
    return sorted(
        p for p in agents.glob("com.researchforge.*.plist") if p.name.startswith(_OUR_PLISTS)
    )


def _systemd_units() -> list[Path]:
    from researchforge.kaggle.service_install import systemd_dir

    d = systemd_dir()
    return sorted(d.glob("researchforge-*")) if d.is_dir() else []


def scrub() -> list[str]:
    """Move keys out of every service file ResearchForge wrote. One line per file changed."""
    from researchforge.kaggle.monitors import LAUNCHERS

    lines: list[str] = []
    if sys.platform == "darwin":
        for plist in _plists():
            moved = _scrub_plist(plist)
            if moved:
                lines.append(f"{plist.name}: {', '.join(moved)}")
    for unit in _systemd_units():
        unit.chmod(0o600)  # units never held keys; the launcher they run did
    if LAUNCHERS.is_dir():
        for launcher in sorted(LAUNCHERS.glob("*.py")):
            moved = _scrub_launcher(launcher)
            if moved:
                lines.append(f"{launcher.name}: {', '.join(moved)}")
    return lines


def scrub_once() -> None:
    """Run ``scrub`` once per installed version, and tell the person what moved."""
    if os.environ.get(SCRUB_ENV):
        return
    import researchforge
    from researchforge.config.registry import researchforge_home

    marker = researchforge_home() / f"service-keys-checked-{researchforge.__version__}"
    if marker.exists():
        return
    lines = scrub()
    marker.parent.mkdir(parents=True, exist_ok=True)
    marker.write_text("\n".join(lines) + "\n", encoding="utf-8")
    if not lines:
        return
    from researchforge.kaggle.auto_run import env_file

    message = (
        "Older versions copied these keys into background-service files. They are now "
        f"kept only in {env_file()} (mode 600, or Kaggle's own files), where the "
        "monitors read them; the service files hold none:\n"
        + "\n".join(f"  {ln}" for ln in lines)
        + "\nA running monitor keeps going; there is nothing to do."
    )
    print(message, file=sys.stderr)
    from researchforge.notifications.service import Notification, send_notification

    send_notification(
        Notification(
            title="ResearchForge: keys moved out of service files",
            message=message[:900],
            tags=["lock"],
        )
    )


def env_file_path() -> Path:
    from researchforge.kaggle.auto_run import env_file

    return env_file()
