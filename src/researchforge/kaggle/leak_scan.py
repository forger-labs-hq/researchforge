"""The leak scan's data check for remote rounds (roadmap 1.2b), on this machine's side.

``wrap`` appends ``leak_harness`` (with ``score_audit.split_data`` and the vault harness
it reads files with) to a round's notebook script; ``parse`` reads its one
``RF_LEAKSCAN`` line back from the log, which the runner keeps in ``round_outputs.json``.
``researchforge audit`` reads the latest one. Only counts, shares, AUCs and column names
come back; the rows stay on Kaggle.

Kaggle's own split doesn't change between rounds, so it is scanned until one round has
measured it (``full``); every round still checks a manifest its own code writes.
"""

from __future__ import annotations

import base64
import contextlib
import json
import re
from pathlib import Path
from typing import Any

from researchforge.kaggle.workspace import read_json

LINE = re.compile(r"^RF_LEAKSCAN (\{.*\})\s*$", re.MULTILINE)
_HERE = Path(__file__).resolve().parent
_MODULES = (
    ("rf_split_data", _HERE.parent / "score_audit" / "split_data.py"),
    ("rf_vault_harness", _HERE / "vault_harness.py"),
    ("rf_leak_harness", _HERE / "leak_harness.py"),
)


def latest(
    artifacts_dir: Path, *, kaggle_settled: bool = False
) -> tuple[int, dict[str, Any]] | None:
    """(round, record) of the newest leak scan in round_outputs.json; with
    ``kaggle_settled``, only one that measured Kaggle's split or found it can't be."""
    outputs = read_json(artifacts_dir / "round_outputs.json", {}) or {}
    best: tuple[int, dict[str, Any]] | None = None
    for key, out in outputs.items() if isinstance(outputs, dict) else []:
        rec = out.get("leak_scan") if isinstance(out, dict) else None
        if not isinstance(rec, dict) or not str(key).isdigit():
            continue
        settled = (rec.get("kaggle") or {}).get("status") in ("measured", "unavailable")
        if kaggle_settled and not settled:
            continue
        if best is None or int(key) > best[0]:
            best = (int(key), rec)
    return best


def settings(artifacts_dir: Path, slug: str, extra: dict[str, Any] | None = None) -> dict[str, Any]:
    from researchforge.kaggle.vault import VaultConfig

    vault = VaultConfig.load(artifacts_dir)
    cfg: dict[str, Any] = {
        "slug": slug,
        "full": latest(artifacts_dir, kaggle_settled=True) is None,
        "group_column": vault.group_column,
        "vault": (
            {"seed": vault.seed, "group_column": vault.group_column}
            if vault.enabled and vault.seed
            else None
        ),
    }
    for key in ("comp_dir", "input_root", "work_dir", "max_seconds"):
        if extra and key in extra:
            cfg[key] = extra[key]
    return cfg


def wrap(script: str, cfg: dict[str, Any]) -> str:
    """The script with the leak scan appended: it runs after the round's code."""
    b64 = base64.b64encode
    sources = ", ".join(
        f'("{name}", "{b64(path.read_bytes()).decode()}")' for name, path in _MODULES
    )
    return (
        script.rstrip("\n") + "\n\n"
        "# ResearchForge leak scan (roadmap 1.2b): checks the split on the data, here on\n"
        "# Kaggle, and prints one RF_LEAKSCAN line of counts and AUCs. No rows leave.\n"
        "import base64 as _rf_b64, json as _rf_json, sys as _rf_sys, types as _rf_types\n"
        f"for _rf_name, _rf_src in ({sources},):\n"
        "    if _rf_name not in _rf_sys.modules:\n"
        "        _rf_mod = _rf_types.ModuleType(_rf_name)\n"
        "        _rf_sys.modules[_rf_name] = _rf_mod\n"
        "        exec(compile(_rf_b64.b64decode(_rf_src).decode(), _rf_name + '.py', 'exec'),"
        " _rf_mod.__dict__)\n"
        f'_rf_sys.modules["rf_leak_harness"].run(_rf_json.loads(_rf_b64.b64decode('
        f'"{b64(json.dumps(cfg).encode()).decode()}")))\n'
    )


def parse(text: str) -> dict[str, Any] | None:
    for raw in reversed(LINE.findall(text or "")):
        with contextlib.suppress(ValueError):
            data = json.loads(raw)
            if isinstance(data, dict) and data.get("status"):
                return data
    return None


def without_lines(text: str) -> str:
    return LINE.sub("", text or "")
