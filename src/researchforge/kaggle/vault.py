"""The vault on ResearchForge's side (roadmap 1.5): its settings, the wrapper, the result.

A vault is a fixed slice of the competition's training rows that no round trains on.
Each Kaggle round's script is wrapped with ``vault_harness``, which holds those rows
back inside the notebook, lets the round predict them as if they were test rows, and
scores them. Only one line comes back, in the notebook's log::

    RF_VAULT {"status": "measured", "vault": 0.8123, "noise": 0.0041, "n": 9000, ...}

No competition data comes to this machine: the vault rows are chosen inside the
notebook from each row's id and a seed kept here (``vault.json``), so the same rows
are held back in every round.

The metric, best first:
  1. Kaggle's own scoring code: the "Kaggle Competition Metrics" notebook named like
     the competition's metric (``metric/roc-auc-score`` for "Roc Auc Score").
  2. A standard metric of the same name, computed by the harness itself.
  3. Written by ResearchForge from the competition's evaluation text, with the
     project's AI driver, and marked as such on the dashboard.
Otherwise the vault is off for that competition.
"""

from __future__ import annotations

import base64
import contextlib
import json
import os
import re
import secrets
import subprocess
import tempfile
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

from researchforge.kaggle.workspace import atomic_write_json, read_json

VAULT_FILE = "vault.json"
LINE = re.compile(r"^RF_VAULT (\{.*\})\s*$", re.MULTILINE)
HARNESS = Path(__file__).with_name("vault_harness.py")

# What the dashboard says for each result.
STATUS_TEXT = {
    "measured": "vault measured",
    "contaminated": "vault contaminated",
    "unmeasured": "vault not measured",
    "off": "no vault needed",
    "unavailable": "no vault",
    "failed": "vault failed",
}


@dataclass
class VaultConfig:
    enabled: bool = True
    seed: int = 0
    group_column: str = ""
    time_column: str = ""
    # source: kaggle_code | standard | written | none; label: Kaggle's metric name.
    metric: dict[str, Any] = field(default_factory=dict)
    created_at: str = ""

    @classmethod
    def load(cls, artifacts_dir: Path) -> VaultConfig:
        data = read_json(artifacts_dir / VAULT_FILE, {}) or {}
        if not isinstance(data, dict):
            return cls()
        known = {k: v for k, v in data.items() if k in cls.__dataclass_fields__}
        return cls(**known)

    def save(self, artifacts_dir: Path) -> None:
        atomic_write_json(artifacts_dir / VAULT_FILE, asdict(self))


def ensure(artifacts_dir: Path, slug: str) -> VaultConfig:
    """The project's vault settings, made on first use: a seed and the metric."""
    cfg = VaultConfig.load(artifacts_dir)
    changed = False
    if not cfg.seed:
        cfg.seed = secrets.randbelow(2**31 - 2) + 1
        cfg.created_at = datetime.now().isoformat(timespec="seconds")
        changed = True
    if not cfg.metric or cfg.metric.get("source") == "none" and not cfg.metric.get("tried"):
        cfg.metric = resolve_metric(artifacts_dir, slug)
        changed = True
    if changed:
        with contextlib.suppress(OSError):
            cfg.save(artifacts_dir)
    return cfg


# ---------------------------------------------------------------------------
# The metric
# ---------------------------------------------------------------------------

_NAMES: list[tuple[str, str]] = [
    ("roc auc", "roc_auc"),
    ("area under", "roc_auc"),
    ("auc", "roc_auc"),
    ("root mean squared logarithmic", "rmsle"),
    ("rmsle", "rmsle"),
    ("root mean squared error", "rmse"),
    ("rmse", "rmse"),
    ("mean squared error", "mse"),
    ("mean absolute percentage", "mape"),
    ("mean absolute error", "mae"),
    ("r2 score", "r2"),
    ("balanced accuracy", "balanced_accuracy"),
    ("categorization accuracy", "accuracy"),
    ("accuracy", "accuracy"),
    ("macro f1", "f1_macro"),
    ("f1 macro", "f1_macro"),
    ("f1", "f1"),
    ("matthews", "mcc"),
    ("quadratic weighted kappa", "qwk"),
    ("multiclass loss", "log_loss"),
    ("log loss", "log_loss"),
    ("logloss", "log_loss"),
    ("binary cross entropy", "log_loss"),
]
_MAP_KS = (1, 3, 5, 10, 12)


def standard_key(name: str) -> str:
    """The harness's own metric for a Kaggle metric name, or ""."""
    n = re.sub(r"[^a-z0-9@]+", " ", name.lower()).strip()
    found = re.search(r"map\s*@\s*(\d+)|mean average precision\s*@?\s*(\d+)", n)
    if found:
        k = int(found.group(1) or found.group(2))
        return f"map@{k}" if k in _MAP_KS else ""
    for words, key in _NAMES:
        if re.search(rf"(^|\s){re.escape(words)}($|\s)", n):
            return key
    return ""


def _pull_metric(ref: str) -> str:
    """The scoring code of one Kaggle metric notebook ("metric/<slug>"), or ""."""
    with tempfile.TemporaryDirectory() as tmp:
        try:
            subprocess.run(
                ["kaggle", "kernels", "pull", ref, "-p", tmp],
                capture_output=True,
                text=True,
                timeout=60,
                check=False,
            )
        except (OSError, subprocess.TimeoutExpired):
            return ""
        for path in Path(tmp).iterdir():
            code = _notebook_code(path)
            if re.search(r"^def score\(", code, re.MULTILINE):
                return code
    return ""


def _metric_by_prefix(name: str) -> str:
    """The one Kaggle metric notebook named for the competition ("CASMI: ..."), or "".

    A competition's own metric can keep a name its notebook no longer has: Enveda's is
    "CASMI: Mean Average Precision", and its notebook is metric/casmi-mean-reciprocal-rank
    (one correct answer per row, so the two are the same number). Taken only when exactly
    one metric notebook has the prefix.
    """
    prefix = name.split(":", 1)[0].strip() if ":" in name else ""
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9 ._-]{1,40}", prefix):
        return ""
    try:
        listed = subprocess.run(
            ["kaggle", "kernels", "list", "--user", "metric", "--search", prefix, "--csv"],
            capture_output=True,
            text=True,
            timeout=60,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        return ""
    want = re.sub(r"[^a-z0-9]+", "-", prefix.lower()).strip("-") + "-"
    refs = sorted(
        {
            line.split(",", 1)[0].strip()
            for line in listed.stdout.splitlines()
            if line.lower().startswith(f"metric/{want}")
        }
    )
    if len(refs) != 1:
        return ""
    code = _pull_metric(refs[0])
    return f"# Kaggle metric notebook {refs[0]}\n{code}" if code else ""


def kaggle_metric_code(name: str) -> str:
    """Kaggle's own scoring code for a metric name: code only, never data."""
    slug = re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-")
    if not slug:
        return ""
    return _pull_metric(f"metric/{slug}") or _metric_by_prefix(name)


def _notebook_code(path: Path) -> str:
    text = path.read_text(encoding="utf-8", errors="replace")
    if path.suffix != ".ipynb":
        return text
    try:
        nb = json.loads(text)
    except ValueError:
        return ""
    cells = []
    for cell in nb.get("cells", []):
        if cell.get("cell_type") == "code":
            src = cell.get("source", "")
            cells.append("".join(src) if isinstance(src, list) else str(src))
    return "\n\n".join(cells)


_WRITE_SYSTEM = """You write one Python function that scores Kaggle submissions exactly
like the competition's evaluation describes. Signature:

def score(solution: pd.DataFrame, submission: pd.DataFrame, row_id_column_name: str) -> float

solution holds the id column and the true target column(s); submission holds the id
column and the predicted column(s) with the same names, rows in the same order. Use
only pandas, numpy and scikit-learn. Reply with the code only, no explanation, no
markdown fences. If the evaluation can't be computed from these two tables, reply with
exactly: CANNOT"""


def written_metric(artifacts_dir: Path, slug: str, name: str) -> str:
    """A metric written by the project's AI driver from the evaluation text, or ""."""
    meta = read_json(artifacts_dir / "competition_metadata.json", {}) or {}
    evaluation = str(meta.get("evaluation_section") or "").strip() if isinstance(meta, dict) else ""
    if not evaluation and not name:
        return ""
    try:
        from researchforge.kaggle.auto_run import project_provider

        provider = project_provider(artifacts_dir, "vault_metric")
        if provider is None:
            return ""
        reply = provider.generate(
            _WRITE_SYSTEM,
            f"Competition: {slug}\nMetric name on Kaggle: {name or 'unknown'}\n\n"
            f"Evaluation section:\n{evaluation or '(not available)'}",
            max_tokens=2048,
        )
    except Exception:
        return ""
    code = re.sub(r"^```(?:python)?\s*|\s*```$", "", str(reply or "").strip())
    if code.strip() == "CANNOT" or not re.search(r"^def score\(", code, re.MULTILINE):
        return ""
    try:
        compile(code, "vault_metric.py", "exec")
    except SyntaxError:
        return ""
    return code


def resolve_metric(artifacts_dir: Path, slug: str) -> dict[str, Any]:
    from researchforge.kaggle.competition_reader import competition_facts

    if os.environ.get("RESEARCHFORGE_VAULT_OFFLINE"):  # tests: no Kaggle, no AI
        return {"source": "none", "label": "", "reason": "offline"}

    name = str(competition_facts(slug).get("metric") or "")
    stamp = datetime.now().isoformat(timespec="seconds")
    if name:
        code = kaggle_metric_code(name)
        if code:
            return {"source": "kaggle_code", "label": name, "code": code, "at": stamp}
    key = standard_key(name) if name else ""
    if key:
        return {"source": "standard", "name": key, "label": name, "at": stamp}
    code = written_metric(artifacts_dir, slug, name)
    if code:
        return {"source": "written", "label": name or "written metric", "code": code, "at": stamp}
    return {
        "source": "none",
        "label": name,
        "tried": stamp,
        "reason": "no Kaggle metric code, no standard metric of that name, none written",
    }


# ---------------------------------------------------------------------------
# The wrapper and the result
# ---------------------------------------------------------------------------


def contamination(inputs: dict[str, Any] | None) -> str:
    """Why attached inputs may already know the vault rows' labels, or ""."""
    inputs = inputs or {}
    kinds = []
    if inputs.get("kernel_sources"):
        kinds.append("other notebooks' outputs")
    if inputs.get("model_sources"):
        kinds.append("Kaggle Models")
    if not kinds:
        return ""
    return (
        f"the round uses {' and '.join(kinds)}, which may have been trained on the full "
        "training data, vault rows included"
    )


def wrap(
    round_code: str,
    cfg: VaultConfig,
    slug: str,
    inputs: dict[str, Any] | None,
    extra: dict[str, Any] | None = None,
) -> str:
    """The notebook script: the harness, then the round's code run inside it.

    ``extra`` overrides harness settings (tests point ``input_root`` at made-up data).
    """
    harness = HARNESS.read_text(encoding="utf-8")
    settings = {
        "slug": slug,
        "seed": cfg.seed,
        "group_column": cfg.group_column,
        "time_column": cfg.time_column,
        "metric": {k: v for k, v in cfg.metric.items() if k in ("source", "name", "label", "code")},
        "contaminated": contamination(inputs),
        **(extra or {}),
    }
    b64 = base64.b64encode
    return (
        "# ResearchForge vault (roadmap 1.5): holds back a fixed slice of the training\n"
        "# rows, runs this round's code, then scores the held-back rows. Only scores leave\n"
        "# the notebook. The round's own code is below, base64-encoded, and runs unchanged.\n"
        "import base64 as _rf_b64, json as _rf_json, sys as _rf_sys, types as _rf_types\n"
        '_rf_vault = _rf_types.ModuleType("rf_vault_harness")\n'
        f'exec(compile(_rf_b64.b64decode("{b64(harness.encode()).decode()}").decode(), '
        '"rf_vault_harness.py", "exec"), _rf_vault.__dict__)\n'
        '_rf_sys.modules["rf_vault_harness"] = _rf_vault\n'
        f'_rf_vault.run("{b64(round_code.encode()).decode()}", '
        f'_rf_json.loads(_rf_b64.b64decode("{b64(json.dumps(settings).encode()).decode()}")))\n'
    )


def parse(text: str) -> dict[str, Any] | None:
    """The vault's result from a notebook's log (the last RF_VAULT line), or None."""
    found = LINE.findall(text or "")
    for raw in reversed(found):
        with contextlib.suppress(ValueError):
            data = json.loads(raw)
            if isinstance(data, dict) and data.get("status"):
                return data
    return None


def without_vault_lines(text: str) -> str:
    """The log without RF_VAULT lines, so the round's own score is read from its output."""
    return LINE.sub("", text or "")


# ---------------------------------------------------------------------------
# Decisions (roadmap 1.5b): a new best must hold up on the vault
# ---------------------------------------------------------------------------


def maximize_of(artifacts_dir: Path) -> bool:
    meta = read_json(artifacts_dir / "competition_metadata.json", {}) or {}
    direction = str(meta.get("metric_direction", "")).lower() if isinstance(meta, dict) else ""
    return direction != "minimize"


def measured_rounds(artifacts_dir: Path) -> list[dict[str, Any]]:
    """Rounds with a local score and an honest vault score, in round order.

    Contaminated, unmeasured and vault-less rounds are left out: they never drive a
    decision. Archived rounds are left out too.
    """
    import sqlite3

    from researchforge.kaggle.experiment_loop import archived_rounds
    from researchforge.storage.db import db_connection

    db = artifacts_dir / "experiment_log.db"
    outputs = read_json(artifacts_dir / "round_outputs.json", {}) or {}
    if not db.exists() or not isinstance(outputs, dict):
        return []
    try:
        with db_connection(db) as conn:
            rows = conn.execute(
                "SELECT round_num, full_metric, full_improved FROM experiments "
                "WHERE full_passed = 1 AND full_metric IS NOT NULL ORDER BY round_num"
            ).fetchall()
    except sqlite3.Error:
        return []
    hidden = archived_rounds(artifacts_dir)
    out = []
    for num, metric, improved in rows:
        o = outputs.get(str(num))
        v = o.get("vault") if isinstance(o, dict) else None
        if int(num) in hidden or not isinstance(v, dict) or v.get("status") != "measured":
            continue
        if not isinstance(v.get("vault"), int | float):
            continue
        out.append(
            {
                "round": int(num),
                "dev": float(metric),
                "improved": bool(improved),
                "vault": float(v["vault"]),
                "noise": float(v["noise"]) if isinstance(v.get("noise"), int | float) else 0.0,
                "held": o.get("vault_held") if isinstance(o, dict) else None,
            }
        )
    return out


def reference(artifacts_dir: Path, maximize: bool) -> dict[str, Any] | None:
    """The best kept round with an honest vault score: what a new best must hold up against."""
    kept = [r for r in measured_rounds(artifacts_dir) if r["improved"] and r["held"] is not False]
    if not kept:
        return None
    return (max if maximize else min)(kept, key=lambda r: r["dev"])


def _n(v: float) -> str:
    return f"{v:.4f}" if abs(v) < 1000 else f"{v:.1f}"


def judge(
    artifacts_dir: Path, dev: float, result: dict[str, Any] | None, maximize: bool
) -> dict[str, Any]:
    """What the vault says about a round that claims a new best: fields for its outputs.

    ``vault_held`` False only when the round beats the reference round locally but its
    vault score is lower by more than the noise: a clear contradiction, not a tie. A
    gain too small for the vault to tell apart counts as holding ("within vault
    noise"). A contaminated or unmeasured vault never decides anything.
    """
    if not result or result.get("status") != "measured":
        return {}
    value = result.get("vault")
    if not isinstance(value, int | float):
        return {}
    ref = reference(artifacts_dir, maximize)
    if ref is None:
        return {
            "vault_held": True,
            "vault_note": "the first vault score here: later rounds are checked against it",
        }
    claims = dev > ref["dev"] if maximize else dev < ref["dev"]
    if not claims:
        return {}
    noise = max(float(result.get("noise") or 0.0), ref["noise"])
    drop = ref["vault"] - value if maximize else value - ref["vault"]
    gain = -drop
    if drop > noise:
        return {
            "vault_held": False,
            "vault_note": (
                f"locally {_n(dev)} beats R{ref['round']}'s {_n(ref['dev'])}, but on the vault "
                f"it scored {_n(value)} against R{ref['round']}'s {_n(ref['vault'])}, worse by "
                f"more than the noise (±{_n(noise)}): the gain didn't hold, so it isn't kept "
                "or offered"
            ),
        }
    if gain > noise:
        note = f"vault {_n(value)} beats R{ref['round']}'s {_n(ref['vault'])} beyond the noise"
    else:
        note = (
            f"vault {_n(value)} against R{ref['round']}'s {_n(ref['vault'])}: within vault "
            f"noise (±{_n(noise)}), kept on its local score"
        )
    return {"vault_held": True, "vault_note": note}
