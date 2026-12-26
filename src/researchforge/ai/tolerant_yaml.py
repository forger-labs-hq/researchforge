"""Load YAML a model wrote, repairing the one mistake small models make most.

A plain scalar can't contain ": " in YAML. Large models quote such values; 8–14B
local models often don't. ``rationale: From the model's own knowledge, not a
retrieved paper: Quantization reduces …`` then fails the whole batch ("mapping
values are not allowed here"), and a round driven by a local model gets no
hypotheses at all (benchmarks, qwen3:8b on Kaggle, 26 Dec). The colon came from
ResearchForge's own label, which the prompt asks every unpapered idea to start with.

``load`` tries the strict parse first. Only if that fails does it quote each plain
``key: value`` line whose value holds a ": " (or a " #", which YAML reads as a
comment), and parse again. Anything it can't repair fails with the original error.
"""

from __future__ import annotations

import re
from typing import Any

import yaml

# "  key: value" or "  - key: value"; the key a plain identifier.
_LINE = re.compile(
    r"^(?P<lead>\s*(?:-\s+)?)(?P<key>[A-Za-z_][A-Za-z0-9_\-]*):[ \t]+(?P<value>.+?)\s*$"
)
# Values YAML already reads as something other than a plain scalar.
_SPECIAL = ("'", '"', "[", "{", "|", ">", "&", "*", "!", "%", "@", "`")


def _quote(value: str) -> str:
    return '"' + value.replace("\\", "\\\\").replace('"', '\\"') + '"'


def repair(text: str) -> str:
    """Quote plain values that hold a ": " or " #"; every other line unchanged."""
    out = []
    for line in text.splitlines():
        m = _LINE.match(line)
        if m:
            value = m.group("value")
            if not value.startswith(_SPECIAL) and (": " in value or " #" in value):
                line = f"{m.group('lead')}{m.group('key')}: {_quote(value)}"
        out.append(line)
    return "\n".join(out) + ("\n" if text.endswith("\n") else "")


def load(text: str) -> Any:
    """``yaml.safe_load``, retried once on the repaired text; the first error if both fail."""
    try:
        return yaml.safe_load(text)
    except yaml.YAMLError as first:
        fixed = repair(text)
        if fixed == text:
            raise
        try:
            return yaml.safe_load(fixed)
        except yaml.YAMLError:
            raise first from None
