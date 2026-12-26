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


# Paper ids stay text exactly as written. An arXiv id left unquoted (1907.02046) is a
# float to YAML, and turning it back loses trailing zeros (2401.00010 -> 2401.0001), so
# the value is taken from the source text instead (benchmarks, qwen3:8b, 26 Dec).
ID_KEYS = frozenset(
    {"paper_id", "paper_ids", "supporting_paper_ids", "contradicting_paper_ids", "arxiv_id"}
)


class TextIdLoader(yaml.SafeLoader):
    """``SafeLoader``, except that values under ``ID_KEYS`` are text as written."""


def _as_text(loader: yaml.SafeLoader, node: yaml.Node) -> Any:
    if isinstance(node, yaml.ScalarNode):
        if node.tag == "tag:yaml.org,2002:null":
            return None
        return str(node.value)
    if isinstance(node, yaml.SequenceNode):
        return [_as_text(loader, item) for item in node.value]
    return loader.construct_object(node, deep=True)


def _mapping(loader: yaml.SafeLoader, node: yaml.MappingNode) -> dict[Any, Any]:
    loader.flatten_mapping(node)
    out: dict[Any, Any] = {}
    for key_node, value_node in node.value:
        key = loader.construct_object(key_node, deep=True)
        if isinstance(key, str) and key in ID_KEYS:
            out[key] = _as_text(loader, value_node)
        else:
            out[key] = loader.construct_object(value_node, deep=True)
    return out


TextIdLoader.add_constructor(yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG, _mapping)


def safe_load(text: str) -> Any:
    """``yaml.safe_load`` with paper ids kept as text."""
    return yaml.load(text, Loader=TextIdLoader)  # noqa: S506 - a SafeLoader subclass


def load(text: str) -> Any:
    """``safe_load``, retried once on the repaired text; the first error if both fail."""
    try:
        return safe_load(text)
    except yaml.YAMLError as first:
        fixed = repair(text)
        if fixed == text:
            raise
        try:
            return safe_load(fixed)
        except yaml.YAMLError:
            raise first from None
