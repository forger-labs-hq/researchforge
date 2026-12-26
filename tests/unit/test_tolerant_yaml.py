"""Model-written YAML: the strict parse first, one repair for unquoted colons."""

from __future__ import annotations

import pytest
import yaml

from researchforge.ai import tolerant_yaml


def test_valid_yaml_is_parsed_exactly_as_before() -> None:
    text = 'a: 1\nb: "x: y"\nc:\n  - d: e\n'
    assert tolerant_yaml.load(text) == yaml.safe_load(text)


def test_an_unquoted_colon_in_a_value_is_repaired() -> None:
    text = "items:\n  - id: 1\n    note: Label here: the real text # not a comment\n    n: 3\n"
    got = tolerant_yaml.load(text)
    assert got == {
        "items": [{"id": 1, "note": "Label here: the real text # not a comment", "n": 3}]
    }


def test_quotes_and_backslashes_in_a_repaired_value_survive() -> None:
    got = tolerant_yaml.load('k: say "hi": now \\o/\n')
    assert got == {"k": 'say "hi": now \\o/'}


def test_what_it_cannot_repair_fails_with_the_original_error() -> None:
    with pytest.raises(yaml.YAMLError):
        tolerant_yaml.load("a: [1, 2\nb: c\n")
