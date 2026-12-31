"""Finer ablation parts read from the code (roadmap 2.4, after the 31 Dec acceptance)."""

from __future__ import annotations

import subprocess
from pathlib import Path

from researchforge.experiments import ablation, split_python

BASE = '''"""Baseline: one model."""
SEED = 42


def helper(x):
    return x


def score(x):
    return helper(x)


def main():
    print(score(1))
'''

# A rewrite, as an agent writes one: an ensemble of four members, a changed score(),
# and main() now calling the new ensemble.
WINNER = '''"""Stacking: four members."""
SEED = 7


def helper(x):
    return x


class Member:
    def __init__(self, k):
        self.k = k


def make_members():
    return [
        ("mnb", Member(1)),
        ("lr", Member(2)),
        ("nblr", Member(3)),
        ("cnn", Member(4)),
    ]


def score(x):
    return helper(x) * 2


def main():
    print([m for m in make_members()], score(1))
'''


def test_a_rewrite_splits_into_members_and_reverted_definitions() -> None:
    full = split_python.diff("train.py", BASE, WINNER)
    assert split_python.one_python_file(full) == "train.py"
    parts, skipped = split_python.python_parts(BASE, WINNER)
    labels = [label for label, _ in parts]
    assert labels == [
        "member 'mnb' of make_members()",
        "member 'lr' of make_members()",
        "member 'nblr' of make_members()",
        "member 'cnn' of make_members()",
        "the change to SEED",
        "the change to score",
        "the change to main",
    ]
    without_cnn = dict(parts)["member 'cnn' of make_members()"]
    assert '("cnn"' not in without_cnn and '("nblr", Member(3))' in without_cnn
    compile(without_cnn, "v.py", "exec")
    assert "return helper(x)\n" in dict(parts)["the change to score"]
    # main()'s baseline calls only score(), which still exists: reverting it can run.
    assert skipped == []


def test_a_part_that_cant_run_alone_is_left_out_with_why() -> None:
    base = "def old():\n    return 1\n\n\ndef main():\n    return old()\n"
    new = "def fresh():\n    return 2\n\n\ndef main():\n    return fresh()\n"
    parts, skipped = split_python.python_parts(base, new)
    assert parts == []
    assert skipped == ["the change to main: it uses old, which it no longer defines"]


def test_a_change_the_hunks_already_divide_is_left_to_them() -> None:
    base = "".join(f"A{i} = {i}\n" + "\n" * 8 for i in range(4))
    new = (
        base.replace("A0 = 0", "A0 = 10").replace("A2 = 2", "A2 = 12").replace("A3 = 3", "A3 = 13")
    )
    full = split_python.diff("m.py", base, new)
    assert full.count("\n@@ ") >= 3
    assert split_python.one_python_file(full) == ""
    assert split_python.one_python_file(full.replace("m.py", "m.txt")) == ""


def test_the_variant_patches_apply_to_the_baseline(tmp_path: Path) -> None:
    full = split_python.diff("src/train.py", BASE, WINNER)
    assert split_python.applied(BASE, full, "src/train.py") == WINNER
    parts, _ = split_python.python_parts(BASE, WINNER)
    for _, variant in parts:
        patch = split_python.diff("src/train.py", BASE, variant)
        assert split_python.applied(BASE, patch, "src/train.py") == variant


def test_the_plan_uses_the_finer_parts_for_a_one_file_rewrite(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "train.py").write_text(BASE)
    for args in (
        ["init", "-qb", "main"],
        ["config", "user.email", "t@example.com"],
        ["config", "user.name", "T"],
        ["add", "."],
        ["commit", "-qm", "baseline"],
    ):
        subprocess.run(["git", "-C", str(repo), *args], check=True)
    commit = subprocess.run(
        ["git", "-C", str(repo), "rev-parse", "HEAD"], capture_output=True, text=True, check=True
    ).stdout.strip()
    full = split_python.diff("train.py", BASE, WINNER)
    found, variants, skipped = ablation._finer(repo, commit, full) or ([], [], [])
    assert len(found) == 7 and len(variants) == 7
    assert found[3].label == "member 'cnn' of make_members()"
    assert all(v.startswith("diff --git a/train.py b/train.py\n") for v in variants)
    assert ablation._finer(repo, "", full) is None  # no baseline to read from
