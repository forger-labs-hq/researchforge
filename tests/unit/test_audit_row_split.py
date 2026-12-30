"""The audit's split-code check never says ✅ for a split it didn't see (0.4.59).

A plain folder whose train.py did `train_test_split(X, y)` on rows sharing a patient_id
used to get "✅ Split code: No held-out group left on the training side".
"""

from __future__ import annotations

from pathlib import Path

from researchforge.score_audit import split_code
from researchforge.score_audit.models import FindingStatus
from researchforge.score_audit.run import _split_finding

ROW = """
import pandas as pd
from sklearn.model_selection import train_test_split
df = pd.read_csv("data.csv")
X_tr, X_va, y_tr, y_va = train_test_split(df.drop(columns=["target"]), df["target"])
"""


def _finding(tmp_path: Path, code: str):  # type: ignore[no-untyped-def]
    (tmp_path / "train.py").write_text(code)
    return _split_finding(tmp_path, [])


def test_a_row_split_is_unknown_not_ok(tmp_path: Path) -> None:
    f = _finding(tmp_path, ROW)
    assert f.status is FindingStatus.UNKNOWN
    assert "Random row split (train_test_split at train.py:5" in f.title
    assert "GroupKFold" in f.detail


def test_a_row_split_with_an_id_column_is_a_warning(tmp_path: Path) -> None:
    f = _finding(tmp_path, ROW.replace('columns=["target"]', 'columns=["target", "patient_id"]'))
    assert f.status is FindingStatus.WARNING and "`patient_id`" in f.title


def test_a_group_aware_split_is_ok(tmp_path: Path) -> None:
    code = (
        "from sklearn.model_selection import GroupKFold\n"
        "for tr, va in GroupKFold(5).split(X, y, groups=g):\n    pass\n"
    )
    f = _finding(tmp_path, code)
    assert f.status is FindingStatus.OK and "keep each group together" in f.title


def test_no_split_at_all_is_unknown(tmp_path: Path) -> None:
    f = _finding(tmp_path, "print('hello')\n")
    assert f.status is FindingStatus.UNKNOWN and "No validation split recognised" in f.title


def test_what_counts_as_an_id_column() -> None:
    import ast

    tree = ast.parse(
        'df[["patient_id", "user", "id", "row_id", "age", "store_id", "target", "inchikey14"]];'
        'torch.device("cuda"); dev = "device"; x = "part4_id"'
    )
    assert split_code.id_columns(tree) == ["patient_id", "user", "store_id", "inchikey14"]


def test_a_cut_evidence_list_says_how_many_it_left_out() -> None:
    """Enveda: "7 of 7 rounds", 6 rows listed and no sign of the seventh (0.4.63)."""
    from researchforge.score_audit.run import _MAX_EVIDENCE, _capped

    rows = [f"R{n}" for n in range(_MAX_EVIDENCE + 1)]
    assert _capped(rows) == [*rows[:_MAX_EVIDENCE], "… and 1 more"]
    assert _capped(rows[:_MAX_EVIDENCE]) == rows[:_MAX_EVIDENCE]
