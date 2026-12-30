"""The demo shortens a decision reason without cutting a bracketed aside in half."""

from __future__ import annotations

from researchforge.demo import _reason


def test_first_clause_but_brackets_stay_whole() -> None:
    def row(reason: str) -> dict[str, object]:
        return {"decision": {"reason": reason}}

    margin = (
        "screening primary metric 0.5714 is 23.8% worse than the screening baseline 0.75 "
        "(> 10.0% margin; no measured screening noise)"
    )
    assert _reason(row(margin)) == margin  # 0.4.66–0.4.72 printed "(> 10.0% margin"
    assert _reason(row("within noise (0.002; paired SE); metric gate off")) == (
        "within noise (0.002; paired SE)"
    )
    assert _reason({"status": "rejected"}) == "rejected"
