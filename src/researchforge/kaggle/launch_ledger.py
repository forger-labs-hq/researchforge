"""What unattended launches cost: one line per launch, and the total for a run.

Kaggle auto-run (``.overnight_<slug>/``) and repository auto-run (``.researchforge/``)
each append to ``launch_ledger.jsonl`` when a launch ends. The state file keeps only
the last 20 launches, so before this a benchmark run's total Claude spend could not
be summed anywhere (Spooky 0.4.14: about $65 across six attempts, in no one place).

Claude Code reports what a launch would cost at API prices. On a Claude plan (Max,
Pro: an OAuth token, no API key) that money is never charged; the plan's quota is
used up instead. So a dollar figure is stored under the name of what it is,
``max_quota_estimate_usd`` or ``billed_usd``, never as a bare cost. A launch whose
cost is unknown has ``null`` and a reason, never 0. Calls that recorded no tokens
(a call stopped at its timeout) make the sum a lower bound, and the report says so.

``RESEARCHFORGE_RUN_ID`` in the environment (``slug/seed3``, say) tags every launch
of one run, so a harness can sum it with ``--run-id``.
"""

from __future__ import annotations

import contextlib
import json
import os
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

LEDGER_FILE = "launch_ledger.jsonl"
MAX_QUOTA_ESTIMATE = "Max-quota estimate"
API_BILLED = "billed to the API key"
RUN_ID_ENV = "RESEARCHFORGE_RUN_ID"
_KEY = {MAX_QUOTA_ESTIMATE: "max_quota_estimate_usd", API_BILLED: "billed_usd"}
BASIS_NOTE = {
    MAX_QUOTA_ESTIMATE: (
        "Max-quota estimate (Claude plan, not billed per token): what these launches "
        "would cost at API prices, counted against the plan's quota. Not money charged."
    ),
    API_BILLED: "Billed to the API key: money spent.",
}


def cost_basis(env: dict[str, str], driver: str = "claude") -> str:
    """What a launch's dollar figure means. "" when the driver reports none (Cursor)."""
    if driver == "byok":
        return API_BILLED
    if driver != "claude":
        return ""
    return API_BILLED if env.get("ANTHROPIC_API_KEY") else MAX_QUOTA_ESTIMATE


def _utc(local_iso: Any) -> str:
    try:
        return datetime.fromisoformat(str(local_iso)).astimezone(UTC).isoformat(timespec="seconds")
    except ValueError:
        return ""


def append(folder: Path, record: dict[str, Any]) -> None:
    """Add one ended launch. ``record['cost_usd']`` is stored under its basis's name."""
    keep = (
        "run_id",
        "started_at",
        "finished_at",
        "driver",
        "model",
        "researchforge_version",
        "claude_code_version",
        "status",
        "stop_reason",
        "rounds_run",
        "compute_failures",
        "slept_minutes",
        "calls",
        "unpriced_calls",
        "tokens",
        "metered_from",
        "error",
    )
    row: dict[str, Any] = {k: record[k] for k in keep if record.get(k) not in (None, "")}
    for local, utc in (("started_at", "started_utc"), ("finished_at", "ended_utc")):
        if row.get(local):
            row[utc] = _utc(row[local])
    basis = str(record.get("cost_basis") or "")
    cost = record.get("cost_usd")
    if isinstance(cost, int | float) and basis in _KEY:
        row[_KEY[basis]] = round(float(cost), 4)
        if record.get("unpriced_calls"):
            row["lower_bound"] = True
    else:
        row["cost_unknown"] = str(
            record.get("cost_unknown")
            or ("the driver reports no cost" if not basis else "the launch reported no cost")
        )
    if basis:
        row["cost_basis"] = basis
    with contextlib.suppress(OSError), (folder / LEDGER_FILE).open("a") as fh:
        fh.write(json.dumps(row) + "\n")


def run_id() -> str:
    return os.environ.get(RUN_ID_ENV, "").strip()


def read(
    folder: Path,
    since: datetime | None = None,
    until: datetime | None = None,
    run: str = "",
) -> list[dict[str, Any]]:
    """Launches that started in [since, until) (local time), of one run if named."""
    rows: list[dict[str, Any]] = []
    try:
        lines = (folder / LEDGER_FILE).read_text().splitlines()
    except OSError:
        return rows
    for line in lines:
        try:
            row = json.loads(line)
        except ValueError:
            continue
        if not isinstance(row, dict) or (run and row.get("run_id") != run):
            continue
        try:
            started = datetime.fromisoformat(str(row.get("started_at") or row["finished_at"]))
        except (KeyError, ValueError):
            continue
        if (since and started < since) or (until and started >= until):
            continue
        rows.append(row)
    return rows


def cost_of(row: dict[str, Any]) -> tuple[float | None, str]:
    """(dollars, basis) of one ledger row; (None, "") when unknown."""
    for basis, key in _KEY.items():
        if isinstance(row.get(key), int | float):
            return float(row[key]), basis
    return None, ""


def summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Totals over launches, by basis, with what makes them incomplete."""
    totals: dict[str, float] = {}
    unknown = lower = 0
    for r in rows:
        cost, basis = cost_of(r)
        if cost is None:
            unknown += 1
            continue
        totals[_KEY[basis]] = round(totals.get(_KEY[basis], 0.0) + cost, 4)
        lower += bool(r.get("lower_bound"))
    return {
        "launches": len(rows),
        "rounds": sum(int(r.get("rounds_run") or 0) for r in rows),
        "host_slept_minutes": sum(int(r.get("slept_minutes") or 0) for r in rows),
        **totals,
        "launches_cost_unknown": unknown,
        "launches_lower_bound": lower,
        "runs": sorted({str(r["run_id"]) for r in rows if r.get("run_id")}),
    }


def calls_spend(
    token_log: Path,
    start: int = 0,
    since: datetime | None = None,
    until: datetime | None = None,
) -> dict[str, Any]:
    """AI calls in the token log, from byte ``start`` on and stamped in [since, until).

    This counts every metered call, including those of a launch that was killed
    before it could write its ledger line. A call stopped at its timeout leaves a row
    with no tokens and no cost; it was paid for all the same, so any such row makes
    the sum a lower bound.
    """
    calls = unpriced = 0
    cost = 0.0
    priced = False
    try:
        with token_log.open("rb") as fh:
            fh.seek(start)
            data = fh.read().decode("utf-8", "replace")
    except OSError:
        return {"calls": 0}
    for line in data.splitlines():
        try:
            row = json.loads(line)
        except ValueError:
            continue
        if not isinstance(row, dict):
            continue
        if since or until:
            try:
                ts = datetime.fromisoformat(str(row.get("ts")))
            except ValueError:
                continue
            if (since and ts < since) or (until and ts >= until):
                continue
        calls += 1
        if isinstance(row.get("cost_usd"), int | float):
            cost += float(row["cost_usd"])
            priced = True
        else:
            unpriced += 1
    out: dict[str, Any] = {"calls": calls, "unpriced_calls": unpriced}
    if priced:
        out["cost_usd"] = round(cost, 4)
    elif calls:
        out["cost_unknown"] = f"none of the launch's {calls} AI call(s) reported a cost"
    return out


def report_lines(rows: list[dict[str, Any]]) -> list[str]:
    """The ledger as text: one line per launch, then the total and what it means."""
    out: list[str] = []
    for r in rows:
        cost, _basis = cost_of(r)
        shown = (
            f"${cost:.2f}" + (" or more" if r.get("lower_bound") else "")
            if cost is not None
            else (
                f"{int(r['tokens']):,} tokens, cost unknown"
                if r.get("tokens")
                else f"cost unknown: {r.get('cost_unknown', 'not reported')}"
            )
        )
        slept = f", slept {r['slept_minutes']} min" if r.get("slept_minutes") else ""
        out.append(
            f"  {str(r.get('started_at', '?'))[:16].replace('T', ' ')}  "
            f"{str(r.get('status', '?')):<10} {int(r.get('rounds_run') or 0)} round(s)  "
            f"{shown}{slept}"
        )
    s = summary(rows)
    parts = []
    for basis, key in _KEY.items():
        if key in s:
            parts.append(f"${s[key]:.2f} {basis}")
    total = " + ".join(parts) or "no reported cost"
    caveats = []
    if s["launches_cost_unknown"]:
        caveats.append(f"{s['launches_cost_unknown']} launch(es) with no reported cost")
    if s["launches_lower_bound"]:
        caveats.append(f"{s['launches_lower_bound']} with calls that recorded no cost")
    out.append(
        f"Total: {total} over {s['launches']} launch(es), {s['rounds']} round(s)"
        + (f"; host slept {s['host_slept_minutes']} min" if s["host_slept_minutes"] else "")
        + (f". A lower bound: {'; '.join(caveats)}" if caveats else "")
    )
    for basis, key in _KEY.items():
        if key in s:
            out.append("  " + BASIS_NOTE[basis])
    return out
