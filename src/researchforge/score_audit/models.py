"""What an audit found: one finding per check, and a verdict on the local score."""

from __future__ import annotations

from enum import StrEnum

from pydantic import BaseModel, Field


class FindingStatus(StrEnum):
    PROBLEM = "problem"  # the local score can't be trusted because of this
    WARNING = "warning"  # worth a look; doesn't decide the verdict on its own
    OK = "ok"  # checked, and nothing wrong found
    UNKNOWN = "unknown"  # couldn't be checked from what the folder holds


class Verdict(StrEnum):
    TRUSTED = "trusted"
    NOT_TRUSTED = "not trusted"
    UNKNOWN = "unknown"


class Finding(BaseModel):
    check: str  # "split code", "local vs leaderboard", "noise", "grader safety"
    status: FindingStatus
    title: str
    detail: str = ""
    evidence: list[str] = Field(default_factory=list)


class AuditReport(BaseModel):
    path: str
    competition: str | None = None
    project: str | None = None  # "a Kaggle project and a repository project", or None
    findings: list[Finding] = Field(default_factory=list)
    verdict: Verdict = Verdict.UNKNOWN
    reason: str = ""
