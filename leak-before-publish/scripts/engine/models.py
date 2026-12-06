"""Core data models and honest status taxonomy for Leak Before Publish."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

PROJECT_NAME = "Leak Before Publish"
ALIAS = "leak"
VERSION = "0.1.0"
TAGLINE = "Reviewer #2 with a SHA-256 microscope."

STATUS_PASS = "PASS"
STATUS_FAIL = "FAIL"
STATUS_WARNING = "WARNING"
STATUS_NOT_RUN = "NOT_RUN"
STATUS_UNKNOWN = "UNKNOWN"

VALID_STATUSES = (
    STATUS_PASS,
    STATUS_FAIL,
    STATUS_WARNING,
    STATUS_NOT_RUN,
    STATUS_UNKNOWN,
)

SEVERITY_RANK = {"critical": 4, "high": 3, "medium": 2, "low": 1}

SCOPE_DISCLAIMER = (
    "Scope & Uncertainty Notice: A PASS result means only that no overlap or leakage "
    "pattern was detected under the configured columns, similarity threshold, and static "
    "AST rules. Passing checks never prove that leakage is absent (for example, unconfigured "
    "proxy columns, site/scanner batch effects, or runtime-constructed features)."
)


@dataclass
class Finding:
    rule_id: str
    category: str
    status: str
    severity: str
    title: str
    message: str
    remediation: str
    splits: list[str] = field(default_factory=list)
    evidence: list[dict[str, Any]] = field(default_factory=list)
    file: str = ""
    line: int = 0
    quip: str = ""
    fingerprint: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class CheckRecord:
    check_id: str
    name: str
    status: str
    summary: str
    details: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class SplitProfile:
    name: str
    path: str
    row_count: int
    columns: list[str]
    loader_backend: str = "stdlib-csv"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class AuditReport:
    tool: str
    version: str
    overall_status: str
    verdict_headline: str
    verdict_quip: str
    splits: list[SplitProfile] = field(default_factory=list)
    checks: list[CheckRecord] = field(default_factory=list)
    findings: list[Finding] = field(default_factory=list)
    contamination_edges: list[dict[str, Any]] = field(default_factory=list)
    split_advice: str = ""
    redacted: bool = True
    scope_disclaimer: str = SCOPE_DISCLAIMER
    config_used: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "tool": self.tool,
            "version": self.version,
            "overall_status": self.overall_status,
            "verdict_headline": self.verdict_headline,
            "verdict_quip": self.verdict_quip,
            "redacted": self.redacted,
            "scope_disclaimer": self.scope_disclaimer,
            "splits": [s.to_dict() for s in self.splits],
            "checks": [c.to_dict() for c in self.checks],
            "findings": [f.to_dict() for f in self.findings],
            "contamination_edges": list(self.contamination_edges),
            "split_advice": self.split_advice,
            "config_used": dict(self.config_used),
        }
