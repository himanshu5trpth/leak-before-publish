"""Top-level audit orchestrator combining tabular checks, AST scan, and honest verdicts."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from .models import (
    PROJECT_NAME,
    SCOPE_DISCLAIMER,
    SEVERITY_RANK,
    STATUS_FAIL,
    STATUS_NOT_RUN,
    STATUS_PASS,
    STATUS_UNKNOWN,
    STATUS_WARNING,
    VERSION,
    AuditReport,
    CheckRecord,
    Finding,
    SplitProfile,
)
from .near_duplicate import run_near_duplicate_check
from .overlap_checks import run_overlap_checks
from .sklearn_ast import run_pipeline_ast_audit
from .split_advisor import generate_split_advice
from .tabular_loader import TabularDataset, load_tabular
from .temporal_proxy import check_target_proxies, check_temporal_causality


def _resolve_overall_status(checks: list[CheckRecord], findings: list[Finding]) -> str:
    statuses = {c.status for c in checks} | {f.status for f in findings}
    if STATUS_FAIL in statuses:
        return STATUS_FAIL
    if STATUS_UNKNOWN in statuses:
        return STATUS_UNKNOWN
    if STATUS_WARNING in statuses:
        return STATUS_WARNING
    if STATUS_PASS in statuses:
        return STATUS_PASS
    return STATUS_NOT_RUN


def _verdict_copy(status: str, fail_count: int, warn_count: int) -> tuple[str, str]:
    if status == STATUS_FAIL:
        return (
            f"REJECT — {fail_count} leakage defect(s) detected",
            "Reviewer #2 has poured cold coffee on your ROC curve. Fix the split before touching Overleaf.",
        )
    if status == STATUS_UNKNOWN:
        return (
            "INCONCLUSIVE — Check could not be verified",
            "Missing columns, unparseable timestamps, or syntax errors stopped the audit. Do not cite this as clean.",
        )
    if status == STATUS_WARNING:
        return (
            f"MAJOR REVISION — {warn_count} candidate warning(s) require inspection",
            "No direct split overlap fired, but suspicious proxies or AST patterns need domain justification.",
        )
    if status == STATUS_PASS:
        return (
            "NO DETECTED OVERLAP UNDER CONFIGURED CHECKS",
            "Nothing tripped the configured detectors. Still check domain proxies before claiming universal innocence.",
        )
    return (
        "NOT RUN — Supply splits or a training script to audit",
        "Zero inputs audited. Even Reviewer #2 needs evidence before rejecting.",
    )


def run_audit(
    *,
    train_path: str | Path | None = None,
    val_path: str | Path | None = None,
    test_path: str | Path | None = None,
    group_col: str | None = None,
    time_col: str | None = None,
    label_col: str | None = None,
    text_col: str | None = None,
    id_col: str | None = None,
    pipeline_path: str | Path | None = None,
    sim_threshold: float = 0.85,
    redact: bool = True,
) -> AuditReport:
    """Execute configured tabular, temporal, proxy, near-duplicate, and AST leakage checks."""
    datasets: dict[str, TabularDataset] = {}
    splits: list[SplitProfile] = []

    for sname, spath in (("train", train_path), ("val", val_path), ("test", test_path)):
        if spath:
            ds = load_tabular(spath, sname)
            datasets[sname] = ds
            splits.append(
                SplitProfile(
                    name=sname,
                    path=ds.path,
                    row_count=len(ds.rows),
                    columns=ds.columns,
                    loader_backend=ds.loader_backend,
                )
            )

    all_checks: list[CheckRecord] = []
    all_findings: list[Finding] = []
    all_edges: list[dict[str, Any]] = []

    # 1. Exact duplicate, label contradiction, group overlap
    ov_checks, ov_findings, ov_edges = run_overlap_checks(
        datasets,
        group_col=group_col,
        label_col=label_col,
        id_col=id_col,
        time_col=time_col,
        redact=redact,
    )
    all_checks.extend(ov_checks)
    all_findings.extend(ov_findings)
    all_edges.extend(ov_edges)

    # 2. Near-duplicate text similarity
    nd_check, nd_findings, nd_edges = run_near_duplicate_check(
        datasets,
        text_col=text_col,
        sim_threshold=sim_threshold,
        redact=redact,
    )
    all_checks.append(nd_check)
    all_findings.extend(nd_findings)
    all_edges.extend(nd_edges)

    # 3. Temporal causality
    tm_check, tm_findings, tm_edges = check_temporal_causality(
        datasets,
        time_col=time_col,
        group_col=group_col,
        redact=redact,
    )
    all_checks.append(tm_check)
    all_findings.extend(tm_findings)
    all_edges.extend(tm_edges)

    # 4. Target proxy warning detector
    px_check, px_findings = check_target_proxies(
        datasets,
        label_col=label_col,
        id_col=id_col,
        text_col=text_col,
        time_col=time_col,
        group_col=group_col,
        redact=redact,
    )
    all_checks.append(px_check)
    all_findings.extend(px_findings)

    # 5. Python AST pipeline audit
    ast_check, ast_findings = run_pipeline_ast_audit(pipeline_path)
    all_checks.append(ast_check)
    all_findings.extend(ast_findings)

    # Sort findings by status priority then severity
    status_order = {STATUS_FAIL: 4, STATUS_UNKNOWN: 3, STATUS_WARNING: 2, STATUS_PASS: 1, STATUS_NOT_RUN: 0}
    all_findings.sort(
        key=lambda f: (-status_order.get(f.status, 0), -SEVERITY_RANK.get(f.severity, 0), f.rule_id, f.line)
    )

    overall = _resolve_overall_status(all_checks, all_findings)
    fail_cnt = sum(1 for f in all_findings if f.status == STATUS_FAIL)
    warn_cnt = sum(1 for f in all_findings if f.status == STATUS_WARNING)
    headline, quip = _verdict_copy(overall, fail_cnt, warn_cnt)

    advice = generate_split_advice(
        group_col=group_col,
        time_col=time_col,
        label_col=label_col,
        train_path=str(train_path) if train_path else "cohort.csv",
    )

    return AuditReport(
        tool=PROJECT_NAME,
        version=VERSION,
        overall_status=overall,
        verdict_headline=headline,
        verdict_quip=quip,
        splits=splits,
        checks=all_checks,
        findings=all_findings,
        contamination_edges=all_edges,
        split_advice=advice,
        redacted=redact,
        scope_disclaimer=SCOPE_DISCLAIMER,
        config_used={
            "group_col": group_col,
            "time_col": time_col,
            "label_col": label_col,
            "text_col": text_col,
            "id_col": id_col,
            "pipeline": str(pipeline_path) if pipeline_path else None,
            "sim_threshold": sim_threshold,
            "redact": redact,
        },
    )
