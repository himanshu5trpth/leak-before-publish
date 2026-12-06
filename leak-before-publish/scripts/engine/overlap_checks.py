"""Exact row duplicate, feature-identical label contradiction, and group overlap checks."""

from __future__ import annotations

import hashlib
import re
from collections import defaultdict
from typing import Any

from .models import (
    STATUS_FAIL,
    STATUS_NOT_RUN,
    STATUS_PASS,
    STATUS_UNKNOWN,
    CheckRecord,
    Finding,
)
from .tabular_loader import TabularDataset, redact_value, short_hash

_WS_RE = re.compile(r"\s+")


def _norm_cell(val: str) -> str:
    s = _WS_RE.sub(" ", val.strip())
    if s == "":
        return ""
    try:
        num = float(s)
        if num == num and abs(num) != float("inf"):
            return f"num:{num:.12g}"
    except ValueError:
        pass
    return f"str:{s.lower()}"


def _hash_fields(row: dict[str, str], cols: list[str]) -> str:
    payload = "\x1f".join(f"{c}={_norm_cell(row.get(c, ''))}" for c in cols)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def run_overlap_checks(
    datasets: dict[str, TabularDataset],
    *,
    group_col: str | None = None,
    label_col: str | None = None,
    id_col: str | None = None,
    time_col: str | None = None,
    redact: bool = True,
) -> tuple[list[CheckRecord], list[Finding], list[dict[str, Any]]]:
    """Check cross-split exact duplicates, label contradictions, and group/patient overlap."""
    checks: list[CheckRecord] = []
    findings: list[Finding] = []
    edges: list[dict[str, Any]] = []

    split_names = [s for s in ("train", "val", "test") if s in datasets]
    if len(split_names) < 2:
        for cid, cname in (
            ("exact_duplicate", "Exact Row Duplicates"),
            ("label_contradiction", "Feature-Identical Label Contradictions"),
            ("group_overlap", "Group / Patient ID Overlap"),
        ):
            checks.append(
                CheckRecord(
                    check_id=cid,
                    name=cname,
                    status=STATUS_NOT_RUN,
                    summary="Requires at least two splits (for example --train and --test).",
                )
            )
        return checks, findings, edges

    # Shared columns across all provided splits
    shared_cols = list(datasets[split_names[0]].columns)
    for s in split_names[1:]:
        s_cols = set(datasets[s].columns)
        shared_cols = [c for c in shared_cols if c in s_cols]

    # 1. Exact row duplicates across splits (excluding id_col so re-numbered IDs still match)
    row_cols = [c for c in shared_cols if c != id_col]
    if not row_cols:
        checks.append(
            CheckRecord(
                check_id="exact_duplicate",
                name="Exact Row Duplicates",
                status=STATUS_UNKNOWN,
                summary="Splits share zero comparable columns after excluding ID column.",
            )
        )
    else:
        seen_rows: dict[str, list[tuple[str, int, dict[str, str]]]] = defaultdict(list)
        for sname in split_names:
            for r_idx, row in enumerate(datasets[sname].rows, start=1):
                digest = _hash_fields(row, row_cols)
                seen_rows[digest].append((sname, r_idx, row))

        pair_examples: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
        total_dup_groups = 0
        for digest, occs in seen_rows.items():
            present_splits = sorted({o[0] for o in occs})
            if len(present_splits) < 2:
                continue
            total_dup_groups += 1
            for i in range(len(present_splits)):
                for j in range(i + 1, len(present_splits)):
                    s_a, s_b = present_splits[i], present_splits[j]
                    row_a = next(o for o in occs if o[0] == s_a)
                    row_b = next(o for o in occs if o[0] == s_b)
                    ev = {
                        "split_a": s_a,
                        "row_a": row_a[1],
                        "split_b": s_b,
                        "row_b": row_b[1],
                        "row_sha256": digest[:12],
                    }
                    if id_col and id_col in row_a[2]:
                        ev["id_a"] = redact_value(row_a[2].get(id_col, ""), kind="id", redact=redact)
                        ev["id_b"] = redact_value(row_b[2].get(id_col, ""), kind="id", redact=redact)
                    pair_examples[(s_a, s_b)].append(ev)

        if total_dup_groups > 0:
            evidence = []
            for (s_a, s_b), ex_list in sorted(pair_examples.items()):
                edges.append(
                    {
                        "source": s_a,
                        "target": s_b,
                        "kind": "exact_duplicate",
                        "count": len(ex_list),
                        "status": STATUS_FAIL,
                    }
                )
                evidence.extend(ex_list[:5])
            findings.append(
                Finding(
                    rule_id="LEAK-EXACT-001",
                    category="EXACT_DUPLICATE",
                    status=STATUS_FAIL,
                    severity="critical",
                    title=f"Exact normalized row duplicates across splits ({total_dup_groups} unique row hash(es))",
                    message=(
                        f"Found {total_dup_groups} normalized row signature(s) shared across "
                        f"evaluation splits. Memorizing identical test rows inflates validation metrics."
                    ),
                    splits=split_names,
                    evidence=evidence[:10],
                    remediation="Deduplicate rows on normalized feature+record signatures before splitting.",
                    quip="Copy-pasting rows from train into test is not 'generalization', it is a mirror.",
                    fingerprint=f"exact-dup:{total_dup_groups}",
                )
            )
            checks.append(
                CheckRecord(
                    check_id="exact_duplicate",
                    name="Exact Row Duplicates",
                    status=STATUS_FAIL,
                    summary=f"{total_dup_groups} normalized row hash(es) appear in multiple splits.",
                    details={"duplicate_groups": total_dup_groups},
                )
            )
        else:
            checks.append(
                CheckRecord(
                    check_id="exact_duplicate",
                    name="Exact Row Duplicates",
                    status=STATUS_PASS,
                    summary="No detected overlap under configured checks (normalized SHA-256 row check).",
                    details={"columns_hashed": len(row_cols)},
                )
            )

    # 2. Feature-identical label-contradiction rows
    if not label_col:
        checks.append(
            CheckRecord(
                check_id="label_contradiction",
                name="Feature-Identical Label Contradictions",
                status=STATUS_NOT_RUN,
                summary="Skipped: pass --label-col to test for identical feature vectors with conflicting labels.",
            )
        )
    elif any(label_col not in datasets[s].columns for s in split_names):
        missing = [s for s in split_names if label_col not in datasets[s].columns]
        checks.append(
            CheckRecord(
                check_id="label_contradiction",
                name="Feature-Identical Label Contradictions",
                status=STATUS_UNKNOWN,
                summary=f"Column '{label_col}' missing in split(s): {', '.join(missing)}.",
            )
        )
    else:
        feat_cols = [c for c in shared_cols if c not in {label_col, id_col, time_col}]
        if not feat_cols:
            checks.append(
                CheckRecord(
                    check_id="label_contradiction",
                    name="Feature-Identical Label Contradictions",
                    status=STATUS_UNKNOWN,
                    summary="No shared feature columns remain after excluding label/ID/time columns.",
                )
            )
        else:
            feat_map: dict[str, list[tuple[str, int, str, dict[str, str]]]] = defaultdict(list)
            for sname in split_names:
                for r_idx, row in enumerate(datasets[sname].rows, start=1):
                    fhash = _hash_fields(row, feat_cols)
                    lbl = row.get(label_col, "").strip()
                    feat_map[fhash].append((sname, r_idx, lbl, row))

            contradictions: list[dict[str, Any]] = []
            contradiction_edges: dict[tuple[str, str], int] = defaultdict(int)
            for fhash, occs in feat_map.items():
                splits_here = {o[0] for o in occs}
                labels_here = {_norm_cell(o[2]) for o in occs}
                if len(splits_here) >= 2 and len(labels_here) >= 2:
                    ordered = sorted(occs, key=lambda item: item[0])
                    first = ordered[0]
                    other = next(o for o in ordered[1:] if _norm_cell(o[2]) != _norm_cell(first[2]) and o[0] != first[0]) if any(
                        _norm_cell(o[2]) != _norm_cell(first[2]) and o[0] != first[0] for o in ordered[1:]
                    ) else next(o for o in ordered[1:] if _norm_cell(o[2]) != _norm_cell(first[2]))
                    pair = tuple(sorted((first[0], other[0])))
                    contradiction_edges[pair] += 1
                    contradictions.append(
                        {
                            "split_a": first[0],
                            "row_a": first[1],
                            "label_a": redact_value(first[2], kind="generic", redact=False),
                            "split_b": other[0],
                            "row_b": other[1],
                            "label_b": redact_value(other[2], kind="generic", redact=False),
                            "feature_sha256": fhash[:12],
                        }
                    )

            if contradictions:
                for (s_a, s_b), cnt in sorted(contradiction_edges.items()):
                    edges.append(
                        {
                            "source": s_a,
                            "target": s_b,
                            "kind": "label_contradiction",
                            "count": cnt,
                            "status": STATUS_FAIL,
                        }
                    )
                findings.append(
                    Finding(
                        rule_id="LEAK-LABEL-002",
                        category="LABEL_CONTRADICTION",
                        status=STATUS_FAIL,
                        severity="critical",
                        title=f"Feature-identical rows with conflicting '{label_col}' labels ({len(contradictions)})",
                        message=(
                            f"Detected {len(contradictions)} feature signature(s) appearing across splits "
                            f"with contradictory '{label_col}' targets. Even the Bayes-optimal model cannot win."
                        ),
                        splits=split_names,
                        evidence=contradictions[:10],
                        remediation="Audit label noise and deduplicate conflicting records before splitting.",
                        quip="Same patient features, opposite diagnosis across train and test. Pick a ground truth.",
                        fingerprint=f"label-contradiction:{len(contradictions)}",
                    )
                )
                checks.append(
                    CheckRecord(
                        check_id="label_contradiction",
                        name="Feature-Identical Label Contradictions",
                        status=STATUS_FAIL,
                        summary=f"{len(contradictions)} cross-split feature collision(s) carry conflicting labels.",
                    )
                )
            else:
                checks.append(
                    CheckRecord(
                        check_id="label_contradiction",
                        name="Feature-Identical Label Contradictions",
                        status=STATUS_PASS,
                        summary="No detected overlap under configured checks (identical features with conflicting labels).",
                    )
                )

    # 3. Group / Patient ID overlap across splits
    if not group_col:
        checks.append(
            CheckRecord(
                check_id="group_overlap",
                name="Group / Patient ID Overlap",
                status=STATUS_NOT_RUN,
                summary="Skipped: pass --group-col (for example patient_id) to verify entity disjointness.",
            )
        )
    elif any(group_col not in datasets[s].columns for s in split_names):
        missing = [s for s in split_names if group_col not in datasets[s].columns]
        findings.append(
            Finding(
                rule_id="LEAK-GROUP-000",
                category="GROUP_OVERLAP",
                status=STATUS_UNKNOWN,
                severity="high",
                title=f"Configured --group-col '{group_col}' missing from split(s)",
                message=f"Cannot verify entity isolation because '{group_col}' is absent in: {', '.join(missing)}.",
                splits=missing,
                remediation=f"Ensure '{group_col}' is present in all splits or pass the correct --group-col name.",
                quip="Hard to claim patient-level separation when the patient ID column vanished before test.",
                fingerprint=f"missing-group-col:{group_col}",
            )
        )
        checks.append(
            CheckRecord(
                check_id="group_overlap",
                name="Group / Patient ID Overlap",
                status=STATUS_UNKNOWN,
                summary=f"Column '{group_col}' missing in: {', '.join(missing)}.",
            )
        )
    else:
        split_groups: dict[str, dict[str, list[int]]] = {}
        for sname in split_names:
            gmap: dict[str, list[int]] = defaultdict(list)
            for r_idx, row in enumerate(datasets[sname].rows, start=1):
                gval = row.get(group_col, "").strip()
                if gval:
                    gmap[gval].append(r_idx)
            split_groups[sname] = gmap

        overlap_evidence: list[dict[str, Any]] = []
        unique_leaked_groups: set[str] = set()
        for i in range(len(split_names)):
            for j in range(i + 1, len(split_names)):
                s_a, s_b = split_names[i], split_names[j]
                shared = sorted(set(split_groups[s_a]) & set(split_groups[s_b]))
                if shared:
                    unique_leaked_groups.update(shared)
                    edges.append(
                        {
                            "source": s_a,
                            "target": s_b,
                            "kind": "group_overlap",
                            "count": len(shared),
                            "status": STATUS_FAIL,
                        }
                    )
                    for gid in shared[:6]:
                        overlap_evidence.append(
                            {
                                "split_a": s_a,
                                "rows_a": split_groups[s_a][gid][:5],
                                "split_b": s_b,
                                "rows_b": split_groups[s_b][gid][:5],
                                "group_id": redact_value(gid, kind="id", redact=redact),
                                "group_sha256": short_hash(gid),
                            }
                        )

        if unique_leaked_groups:
            findings.append(
                Finding(
                    rule_id="LEAK-GROUP-001",
                    category="GROUP_OVERLAP",
                    status=STATUS_FAIL,
                    severity="critical",
                    title=f"Group / patient leakage across splits on '{group_col}' ({len(unique_leaked_groups)} shared ID(s))",
                    message=(
                        f"Found {len(unique_leaked_groups)} unique '{group_col}' value(s) appearing in more than one split. "
                        "Your model can memorize subject-specific baselines instead of generalizing."
                    ),
                    splits=split_names,
                    evidence=overlap_evidence[:12],
                    remediation=f"Replace row-level splitting with GroupShuffleSplit or StratifiedGroupKFold grouped by '{group_col}'.",
                    quip="The same patient walked into train and test. Reviewer #2 just circled Figure 1 in red ink.",
                    fingerprint=f"group-overlap:{group_col}:{len(unique_leaked_groups)}",
                )
            )
            checks.append(
                CheckRecord(
                    check_id="group_overlap",
                    name="Group / Patient ID Overlap",
                    status=STATUS_FAIL,
                    summary=f"{len(unique_leaked_groups)} '{group_col}' entity ID(s) cross split boundaries.",
                    details={"leaked_group_count": len(unique_leaked_groups)},
                )
            )
        else:
            checks.append(
                CheckRecord(
                    check_id="group_overlap",
                    name="Group / Patient ID Overlap",
                    status=STATUS_PASS,
                    summary=f"No detected overlap under configured checks on '{group_col}'.",
                    details={"group_col": group_col},
                )
            )

    return checks, findings, edges
