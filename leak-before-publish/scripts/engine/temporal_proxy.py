"""Temporal causality violation check and honest single-column target-proxy detector."""

from __future__ import annotations

import math
import re
from collections import Counter, defaultdict
from datetime import datetime
from typing import Any

from .models import (
    STATUS_FAIL,
    STATUS_NOT_RUN,
    STATUS_PASS,
    STATUS_UNKNOWN,
    STATUS_WARNING,
    CheckRecord,
    Finding,
)
from .tabular_loader import TabularDataset, redact_value

_DATE_FORMATS = (
    "%Y-%m-%d",
    "%Y/%m/%d",
    "%Y-%m-%d %H:%M:%S",
    "%Y-%m-%dT%H:%M:%S",
    "%Y-%m-%d %H:%M",
    "%m/%d/%Y",
    "%d-%m-%Y",
)
_DIGIT_EXTRACT_RE = re.compile(r"(\d+(?:\.\d+)?)")


def _parse_time(raw: str) -> float | None:
    s = raw.strip()
    if not s:
        return None
    try:
        return float(s)
    except ValueError:
        pass
    cleaned = s[:-1] + "+00:00" if s.endswith("Z") else s
    try:
        return datetime.fromisoformat(cleaned).timestamp()
    except ValueError:
        pass
    for fmt in _DATE_FORMATS:
        try:
            return datetime.strptime(s, fmt).timestamp()
        except ValueError:
            continue
    return None


def _fmt_ts(raw_val: str, ts: float) -> str:
    return raw_val.strip() or str(ts)


def check_temporal_causality(
    datasets: dict[str, TabularDataset],
    *,
    time_col: str | None = None,
    group_col: str | None = None,
    redact: bool = True,
) -> tuple[CheckRecord, list[Finding], list[dict[str, Any]]]:
    """Check whether train timestamps bleed past validation/test timestamps."""
    split_names = [s for s in ("train", "val", "test") if s in datasets]
    if len(split_names) < 2:
        return (
            CheckRecord(
                check_id="temporal_causality",
                name="Temporal Causality Ordering",
                status=STATUS_NOT_RUN,
                summary="Requires at least two splits to check temporal causality.",
            ),
            [],
            [],
        )
    if not time_col:
        return (
            CheckRecord(
                check_id="temporal_causality",
                name="Temporal Causality Ordering",
                status=STATUS_NOT_RUN,
                summary="Skipped: pass --time-col to check future-to-past split violations.",
            ),
            [],
            [],
        )

    missing = [s for s in split_names if time_col not in datasets[s].columns]
    if missing:
        finding = Finding(
            rule_id="LEAK-TIME-000",
            category="TEMPORAL_LEAK",
            status=STATUS_UNKNOWN,
            severity="high",
            title=f"Configured --time-col '{time_col}' missing from split(s)",
            message=f"Cannot audit temporal causality because '{time_col}' is absent in: {', '.join(missing)}.",
            splits=missing,
            remediation=f"Verify '{time_col}' exists in all splits.",
            quip="Time-travel audit aborted: the timestamp column missed the flight.",
            fingerprint=f"missing-time-col:{time_col}",
        )
        return (
            CheckRecord(
                check_id="temporal_causality",
                name="Temporal Causality Ordering",
                status=STATUS_UNKNOWN,
                summary=f"Column '{time_col}' missing in: {', '.join(missing)}.",
            ),
            [finding],
            [],
        )

    parsed_by_split: dict[str, list[tuple[int, float, str, str]]] = {}
    unparsed_total = 0
    row_total = 0
    for sname in split_names:
        items: list[tuple[int, float, str, str]] = []
        for r_idx, row in enumerate(datasets[sname].rows, start=1):
            row_total += 1
            raw_t = row.get(time_col, "")
            ts = _parse_time(raw_t)
            if ts is None:
                unparsed_total += 1
                continue
            grp = row.get(group_col, "").strip() if group_col and group_col in row else ""
            items.append((r_idx, ts, raw_t.strip(), grp))
        parsed_by_split[sname] = items

    if any(not parsed_by_split[s] for s in split_names) or (row_total > 0 and unparsed_total / row_total > 0.25):
        finding = Finding(
            rule_id="LEAK-TIME-002",
            category="TEMPORAL_LEAK",
            status=STATUS_UNKNOWN,
            severity="medium",
            title=f"Unparseable timestamps in '{time_col}' ({unparsed_total}/{row_total} rows)",
            message=(
                f"Could not parse enough values in '{time_col}' as ISO dates or numbers to certify temporal causality."
            ),
            splits=split_names,
            remediation=f"Format '{time_col}' as ISO-8601 dates (YYYY-MM-DD) or numeric timestamps.",
            quip="If your date format confuses Python, imagine what it did to your split script.",
            fingerprint=f"unparseable-time:{time_col}",
        )
        return (
            CheckRecord(
                check_id="temporal_causality",
                name="Temporal Causality Ordering",
                status=STATUS_UNKNOWN,
                summary=f"Too many unparseable values in '{time_col}' ({unparsed_total}/{row_total}).",
            ),
            [finding],
            [],
        )

    ordered_pairs = [("train", "val"), ("val", "test"), ("train", "test")]
    violations: list[dict[str, Any]] = []
    edges: list[dict[str, Any]] = []

    for earlier, later in ordered_pairs:
        if earlier not in parsed_by_split or later not in parsed_by_split:
            continue
        early_rows = parsed_by_split[earlier]
        late_rows = parsed_by_split[later]
        max_early = max(early_rows, key=lambda x: x[1])
        min_late = min(late_rows, key=lambda x: x[1])
        if max_early[1] > min_late[1]:
            overlap_count = sum(1 for item in early_rows if item[1] > min_late[1])
            edges.append(
                {
                    "source": earlier,
                    "target": later,
                    "kind": "temporal_leak",
                    "count": overlap_count,
                    "status": STATUS_FAIL,
                }
            )
            violations.append(
                {
                    "violation": f"{earlier}_after_{later}",
                    "max_earlier_split": earlier,
                    "max_earlier_time": _fmt_ts(max_early[2], max_early[1]),
                    "max_earlier_row": max_early[0],
                    "min_later_split": later,
                    "min_later_time": _fmt_ts(min_late[2], min_late[1]),
                    "min_later_row": min_late[0],
                    "rows_after_cutoff": overlap_count,
                }
            )

        # Per-group future leak check if group_col also exists
        if group_col:
            early_grp: dict[str, list[tuple[int, float, str]]] = defaultdict(list)
            for r_idx, ts, raw_t, grp in early_rows:
                if grp:
                    early_grp[grp].append((r_idx, ts, raw_t))
            for r_idx, ts, raw_t, grp in late_rows:
                if grp and grp in early_grp:
                    future_hits = [e for e in early_grp[grp] if e[1] > ts]
                    if future_hits:
                        latest_early = max(future_hits, key=lambda x: x[1])
                        violations.append(
                            {
                                "violation": "per_group_future_leak",
                                "group_id": redact_value(grp, kind="id", redact=redact),
                                "earlier_split": earlier,
                                "earlier_time": latest_early[2],
                                "later_split": later,
                                "later_time": raw_t,
                            }
                        )
                        if len(violations) >= 12:
                            break

    if violations:
        finding = Finding(
            rule_id="LEAK-TIME-001",
            category="TEMPORAL_LEAK",
            status=STATUS_FAIL,
            severity="critical",
            title=f"Temporal causality violation on '{time_col}' (training sees future relative to eval)",
            message=(
                f"Detected {len(violations)} temporal ordering violation(s) on '{time_col}'. "
                "Training records occur after evaluation timestamps, leaking future distribution shifts or outcomes."
            ),
            splits=split_names,
            evidence=violations[:10],
            remediation=f"Enforce a strict chronological cutoff on '{time_col}' so max(train) <= min(val) <= min(test).",
            quip="Training on 2025 visits to predict 2024 outcomes works wonderfully until time moves forward.",
            fingerprint=f"temporal-leak:{time_col}",
        )
        return (
            CheckRecord(
                check_id="temporal_causality",
                name="Temporal Causality Ordering",
                status=STATUS_FAIL,
                summary=f"Future timestamps found in earlier split on '{time_col}'.",
                details={"violation_count": len(violations)},
            ),
            [finding],
            edges,
        )

    return (
        CheckRecord(
            check_id="temporal_causality",
            name="Temporal Causality Ordering",
            status=STATUS_PASS,
            summary=f"No detected temporal causality violation under configured '{time_col}' check.",
        ),
        [],
        [],
    )


def _pearson(xs: list[float], ys: list[float]) -> float | None:
    n = len(xs)
    if n < 6:
        return None
    mx = sum(xs) / n
    my = sum(ys) / n
    num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    dx = sum((x - mx) ** 2 for x in xs)
    dy = sum((y - my) ** 2 for y in ys)
    if dx <= 1e-12 or dy <= 1e-12:
        return None
    return num / math.sqrt(dx * dy)


def _entropy(labels: list[str]) -> float:
    n = len(labels)
    if n == 0:
        return 0.0
    counts = Counter(labels)
    return -sum((c / n) * math.log2(c / n) for c in counts.values() if c > 0)


def _normalized_mutual_info(xs: list[str], ys: list[str]) -> float:
    n = len(xs)
    if n < 6:
        return 0.0
    hy = _entropy(ys)
    hx = _entropy(xs)
    if hy <= 1e-12 or hx <= 1e-12:
        return 0.0
    joint = Counter(zip(xs, ys))
    px = Counter(xs)
    py = Counter(ys)
    mi = 0.0
    for (x, y), c in joint.items():
        p_xy = c / n
        mi += p_xy * math.log2(p_xy / ((px[x] / n) * (py[y] / n)))
    return max(0.0, min(1.0, mi / min(hx, hy)))


def _discretize_column(vals: list[str], *, bins: int | None = None) -> tuple[list[str], list[float] | None]:
    nums: list[float] = []
    for v in vals:
        try:
            num = float(v)
            if math.isfinite(num):
                nums.append(num)
            else:
                nums = []
                break
        except ValueError:
            nums = []
            break

    if len(nums) == len(vals) and nums:
        lo, hi = min(nums), max(nums)
        if hi <= lo:
            return ["const"] * len(vals), nums
        eff_bins = bins if bins is not None else max(2, min(5, len(vals) // 5))
        step = (hi - lo) / eff_bins
        binned = [f"b{min(eff_bins - 1, int((x - lo) / step))}" for x in nums]
        return binned, nums

    return [v.strip().lower() or "<empty>" for v in vals], None


def check_target_proxies(
    datasets: dict[str, TabularDataset],
    *,
    label_col: str | None = None,
    id_col: str | None = None,
    text_col: str | None = None,
    time_col: str | None = None,
    group_col: str | None = None,
    redact: bool = True,
) -> tuple[CheckRecord, list[Finding]]:
    """Flag candidate single-column target proxies strictly as WARNING (never proof)."""
    train_ds = datasets.get("train") or next(iter(datasets.values()), None)
    if not train_ds or not label_col:
        return (
            CheckRecord(
                check_id="target_proxy",
                name="Candidate Target-Proxy Detector",
                status=STATUS_NOT_RUN,
                summary="Skipped: pass --label-col to scan training features and IDs for suspicious target proxies.",
            ),
            [],
        )

    if label_col not in train_ds.columns:
        return (
            CheckRecord(
                check_id="target_proxy",
                name="Candidate Target-Proxy Detector",
                status=STATUS_UNKNOWN,
                summary=f"Column '{label_col}' not found in '{train_ds.name}' split.",
            ),
            [],
        )

    rows = train_ds.rows
    if len(rows) < 8:
        return (
            CheckRecord(
                check_id="target_proxy",
                name="Candidate Target-Proxy Detector",
                status=STATUS_NOT_RUN,
                summary="Too few training rows (<8) for stable proxy correlation estimates.",
            ),
            [],
        )

    raw_y = [r.get(label_col, "").strip() for r in rows]
    cat_y = [v.lower() or "<empty>" for v in raw_y]
    # Numeric encoding for binary/numeric labels
    uniq_y = sorted(set(cat_y))
    y_nums: list[float] | None = None
    try:
        y_nums = [float(v) for v in raw_y]
    except ValueError:
        if len(uniq_y) == 2:
            mapping = {uniq_y[0]: 0.0, uniq_y[1]: 1.0}
            y_nums = [mapping[v] for v in cat_y]

    suspects: list[dict[str, Any]] = []
    skip_cols = {label_col, text_col, time_col, group_col}

    for col in train_ds.columns:
        if col in skip_cols:
            continue
        vals = [r.get(col, "").strip() for r in rows]
        is_id_candidate = col == id_col or col.lower().endswith("_id") or col.lower() == "id"

        # Extract numeric component from ID columns (for example P-001 -> 1, REC_9001 -> 9001)
        if is_id_candidate:
            extracted: list[float] = []
            for v in vals:
                m = _DIGIT_EXTRACT_RE.search(v)
                if m:
                    extracted.append(float(m.group(1)))
            if len(extracted) == len(vals) and y_nums is not None:
                r_id = _pearson(extracted, y_nums)
                if r_id is not None and abs(r_id) >= 0.80:
                    suspects.append(
                        {
                            "column": col,
                            "signal_type": "id_numeric_correlation",
                            "pearson_r": round(r_id, 4),
                            "sample_value": redact_value(vals[0], kind="id", redact=redact),
                            "note": "Candidate ID-order proxy only — inspect collection/accession numbering.",
                        }
                    )
                    continue

        disc_x, x_nums = _discretize_column(vals)
        pearson_r = _pearson(x_nums, y_nums) if (x_nums is not None and y_nums is not None) else None
        # Only compute NMI when feature cardinality is genuinely low relative to row count (avoids ID inflation)
        distinct_x = len(set(disc_x))
        max_card = max(2, min(20, int(len(rows) * 0.5)))
        nmi = _normalized_mutual_info(disc_x, cat_y) if (1 < distinct_x <= max_card and distinct_x < len(rows)) else 0.0

        reasons: list[str] = []
        if pearson_r is not None and abs(pearson_r) >= 0.90:
            reasons.append(f"|r|={abs(pearson_r):.3f}")
        if nmi >= 0.85:
            reasons.append(f"NMI={nmi:.3f}")

        if reasons:
            suspects.append(
                {
                    "column": col,
                    "signal_type": ", ".join(reasons),
                    "pearson_r": round(pearson_r, 4) if pearson_r is not None else None,
                    "nmi": round(nmi, 4),
                    "note": "Candidate target proxy — requires domain verification, never proof of leakage.",
                }
            )

    # Also check raw row-order correlation against target
    if y_nums is not None:
        idx_r = _pearson([float(i) for i in range(len(rows))], y_nums)
        if idx_r is not None and abs(idx_r) >= 0.85:
            suspects.append(
                {
                    "column": "<row_order>",
                    "signal_type": f"row_index_r={idx_r:.3f}",
                    "pearson_r": round(idx_r, 4),
                    "note": "Rows appear sorted by target label in training file — verify shuffling/batching.",
                }
            )

    if suspects:
        finding = Finding(
            rule_id="LEAK-PROXY-001",
            category="TARGET_PROXY",
            status=STATUS_WARNING,
            severity="medium",
            title=f"Candidate target-proxy signal(s) detected ({len(suspects)} column(s))",
            message=(
                f"Detected {len(suspects)} column(s) strongly correlated with '{label_col}' "
                "(Pearson, mutual information, or ID/row ordering). Treat strictly as a candidate proxy "
                "warning for domain inspection, never automated proof of leakage."
            ),
            splits=[train_ds.name],
            evidence=suspects[:10],
            remediation="Inspect flagged columns with domain experts; drop post-outcome attributes, site codes, or label-encoded IDs.",
            quip="When an accession number predicts survival better than biomarkers, somebody encoded the diagnosis in the folder name.",
            fingerprint=f"proxy:{','.join(s['column'] for s in suspects)}",
        )
        return (
            CheckRecord(
                check_id="target_proxy",
                name="Candidate Target-Proxy Detector",
                status=STATUS_WARNING,
                summary=f"{len(suspects)} candidate target-proxy column(s) flagged for domain review (WARNING only).",
                details={"candidate_columns": [s["column"] for s in suspects]},
            ),
            [finding],
        )

    return (
        CheckRecord(
            check_id="target_proxy",
            name="Candidate Target-Proxy Detector",
            status=STATUS_PASS,
            summary=f"No suspicious single-column target proxies detected under configured checks for '{label_col}'.",
        ),
        [],
    )
