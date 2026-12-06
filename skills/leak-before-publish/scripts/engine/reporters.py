"""Formatters: terminal, JSON, Markdown, SARIF 2.1.0, and offline dark-mode Split Contamination Map HTML."""

from __future__ import annotations

import html
import json
from typing import Any

from .models import (
    PROJECT_NAME,
    STATUS_FAIL,
    STATUS_NOT_RUN,
    STATUS_PASS,
    STATUS_UNKNOWN,
    STATUS_WARNING,
    AuditReport,
)


def render_terminal(report: AuditReport, *, verbose: bool = False, quiet: bool = False) -> str:
    if quiet:
        return (
            f"[{report.overall_status}] {report.verdict_headline} "
            f"({len(report.findings)} finding(s), redacted={report.redacted})\n"
        )

    lines = [
        f"=== {PROJECT_NAME} v{report.version} — Peer-Review Split Audit ===",
        f"Overall Status: [{report.overall_status}] {report.verdict_headline}",
        f"Reviewer Note:  {report.verdict_quip}",
        f"Privacy Guard:  {'REDACTED (use --no-redact to unmask)' if report.redacted else 'UNREDACTED (sensitive cells visible)'}",
        "",
    ]

    if report.splits:
        lines.append("Audited Splits:")
        for sp in report.splits:
            lines.append(f"  - {sp.name:<5} | {sp.row_count:>5} row(s) | {len(sp.columns)} col(s) | {sp.path} ({sp.loader_backend})")
        lines.append("")

    lines.append("Check Matrix:")
    for chk in report.checks:
        lines.append(f"  [{chk.status:<7}] {chk.name}: {chk.summary}")
    lines.append("")

    if not report.findings:
        lines.append("No leakage findings triggered under the configured checks.")
    else:
        lines.append(f"Findings ({len(report.findings)}):")
        for idx, f in enumerate(report.findings, start=1):
            lines.append(f"\n[{idx}] [{f.status}] ({f.severity.upper()}) {f.rule_id} [{f.category}] {f.title}")
            lines.append(f"    Detail: {f.message}")
            if f.file:
                lines.append(f"    Where:  {f.file}:{f.line}")
            if f.evidence:
                preview_items = f.evidence[:3] if not verbose else f.evidence
                for ev in preview_items:
                    ev_str = ", ".join(f"{k}={v}" for k, v in ev.items())
                    lines.append(f"    Proof:  {ev_str}")
                if not verbose and len(f.evidence) > 3:
                    lines.append(f"    Proof:  ... (+{len(f.evidence) - 3} more; pass --verbose for all)")
            lines.append(f"    Fix:    {f.remediation}")
            if verbose and f.quip:
                lines.append(f"    Quip:   {f.quip}")

    lines.append("")
    lines.append(report.scope_disclaimer)
    return "\n".join(lines) + "\n"


def render_json(report: AuditReport) -> str:
    return json.dumps(report.to_dict(), indent=2) + "\n"


def render_markdown(report: AuditReport) -> str:
    lines = [
        f"# {PROJECT_NAME} Audit Report",
        "",
        f"- **Overall Status**: `{report.overall_status}` — **{report.verdict_headline}**",
        f"- **Privacy Redaction**: `{'ON' if report.redacted else 'OFF'}`",
        f"- **Reviewer Note**: *{report.verdict_quip}*",
        "",
        "## Check Matrix",
        "",
        "| Check | Status | Summary |",
        "| --- | --- | --- |",
    ]
    for chk in report.checks:
        lines.append(f"| {chk.name} | `{chk.status}` | {chk.summary} |")
    lines.append("")

    if report.findings:
        lines.append(f"## Findings ({len(report.findings)})")
        lines.append("")
        for idx, f in enumerate(report.findings, start=1):
            lines.append(f"### {idx}. [{f.status}] {f.title} (`{f.rule_id}`)")
            lines.append(f"- **Severity**: `{f.severity}` | **Category**: `{f.category}`")
            if f.file:
                lines.append(f"- **Location**: `{f.file}:{f.line}`")
            lines.append(f"- **Summary**: {f.message}")
            if f.evidence:
                lines.append("- **Sample Evidence**:")
                for ev in f.evidence[:5]:
                    lines.append(f"  - `{json.dumps(ev, ensure_ascii=False)}`")
            lines.append(f"- **Remediation**: {f.remediation}")
            lines.append("")
    else:
        lines.append("## Findings")
        lines.append("")
        lines.append("No leakage findings detected under configured checks.")
        lines.append("")

    lines.append("## Recommended Leak-Safe Split Template")
    lines.append("")
    lines.append("```python")
    lines.append(report.split_advice.rstrip())
    lines.append("```")
    lines.append("")
    lines.append(f"> {report.scope_disclaimer}")
    return "\n".join(lines) + "\n"


def render_sarif(report: AuditReport) -> str:
    level_map = {
        STATUS_FAIL: "error",
        STATUS_UNKNOWN: "warning",
        STATUS_WARNING: "warning",
        STATUS_PASS: "note",
        STATUS_NOT_RUN: "note",
    }
    rules_seen: dict[str, dict[str, Any]] = {}
    sarif_results: list[dict[str, Any]] = []

    default_uri = report.splits[0].path.replace("\\", "/") if report.splits else "dataset"
    for f in report.findings:
        if f.rule_id not in rules_seen:
            rules_seen[f.rule_id] = {
                "id": f.rule_id,
                "name": f.category,
                "shortDescription": {"text": f.title},
                "help": {"text": f.remediation},
            }
        uri = f.file.replace("\\", "/") if f.file else default_uri
        sarif_results.append(
            {
                "ruleId": f.rule_id,
                "level": level_map.get(f.status, "warning"),
                "message": {"text": f"[{f.status}] {f.message} Fix: {f.remediation}"},
                "locations": [
                    {
                        "physicalLocation": {
                            "artifactLocation": {"uri": uri},
                            "region": {"startLine": max(1, f.line)},
                        }
                    }
                ],
            }
        )

    payload = {
        "$schema": "https://json.schemastore.org/sarif-2.1.0.json",
        "version": "2.1.0",
        "runs": [
            {
                "tool": {
                    "driver": {
                        "name": PROJECT_NAME,
                        "version": report.version,
                        "informationUri": "https://github.com/himanshu5trpth/leak-before-publish",
                        "rules": list(rules_seen.values()),
                    }
                },
                "results": sarif_results,
            }
        ],
    }
    return json.dumps(payload, indent=2) + "\n"


def _build_contamination_svg(report: AuditReport) -> str:
    """Build an inline offline SVG Split Contamination Map across train/val/test."""
    split_names = [sp.name for sp in report.splits] or ["train", "test"]
    coords = {
        "train": (160, 165),
        "val": (430, 80),
        "test": (700, 165),
    }
    if "val" not in split_names:
        coords["train"] = (200, 160)
        coords["test"] = (660, 160)

    svg_parts = [
        '<svg viewBox="0 0 860 320" width="100%" height="320" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="Split Contamination Map">',
        '<rect x="0" y="0" width="860" height="320" rx="12" fill="#060c18" stroke="#1e293b"/>',
    ]

    # Draw edges between splits
    edges = report.contamination_edges
    if edges:
        grouped: dict[tuple[str, str], list[dict[str, Any]]] = {}
        for edge in edges:
            key = (edge["source"], edge["target"])
            grouped.setdefault(key, []).append(edge)

        for (src, dst), items in grouped.items():
            x1, y1 = coords.get(src, (200, 160))
            x2, y2 = coords.get(dst, (660, 160))
            for idx, item in enumerate(items):
                offset = (idx - (len(items) - 1) / 2.0) * 84.0
                mx = (x1 + x2) / 2.0
                my = (y1 + y2) / 2.0 + offset
                # Actual quadratic Bezier midpoint at t=0.5
                lx = 0.25 * x1 + 0.5 * mx + 0.25 * x2
                ly = 0.25 * y1 + 0.5 * my + 0.25 * y2
                col = "#ef4444" if item["status"] == STATUS_FAIL else "#f59e0b"
                svg_parts.append(
                    f'<path d="M {x1} {y1} Q {mx} {my} {x2} {y2}" fill="none" stroke="{col}" stroke-width="2.5" stroke-dasharray="6 4"/>'
                )
                label = html.escape(f"{item['kind'].replace('_', ' ')}: {item['count']}")
                svg_parts.append(
                    f'<rect x="{lx - 86:.1f}" y="{ly - 11:.1f}" width="172" height="22" rx="5" fill="#111827" stroke="{col}"/>'
                )
                svg_parts.append(
                    f'<text x="{lx:.1f}" y="{ly + 4:.1f}" fill="#f8fafc" font-size="11" font-family="ui-monospace, monospace" text-anchor="middle">{label}</text>'
                )
    elif len(split_names) >= 2:
        x1, y1 = coords.get(split_names[0], (200, 140))
        x2, y2 = coords.get(split_names[-1], (660, 140))
        svg_parts.append(
            f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="#10b981" stroke-width="2.5" stroke-dasharray="5 5"/>'
        )
        mx, my = (x1 + x2) / 2.0, (y1 + y2) / 2.0 - 20.0
        svg_parts.append(
            f'<rect x="{mx - 125:.1f}" y="{my - 12:.1f}" width="250" height="22" rx="6" fill="#064e3b" stroke="#10b981"/>'
        )
        svg_parts.append(
            f'<text x="{mx:.1f}" y="{my + 3:.1f}" fill="#d1fae5" font-size="11" font-family="ui-monospace, monospace" text-anchor="middle">No detected cross-split overlap</text>'
        )

    # Draw split nodes
    split_map = {sp.name: sp for sp in report.splits}
    for name in split_names:
        cx, cy = coords.get(name, (430, 110))
        sp = split_map.get(name)
        rows_lbl = f"{sp.row_count} rows" if sp else "not loaded"
        has_edge = any(e["source"] == name or e["target"] == name for e in edges)
        stroke = "#ef4444" if has_edge else "#38bdf8"
        fill = "#1f1220" if has_edge else "#0f172a"
        svg_parts.append(
            f'<rect x="{cx - 72}" y="{cy - 36}" width="144" height="72" rx="10" fill="{fill}" stroke="{stroke}" stroke-width="2.5"/>'
        )
        svg_parts.append(
            f'<text x="{cx}" y="{cy - 6}" fill="#f8fafc" font-size="15" font-weight="700" font-family="system-ui, sans-serif" text-anchor="middle">{html.escape(name.upper())}</text>'
        )
        svg_parts.append(
            f'<text x="{cx}" y="{cy + 16}" fill="#94a3b8" font-size="12" font-family="ui-monospace, monospace" text-anchor="middle">{html.escape(rows_lbl)}</text>'
        )

    svg_parts.append("</svg>")
    return "\n".join(svg_parts)


def render_html_report(report: AuditReport) -> str:
    """Single-file offline dark-mode Split Contamination Map HTML report."""
    status_color = {
        STATUS_FAIL: "#ef4444",
        STATUS_UNKNOWN: "#a855f7",
        STATUS_WARNING: "#f59e0b",
        STATUS_PASS: "#10b981",
        STATUS_NOT_RUN: "#64748b",
    }.get(report.overall_status, "#38bdf8")

    esc_headline = html.escape(report.verdict_headline)
    esc_quip = html.escape(report.verdict_quip)
    esc_disclaimer = html.escape(report.scope_disclaimer)
    esc_advice = html.escape(report.split_advice)
    svg_map = _build_contamination_svg(report)

    check_cards = []
    for chk in report.checks:
        c_col = {
            STATUS_FAIL: "#ef4444",
            STATUS_UNKNOWN: "#a855f7",
            STATUS_WARNING: "#f59e0b",
            STATUS_PASS: "#10b981",
            STATUS_NOT_RUN: "#64748b",
        }.get(chk.status, "#38bdf8")
        check_cards.append(
            f'<div class="card" style="border-top: 3px solid {c_col};">'
            f'<div class="chk-head"><span class="badge" style="color:{c_col};border:1px solid {c_col};">{html.escape(chk.status)}</span></div>'
            f'<h3>{html.escape(chk.name)}</h3>'
            f'<p>{html.escape(chk.summary)}</p>'
            f"</div>"
        )

    finding_blocks = []
    ast_blocks = []
    evidence_rows = []

    for f in report.findings:
        badge_col = "#ef4444" if f.status == STATUS_FAIL else ("#f59e0b" if f.status == STATUS_WARNING else "#a855f7")
        ev_html = ""
        if f.evidence:
            for ev in f.evidence[:6]:
                kv = " | ".join(f"<span><b>{html.escape(str(k))}</b>: {html.escape(str(v))}</span>" for k, v in ev.items())
                evidence_rows.append(
                    f"<tr><td><code>{html.escape(f.rule_id)}</code></td><td>{html.escape(f.category)}</td><td>{kv}</td></tr>"
                )
        loc_line = f"<div class='loc'>Location: <code>{html.escape(f.file)}:{f.line}</code></div>" if f.file else ""
        block = (
            f'<div class="finding" style="border-left-color:{badge_col};">'
            f'<div class="f-head">'
            f'<span class="badge" style="color:{badge_col};border:1px solid {badge_col};">{html.escape(f.status)}</span>'
            f'<span class="badge">{html.escape(f.severity.upper())}</span>'
            f'<span class="badge">{html.escape(f.rule_id)}</span>'
            f'<strong>{html.escape(f.title)}</strong>'
            f'</div>'
            f'{loc_line}'
            f'<p>{html.escape(f.message)}</p>'
            f'<p class="fix">Fix: {html.escape(f.remediation)}</p>'
            f'<p class="quip">{html.escape(f.quip)}</p>'
            f'</div>'
        )
        if f.category == "PIPELINE_AST":
            ast_blocks.append(block)
        else:
            finding_blocks.append(block)

    findings_section = (
        "\n".join(finding_blocks)
        if finding_blocks
        else '<p class="muted">No data/split findings triggered under the configured checks.</p>'
    )
    ast_section = (
        "\n".join(ast_blocks)
        if ast_blocks
        else '<p class="muted">No pipeline AST findings (either clean under AST rules or --pipeline not supplied).</p>'
    )
    evidence_table = (
        "<table class='ev-table'><thead><tr><th>Rule</th><th>Category</th><th>Redacted Evidence</th></tr></thead><tbody>"
        + "\n".join(evidence_rows)
        + "</tbody></table>"
        if evidence_rows
        else '<p class="muted">No cross-split evidence pairs recorded.</p>'
    )
    privacy_badge = "REDACTED MODE ON" if report.redacted else "UNREDACTED MODE (--no-redact)"

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{PROJECT_NAME} — Split Contamination Map</title>
<style>
  :root {{
    --bg: #070d19; --panel: #0f172a; --border: #1e293b;
    --text: #f1f5f9; --muted: #94a3b8; --accent: #38bdf8;
  }}
  * {{ box-sizing: border-box; }}
  body {{ margin: 0; font-family: system-ui, -apple-system, Segoe UI, Roboto, sans-serif; background: var(--bg); color: var(--text); line-height: 1.5; }}
  header {{ padding: 24px 32px; border-bottom: 1px solid var(--border); display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 16px; background: #091122; }}
  .brand h1 {{ margin: 0; font-size: 1.45rem; }}
  .brand p {{ margin: 4px 0 0; color: var(--muted); font-size: 0.9rem; }}
  .verdict {{ background: var(--panel); border: 1px solid {status_color}; padding: 12px 18px; border-radius: 10px; max-width: 540px; }}
  .verdict .st {{ font-size: 1.1rem; font-weight: 800; color: {status_color}; }}
  main {{ max-width: 1180px; margin: 0 auto; padding: 24px 32px 64px; }}
  h2 {{ font-size: 1.1rem; margin: 28px 0 12px; color: #e2e8f0; border-bottom: 1px solid var(--border); padding-bottom: 6px; }}
  .grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(220px, 1fr)); gap: 14px; }}
  .card {{ background: var(--panel); border: 1px solid var(--border); border-radius: 10px; padding: 14px; }}
  .card h3 {{ margin: 8px 0 6px; font-size: 0.95rem; }}
  .card p {{ margin: 0; color: var(--muted); font-size: 0.85rem; }}
  .badge {{ display: inline-block; padding: 2px 8px; border-radius: 5px; font-size: 0.72rem; font-weight: 700; background: #1e293b; margin-right: 6px; font-family: ui-monospace, monospace; }}
  .finding {{ background: var(--panel); border: 1px solid var(--border); border-left: 4px solid #ef4444; border-radius: 8px; padding: 14px 16px; margin-bottom: 12px; }}
  .f-head {{ display: flex; flex-wrap: wrap; align-items: center; gap: 4px; margin-bottom: 6px; }}
  .loc {{ font-size: 0.84rem; color: var(--accent); margin-bottom: 6px; }}
  .fix {{ color: #6ee7b7; font-size: 0.9rem; margin: 6px 0; }}
  .quip {{ color: var(--muted); font-style: italic; font-size: 0.84rem; margin: 4px 0 0; }}
  .ev-table {{ width: 100%; border-collapse: collapse; background: var(--panel); border: 1px solid var(--border); border-radius: 8px; overflow: hidden; font-size: 0.84rem; }}
  .ev-table th, .ev-table td {{ padding: 10px 12px; border-bottom: 1px solid var(--border); text-align: left; vertical-align: top; }}
  .ev-table th {{ background: #111c33; color: var(--muted); font-size: 0.75rem; text-transform: uppercase; }}
  .ev-table span {{ display: inline-block; margin-right: 10px; }}
  pre {{ background: #040812; border: 1px solid var(--border); border-radius: 8px; padding: 14px; overflow-x: auto; font-size: 0.82rem; color: #e2e8f0; }}
  .disclaimer {{ margin-top: 28px; background: #172033; border: 1px solid #334155; border-radius: 10px; padding: 14px 18px; font-size: 0.86rem; color: #cbd5e1; }}
  .muted {{ color: var(--muted); font-size: 0.9rem; }}
</style>
</head>
<body>
<header>
  <div class="brand">
    <h1>{PROJECT_NAME} — Split Contamination Map</h1>
    <p>Version {html.escape(report.version)} | <span class="badge">{privacy_badge}</span></p>
  </div>
  <div class="verdict">
    <div class="st">[{html.escape(report.overall_status)}] {esc_headline}</div>
    <div style="color:var(--muted);font-size:0.86rem;margin-top:4px;">{esc_quip}</div>
  </div>
</header>
<main>
  <h2>Split Contamination Map</h2>
  {svg_map}

  <h2>Honest Check Matrix</h2>
  <div class="grid">
    {"".join(check_cards)}
  </div>

  <h2>Data &amp; Split Leakage Findings</h2>
  {findings_section}

  <h2>Pipeline AST Findings</h2>
  {ast_section}

  <h2>Evidence Pairs ({privacy_badge})</h2>
  {evidence_table}

  <h2>Leak-Safe Split Advisor Snippet</h2>
  <pre><code>{esc_advice}</code></pre>

  <div class="disclaimer">
    <strong>Scientific Scope &amp; Uncertainty Disclaimer:</strong> {esc_disclaimer}
  </div>
</main>
</body>
</html>
"""
