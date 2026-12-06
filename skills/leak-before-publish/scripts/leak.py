#!/usr/bin/env python3
"""Leak Before Publish (`leak`) — Peer-reviewer split & pipeline leakage auditor."""

from __future__ import annotations

import argparse
import json
import platform
import shutil
import sys
from pathlib import Path
from typing import Any

# Ensure sibling `engine` package is importable whether invoked directly or via launcher
SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from engine.auditor import run_audit
from engine.models import (
    ALIAS,
    PROJECT_NAME,
    SCOPE_DISCLAIMER,
    STATUS_FAIL,
    STATUS_PASS,
    STATUS_UNKNOWN,
    STATUS_WARNING,
    VERSION,
    AuditReport,
)
from engine.reporters import (
    render_html_report,
    render_json,
    render_markdown,
    render_sarif,
    render_terminal,
)
from engine.sklearn_ast import run_pipeline_ast_audit
from engine.split_advisor import generate_split_advice
from engine.tabular_loader import (
    TabularLoadError,
    optional_pandas_available,
    optional_sklearn_available,
)


def _find_examples_dir() -> Path | None:
    candidates = [
        SCRIPT_DIR.parent.parent / "examples" / "clinical-mirage",
        SCRIPT_DIR.parent / "examples" / "clinical-mirage",
        SCRIPT_DIR.parent.parent.parent / "examples" / "clinical-mirage",
    ]
    for cand in candidates:
        if cand.is_dir():
            return cand
    return None


def _find_skill_source_dir() -> Path:
    # Works both inside raw repo (`src/leak.py` -> `../skill`) and `gh/skills/leak/scripts/leak.py` (`..`)
    raw_skill = SCRIPT_DIR.parent / "skill"
    if (raw_skill / "SKILL.md").is_file():
        return raw_skill
    return SCRIPT_DIR.parent


def _load_config(config_path: str | None) -> dict[str, Any]:
    if not config_path:
        return {}
    p = Path(config_path)
    if not p.is_file():
        raise FileNotFoundError(f"Config file not found: {p}")
    data = json.loads(p.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"Config file '{p}' must contain a JSON object.")
    return data


def _write_or_print(text: str, output_path: str | None, *, dry_run: bool = False) -> None:
    if output_path:
        if dry_run:
            print(f"[dry-run] Would write {len(text)} byte(s) to {output_path}")
            return
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(text, encoding="utf-8")
        print(f"Wrote report to {out}")
    else:
        sys.stdout.write(text)


def _format_report(report: AuditReport, fmt: str, *, verbose: bool = False, quiet: bool = False) -> str:
    f = fmt.lower()
    if f == "json":
        return render_json(report)
    if f == "markdown":
        return render_markdown(report)
    if f == "sarif":
        return render_sarif(report)
    if f == "html":
        return render_html_report(report)
    return render_terminal(report, verbose=verbose, quiet=quiet)


def _exit_code_for_report(report: AuditReport, *, fail_on_warn: bool = False) -> int:
    if report.overall_status in (STATUS_FAIL, STATUS_UNKNOWN):
        return 1
    if fail_on_warn and report.overall_status == STATUS_WARNING:
        return 1
    return 0


def _add_common_flags(p: argparse.ArgumentParser, *, is_subparser: bool = False) -> None:
    sup = argparse.SUPPRESS
    d = (lambda val: sup) if is_subparser else (lambda val: val)

    p.add_argument("--train", metavar="FILE", default=d(None), help="Path to training split (CSV/TSV/JSONL/Parquet).")
    p.add_argument("--val", metavar="FILE", default=d(None), help="Path to validation split (CSV/TSV/JSONL/Parquet).")
    p.add_argument("--test", metavar="FILE", default=d(None), help="Path to test split (CSV/TSV/JSONL/Parquet).")
    p.add_argument("--group-col", metavar="COL", default=d(None), help="Subject/patient/group ID column that must remain disjoint.")
    p.add_argument("--time-col", metavar="COL", default=d(None), help="Timestamp or date column for temporal causality checks.")
    p.add_argument("--label-col", metavar="COL", default=d(None), help="Target label column for label-contradiction & proxy warnings.")
    p.add_argument("--text-col", metavar="COL", default=d(None), help="Text column for TF-IDF + MinHash near-duplicate checks.")
    p.add_argument("--id-col", metavar="COL", default=d(None), help="Row/record identifier column excluded from row hash and checked as proxy.")
    p.add_argument("--pipeline", metavar="PATH", default=d(None), help="Python training script or directory for AST leakage scan.")
    p.add_argument("--sim-threshold", type=float, metavar="FLOAT", default=d(None), help="Cosine similarity threshold for near-duplicates (default: 0.85).")
    p.add_argument("--redact", action="store_true", default=d(None), help="Mask IDs and clinical/private text in reports (default: ON).")
    p.add_argument("--no-redact", action="store_true", default=d(None), help="Disable masking and display raw cell values in reports.")
    p.add_argument("--fail-on-warn", action="store_true", default=d(None), help="Return exit code 1 on WARNING findings in addition to FAIL.")
    p.add_argument("--config", metavar="FILE", default=d(None), help="Path to JSON configuration file.")
    p.add_argument("--output", "-o", metavar="FILE", default=d(None), help="Write output to FILE instead of stdout.")
    p.add_argument(
        "--format",
        "-f",
        choices=["terminal", "json", "markdown", "html", "sarif"],
        default=d(None),
        help="Output format (default: terminal).",
    )
    p.add_argument("--verbose", "-v", action="store_true", default=d(None), help="Show extended evidence and Reviewer #2 commentary.")
    p.add_argument("--quiet", "-q", action="store_true", default=d(None), help="Print only a one-line status summary.")
    p.add_argument("--dry-run", action="store_true", default=d(None), help="Preview planned checks or writes without writing files.")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog=ALIAS,
        description=(
            f"{PROJECT_NAME} v{VERSION} — Reviewer #2 with a SHA-256 microscope. "
            "Catch patient overlap, near-duplicates, temporal leakage, target proxies, and pre-split AST bugs before submission."
        ),
    )
    parser.add_argument("--version", action="version", version=f"{PROJECT_NAME} ({ALIAS}) {VERSION}")
    _add_common_flags(parser, is_subparser=False)

    sub_common = argparse.ArgumentParser(add_help=False)
    _add_common_flags(sub_common, is_subparser=True)

    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("audit", parents=[sub_common], help="Audit dataset splits and optional Python training pipeline for leakage.")

    p_code = sub.add_parser("code-scan", parents=[sub_common], help="Run static Python AST leakage scan on a script or directory.")
    p_code.add_argument("target", nargs="?", default=None, help="Optional script or directory path (alias for --pipeline).")

    p_split = sub.add_parser("suggest-split", parents=[sub_common], help="Emit a ready-to-run leak-safe scikit-learn split snippet (read-only).")
    p_split.add_argument(
        "--strategy",
        choices=["auto", "group", "stratified-group", "temporal"],
        default="auto",
        help="Split strategy to generate (default: auto).",
    )

    sub.add_parser("demo", parents=[sub_common], help="Run an offline audit on the bundled Clinical Mirage leaky cohort.")

    p_inst = sub.add_parser("install-host", parents=[sub_common], help="Install portable /leak skill files into a host workspace.")
    p_inst.add_argument("host", choices=["claude", "antigravity", "codex", "cursor"], help="Target host platform.")
    p_inst.add_argument("--workspace", default=".", help="Workspace directory where the host skill folder will be installed (default: .).")

    sub.add_parser("doctor", parents=[sub_common], help="Check Python runtime, optional pandas/sklearn adapters, and bundled fixtures.")

    return parser


def _resolve_redact(args: argparse.Namespace, cfg: dict[str, Any]) -> bool:
    if getattr(args, "no_redact", None):
        return False
    if getattr(args, "redact", None):
        return True
    return bool(cfg.get("redact", True))


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    try:
        cfg = _load_config(args.config)
    except (FileNotFoundError, json.JSONDecodeError, ValueError) as err:
        sys.stderr.write(f"Configuration error: {err}\n")
        return 2

    train_path = args.train or cfg.get("train")
    val_path = args.val or cfg.get("val")
    test_path = args.test or cfg.get("test")
    group_col = args.group_col or cfg.get("group_col")
    time_col = args.time_col or cfg.get("time_col")
    label_col = args.label_col or cfg.get("label_col")
    text_col = args.text_col or cfg.get("text_col")
    id_col = args.id_col or cfg.get("id_col")
    pipeline_path = getattr(args, "target", None) or args.pipeline or cfg.get("pipeline")
    sim_threshold = args.sim_threshold if args.sim_threshold is not None else float(cfg.get("sim_threshold", 0.85))
    redact = _resolve_redact(args, cfg)
    fail_on_warn = bool(args.fail_on_warn) or bool(cfg.get("fail_on_warn", False))
    fmt = args.format or cfg.get("format", "terminal")
    verbose = bool(args.verbose)
    quiet = bool(args.quiet)
    dry_run = bool(args.dry_run)

    if not (0.0 < sim_threshold <= 1.0):
        sys.stderr.write("Argument error: --sim-threshold must be in (0.0, 1.0].\n")
        return 2

    if args.command == "doctor":
        demo_dir = _find_examples_dir()
        info = {
            "tool": PROJECT_NAME,
            "alias": ALIAS,
            "version": VERSION,
            "python": platform.python_version(),
            "platform": platform.platform(),
            "stdlib_core": "ready",
            "optional_pandas": "installed" if optional_pandas_available() else "not installed (CSV/TSV/JSONL core works without it)",
            "optional_sklearn": "installed" if optional_sklearn_available() else "not installed (AST auditor & advisor work without it)",
            "demo_fixture": str(demo_dir) if demo_dir else "missing",
        }
        if fmt == "json":
            _write_or_print(json.dumps(info, indent=2) + "\n", args.output, dry_run=dry_run)
        else:
            lines = [f"{PROJECT_NAME} ({ALIAS}) doctor:"] + [f"  {k}: {v}" for k, v in info.items()]
            _write_or_print("\n".join(lines) + "\n", args.output, dry_run=dry_run)
        return 0

    if args.command == "install-host":
        host_dirs = {
            "claude": Path(args.workspace) / ".claude" / "skills" / "leak",
            "antigravity": Path(args.workspace) / ".agents" / "skills" / "leak",
            "codex": Path(args.workspace) / ".codex" / "skills" / "leak",
            "cursor": Path(args.workspace) / ".cursor" / "skills" / "leak",
        }
        dest = host_dirs[args.host]
        src_skill = _find_skill_source_dir()
        if dry_run:
            print(f"[dry-run] Would install /leak skill from '{src_skill}' into '{dest}'")
            return 0
        dest.mkdir(parents=True, exist_ok=True)
        if (src_skill / "SKILL.md").is_file():
            shutil.copy2(src_skill / "SKILL.md", dest / "SKILL.md")
        for sub_name in ("references", "assets"):
            s_dir = src_skill / sub_name
            if s_dir.is_dir():
                t_dir = dest / sub_name
                if t_dir.exists():
                    shutil.rmtree(t_dir)
                shutil.copytree(s_dir, t_dir)
        t_scripts = dest / "scripts"
        if t_scripts.exists():
            shutil.rmtree(t_scripts)
        shutil.copytree(SCRIPT_DIR, t_scripts, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
        print(f"Installed /leak skill for {args.host} into {dest}")
        return 0

    if args.command == "suggest-split":
        snippet = generate_split_advice(
            group_col=group_col,
            time_col=time_col,
            label_col=label_col,
            strategy=args.strategy,
            train_path=str(train_path) if train_path else "cohort.csv",
        )
        if fmt == "json":
            payload = json.dumps(
                {
                    "tool": PROJECT_NAME,
                    "strategy": args.strategy,
                    "read_only": True,
                    "snippet": snippet,
                },
                indent=2,
            ) + "\n"
            _write_or_print(payload, args.output, dry_run=dry_run)
        elif fmt == "markdown":
            _write_or_print(f"```python\n{snippet.rstrip()}\n```\n", args.output, dry_run=dry_run)
        else:
            _write_or_print(snippet, args.output, dry_run=dry_run)
        return 0

    if args.command == "demo":
        demo_dir = _find_examples_dir()
        if not demo_dir:
            sys.stderr.write("Demo fixture 'examples/clinical-mirage' not found.\n")
            return 2
        if dry_run and not args.output:
            print(f"[dry-run] Would audit Clinical Mirage demo fixture in '{demo_dir}' (redact={redact}, format={fmt})")
            return 0
        report = run_audit(
            train_path=demo_dir / "train.csv",
            test_path=demo_dir / "test.csv",
            group_col="patient_id",
            time_col="visit_date",
            label_col="outcome",
            text_col="clinical_note",
            id_col="record_id",
            pipeline_path=demo_dir / "leaky_pipeline.py",
            sim_threshold=sim_threshold,
            redact=redact,
        )
        rendered = _format_report(report, fmt, verbose=verbose, quiet=quiet)
        _write_or_print(rendered, args.output, dry_run=dry_run)
        return 0

    if args.command == "code-scan":
        if not pipeline_path:
            sys.stderr.write("Missing target: pass a Python file/directory or --pipeline <path>.\n")
            return 2
        if dry_run and not args.output:
            print(f"[dry-run] Would run AST pipeline audit on '{pipeline_path}' (format={fmt})")
            return 0
        ast_chk, ast_findings = run_pipeline_ast_audit(pipeline_path)
        overall = ast_chk.status
        headline = (
            f"AST FAIL — {len(ast_findings)} pipeline leakage defect(s)"
            if overall == STATUS_FAIL
            else (
                "NO DETECTED PREPROCESSING LEAKAGE UNDER AST RULES"
                if overall == STATUS_PASS
                else f"{overall} — {ast_chk.summary}"
            )
        )
        report = AuditReport(
            tool=PROJECT_NAME,
            version=VERSION,
            overall_status=overall,
            verdict_headline=headline,
            verdict_quip="Static AST scan complete. Remember: runtime dynamics still require careful review.",
            checks=[ast_chk],
            findings=ast_findings,
            split_advice=generate_split_advice(group_col=group_col, time_col=time_col, label_col=label_col),
            redacted=redact,
            scope_disclaimer=SCOPE_DISCLAIMER,
            config_used={"pipeline": str(pipeline_path)},
        )
        rendered = _format_report(report, fmt, verbose=verbose, quiet=quiet)
        _write_or_print(rendered, args.output, dry_run=dry_run)
        return _exit_code_for_report(report, fail_on_warn=fail_on_warn)

    if args.command == "audit":
        if not any([train_path, val_path, test_path, pipeline_path]):
            sys.stderr.write("Nothing to audit: supply at least --train/--test or --pipeline.\n")
            return 2
        if dry_run and not args.output:
            print(
                f"[dry-run] Would audit splits (train={train_path}, val={val_path}, test={test_path}, "
                f"pipeline={pipeline_path}, redact={redact}, format={fmt})"
            )
            return 0
        try:
            report = run_audit(
                train_path=train_path,
                val_path=val_path,
                test_path=test_path,
                group_col=group_col,
                time_col=time_col,
                label_col=label_col,
                text_col=text_col,
                id_col=id_col,
                pipeline_path=pipeline_path,
                sim_threshold=sim_threshold,
                redact=redact,
            )
        except TabularLoadError as err:
            sys.stderr.write(f"Dataset load error: {err}\n")
            return 2

        rendered = _format_report(report, fmt, verbose=verbose, quiet=quiet)
        _write_or_print(rendered, args.output, dry_run=dry_run)
        return _exit_code_for_report(report, fail_on_warn=fail_on_warn)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
