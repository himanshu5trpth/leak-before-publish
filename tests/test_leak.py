"""Comprehensive unit and CLI tests for Leak Before Publish (`leak`)."""

from __future__ import annotations

import hashlib
import html
import json
import sys
import tempfile
import unittest
from pathlib import Path

TESTS_DIR = Path(__file__).resolve().parent
REPO_ROOT = TESTS_DIR.parent

# Locate scripts directory whether running from raw working tree or gh/ release tree
_SCRIPT_CANDIDATES = [
    REPO_ROOT / "leak-before-publish" / "scripts",
    REPO_ROOT / "skills" / "leak" / "scripts",
    REPO_ROOT / "src",
]
for _cand in _SCRIPT_CANDIDATES:
    if (_cand / "leak.py").is_file():
        if str(_cand) not in sys.path:
            sys.path.insert(0, str(_cand))
        break

import leak  # noqa: E402
from engine.auditor import run_audit  # noqa: E402
from engine.models import (  # noqa: E402
    SCOPE_DISCLAIMER,
    STATUS_FAIL,
    STATUS_NOT_RUN,
    STATUS_PASS,
    STATUS_UNKNOWN,
    STATUS_WARNING,
)
from engine.tabular_loader import TabularLoadError, load_tabular  # noqa: E402


def _find_examples_root() -> Path:
    for cand in (
        REPO_ROOT / "examples" / "clinical-mirage",
        REPO_ROOT.parent / "examples" / "clinical-mirage",
    ):
        if cand.is_dir():
            return cand
    raise FileNotFoundError("Could not locate examples/clinical-mirage fixture directory.")


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


class LeakBeforePublishTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.mirage = _find_examples_root()
        cls.clean = cls.mirage / "clean_cohort"

    def test_clean_cohort_passes_with_honest_scope_disclaimer(self) -> None:
        report = run_audit(
            train_path=self.clean / "train.csv",
            test_path=self.clean / "test.csv",
            group_col="patient_id",
            time_col="visit_date",
            label_col="outcome",
            text_col="clinical_note",
            id_col="record_id",
            pipeline_path=self.clean / "clean_pipeline.py",
        )
        self.assertEqual(report.overall_status, STATUS_PASS)
        self.assertEqual(report.findings, [])
        self.assertIn("No detected overlap under configured checks", report.verdict_headline.title() if False else report.checks[0].summary)
        self.assertIn("never prove that leakage is absent", report.scope_disclaimer)

    def test_clinical_mirage_catches_all_planted_leaks(self) -> None:
        report = run_audit(
            train_path=self.mirage / "train.csv",
            test_path=self.mirage / "test.csv",
            group_col="patient_id",
            time_col="visit_date",
            label_col="outcome",
            text_col="clinical_note",
            id_col="record_id",
            pipeline_path=self.mirage / "leaky_pipeline.py",
        )
        self.assertEqual(report.overall_status, STATUS_FAIL)
        rule_ids = {f.rule_id for f in report.findings}
        for expected in (
            "LEAK-EXACT-001",
            "LEAK-LABEL-002",
            "LEAK-GROUP-001",
            "LEAK-NEARDUP-001",
            "LEAK-TIME-001",
            "LEAK-PROXY-001",
            "LEAK-AST-001",
            "LEAK-AST-002",
            "LEAK-AST-003",
            "LEAK-AST-005",
        ):
            self.assertIn(expected, rule_ids, f"Expected rule {expected} to fire on clinical-mirage")

        proxy_findings = [f for f in report.findings if f.rule_id == "LEAK-PROXY-001"]
        self.assertTrue(all(f.status == STATUS_WARNING for f in proxy_findings))

    def test_redaction_default_on_and_no_redact_toggle(self) -> None:
        redacted_report = run_audit(
            train_path=self.mirage / "train.csv",
            test_path=self.mirage / "test.csv",
            group_col="patient_id",
            text_col="clinical_note",
            id_col="record_id",
            redact=True,
        )
        raw_json_redacted = json.dumps(redacted_report.to_dict())
        self.assertNotIn("PAT-1042", raw_json_redacted)
        self.assertNotIn("elevated troponin following brisk walking", raw_json_redacted)
        self.assertIn("[REDACTED TEXT", raw_json_redacted)

        unredacted_report = run_audit(
            train_path=self.mirage / "train.csv",
            test_path=self.mirage / "test.csv",
            group_col="patient_id",
            text_col="clinical_note",
            id_col="record_id",
            redact=False,
        )
        raw_json_open = json.dumps(unredacted_report.to_dict())
        self.assertIn("PAT-1042", raw_json_open)
        self.assertIn("elevated troponin following brisk walking", raw_json_open)

    def test_three_way_val_split_and_tsv_jsonl_support(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            td = Path(tmp)
            tr = td / "train.tsv"
            va = td / "val.jsonl"
            te = td / "test.csv"
            tr.write_text("patient_id\tvisit_date\toutcome\nP1\t2024-01-01\t0\nP2\t2024-01-02\t1\n", encoding="utf-8")
            va.write_text(
                json.dumps({"patient_id": "P3", "visit_date": "2024-02-01", "outcome": 0}) + "\n"
                + json.dumps({"patient_id": "P4", "visit_date": "2024-02-02", "outcome": 1}) + "\n",
                encoding="utf-8",
            )
            te.write_text("patient_id,visit_date,outcome\nP3,2024-01-15,0\nP5,2024-03-01,1\n", encoding="utf-8")

            report = run_audit(
                train_path=tr,
                val_path=va,
                test_path=te,
                group_col="patient_id",
                time_col="visit_date",
                label_col="outcome",
            )
            self.assertEqual(report.overall_status, STATUS_FAIL)
            rule_ids = {f.rule_id for f in report.findings}
            self.assertIn("LEAK-GROUP-001", rule_ids)
            self.assertIn("LEAK-TIME-001", rule_ids)

    def test_malformed_csv_and_missing_column_honesty(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            td = Path(tmp)
            bad = td / "bad.csv"
            bad.write_text("a,b,c\n1,2\n", encoding="utf-8")
            with self.assertRaises(TabularLoadError):
                load_tabular(bad, "train")

            rc = leak.main(["audit", "--train", str(bad), "--test", str(self.clean / "test.csv")])
            self.assertEqual(rc, 2)

            # Unparseable timestamps must yield UNKNOWN, never silent PASS
            weird_tr = td / "tr.csv"
            weird_te = td / "te.csv"
            weird_tr.write_text("patient_id,visit_date\nP1,not-a-date\nP2,also-bad\n", encoding="utf-8")
            weird_te.write_text("patient_id,visit_date\nP3,still-bad\nP4,nope\n", encoding="utf-8")
            rep = run_audit(train_path=weird_tr, test_path=weird_te, group_col="patient_id", time_col="visit_date")
            self.assertEqual(rep.overall_status, STATUS_UNKNOWN)

    def test_not_run_when_optional_columns_omitted(self) -> None:
        report = run_audit(
            train_path=self.clean / "train.csv",
            test_path=self.clean / "test.csv",
        )
        statuses = {c.check_id: c.status for c in report.checks}
        self.assertEqual(statuses["group_overlap"], STATUS_NOT_RUN)
        self.assertEqual(statuses["near_duplicate"], STATUS_NOT_RUN)
        self.assertEqual(statuses["temporal_causality"], STATUS_NOT_RUN)
        self.assertEqual(statuses["target_proxy"], STATUS_NOT_RUN)
        self.assertEqual(statuses["pipeline_ast"], STATUS_NOT_RUN)

    def test_non_mutation_of_original_csvs_and_dry_run(self) -> None:
        train_csv = self.mirage / "train.csv"
        test_csv = self.mirage / "test.csv"
        before_tr = _sha256_file(train_csv)
        before_te = _sha256_file(test_csv)

        with tempfile.TemporaryDirectory() as tmp:
            out_file = Path(tmp) / "should_not_exist.html"
            rc_dry = leak.main(["demo", "--format", "html", "--output", str(out_file), "--dry-run"])
            self.assertEqual(rc_dry, 0)
            self.assertFalse(out_file.exists())

            rc_split = leak.main(["suggest-split", "--group-col", "patient_id", "--time-col", "visit_date", "--dry-run", "--output", str(out_file)])
            self.assertEqual(rc_split, 0)
            self.assertFalse(out_file.exists())

        self.assertEqual(_sha256_file(train_csv), before_tr)
        self.assertEqual(_sha256_file(test_csv), before_te)

    def test_cli_formats_config_fail_on_warn_and_subcommands(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            td = Path(tmp)

            # doctor
            doc_json = td / "doctor.json"
            self.assertEqual(leak.main(["doctor", "--format", "json", "--output", str(doc_json)]), 0)
            self.assertEqual(json.loads(doc_json.read_text(encoding="utf-8"))["alias"], "leak")

            # HTML, SARIF, Markdown, JSON formats on demo
            for fmt in ("json", "markdown", "html", "sarif"):
                out_p = td / f"demo.{fmt}"
                rc = leak.main(["demo", "--format", fmt, "--output", str(out_p)])
                self.assertEqual(rc, 0)
                content = out_p.read_text(encoding="utf-8")
                if fmt == "html":
                    self.assertIn("Split Contamination Map", content)
                    self.assertIn(html.escape(SCOPE_DISCLAIMER), content)
                elif fmt == "sarif":
                    sarif = json.loads(content)
                    self.assertEqual(sarif["version"], "2.1.0")
                    self.assertGreater(len(sarif["runs"][0]["results"]), 0)

            # code-scan
            self.assertEqual(leak.main(["code-scan", str(self.mirage / "leaky_pipeline.py"), "--quiet"]), 1)
            self.assertEqual(leak.main(["code-scan", str(self.clean / "clean_pipeline.py"), "--quiet"]), 0)

            # --config + --fail-on-warn
            warn_tr = td / "warn_tr.csv"
            warn_te = td / "warn_te.csv"
            warn_tr.write_text(
                "patient_id,proxy,outcome\n"
                + "\n".join(f"P{i},{i*10},{1 if i >= 5 else 0}" for i in range(10))
                + "\n",
                encoding="utf-8",
            )
            warn_te.write_text("patient_id,proxy,outcome\nP99,10,0\nP100,90,1\n", encoding="utf-8")

            cfg_path = td / "leak.json"
            cfg_path.write_text(
                json.dumps(
                    {
                        "train": str(warn_tr),
                        "test": str(warn_te),
                        "group_col": "patient_id",
                        "label_col": "outcome",
                    }
                ),
                encoding="utf-8",
            )
            self.assertEqual(leak.main(["audit", "--config", str(cfg_path), "--quiet"]), 0)
            self.assertEqual(leak.main(["audit", "--config", str(cfg_path), "--fail-on-warn", "--quiet"]), 1)

            # install-host (claude, antigravity, codex)
            ws = td / "workspace"
            ws.mkdir()
            self.assertEqual(leak.main(["install-host", "antigravity", "--workspace", str(ws)]), 0)
            self.assertTrue((ws / ".agents" / "skills" / "leak" / "SKILL.md").is_file())
            self.assertTrue((ws / ".agents" / "skills" / "leak" / "scripts" / "leak.py").is_file())


if __name__ == "__main__":
    unittest.main()
