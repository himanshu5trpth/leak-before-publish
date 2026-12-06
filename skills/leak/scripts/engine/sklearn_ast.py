"""Python AST auditor for scikit-learn and preprocessing leakage anti-patterns."""

from __future__ import annotations

import ast
from pathlib import Path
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

_SCALER_IMPUTER_VEC = {
    "StandardScaler",
    "MinMaxScaler",
    "RobustScaler",
    "MaxAbsScaler",
    "QuantileTransformer",
    "PowerTransformer",
    "Normalizer",
    "SimpleImputer",
    "KNNImputer",
    "IterativeImputer",
    "TfidfVectorizer",
    "CountVectorizer",
    "HashingVectorizer",
    "OneHotEncoder",
    "OrdinalEncoder",
    "LabelEncoder",
    "TargetEncoder",
    "KBinsDiscretizer",
    "PolynomialFeatures",
}

_SELECTOR_REDUCER_RESAMPLER = {
    "SelectKBest",
    "SelectPercentile",
    "SelectFromModel",
    "RFE",
    "RFECV",
    "VarianceThreshold",
    "PCA",
    "TruncatedSVD",
    "SMOTE",
    "RandomOverSampler",
    "ADASYN",
}

_ALL_LEAK_ESTIMATORS = _SCALER_IMPUTER_VEC | _SELECTOR_REDUCER_RESAMPLER

_ESTIMATOR_NAME_HINTS = (
    "scaler",
    "imputer",
    "vectorizer",
    "encoder",
    "pca",
    "selector",
    "kbest",
    "smote",
    "tfidf",
)

_SPLITTER_CALLS = {
    "train_test_split",
    "KFold",
    "StratifiedKFold",
    "GroupKFold",
    "StratifiedGroupKFold",
    "GroupShuffleSplit",
    "ShuffleSplit",
    "TimeSeriesSplit",
}

_TEST_ARG_HINTS = ("test", "val", "valid", "holdout", "eval")
_FULL_DATA_HINTS = {"x", "df", "data", "dataset", "features", "x_all", "full_df", "raw_df", "corpus"}


def _call_name(node: ast.Call) -> str:
    if isinstance(node.func, ast.Name):
        return node.func.id
    if isinstance(node.func, ast.Attribute):
        return node.func.attr
    return ""


def _expr_names(node: ast.AST) -> set[str]:
    return {n.id for n in ast.walk(node) if isinstance(n, ast.Name)}


def _is_test_like(expr: ast.AST) -> bool:
    for name in _expr_names(expr):
        low = name.lower()
        if any(tok == low or low.startswith(tok + "_") or low.endswith("_" + tok) for tok in _TEST_ARG_HINTS):
            return True
    return False


def _is_full_data_like(expr: ast.AST) -> bool:
    for name in _expr_names(expr):
        low = name.lower()
        if low in _FULL_DATA_HINTS:
            return True
    return False


def _source_line(lines: list[str], lineno: int) -> str:
    if 1 <= lineno <= len(lines):
        return lines[lineno - 1].strip()
    return ""


def _collect_py_files(target: Path) -> list[Path]:
    if target.is_file():
        return [target] if target.suffix == ".py" else []
    if not target.is_dir():
        return []
    skip_dirs = {"__pycache__", ".git", ".venv", "venv", "node_modules", "dist", "build"}
    out: list[Path] = []
    for p in sorted(target.rglob("*.py")):
        if any(part in skip_dirs for part in p.parts):
            continue
        out.append(p)
    return out


def scan_python_file(path: Path) -> tuple[list[Finding], bool]:
    """Scan one Python file via AST for preprocessing and split leakage patterns."""
    try:
        src = path.read_text(encoding="utf-8-sig")
    except (OSError, UnicodeDecodeError) as err:
        return (
            [
                Finding(
                    rule_id="LEAK-AST-000",
                    category="PIPELINE_AST",
                    status=STATUS_UNKNOWN,
                    severity="medium",
                    title=f"Unable to read Python pipeline '{path.name}'",
                    message=str(err),
                    file=str(path),
                    line=1,
                    remediation="Ensure the pipeline file exists and is valid UTF-8.",
                    fingerprint=f"ast-read-err:{path}",
                )
            ],
            False,
        )

    try:
        tree = ast.parse(src, filename=str(path))
    except SyntaxError as err:
        return (
            [
                Finding(
                    rule_id="LEAK-AST-000",
                    category="PIPELINE_AST",
                    status=STATUS_UNKNOWN,
                    severity="medium",
                    title=f"SyntaxError prevents AST leakage audit in '{path.name}'",
                    message=f"{err.msg} at line {err.lineno}",
                    file=str(path),
                    line=err.lineno or 1,
                    remediation="Fix Python syntax errors before running static pipeline audit.",
                    quip="Your training script does not even parse, which is technically one way to avoid overfitting.",
                    fingerprint=f"ast-syntax-err:{path}:{err.lineno}",
                )
            ],
            False,
        )

    lines = src.splitlines()
    findings: list[Finding] = []
    seen_fp: set[str] = set()

    # Map variable names assigned to known leak estimators (e.g., scaler = StandardScaler())
    estimator_vars: dict[str, str] = {}
    split_lines: list[int] = []
    split_calls_meta: list[tuple[int, str, ast.Call]] = []
    has_pipeline_wrap = False

    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            cname = _call_name(node)
            if cname in ("Pipeline", "make_pipeline", "ColumnTransformer"):
                has_pipeline_wrap = True
            if cname in _SPLITTER_CALLS:
                split_lines.append(node.lineno)
                split_calls_meta.append((node.lineno, cname, node))
        elif isinstance(node, ast.Assign) and isinstance(node.value, ast.Call):
            cname = _call_name(node.value)
            if cname in _ALL_LEAK_ESTIMATORS:
                for tgt in node.targets:
                    if isinstance(tgt, ast.Name):
                        estimator_vars[tgt.id] = cname
            elif cname in _SPLITTER_CALLS:
                # e.g., gss = GroupShuffleSplit(...)
                pass

    first_split_line = min(split_lines) if split_lines else None
    all_identifiers = {n.id.lower() for n in ast.walk(tree) if isinstance(n, ast.Name)}
    script_mentions_groups = any(
        tok in ident for ident in all_identifiers for tok in ("patient", "subject", "group_id", "donor", "hospital")
    )

    def _add(f: Finding) -> None:
        if f.fingerprint not in seen_fp:
            seen_fp.add(f.fingerprint)
            findings.append(f)

    # Walk calls for fit / fit_transform / split / global preprocessing
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        if not isinstance(node.func, ast.Attribute):
            continue
        method = node.func.attr
        lineno = node.lineno
        snippet = _source_line(lines, lineno)

        # Identify receiver estimator name (either variable or inline Class().fit_transform(...))
        est_kind = ""
        est_var_name = ""
        recv = node.func.value
        if isinstance(recv, ast.Name):
            est_var_name = recv.id
            est_kind = estimator_vars.get(recv.id, "")
            if not est_kind and any(h in recv.id.lower() for h in _ESTIMATOR_NAME_HINTS):
                est_kind = recv.id
        elif isinstance(recv, ast.Call):
            cname = _call_name(recv)
            if cname in _ALL_LEAK_ESTIMATORS:
                est_kind = cname

        # Check .fit() / .fit_transform()
        if method in ("fit", "fit_transform") and est_kind:
            arg0 = node.args[0] if node.args else None
            # 1. Test/val data passed to fit / fit_transform
            if arg0 is not None and _is_test_like(arg0):
                _add(
                    Finding(
                        rule_id="LEAK-AST-002",
                        category="PIPELINE_AST",
                        status=STATUS_FAIL,
                        severity="critical",
                        title=f"Evaluation split passed to `{est_kind}.{method}()`",
                        message=(
                            f"Line {lineno} in '{path.name}' fits `{est_kind}` directly on test/validation data "
                            f"(`{snippet}`). Only `.transform()` may run on evaluation splits."
                        ),
                        file=str(path),
                        line=lineno,
                        evidence=[{"file": str(path), "line": lineno, "code": snippet}],
                        remediation="Fit exclusively on X_train (or inside a scikit-learn Pipeline) and call `.transform(X_test)`.",
                        quip="Fitting your scaler on X_test lets the test set whisper its mean and variance into training.",
                        fingerprint=f"ast-test-fit:{path}:{lineno}:{est_kind}",
                    )
                )
                continue

            # 2. Pre-split fit/fit_transform on combined X / df before train_test_split
            pre_split_position = first_split_line is not None and lineno < first_split_line
            full_data_arg = arg0 is not None and _is_full_data_like(arg0)
            if pre_split_position or (full_data_arg and not has_pipeline_wrap and not (arg0 is not None and "train" in " ".join(_expr_names(arg0)).lower())):
                is_selector = est_kind in _SELECTOR_REDUCER_RESAMPLER
                rule_id = "LEAK-AST-003" if is_selector else "LEAK-AST-001"
                kind_desc = "feature selector / dimensionality reducer / resampler" if is_selector else "preprocessing transformer"
                _add(
                    Finding(
                        rule_id=rule_id,
                        category="PIPELINE_AST",
                        status=STATUS_FAIL,
                        severity="critical",
                        title=f"Pre-split `{est_kind}.{method}()` leakage before train/test split",
                        message=(
                            f"Line {lineno} in '{path.name}' calls `{est_kind}.{method}()` on unsplit data "
                            f"(`{snippet}`) {'before line ' + str(first_split_line) if pre_split_position else 'without split isolation'}. "
                            f"Fitting a {kind_desc} on the full cohort leaks test statistics or synthetic minority neighbors."
                        ),
                        file=str(path),
                        line=lineno,
                        evidence=[{"file": str(path), "line": lineno, "code": snippet}],
                        remediation=f"Move `{est_kind}` inside `sklearn.pipeline.Pipeline` or fit strictly on `X_train` after splitting.",
                        quip=f"Calling `{est_kind}.{method}(X)` before splitting means your test set helped compute your training features.",
                        fingerprint=f"ast-presplit:{path}:{lineno}:{est_kind}",
                    )
                )

        # Check pre-split pandas global fillna / get_dummies
        if method in ("fillna",) and first_split_line is not None and lineno < first_split_line:
            if node.args and any(w in ast.dump(node.args[0]).lower() for w in ("mean", "median", "mode")):
                _add(
                    Finding(
                        rule_id="LEAK-AST-004",
                        category="PIPELINE_AST",
                        status=STATUS_WARNING,
                        severity="medium",
                        title="Pre-split global statistic imputation (`fillna`)",
                        message=f"Line {lineno} in '{path.name}' imputes missing values using global statistics before splitting (`{snippet}`).",
                        file=str(path),
                        line=lineno,
                        evidence=[{"file": str(path), "line": lineno, "code": snippet}],
                        remediation="Use `SimpleImputer` inside a `Pipeline` fitted on `X_train` only.",
                        quip="Imputing train rows with test medians is subtle leakage wearing a lab coat.",
                        fingerprint=f"ast-fillna:{path}:{lineno}",
                    )
                )

    # Check non-grouped splitter when patient/group identifiers are referenced
    for lineno, cname, call_node in split_calls_meta:
        kw_names = {kw.arg for kw in call_node.keywords if kw.arg}
        if cname in ("train_test_split", "KFold", "StratifiedKFold") and script_mentions_groups and "groups" not in kw_names:
            snippet = _source_line(lines, lineno)
            _add(
                Finding(
                    rule_id="LEAK-AST-005",
                    category="PIPELINE_AST",
                    status=STATUS_WARNING,
                    severity="high",
                    title=f"Row-level `{cname}()` used in script referencing subject/group identifiers",
                    message=(
                        f"Line {lineno} in '{path.name}' uses `{cname}` (`{snippet}`), while the script references "
                        "group/patient identifiers. Row-level splitting can place the same subject in train and test."
                    ),
                    file=str(path),
                    line=lineno,
                    evidence=[{"file": str(path), "line": lineno, "code": snippet}],
                    remediation="Switch to `GroupShuffleSplit` or `StratifiedGroupKFold` with `groups=df[group_col]`.",
                    quip="Randomly splitting repeated patient visits with `train_test_split` is how 0.99 AUC mirages are born.",
                    fingerprint=f"ast-row-split:{path}:{lineno}:{cname}",
                )
            )

    return findings, True


def run_pipeline_ast_audit(pipeline_path: str | Path | None) -> tuple[CheckRecord, list[Finding]]:
    """Audit a training script or folder of Python scripts for preprocessing/split leakage."""
    if not pipeline_path:
        return (
            CheckRecord(
                check_id="pipeline_ast",
                name="Training Pipeline AST Audit",
                status=STATUS_NOT_RUN,
                summary="Skipped: pass --pipeline <script.py|dir> to scan scikit-learn/preprocessing code.",
            ),
            [],
        )

    target = Path(pipeline_path)
    if not target.exists():
        finding = Finding(
            rule_id="LEAK-AST-000",
            category="PIPELINE_AST",
            status=STATUS_UNKNOWN,
            severity="high",
            title=f"Pipeline path does not exist: '{target}'",
            message=f"Could not inspect '{target}' because the path was not found.",
            file=str(target),
            remediation="Pass a valid Python script or directory to --pipeline.",
            fingerprint=f"ast-missing:{target}",
        )
        return (
            CheckRecord(
                check_id="pipeline_ast",
                name="Training Pipeline AST Audit",
                status=STATUS_UNKNOWN,
                summary=f"Pipeline path not found: '{target}'.",
            ),
            [finding],
        )

    py_files = _collect_py_files(target)
    if not py_files:
        return (
            CheckRecord(
                check_id="pipeline_ast",
                name="Training Pipeline AST Audit",
                status=STATUS_UNKNOWN,
                summary=f"No .py files found under '{target}'.",
            ),
            [],
        )

    all_findings: list[Finding] = []
    parsed_count = 0
    for pf in py_files:
        file_findings, parsed_ok = scan_python_file(pf)
        if parsed_ok:
            parsed_count += 1
        all_findings.extend(file_findings)

    has_fail = any(f.status == STATUS_FAIL for f in all_findings)
    has_unknown = any(f.status == STATUS_UNKNOWN for f in all_findings)
    has_warn = any(f.status == STATUS_WARNING for f in all_findings)

    if has_fail:
        status = STATUS_FAIL
        summary = f"Detected {sum(1 for f in all_findings if f.status == STATUS_FAIL)} preprocessing/split AST leakage defect(s) across {len(py_files)} file(s)."
    elif has_unknown:
        status = STATUS_UNKNOWN
        summary = f"AST audit incomplete across {len(py_files)} file(s) due to parse/read errors."
    elif has_warn:
        status = STATUS_WARNING
        summary = f"Found {len(all_findings)} AST warning(s) across {parsed_count} Python file(s)."
    else:
        status = STATUS_PASS
        summary = f"No detected preprocessing leakage under configured AST rules ({parsed_count} file(s) scanned)."

    return (
        CheckRecord(
            check_id="pipeline_ast",
            name="Training Pipeline AST Audit",
            status=status,
            summary=summary,
            details={"files_scanned": len(py_files), "files_parsed": parsed_count},
        ),
        all_findings,
    )
