---
name: leak
description: "Audit ML/medical-AI datasets and training scripts for train/val/test leakage before publishing: exact row duplicates, label contradictions, patient/group overlap, near-duplicate text, temporal causality violations, candidate target proxies, and scikit-learn pre-split AST bugs. Use when auditing dataset splits, checking for patient/data leakage, reviewing ML training scripts, or running /leak."
---

# Leak Before Publish (`/leak`)

*Reviewer #2 with a SHA-256 microscope.*

Leak Before Publish inspects CSV, TSV, JSONL, and optional Parquet evaluation splits alongside Python training scripts to catch patient overlap, exact or paraphrased duplicates, future-to-past temporal leaks, suspicious target-proxy columns, and pre-split `scikit-learn` preprocessing errors before camera-ready submission.

## Short Command and Host Syntax

- **Terminal CLI**: `leak --help` (or `python <skill-dir>/scripts/leak.py --help`)
- **Antigravity**: `/leak`
- **Claude**: `/leak-before-publish:leak`
- **ChatGPT / Codex**: Mention `Leak Before Publish` or `$leak` with split paths and column flags

## Four-Step Peer-Review Audit Workflow

### 1. Run the Combined Split & Pipeline Audit
Point `leak audit` at your splits, key columns, and training script:

```shell
python <skill-dir>/scripts/leak.py audit \
  --train train.csv \
  --val val.csv \
  --test test.csv \
  --group-col patient_id \
  --time-col visit_date \
  --label-col outcome \
  --text-col clinical_note \
  --id-col record_id \
  --pipeline train_model.py \
  --format html \
  --output split-contamination-map.html
```

Sensitive IDs and clinical text cells are redacted by default (`--redact` ON). Pass `--no-redact` only when inspecting local private data offline.

### 2. Interpret the Honest Status Taxonomy
Every check reports one of five explicit states:

- `FAIL`: Verified cross-split overlap, label contradiction, temporal violation, or pre-split AST leakage.
- `WARNING`: Candidate target-proxy signal (Pearson, mutual information, or ID-order correlation) or non-grouped split heuristic requiring domain review — never automated proof of leakage.
- `UNKNOWN`: Missing column, unparseable timestamps, or Python syntax error prevented verification.
- `NOT_RUN`: Optional check skipped because the corresponding column or `--pipeline` flag was omitted.
- `PASS`: No detected overlap under the configured checks (never a blanket guarantee that unconfigured or hidden leakage is absent).

Consult `references/leakage-taxonomy.md` for full rule definitions.

### 3. Scan Training Code via Python AST (`code-scan`)
Audit a standalone script or repository folder for pre-split `StandardScaler`, `SimpleImputer`, `TfidfVectorizer`, `SelectKBest`, `PCA`, or `SMOTE` calls, or test data passed into `.fit()`:

```shell
python <skill-dir>/scripts/leak.py code-scan train_model.py --verbose
```

Consult `references/sklearn-antipatterns.md` for safe `Pipeline` rewrites.

### 4. Generate a Read-Only Split Fix (`suggest-split`)
Emit a copy-pasteable `GroupShuffleSplit`, `StratifiedGroupKFold`, or chronological cutoff snippet without touching any user CSV:

```shell
python <skill-dir>/scripts/leak.py suggest-split \
  --group-col patient_id \
  --label-col outcome \
  --time-col visit_date
```

## Offline Demo

Inspect the bundled `clinical-mirage` cohort (containing planted patient overlap, near-duplicate notes, temporal leakage, proxy ID correlation, and pre-split scaler bugs):

```shell
python <skill-dir>/scripts/leak.py demo --verbose
```
