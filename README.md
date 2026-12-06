<p align="center"><img src="assets/logo.png" width="220" alt="Leak Before Publish logo"></p>

<h1 align="center">Leak Before Publish</h1>

<p align="center"><i>Reviewer #2 with a SHA-256 microscope.</i></p>

<p align="center">
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-287c65" alt="MIT License"></a>
  <a href="pyproject.toml"><img src="https://img.shields.io/badge/version-0.1.0-4268b2" alt="Version 0.1.0"></a>
  <a href="#install"><img src="https://img.shields.io/badge/platforms-Claude%20%7C%20Antigravity%20%7C%20ChatGPT%20%2F%20Codex-0ea5a4" alt="Supported Platforms"></a>
  <a href="https://github.com/himanshu5trpth/leak-before-publish/actions/workflows/ci.yml"><img src="https://github.com/himanshu5trpth/leak-before-publish/actions/workflows/ci.yml/badge.svg" alt="CI Status"></a>
</p>

Leak Before Publish (`/leak`) audits machine-learning and medical-AI evaluation splits alongside Python training scripts before manuscript submission. It catches exact row duplicates, label contradictions, patient or group overlap, near-duplicate text, temporal causality violations, suspicious target proxies, and pre-split `scikit-learn` preprocessing bugs without modifying source CSV files.

## Why it matters and who benefits

A 0.98 AUROC can collapse in external validation when a single patient appears in both training and test splits, a clinical note is reworded across folds, or `StandardScaler().fit_transform(X)` runs before `train_test_split`. Manual spot-checks miss these defects across thousands of rows and multi-file pipelines. Leak Before Publish runs deterministic split and AST checks in one pass and reports every finding under an honest five-state taxonomy (`PASS`, `FAIL`, `WARNING`, `NOT_RUN`, `UNKNOWN`).

- **Medical-AI and ML researchers** verify patient-level isolation, chronological cutoffs, and pipeline hygiene before peer review or camera-ready release, with automatic SHA-256 redaction of clinical notes and patient IDs.
- **Data scientists and ML engineers** catch pre-split scalers, feature selectors, and resamplers in Python scripts and enforce leakage gates in CI with SARIF 2.1.0 and JSON output.
- **Students and lab teams** generate ready-to-run `GroupShuffleSplit`, `StratifiedGroupKFold`, and temporal cutoff snippets plus an offline HTML **Split Contamination Map** showing exact cross-split edges.

## How it works

![Quick overview of the Leak Before Publish workflow](assets/overview.png)

## See it run

![Leak Before Publish terminal and HTML Split Contamination Map walkthrough](assets/demo.gif)

[Read the full recorded command transcript](assets/demo-transcript.txt)

## Platform packages

| Platform | Skill location | Invocation |
| --- | --- | --- |
| Claude | `skills/leak/SKILL.md` with `.claude-plugin/plugin.json` | `/leak-before-publish:leak` where plugin skills are supported |
| Antigravity | `skills/leak/SKILL.md` with `plugin.json` | `/leak` where skill slash commands are supported |
| ChatGPT / Codex | `skills/leak-before-publish/SKILL.md` with `plugin.json` | Mention `Leak Before Publish` or `$leak` with split paths |
| GitHub / CLI | `leak-before-publish/SKILL.md` with runtime, launchers, and tests | Run `leak --help` locally or load the skill in a compatible host |

All scripts, reference guides, bundled `clinical-mirage` fixtures, and logo assets ship inside this single repository. The core runtime uses only the Python 3.10+ standard library, with optional `pandas` and `scikit-learn` detection in `leak doctor`.

## Install

### Terminal CLI

```shell
git clone https://github.com/himanshu5trpth/leak-before-publish.git
cd leak-before-publish
python -m pip install .
leak --help
```

### Claude

Install as a Claude Code plugin from GitHub:

```text
/plugin marketplace add himanshu5trpth/leak-before-publish
/plugin install leak-before-publish@leak-before-publish-marketplace
/leak-before-publish:leak
```

Or copy the portable skill into a local workspace (uses `/leak`):

```shell
python leak-before-publish/scripts/leak.py install-host claude --workspace /path/to/your/project
```

### Antigravity

Clone directly as a plugin or install the portable skill into a project workspace (uses `/leak`):

```shell
# Windows PowerShell plugin install
git clone https://github.com/himanshu5trpth/leak-before-publish.git "$HOME\.gemini\config\plugins\leak-before-publish"

# macOS / Linux plugin install
git clone https://github.com/himanshu5trpth/leak-before-publish.git ~/.gemini/config/plugins/leak-before-publish

# Or copy portable skill into a project workspace
python leak-before-publish/scripts/leak.py install-host antigravity --workspace /path/to/your/project
```

### ChatGPT / Codex

Install the portable skill into a Codex workspace (uses `$leak`):

```shell
python leak-before-publish/scripts/leak.py install-host codex --workspace /path/to/your/project
```

For environments that load plugin manifests directly, point to the repository root (`plugin.json`).

### Direct ZIP download

[Download the source ZIP](https://github.com/himanshu5trpth/leak-before-publish/archive/refs/heads/main.zip), extract it, and run `python leak-before-publish/scripts/leak.py --help` or call `leak.cmd` (Windows) and `sh ./leak` (macOS / Linux).

## Quick start

Run the bundled `clinical-mirage` demo first, then audit your own splits:

```shell
leak --version
leak doctor
leak demo --verbose
leak audit \
  --train examples/clinical-mirage/train.csv \
  --test examples/clinical-mirage/test.csv \
  --group-col patient_id \
  --time-col visit_date \
  --label-col outcome \
  --text-col clinical_note \
  --id-col record_id \
  --pipeline examples/clinical-mirage/leaky_pipeline.py \
  --format html \
  --output split-contamination-map.html
leak code-scan examples/clinical-mirage/leaky_pipeline.py
leak suggest-split --group-col patient_id --label-col outcome --time-col visit_date
```

## Detailed workflow

![Full component architecture showing tabular loader, redaction guard, overlap checks, MinHash near-duplicates, temporal and proxy checks, AST auditor, and Split Contamination Map](assets/architecture.png)

1. **Load and redact (`tabular_loader.py`)**: Reads CSV, TSV, and JSONL via zero-dependency standard-library parsers (plus optional `.parquet` support when `pandas` is installed). Rejects empty headers, invalid UTF-8, and jagged row widths with exact line numbers. Redaction (`--redact`) stays on by default so saved reports mask patient IDs and hash clinical text unless `--no-redact` is passed.
2. **Exact duplicates, label conflicts, and group isolation (`overlap_checks.py`)**: Normalizes numeric formatting, whitespace, and case across shared columns before computing SHA-256 row digests (`LEAK-EXACT-001`). Detects identical feature signatures carrying contradictory labels across splits (`LEAK-LABEL-002`) and verifies disjoint `--group-col` membership (`LEAK-GROUP-001`).
3. **Near-duplicate text similarity (`near_duplicate.py`)**: Combines 64-hash MinHash LSH banding with bounded word and character n-gram TF-IDF cosine similarity to flag paraphrased or lightly edited text across splits above `--sim-threshold` (`LEAK-NEARDUP-001`).
4. **Temporal causality and candidate target proxies (`temporal_proxy.py`)**: Checks `max(train_time) <= min(val_time) <= min(test_time)` and per-group chronological ordering on `--time-col` (`LEAK-TIME-001`). Computes Pearson correlation, quantile-binned normalized mutual information, and ID-order correlation against `--label-col`, reporting suspicious columns strictly as `WARNING` candidate proxies (`LEAK-PROXY-001`) rather than proof of leakage.
5. **Python AST audit and read-only split advice (`sklearn_ast.py`, `split_advisor.py`)**: Scans training scripts for pre-split `fit()`/`fit_transform()` calls on scalers, vectorizers, `SelectKBest`, `PCA`, or `SMOTE`, evaluation splits passed into `.fit()`, and row-level splits used alongside patient identifiers. Generates ready-to-run `GroupShuffleSplit`, `StratifiedGroupKFold`, or chronological cutoff snippets without touching source CSVs.

## Honest status taxonomy

| Status | Meaning |
| --- | --- |
| `PASS` | No detected overlap or leakage pattern under configured columns, `--sim-threshold`, and AST rules. Never claimed as proof that leakage is absent. |
| `FAIL` | Verified cross-split duplicate, conflicting label collision, group overlap, near-duplicate pair, temporal violation, or pre-split AST defect. |
| `WARNING` | Candidate target proxy or heuristic AST split warning requiring domain review. Exits `0` unless `--fail-on-warn` is passed. |
| `NOT_RUN` | Check skipped because the required column flag or `--pipeline` argument was omitted. |
| `UNKNOWN` | Missing column, >25% unparseable timestamps, or Python syntax error prevented verification. |

## CLI subcommands and options

| Subcommand | Purpose |
| --- | --- |
| `leak audit` | Run configured tabular, temporal, near-duplicate, proxy, and AST checks |
| `leak code-scan [TARGET]` | Scan a Python training script or folder via AST for preprocessing leakage |
| `leak suggest-split` | Emit a read-only `GroupShuffleSplit`, `StratifiedGroupKFold`, or temporal snippet |
| `leak demo` | Run an offline audit against `examples/clinical-mirage/` |
| `leak install-host HOST` | Install portable `/leak` skill into `claude`, `antigravity`, `codex`, or `cursor` |
| `leak doctor` | Verify Python runtime, optional `pandas`/`scikit-learn`, and bundled fixtures |

Supported flags: `--train`, `--val`, `--test`, `--group-col`, `--time-col`, `--label-col`, `--text-col`, `--id-col`, `--pipeline`, `--sim-threshold`, `--redact`, `--no-redact`, `--fail-on-warn`, `--config`, `--output`, `--format {terminal,json,markdown,html,sarif}`, `--verbose`, `--quiet`, `--dry-run`, `--help`, and `--version`.

## Testing

Run the standard-library test suite from the repository root:

```shell
python -m unittest discover -s tests -v
```

## License

MIT. Copyright (c) 2026 Himanshu Tripathi.
