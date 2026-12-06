# Leakage Taxonomy & Honest Status Rules

Leak Before Publish enforces an explicit five-state diagnostic vocabulary so passing checks are never overstated as mathematical proof of zero leakage.

## Status Vocabulary

| Status | Meaning | CI Exit Code |
| --- | --- | --- |
| `FAIL` | Concrete cross-split overlap, conflicting label collision, temporal violation, or AST pre-split `.fit()` defect. | `1` |
| `WARNING` | Candidate target proxy (`LEAK-PROXY-001`) or heuristic split warning (`LEAK-AST-005`, `LEAK-AST-004`). Requires human domain review; never proof. | `0` (`1` with `--fail-on-warn`) |
| `UNKNOWN` | Configured column missing from a split, >25% unparseable timestamps, or Python `SyntaxError` in `--pipeline`. | `1` |
| `NOT_RUN` | Check skipped because `--group-col`, `--time-col`, `--label-col`, `--text-col`, or `--pipeline` was not supplied. | `0` |
| `PASS` | No detected overlap under configured columns, `--sim-threshold`, and AST rules. | `0` |

## Rule Catalog

### `LEAK-EXACT-001` — Exact Normalized Row Duplicates (`FAIL`, Critical)
Normalizes whitespace, numeric formatting, and letter case across shared columns (excluding `--id-col`), hashes each record with SHA-256, and flags identical hashes appearing in multiple splits.

### `LEAK-LABEL-002` — Feature-Identical Label Contradictions (`FAIL`, Critical)
Hashes shared feature columns (excluding `--label-col`, `--id-col`, `--time-col`) and flags identical feature vectors carrying conflicting `--label-col` values across splits.

### `LEAK-GROUP-001` — Group / Patient Overlap (`FAIL`, Critical)
Verifies strict disjointness of `--group-col` values across `train`, `val`, and `test`. Even one shared patient allows models to memorize subject-specific baselines.

### `LEAK-NEARDUP-001` — Near-Duplicate Text Similarity (`FAIL`, High)
Combines 64-hash MinHash LSH banding with exact word/character n-gram TF-IDF cosine similarity on `--text-col`. Pairs at or above `--sim-threshold` (default `0.85`) are flagged with redacted previews.

### `LEAK-TIME-001` — Temporal Causality Violation (`FAIL`, Critical)
Checks global ordering (`max(train_time) <= min(val_time) <= min(test_time)`) and per-group chronological ordering when both `--time-col` and `--group-col` are present.

### `LEAK-PROXY-001` — Candidate Target Proxy (`WARNING`, Medium)
Computes Pearson `|r|`, quantile-binned Normalized Mutual Information (NMI), and ID/row-order correlation against `--label-col`. Flagged strictly as `WARNING` because legitimate strong predictors (for example baseline troponin in myocardial infarction) can correlate strongly with outcomes without representing leakage.
