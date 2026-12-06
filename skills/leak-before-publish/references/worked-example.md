# Worked Example: Auditing `clinical-mirage`

## Command

```shell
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
  --output mirage-report.html
```

## Expected Findings

1. **`LEAK-EXACT-001` (`FAIL`)**: `PAT-1001` / `REC-1001` in `train.csv` matches `REC-2001` in `test.csv` on every feature and clinical note despite a different `record_id`.
2. **`LEAK-LABEL-002` (`FAIL`)**: `PAT-1088` carries identical features across `train.csv` (`outcome=1`) and `test.csv` (`outcome=0`).
3. **`LEAK-GROUP-001` (`FAIL`)**: `PAT-1042` and `PAT-1088` appear in both `train.csv` and `test.csv` (redacted by default as `P***2 [sha256:...]` and `P***8 [sha256:...]`).
4. **`LEAK-NEARDUP-001` (`FAIL`)**: `REC-1005` (`"...elevated troponin following brisk walking."`) and `REC-2002` (`"...elevated troponin after brisk walking."`) exceed `0.85` TF-IDF cosine similarity.
5. **`LEAK-TIME-001` (`FAIL`)**: `train.csv` contains visits up to `2025-04-15` while `test.csv` begins on `2024-09-10`.
6. **`LEAK-PROXY-001` (`WARNING`)**: `diagnosis_code_proxy` exhibits high mutual information / correlation with `outcome`, flagged strictly as a candidate proxy warning.
7. **`LEAK-AST-001` / `LEAK-AST-002` / `LEAK-AST-003` / `LEAK-AST-005` (`FAIL`/`WARNING`)**: `leaky_pipeline.py` runs `StandardScaler().fit_transform(X)` and `SelectKBest.fit_transform(X_scaled, y)` before `train_test_split`, then runs `test_scaler.fit_transform(X_test)`.

## Clean Control Verification

Running the same audit against `examples/clinical-mirage/clean_cohort/` yields `[PASS]` with `"No detected overlap under configured checks"` and exit code `0`.
