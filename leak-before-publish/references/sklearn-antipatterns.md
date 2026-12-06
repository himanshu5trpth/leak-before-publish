# Scikit-Learn & Preprocessing Leakage Anti-Patterns

The AST auditor (`leak code-scan`) parses Python scripts without executing them and flags five structural anti-patterns.

## 1. Pre-Split Scaler / Imputer / Vectorizer (`LEAK-AST-001`)

**Leaky:**
```python
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2)
```

**Leak-Safe:**
```python
pipe = Pipeline([
    ("scaler", StandardScaler()),
    ("clf", LogisticRegression()),
])
pipe.fit(X_train, y_train)
```

## 2. Fitting on Evaluation Splits (`LEAK-AST-002`)

**Leaky:**
```python
X_test_scaled = StandardScaler().fit_transform(X_test)
```

**Leak-Safe:**
```python
X_test_scaled = fitted_scaler.transform(X_test)
```

## 3. Pre-Split Feature Selection, PCA, or SMOTE (`LEAK-AST-003`)
Calling `SelectKBest`, `SelectFromModel`, `RFE`, `PCA`, `TruncatedSVD`, or `SMOTE` on the combined cohort before cross-validation or train/test splitting leaks test label information or synthetic minority neighbors into training folds. Place every transformer inside `sklearn.pipeline.Pipeline` (or `imblearn.pipeline.Pipeline` for resampling).

## 4. Global DataFrame Imputation (`LEAK-AST-004`)
Calling `df.fillna(df.median())` before splitting leaks test quantiles into missing training cells. Replace with `SimpleImputer(strategy="median")` inside a `Pipeline`.

## 5. Row-Level Split on Grouped Cohorts (`LEAK-AST-005`)
Using `train_test_split`, `KFold`, or `StratifiedKFold` in a script that loads `patient_id` / `subject_id` / `hospital` identifiers without `groups=` risks splitting longitudinal visits from one entity across train and test. Use `GroupShuffleSplit` or `StratifiedGroupKFold`.
