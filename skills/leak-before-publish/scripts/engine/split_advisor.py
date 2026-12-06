"""Read-only split code advisor emitting GroupShuffleSplit, StratifiedGroupKFold, or temporal cutoff snippets."""

from __future__ import annotations


def generate_split_advice(
    *,
    group_col: str | None = None,
    time_col: str | None = None,
    label_col: str | None = None,
    strategy: str = "auto",
    train_path: str = "dataset.csv",
) -> str:
    """Return a ready-to-run leak-safe Python snippet without mutating any user CSV."""
    lbl = label_col or "target"
    grp = group_col or "patient_id"
    tcol = time_col or "visit_date"

    chosen = strategy
    if chosen == "auto":
        if time_col:
            chosen = "temporal"
        elif group_col and label_col:
            chosen = "stratified-group"
        elif group_col:
            chosen = "group"
        else:
            chosen = "stratified-group"

    if chosen == "temporal":
        return f"""# Leak-safe chronological cutoff + Pipeline (never mutates source CSV)
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

df = pd.read_csv({train_path!r})
df[{tcol!r}] = pd.to_datetime(df[{tcol!r}])
cutoff = df[{tcol!r}].quantile(0.80)

train_df = df[df[{tcol!r}] < cutoff].copy()
test_df = df[df[{tcol!r}] >= cutoff].copy()
assert train_df[{tcol!r}].max() < test_df[{tcol!r}].min(), "Temporal overlap detected"

feature_cols = [c for c in df.columns if c not in {{{lbl!r}, {tcol!r}, {grp!r}}}]
X_train, y_train = train_df[feature_cols], train_df[{lbl!r}]
X_test, y_test = test_df[feature_cols], test_df[{lbl!r}]

pipe = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler()),
    ("clf", LogisticRegression(max_iter=1000)),
])
pipe.fit(X_train, y_train)
print("Leak-safe temporal test score:", pipe.score(X_test, y_test))
"""

    if chosen == "group":
        return f"""# Leak-safe GroupShuffleSplit + Pipeline (never mutates source CSV)
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

df = pd.read_csv({train_path!r})
feature_cols = [c for c in df.columns if c not in {{{lbl!r}, {grp!r}}}]
X, y, groups = df[feature_cols], df[{lbl!r}], df[{grp!r}]

gss = GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=42)
train_idx, test_idx = next(gss.split(X, y, groups=groups))

assert set(groups.iloc[train_idx]).isdisjoint(set(groups.iloc[test_idx])), "Group leakage!"

pipe = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler()),
    ("clf", LogisticRegression(max_iter=1000)),
])
pipe.fit(X.iloc[train_idx], y.iloc[train_idx])
print("Leak-safe group test score:", pipe.score(X.iloc[test_idx], y.iloc[test_idx]))
"""

    # Default / stratified-group
    return f"""# Leak-safe StratifiedGroupKFold + Pipeline (never mutates source CSV)
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

df = pd.read_csv({train_path!r})
feature_cols = [c for c in df.columns if c not in {{{lbl!r}, {grp!r}}}]
X, y, groups = df[feature_cols], df[{lbl!r}], df[{grp!r}]

cv = StratifiedGroupKFold(n_splits=5)
pipe = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler()),
    ("clf", LogisticRegression(max_iter=1000)),
])

scores = cross_val_score(pipe, X, y, cv=cv, groups=groups, scoring="roc_auc")
print(f"Leak-safe StratifiedGroupKFold ROC-AUC: {{scores.mean():.3f}} +/- {{scores.std():.3f}}")
"""
