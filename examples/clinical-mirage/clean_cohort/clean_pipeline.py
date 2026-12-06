"""Leak-safe reference training pipeline using GroupShuffleSplit and Pipeline."""

import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

df = pd.read_csv("train.csv")
feature_cols = ["age", "biomarker_x", "biomarker_y"]
X = df[feature_cols]
y = df["outcome"]
groups = df["patient_id"]

gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
train_idx, val_idx = next(gss.split(X, y, groups=groups))

pipe = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler()),
    ("clf", LogisticRegression(max_iter=1000)),
])

pipe.fit(X.iloc[train_idx], y.iloc[train_idx])
print("Clean validation score:", pipe.score(X.iloc[val_idx], y.iloc[val_idx]))
