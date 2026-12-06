"""Intentionally leaky clinical training script for demonstrating `leak` AST checks."""

import pandas as pd
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

df = pd.read_csv("train.csv")
features = ["age", "biomarker_x", "biomarker_y", "diagnosis_code_proxy"]
X = df[features]
y = df["outcome"]
patient_ids = df["patient_id"]

# Bug 1: Fit scaler on the full cohort before splitting
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Bug 2: Feature selection fitted on the combined matrix pre-split
selector = SelectKBest(score_func=f_classif, k=3)
X_selected = selector.fit_transform(X_scaled, y)

# Bug 3: Row-level train_test_split ignoring patient_ids
X_train, X_test, y_train, y_test = train_test_split(X_selected, y, test_size=0.25, random_state=42)

# Bug 4: Re-fitting a scaler on X_test
test_scaler = StandardScaler()
X_test_leaked = test_scaler.fit_transform(X_test)

model = LogisticRegression()
model.fit(X_train, y_train)
print("Mirage test accuracy:", model.score(X_test_leaked, y_test))
