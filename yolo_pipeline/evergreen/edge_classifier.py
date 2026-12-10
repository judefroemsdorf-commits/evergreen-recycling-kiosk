from __future__ import annotations
from pathlib import Path
import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GroupShuffleSplit
from sklearn.metrics import classification_report

from .constants import EDGE_FEATURES_DIR


def train_edge_classifier() -> dict:
    csv_path = EDGE_FEATURES_DIR / "edge_features.csv"
    if not csv_path.exists():
        return {"error": "edge_features.csv not found. Extract features first."}
    df = pd.read_csv(csv_path).fillna(0)
    if "class_label" not in df.columns or df["class_label"].nunique() < 2:
        return {"error": "Need at least 2 labeled classes in edge_features.csv."}
    feature_cols = [c for c in df.columns if c not in ("sample_id", "frame_id", "class_label", "blur_direction")]
    if "blur_direction" in df.columns:
        df = pd.get_dummies(df, columns=["blur_direction"])
        feature_cols = [c for c in df.columns if c not in ("sample_id", "frame_id", "class_label")]
    X, y = df[feature_cols], df["class_label"]
    groups = df["sample_id"] if "sample_id" in df.columns else df.index
    if len(set(groups)) > 2:
        splitter = GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=42)
        train_idx, test_idx = next(splitter.split(X, y, groups))
    else:
        train_idx, test_idx = list(range(len(df))), list(range(len(df)))
    clf = RandomForestClassifier(n_estimators=200, random_state=42, class_weight="balanced")
    clf.fit(X.iloc[train_idx], y.iloc[train_idx])
    preds = clf.predict(X.iloc[test_idx])
    report = classification_report(y.iloc[test_idx], preds, output_dict=True, zero_division=0)
    out = EDGE_FEATURES_DIR / "edge_classifier.joblib"
    joblib.dump({"model": clf, "feature_cols": feature_cols, "report": report}, out)
    return {"model_path": str(out), "report": report}
