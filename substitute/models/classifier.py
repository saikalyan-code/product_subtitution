"""Classifier factory."""

from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier


def build_classifier(cfg: dict) -> Pipeline:
    mcfg = cfg["model"]
    rs = mcfg["random_state"]
    name = mcfg.get("classifier", "decision_tree")
    if name == "logistic":
        return Pipeline([
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(max_iter=500, class_weight="balanced", random_state=rs)),
        ])
    if name == "random_forest":
        return Pipeline([
            ("clf", RandomForestClassifier(
                n_estimators=mcfg.get("rf_n_estimators", 100),
                max_depth=mcfg.get("rf_max_depth", 12),
                class_weight="balanced",
                random_state=rs,
                n_jobs=-1,
            )),
        ])
    return Pipeline([
        ("clf", DecisionTreeClassifier(
            max_depth=mcfg.get("dt_max_depth", 8),
            min_samples_leaf=mcfg.get("dt_min_samples_leaf", 20),
            class_weight="balanced",
            random_state=rs,
        )),
    ])
