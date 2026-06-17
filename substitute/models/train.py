"""Model training and metrics."""

import json

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from substitute.constants import ARTIFACTS, FEATURE_NAMES, FEATURE_VERSION
from substitute.data.cache import prepare_data, prepare_split_pairs
from substitute.data.loaders import resolve_path
from substitute.data.prep import build_l3_activity
from substitute.features.pairs import feature_matrix, features_to_array, pair_features
from substitute.models.classifier import build_classifier


def tune_f1_threshold(proba: np.ndarray, y: np.ndarray) -> float:
    best_t, best_f1 = 0.5, 0.0
    for t in np.arange(0.35, 0.76, 0.01):
        pred = (proba >= t).astype(int)
        f1 = f1_score(y, pred, zero_division=0)
        if f1 > best_f1:
            best_f1, best_t = f1, float(t)
    return best_t


def compute_metrics(pipeline, X, y, threshold: float = 0.5) -> dict:
    proba = pipeline.predict_proba(X)[:, 1]
    pred = (proba >= threshold).astype(int)
    return {
        "decision_threshold": float(threshold),
        "auc": float(roc_auc_score(y, proba)) if len(np.unique(y)) > 1 else 0.0,
        "avg_precision": float(average_precision_score(y, proba)) if y.sum() else 0.0,
        "precision": float(precision_score(y, pred, zero_division=0)),
        "recall": float(recall_score(y, pred, zero_division=0)),
        "f1": float(f1_score(y, pred, zero_division=0)),
    }


def print_metrics(m: dict, title: str) -> None:
    print(f"\n{title}:")
    if "decision_threshold" in m:
        print(f"  threshold: {m['decision_threshold']:.2f}")
    for k in ("auc", "avg_precision", "precision", "recall", "f1"):
        if k in m:
            print(f"  {k}: {m[k]:.4f}")


def train(catalog: pd.DataFrame, search: pd.DataFrame, cfg: dict) -> dict:
    """Split search rows into train/test, fit on train pairs, report test metrics."""
    mcfg = cfg["model"]
    force = mcfg.get("force_rebuild", False)
    refresh_pairs = mcfg.get("refresh_pairs", False)
    prep = prepare_data(
        catalog, search, cfg, force=force, refresh_features=refresh_pairs,
    )
    l3_map = prep["l3_map"]
    attrs = prep["attrs"]
    embedding_model = prep["embedding_model"]
    embeddings = prep["embeddings"]

    pairs_train, pairs_test, edges_test, pc_test, out_test = prepare_split_pairs(
        catalog, search, prep, cfg, force=force or refresh_pairs,
    )
    l3_activity = build_l3_activity(search)

    X_train = feature_matrix(pairs_train)
    y_train = pairs_train["label"].values
    X_test = feature_matrix(pairs_test)
    y_test = pairs_test["label"].values

    pipeline = build_classifier(cfg)
    print(f"Classifier: {mcfg.get('classifier', 'decision_tree')}")
    pipeline.fit(X_train, y_train)

    train_proba = pipeline.predict_proba(X_train)[:, 1]
    decision_threshold = tune_f1_threshold(train_proba, y_train)
    print(f"F1-tuned decision threshold (train): {decision_threshold:.2f}")

    train_metrics = compute_metrics(pipeline, X_train, y_train, threshold=decision_threshold)
    test_metrics = compute_metrics(pipeline, X_test, y_test, threshold=decision_threshold)
    train_metrics.update({
        "pairs": int(len(pairs_train)),
        "positives": int((pairs_train["label"] == 1).sum()),
        "negatives": int((pairs_train["label"] == 0).sum()),
        "hard_negatives": int(pairs_train["hard_neg"].sum()) if "hard_neg" in pairs_train.columns else 0,
    })
    test_metrics.update({
        "pairs": int(len(pairs_test)),
        "positives": int((pairs_test["label"] == 1).sum()),
        "negatives": int((pairs_test["label"] == 0).sum()),
    })

    same_l3_test = edges_test[
        edges_test["previous_category_level3"] == edges_test["next_category_level3"]
    ]
    scored = []
    for r in same_l3_test.itertuples():
        a, b = r.previous_product_id, r.next_product_id
        feats = pair_features(a, b, attrs, pc_test, out_test, embeddings, embedding_model)
        sub = float(pipeline.predict_proba(features_to_array(feats))[0, 1])
        scored.append({"a": a, "b": b, "substitute_score": sub, "co_nav_count": r.count})
    rank_df = pd.DataFrame(scored).sort_values("substitute_score", ascending=False)

    bundle = {
        "pipeline": pipeline,
        "classifier": mcfg.get("classifier", "decision_tree"),
        "decision_threshold": decision_threshold,
        "feature_names": FEATURE_NAMES,
        "feature_version": FEATURE_VERSION,
        "embedding_model": embedding_model,
        "embeddings": embeddings,
        "attrs": attrs,
        "pair_counts": prep["pair_counts"],
        "out_totals": prep["out_totals"],
        "l3_map": l3_map,
        "l3_activity": l3_activity,
        "min_text_sim": mcfg["min_text_sim"],
    }

    model_path = resolve_path(mcfg["path"])
    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, model_path)

    eval_dir = ARTIFACTS / "eval"
    eval_dir.mkdir(parents=True, exist_ok=True)
    rank_df.to_csv(eval_dir / "test_scored_pairs.csv", index=False)
    report = {
        "classifier": mcfg.get("classifier", "decision_tree"),
        "decision_threshold": decision_threshold,
        "train_pairs": len(pairs_train),
        "test_pairs": len(pairs_test),
        "train_metrics": train_metrics,
        "test_metrics": test_metrics,
        "top_5_test_pairs": rank_df.head(5).to_dict("records") if len(rank_df) else [],
    }
    with open(eval_dir / "eval_summary.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print(f"\nSaved model -> {model_path}")
    print(f"Train pairs: {len(pairs_train):,} (+{train_metrics['positives']} / -{train_metrics['negatives']})")
    print(f"Test pairs:  {len(pairs_test):,} (+{test_metrics['positives']} / -{test_metrics['negatives']})")
    print_metrics(train_metrics, "Train (search split)")
    print_metrics(test_metrics, "Test (search split)")
    print(f"Saved -> {eval_dir / 'eval_summary.json'}")
    return bundle
