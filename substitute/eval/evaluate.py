"""Evaluation on held-out test pairs."""

import json

import joblib
import pandas as pd

from substitute.constants import ARTIFACTS
from substitute.config import load_config
from substitute.data.cache import prepare_data, prepare_split_pairs
from substitute.data.loaders import resolve_path
from substitute.features.pairs import feature_matrix
from substitute.models.train import compute_metrics, print_metrics
from substitute.scoring.score import score_pair


def load_model(path: str | None = None, cfg: dict | None = None) -> dict:
    if cfg is None:
        cfg = load_config()
    p = path or cfg["model"]["path"]
    bundle = joblib.load(resolve_path(p))
    if "embeddings" not in bundle:
        raise ValueError("Saved model uses old TF-IDF text features — retrain: python run.py")
    return bundle


def sample_test_examples(pairs_test: pd.DataFrame, n: int, seed: int) -> pd.DataFrame:
    n = min(n, len(pairs_test))
    if n == 0:
        return pairs_test
    pos = pairs_test[pairs_test["label"] == 1]
    neg = pairs_test[pairs_test["label"] == 0]
    n_pos = min(len(pos), max(1, n // 2))
    n_neg = n - n_pos
    parts = []
    if n_pos and len(pos):
        parts.append(pos.sample(n=min(n_pos, len(pos)), random_state=seed))
    if n_neg and len(neg):
        parts.append(neg.sample(n=min(n_neg, len(neg)), random_state=seed + 1))
    if not parts:
        return pairs_test.sample(n=n, random_state=seed)
    return pd.concat(parts).sample(frac=1, random_state=seed).reset_index(drop=True)


def run_evaluate(
    catalog: pd.DataFrame,
    search: pd.DataFrame,
    cfg: dict,
    n_examples: int = 10,
) -> dict:
    """Evaluate saved model on held-out test pairs; show random scored examples."""
    mcfg = cfg["model"]
    bundle = load_model(cfg=cfg)
    prep = prepare_data(catalog, search, cfg, force=False)
    _, pairs_test, _, pc_test, out_test = prepare_split_pairs(
        catalog, search, prep, cfg, force=False,
    )

    X_test = feature_matrix(pairs_test)
    y_test = pairs_test["label"].values
    threshold = bundle.get("decision_threshold", 0.5)
    test_metrics = compute_metrics(bundle["pipeline"], X_test, y_test, threshold=threshold)
    test_metrics.update({
        "pairs": int(len(pairs_test)),
        "positives": int((pairs_test["label"] == 1).sum()),
        "negatives": int((pairs_test["label"] == 0).sum()),
    })

    samples = sample_test_examples(pairs_test, n_examples, mcfg["random_state"])
    examples = []
    for row in samples.itertuples():
        out = score_pair(row.a, row.b, bundle, pair_counts=pc_test, out_totals=out_test)
        out["weak_label"] = int(row.label)
        out["co_nav_count"] = int(getattr(row, "co_nav_count", 0))
        examples.append(out)

    report = {
        "classifier": bundle.get("classifier", "unknown"),
        "test_pairs": len(pairs_test),
        "test_metrics": test_metrics,
        "random_examples": examples,
    }

    eval_dir = ARTIFACTS / "eval"
    eval_dir.mkdir(parents=True, exist_ok=True)
    with open(eval_dir / "eval_test_only.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print(f"\nTest-only evaluation ({len(pairs_test):,} pairs)")
    print_metrics(test_metrics, "Test metrics")
    print(f"\nRandom examples ({len(examples)}):")
    for i, ex in enumerate(examples, 1):
        print(f"\n--- Example {i} (weak_label={ex['weak_label']}) ---")
        print(f"  A: {ex['product_a']} | {ex.get('title_a', '')[:60]}")
        print(f"  B: {ex['product_b']} | {ex.get('title_b', '')[:60]}")
        print(f"  L3: {ex.get('l3', '')}")
        print(f"  Substitute score:  {ex['substitute_score']}")
        print(f"  Confidence score:  {ex['confidence_score']}")
        print(f"  Explanation: {ex['explanation']}")
    print(f"\nSaved -> {eval_dir / 'eval_test_only.json'}")
    return report
