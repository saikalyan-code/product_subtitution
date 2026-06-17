"""Pair scoring and explanations."""

import numpy as np

from substitute.constants import FEATURE_NAMES
from substitute.features.pairs import compute_confidence, features_to_array, pair_features


def feature_contributions(feats: dict, bundle: dict) -> np.ndarray:
    clf = bundle["pipeline"].named_steps["clf"]
    x = features_to_array(feats)
    scaler = bundle["pipeline"].named_steps.get("scaler")
    if scaler is not None:
        x = scaler.transform(x)
        return clf.coef_[0] * x[0]
    return clf.feature_importances_ * x[0]


def explain(feats: dict, bundle: dict, l3: str, sub_score: float, confidence: float) -> str:
    contrib = feature_contributions(feats, bundle)
    order = np.argsort(np.abs(contrib))[::-1]
    names = {
        "text_sim": "semantically similar descriptions",
        "package_size_ratio": "similar package size",
        "package_unit_match": "same package unit",
        "price_ratio": "comparable price",
        "same_manufacturer": "same manufacturer",
        "same_brand": "same brand",
        "log_co_nav_count": "co-navigation clicks",
        "co_nav_share": "share of clicks from A to B",
        "reverse_co_nav_log": "reverse co-navigation clicks",
        "spec_alignment": "aligned package, unit, and price",
        "both_in_catalog": "both products in catalog",
        "subcategory_match": "same subcategory",
    }
    reasons = [names[FEATURE_NAMES[i]] for i in order[:3] if contrib[i] > 0]
    parts = [f"Same category_level3 ({l3})."]
    if reasons:
        parts.append("Signals: " + ", ".join(reasons) + ".")
    if feats["co_nav_count"] >= 1:
        parts.append(f"{int(feats['co_nav_count'])} user(s) navigated A→B.")
    thresh = bundle.get("decision_threshold", 0.6)
    parts.append(
        f"Substitute score {sub_score:.2f}; confidence {confidence:.2f} "
        f"({'show' if sub_score >= thresh and confidence >= 0.5 else 'verify before suggesting'})."
    )
    return " ".join(parts)


def score_pair(
    a: str,
    b: str,
    bundle: dict,
    pair_counts: dict[tuple[str, str], int] | None = None,
    out_totals: dict[str, int] | None = None,
) -> dict:
    a, b = str(a).strip(), str(b).strip()
    l3_map = bundle["l3_map"]
    l3_a, l3_b = l3_map.get(a), l3_map.get(b)
    pc = pair_counts if pair_counts is not None else bundle["pair_counts"]
    ot = out_totals if out_totals is not None else bundle["out_totals"]

    if not l3_a or not l3_b or l3_a != l3_b:
        return {
            "product_a": a,
            "product_b": b,
            "substitute_score": 0.0,
            "confidence_score": 0.1,
            "explanation": f"Different category_level3 ({l3_a} vs {l3_b}) — not substitutes.",
        }

    feats = pair_features(
        a, b, bundle["attrs"], pc, ot,
        bundle["embeddings"], bundle["embedding_model"],
    )
    X = features_to_array(feats)
    sub_score = float(np.clip(bundle["pipeline"].predict_proba(X)[0, 1], 0, 1))
    confidence = compute_confidence(feats, l3_a, bundle["l3_activity"])
    explanation = explain(feats, bundle, l3_a, sub_score, confidence)
    pa = bundle["attrs"].get(a, {})
    pb = bundle["attrs"].get(b, {})
    return {
        "product_a": a,
        "product_b": b,
        "title_a": pa.get("title", ""),
        "title_b": pb.get("title", ""),
        "l3": l3_a,
        "substitute_score": round(sub_score, 4),
        "confidence_score": round(confidence, 4),
        "explanation": explanation,
    }
