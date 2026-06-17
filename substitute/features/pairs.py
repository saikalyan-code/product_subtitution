"""Pair-level feature engineering."""

import numpy as np
import pandas as pd

from substitute.constants import FEATURE_NAMES
from substitute.features.embeddings import embedding_sim


def is_valid_number(x) -> bool:
    if x is None or (isinstance(x, str) and not str(x).strip()):
        return False
    try:
        v = float(x)
        return not (np.isnan(v) or np.isinf(v))
    except (TypeError, ValueError):
        return False


def safe_ratio(a: float | None, b: float | None) -> float:
    if not is_valid_number(a) or not is_valid_number(b):
        return 0.0
    a, b = float(a), float(b)
    if a <= 0 or b <= 0:
        return 0.0
    return min(a, b) / max(a, b)


def pair_features(
    a: str,
    b: str,
    attrs: dict[str, dict],
    pair_counts: dict[tuple[str, str], int],
    out_totals: dict[str, int],
    embeddings: dict[str, np.ndarray],
    embedding_model: str,
) -> dict[str, float]:
    pa, pb = attrs.get(a, {}), attrs.get(b, {})
    count = pair_counts.get((a, b), 0)
    rev_count = pair_counts.get((b, a), 0)
    out_a = out_totals.get(a, 0) or 1

    unit_a = str(pa.get("package_unit", "")).strip().lower()
    unit_b = str(pb.get("package_unit", "")).strip().lower()
    unit_match = 1.0 if unit_a and unit_a == unit_b else 0.0
    pkg_ratio = safe_ratio(pa.get("package_size"), pb.get("package_size"))
    price_ratio = safe_ratio(pa.get("list_price"), pb.get("list_price"))
    sub_a = str(pa.get("subcategory", "")).strip()
    sub_b = str(pb.get("subcategory", "")).strip()

    return {
        "text_sim": embedding_sim(a, b, attrs, embeddings, embedding_model),
        "package_size_ratio": pkg_ratio,
        "package_unit_match": unit_match,
        "price_ratio": price_ratio,
        "same_manufacturer": 1.0 if pa.get("manufacturer") and pa["manufacturer"] == pb.get("manufacturer") else 0.0,
        "same_brand": 1.0 if pa.get("brand") and pa["brand"] == pb.get("brand") else 0.0,
        "log_co_nav_count": float(np.log1p(count)),
        "co_nav_share": count / out_a,
        "reverse_co_nav_log": float(np.log1p(rev_count)),
        "spec_alignment": float(np.mean([pkg_ratio, price_ratio, unit_match])),
        "both_in_catalog": float(pa.get("in_catalog", 0.0) and pb.get("in_catalog", 0.0)),
        "subcategory_match": 1.0 if sub_a and sub_a == sub_b else 0.0,
        "co_nav_count": float(count),
        "has_description": float(
            bool(str(pa.get("description", "")).strip())
            and bool(str(pb.get("description", "")).strip())
        ),
        "has_package": float(
            is_valid_number(pa.get("package_size")) and is_valid_number(pb.get("package_size"))
        ),
        "has_price": float(
            is_valid_number(pa.get("list_price")) and is_valid_number(pb.get("list_price"))
        ),
    }


def feature_matrix(pairs: pd.DataFrame) -> np.ndarray:
    X = pairs[FEATURE_NAMES].astype(float).fillna(0.0)
    if X.isna().any().any():
        bad = X.columns[X.isna().any()].tolist()
        raise ValueError(f"NaN features remain after cleanup: {bad}")
    return X.values


def features_to_array(feats: dict[str, float]) -> np.ndarray:
    row = [float(feats.get(n, 0.0) or 0.0) for n in FEATURE_NAMES]
    arr = np.array([row], dtype=float)
    return np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)


def compute_confidence(feats: dict[str, float], l3: str, l3_activity: dict[str, float]) -> float:
    co_nav_support = min(1.0, feats["co_nav_count"] / 3.0)
    coverage = np.mean([feats["has_description"], feats["has_package"], feats["has_price"]])
    spec_agreement = np.mean([
        feats["package_size_ratio"], feats["price_ratio"], feats["package_unit_match"],
    ])
    l3_act = l3_activity.get(l3, 0.0)
    score = 0.35 * co_nav_support + 0.25 * coverage + 0.25 * spec_agreement + 0.15 * l3_act
    return float(np.clip(score, 0.0, 1.0))
