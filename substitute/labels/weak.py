"""Weak labels and training pair construction."""

import numpy as np
import pandas as pd

from substitute.constants import FEATURE_NAMES
from substitute.features.embeddings import embedding_sim
from substitute.features.pairs import pair_features


def label_config(mcfg: dict) -> dict:
    """Substitutability-focused weak label thresholds (not similarity-only)."""
    return {
        "pos_min_co_nav": int(mcfg.get("label_pos_min_co_nav", 2)),
        "pos_min_co_nav_share": float(mcfg.get("label_pos_min_co_nav_share", 0.08)),
        "pos_catalog_text_sim": float(mcfg.get("label_pos_catalog_text_sim", 0.65)),
        "pos_catalog_pkg": float(mcfg.get("label_pos_catalog_pkg", 0.8)),
        "pos_catalog_price": float(mcfg.get("label_pos_catalog_price", 0.35)),
        "neg_low_text_sim": float(mcfg.get("label_neg_low_text_sim", 0.5)),
        "neg_lookalike_text_sim": float(mcfg.get("label_neg_lookalike_text_sim", 0.55)),
        "neg_lookalike_max_pkg": float(mcfg.get("label_neg_lookalike_max_pkg", 0.6)),
        "neg_lookalike_max_price": float(mcfg.get("label_neg_lookalike_max_price", 0.25)),
    }


def weak_label(same_l3: bool, feats: dict[str, float], lc: dict) -> int | None:
    """1=substitute, 0=not, None=ambiguous (skip)."""
    if not same_l3:
        return 0

    co = feats["co_nav_count"]
    share = feats["co_nav_share"]
    text = feats["text_sim"]
    pkg = feats["package_size_ratio"]
    price = feats["price_ratio"]

    if co >= lc["pos_min_co_nav"]:
        return 1
    if co >= 1 and share >= lc["pos_min_co_nav_share"]:
        return 1
    if (
        co >= 1
        and text >= lc["pos_catalog_text_sim"]
        and pkg >= lc["pos_catalog_pkg"]
        and price >= lc["pos_catalog_price"]
    ):
        return 1
    if (
        co >= 1
        and text >= 0.82
        and pkg >= 0.9
        and price >= 0.5
        and feats["package_unit_match"] >= 1.0
    ):
        return 1

    if co == 0:
        if text < lc["neg_low_text_sim"]:
            return 0
        if text >= lc["neg_lookalike_text_sim"] and pkg < lc["neg_lookalike_max_pkg"]:
            return 0
        if text >= lc["neg_lookalike_text_sim"] and price < lc["neg_lookalike_max_price"]:
            return 0
        if text >= 0.65 and pkg < 0.75 and not feats["same_brand"] and not feats["same_manufacturer"]:
            return 0

    return None


def products_by_l3(catalog: pd.DataFrame) -> dict[str, list[str]]:
    return (
        catalog.groupby("category_level3_name")["product_id"]
        .apply(lambda s: s.astype(str).tolist())
        .to_dict()
    )


def sample_same_l3_hard_negatives(
    catalog: pd.DataFrame,
    attrs: dict[str, dict],
    pair_counts: dict[tuple[str, str], int],
    out_totals: dict[str, int],
    embeddings: dict[str, np.ndarray],
    embedding_model: str,
    per_l3: int = 25,
    max_text_sim: float = 0.4,
    seed: int = 42,
) -> pd.DataFrame:
    """Same-L3 catalog pairs: low text similarity, no co-nav → label 0."""
    if per_l3 <= 0:
        return pd.DataFrame()

    rng = np.random.default_rng(seed)
    rows = []
    for l3, pids in products_by_l3(catalog).items():
        pids = list({str(p) for p in pids})
        if len(pids) < 2:
            continue
        found = 0
        attempts = 0
        limit = per_l3 * 30
        while found < per_l3 and attempts < limit:
            attempts += 1
            a, b = rng.choice(pids, size=2, replace=False)
            a, b = str(a), str(b)
            if pair_counts.get((a, b), 0) or pair_counts.get((b, a), 0):
                continue
            if embedding_sim(a, b, attrs, embeddings, embedding_model) >= max_text_sim:
                continue
            feats = pair_features(a, b, attrs, pair_counts, out_totals, embeddings, embedding_model)
            rows.append({"a": a, "b": b, "label": 0, "l3": l3, "hard_neg": 1, "same_l3": 1, **feats})
            found += 1

    if not rows:
        return pd.DataFrame()
    df = pd.DataFrame(rows)
    for col in FEATURE_NAMES:
        df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0.0)
    return df


def sample_same_l3_lookalike_negatives(
    catalog: pd.DataFrame,
    attrs: dict[str, dict],
    pair_counts: dict[tuple[str, str], int],
    out_totals: dict[str, int],
    embeddings: dict[str, np.ndarray],
    embedding_model: str,
    label_cfg: dict,
    per_l3: int = 15,
    seed: int = 42,
) -> pd.DataFrame:
    """Same-L3 pairs that read similar but differ in specs and have no co-nav."""
    if per_l3 <= 0:
        return pd.DataFrame()

    rng = np.random.default_rng(seed)
    rows = []
    min_text = label_cfg["neg_lookalike_text_sim"]
    max_pkg = label_cfg["neg_lookalike_max_pkg"]
    max_price = label_cfg["neg_lookalike_max_price"]

    for l3, pids in products_by_l3(catalog).items():
        pids = list({str(p) for p in pids})
        if len(pids) < 2:
            continue
        found = 0
        attempts = 0
        limit = per_l3 * 40
        while found < per_l3 and attempts < limit:
            attempts += 1
            a, b = rng.choice(pids, size=2, replace=False)
            a, b = str(a), str(b)
            if pair_counts.get((a, b), 0) or pair_counts.get((b, a), 0):
                continue
            feats = pair_features(a, b, attrs, pair_counts, out_totals, embeddings, embedding_model)
            if feats["text_sim"] < min_text:
                continue
            if feats["package_size_ratio"] >= max_pkg and feats["price_ratio"] >= max_price:
                continue
            rows.append({"a": a, "b": b, "label": 0, "l3": l3, "hard_neg": 1, "same_l3": 1, **feats})
            found += 1

    if not rows:
        return pd.DataFrame()
    df = pd.DataFrame(rows)
    for col in FEATURE_NAMES:
        df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0.0)
    return df


def subsample_cross_l3_negatives(
    df: pd.DataFrame, max_ratio: float | None, seed: int,
) -> pd.DataFrame:
    """Cap easy cross-L3 negatives so training focuses on same-L3 decisions."""
    if max_ratio is None or max_ratio <= 0 or df.empty or "same_l3" not in df.columns:
        return df
    cross = df[df["same_l3"] == 0]
    same = df[df["same_l3"] == 1]
    if cross.empty or same.empty:
        return df
    n_pos = int((same["label"] == 1).sum())
    if n_pos == 0:
        return df
    max_cross = int(n_pos * max_ratio)
    if len(cross) <= max_cross:
        return df
    cross = cross.sample(n=max_cross, random_state=seed)
    return pd.concat([same, cross], ignore_index=True)


def cap_pairs_per_l3(df: pd.DataFrame, max_pairs_per_l3: int, seed: int) -> pd.DataFrame:
    capped = []
    for _, grp in df.groupby("l3"):
        pos = grp[grp["label"] == 1]
        neg = grp[grp["label"] == 0]
        n_pos = min(len(pos), max_pairs_per_l3 // 2)
        n_neg = min(len(neg), max_pairs_per_l3 // 2)
        if n_pos:
            capped.append(pos.sample(n=n_pos, random_state=seed) if len(pos) > n_pos else pos)
        if n_neg:
            capped.append(neg.sample(n=n_neg, random_state=seed) if len(neg) > n_neg else neg)
    return pd.concat(capped, ignore_index=True) if capped else df


def build_training_pairs(
    edges: pd.DataFrame,
    attrs: dict[str, dict],
    pair_counts: dict[tuple[str, str], int],
    out_totals: dict[str, int],
    embeddings: dict[str, np.ndarray],
    embedding_model: str,
    l3_map: dict[str, str],
    catalog: pd.DataFrame | None = None,
    label_cfg: dict | None = None,
    max_pairs_per_l3: int | None = 100,
    hard_neg_per_l3: int = 0,
    hard_neg_max_text_sim: float = 0.4,
    hard_neg_lookalike_per_l3: int = 0,
    max_cross_l3_neg_ratio: float | None = None,
    seed: int = 42,
) -> pd.DataFrame:
    lc = label_cfg or label_config({})
    rows = []
    for r in edges.itertuples():
        a, b = r.previous_product_id, r.next_product_id
        same_l3 = r.previous_category_level3 == r.next_category_level3
        feats = pair_features(a, b, attrs, pair_counts, out_totals, embeddings, embedding_model)
        label = weak_label(same_l3, feats, lc)
        if label is None:
            continue
        l3 = l3_map.get(a, r.previous_category_level3)
        rows.append({"a": a, "b": b, "label": label, "l3": l3, "hard_neg": 0, "same_l3": int(same_l3), **feats})

    df = pd.DataFrame(rows)
    if df.empty and not (catalog is not None and (hard_neg_per_l3 > 0 or hard_neg_lookalike_per_l3 > 0)):
        raise ValueError("No training pairs generated — check data paths")

    if not df.empty:
        for col in FEATURE_NAMES:
            df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0.0)
        df = subsample_cross_l3_negatives(df, max_cross_l3_neg_ratio, seed)

    if catalog is not None and hard_neg_per_l3 > 0:
        hard = sample_same_l3_hard_negatives(
            catalog, attrs, pair_counts, out_totals, embeddings, embedding_model,
            per_l3=hard_neg_per_l3, max_text_sim=hard_neg_max_text_sim, seed=seed,
        )
        if not hard.empty:
            print(f"  added {len(hard):,} low-sim same-L3 hard negatives")
            df = pd.concat([df, hard], ignore_index=True) if not df.empty else hard

    if catalog is not None and hard_neg_lookalike_per_l3 > 0:
        lookalike = sample_same_l3_lookalike_negatives(
            catalog, attrs, pair_counts, out_totals, embeddings, embedding_model,
            label_cfg=lc, per_l3=hard_neg_lookalike_per_l3, seed=seed + 1,
        )
        if not lookalike.empty:
            print(f"  added {len(lookalike):,} lookalike same-L3 hard negatives")
            df = pd.concat([df, lookalike], ignore_index=True) if not df.empty else lookalike

    if max_pairs_per_l3 is None:
        return df

    return cap_pairs_per_l3(df, max_pairs_per_l3, seed)
