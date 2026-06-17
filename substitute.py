"""Load data, train substitute model, score pairs, evaluate."""

from __future__ import annotations

import hashlib
import json
import os
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import yaml
from dotenv import load_dotenv
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent
ARTIFACTS = ROOT / "artifacts"
DEFAULT_EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
_embedder_cache: dict[str, object] = {}

CATALOG_COLS = [
    "product_id", "product_title", "manufacturer_name", "brand_name",
    "category", "subcategory", "category_level3_name", "product_description",
    "package_size", "package_unit", "catalog_number", "list_price",
]
SEARCH_COLS = [
    "user_id", "search_term", "previous_product_id", "previous_product_viewed",
    "previous_category", "previous_subcategory", "previous_category_level3",
    "previous_manufacturer", "previous_brand", "previous_list_price",
    "next_product_id", "next_product_viewed", "next_category", "next_subcategory",
    "next_category_level3", "next_manufacturer", "next_brand", "next_list_price",
    "count",
]
FEATURE_NAMES = [
    "text_sim", "package_size_ratio", "package_unit_match", "price_ratio",
    "same_manufacturer", "same_brand", "log_co_nav_count", "co_nav_share",
    "reverse_co_nav_log", "spec_alignment", "both_in_catalog", "subcategory_match",
]
FEATURE_VERSION = "v3"


def load_config(path: str | Path | None = None) -> dict:
    load_dotenv(ROOT / ".env")
    cfg_path = Path(path) if path else ROOT / "config.yaml"
    with open(cfg_path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    cfg["data"]["catalog_path"] = os.getenv("CATALOG_PATH", cfg["data"]["catalog_path"])
    cfg["data"]["search_path"] = os.getenv("SEARCH_PATH", cfg["data"]["search_path"])
    cfg.setdefault("model", {})
    cfg["model"].setdefault("path", "artifacts/model.joblib")
    cfg["model"].setdefault("min_text_sim", 0.7)
    cfg["model"].setdefault("max_pairs_per_l3", 100)
    cfg["model"].setdefault("test_size", 0.2)
    cfg["model"].setdefault("random_state", 42)
    cfg["model"].setdefault("embedding_model", DEFAULT_EMBEDDING_MODEL)
    cfg["model"].setdefault("embedding_batch_size", 256)
    cfg["model"].setdefault("cache_dir", "artifacts/cache")
    cfg["model"].setdefault("force_rebuild", False)
    cfg["model"].setdefault("refresh_pairs", False)
    cfg["model"].setdefault("hard_neg_per_l3", 25)
    cfg["model"].setdefault("hard_neg_max_text_sim", 0.4)
    cfg["model"].setdefault("hard_neg_lookalike_per_l3", 15)
    cfg["model"].setdefault("label_scheme", "v2")
    cfg["model"].setdefault("label_pos_min_co_nav", 2)
    cfg["model"].setdefault("label_pos_min_co_nav_share", 0.08)
    cfg["model"].setdefault("label_pos_catalog_text_sim", 0.65)
    cfg["model"].setdefault("label_pos_catalog_pkg", 0.8)
    cfg["model"].setdefault("label_pos_catalog_price", 0.35)
    cfg["model"].setdefault("label_neg_low_text_sim", 0.5)
    cfg["model"].setdefault("label_neg_lookalike_text_sim", 0.55)
    cfg["model"].setdefault("label_neg_lookalike_max_pkg", 0.6)
    cfg["model"].setdefault("label_neg_lookalike_max_price", 0.25)
    cfg["model"].setdefault("max_cross_l3_neg_ratio", 2.0)
    cfg["model"].setdefault("classifier", "decision_tree")
    cfg["model"].setdefault("rf_n_estimators", 100)
    cfg["model"].setdefault("rf_max_depth", 12)
    cfg["model"].setdefault("xgb_n_estimators", 100)
    cfg["model"].setdefault("xgb_max_depth", 5)
    cfg["model"].setdefault("xgb_learning_rate", 0.1)
    cfg["model"].setdefault("xgb_subsample", 0.8)
    cfg["model"].setdefault("xgb_colsample_bytree", 0.8)
    cfg["model"].setdefault("dt_max_depth", 8)
    cfg["model"].setdefault("dt_min_samples_leaf", 20)
    return cfg


def _get_embedder(model_name: str):
    if model_name not in _embedder_cache:
        from sentence_transformers import SentenceTransformer
        _embedder_cache[model_name] = SentenceTransformer(model_name)
    return _embedder_cache[model_name]


def _product_text(attrs: dict[str, dict], pid: str) -> str:
    a = attrs.get(pid, {})
    return f"{a.get('title', '')} {a.get('description', '')}".strip()


def _embedding_sim(
    a: str,
    b: str,
    attrs: dict[str, dict],
    embeddings: dict[str, np.ndarray],
    model_name: str,
) -> float:
    if a in embeddings and b in embeddings:
        sim = float(np.dot(embeddings[a], embeddings[b]))
        return 0.0 if np.isnan(sim) else sim
    embedder = _get_embedder(model_name)
    ta, tb = _product_text(attrs, a), _product_text(attrs, b)
    if not ta or not tb:
        return 0.0
    va, vb = embedder.encode([ta, tb], normalize_embeddings=True)
    sim = float(np.dot(va, vb))
    return 0.0 if np.isnan(sim) else sim


def _norm_product_id(x) -> str:
    """68177431.0 (float CSV) -> 68177431 to match catalog ids."""
    s = str(x).strip()
    if s.endswith(".0"):
        try:
            return str(int(float(s)))
        except ValueError:
            pass
    return s


def _resolve(p: str) -> Path:
    path = Path(p)
    return path if path.is_absolute() else ROOT / path


def load_catalog(path: str) -> pd.DataFrame:
    df = pd.read_csv(_resolve(path))
    missing = [c for c in CATALOG_COLS if c not in df.columns]
    if missing:
        raise ValueError(f"catalog missing columns: {missing}")
    df["product_id"] = df["product_id"].map(_norm_product_id)
    df["product_description"] = df["product_description"].fillna(df["product_title"])
    for col in ("package_size", "list_price"):
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    return df.drop_duplicates("product_id").reset_index(drop=True)


def load_search(path: str) -> pd.DataFrame:
    df = pd.read_csv(_resolve(path))
    missing = [c for c in SEARCH_COLS if c not in df.columns]
    if missing:
        raise ValueError(f"search missing columns: {missing}")
    df["previous_product_id"] = df["previous_product_id"].map(_norm_product_id)
    df["next_product_id"] = df["next_product_id"].map(_norm_product_id)
    df["count"] = pd.to_numeric(df["count"], errors="coerce").fillna(1).astype(int)
    return df[df["previous_product_id"] != df["next_product_id"]].reset_index(drop=True)


# ---------------------------------------------------------------------------
# Data prep
# ---------------------------------------------------------------------------

def build_co_nav(search: pd.DataFrame) -> tuple[pd.DataFrame, dict[tuple[str, str], int], dict[str, int]]:
    edges = (
        search.groupby(["previous_product_id", "next_product_id"], as_index=False)["count"]
        .sum()
    )
    meta = (
        search.groupby(["previous_product_id", "next_product_id"], as_index=False)
        .first()[
            ["previous_product_id", "next_product_id",
             "previous_category_level3", "next_category_level3"]
        ]
    )
    edges = edges.merge(meta, on=["previous_product_id", "next_product_id"])
    out_totals = search.groupby("previous_product_id")["count"].sum().to_dict()
    pair_counts = {
        (r.previous_product_id, r.next_product_id): int(r.count)
        for r in edges.itertuples()
    }
    return edges, pair_counts, out_totals


def build_l3_map(catalog: pd.DataFrame, search: pd.DataFrame) -> dict[str, str]:
    l3 = catalog.set_index("product_id")["category_level3_name"].to_dict()
    for prefix in ("previous", "next"):
        pid_col = f"{prefix}_product_id"
        l3_col = f"{prefix}_category_level3"
        for pid, grp in search.groupby(pid_col)[l3_col]:
            pid = str(pid).strip()
            if pid not in l3 or pd.isna(l3.get(pid)):
                l3[pid] = grp.mode().iloc[0] if len(grp.mode()) else grp.iloc[0]
    return l3


def build_product_attrs(catalog: pd.DataFrame, search: pd.DataFrame) -> dict[str, dict]:
    attrs: dict[str, dict] = {}
    for row in catalog.itertuples():
        attrs[row.product_id] = {
            "title": row.product_title,
            "description": row.product_description,
            "manufacturer": row.manufacturer_name,
            "brand": row.brand_name,
            "category": row.category,
            "subcategory": row.subcategory,
            "l3": row.category_level3_name,
            "package_size": row.package_size,
            "package_unit": row.package_unit,
            "list_price": row.list_price,
            "in_catalog": 1.0,
        }

    def _fill_from_search(pid: str, prefix: str) -> None:
        if pid in attrs and attrs[pid].get("package_size") is not None:
            return
        sub = search[search[f"{prefix}_product_id"] == pid]
        if sub.empty:
            return
        r = sub.iloc[0]
        attrs.setdefault(pid, {"in_catalog": 0.0})
        attrs[pid].update({
            "title": attrs[pid].get("title") or r[f"{prefix}_product_viewed"],
            "description": attrs[pid].get("description") or r[f"{prefix}_product_viewed"],
            "manufacturer": attrs[pid].get("manufacturer") or r[f"{prefix}_manufacturer"],
            "brand": attrs[pid].get("brand") or r[f"{prefix}_brand"],
            "category": attrs[pid].get("category") or r[f"{prefix}_category"],
            "subcategory": attrs[pid].get("subcategory") or r[f"{prefix}_subcategory"],
            "l3": attrs[pid].get("l3") or r[f"{prefix}_category_level3"],
            "list_price": attrs[pid].get("list_price") or r[f"{prefix}_list_price"],
        })
        if "in_catalog" not in attrs[pid]:
            attrs[pid]["in_catalog"] = 0.0

    for pid in search["previous_product_id"].unique():
        _fill_from_search(pid, "previous")
    for pid in search["next_product_id"].unique():
        _fill_from_search(pid, "next")
    return attrs


def build_embeddings(
    catalog: pd.DataFrame,
    attrs: dict[str, dict],
    model_name: str,
    batch_size: int = 256,
) -> tuple[str, dict[str, np.ndarray]]:
    texts, pids = [], []
    seen: set[str] = set()
    for pid, a in attrs.items():
        text = _product_text(attrs, pid)
        if text and pid not in seen:
            texts.append(text)
            pids.append(pid)
            seen.add(pid)
    for row in catalog.itertuples():
        if row.product_id not in seen:
            texts.append(f"{row.product_title} {row.product_description}")
            pids.append(row.product_id)
            seen.add(row.product_id)

    print(f"Encoding {len(texts):,} product texts with {model_name}...")
    embedder = _get_embedder(model_name)
    matrix = embedder.encode(texts, batch_size=batch_size, show_progress_bar=True, normalize_embeddings=True)
    embeddings = {pid: matrix[i] for i, pid in enumerate(pids)}
    return model_name, embeddings


def _file_fingerprint(path: str) -> str:
    p = _resolve(path)
    if not p.exists():
        raise FileNotFoundError(f"Data file not found: {p}")
    st = p.stat()
    return f"{st.st_size}:{int(st.st_mtime)}"


def _cache_key(cfg: dict) -> str:
    raw = "|".join([
        str(_resolve(cfg["data"]["catalog_path"])),
        _file_fingerprint(cfg["data"]["catalog_path"]),
        str(_resolve(cfg["data"]["search_path"])),
        _file_fingerprint(cfg["data"]["search_path"]),
        cfg["model"]["embedding_model"],
    ])
    return hashlib.sha256(raw.encode()).hexdigest()[:16]


def _cache_dir(cfg: dict) -> Path:
    return _resolve(cfg["model"]["cache_dir"]) / _cache_key(cfg)


def _write_feature_cache(
    cache: Path,
    cfg: dict,
    *,
    l3_map: dict,
    attrs: dict,
    embeddings: dict,
    embedding_model: str,
    edges: pd.DataFrame,
    pair_counts: dict,
    out_totals: dict,
    catalog: pd.DataFrame,
    search: pd.DataFrame,
) -> None:
    cache.mkdir(parents=True, exist_ok=True)
    joblib.dump(l3_map, cache / "l3_map.joblib")
    joblib.dump(attrs, cache / "attrs.joblib")
    joblib.dump(embeddings, cache / "embeddings.joblib")
    joblib.dump(edges, cache / "edges.joblib")
    joblib.dump(pair_counts, cache / "pair_counts.joblib")
    joblib.dump(out_totals, cache / "out_totals.joblib")
    meta = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "catalog_path": str(_resolve(cfg["data"]["catalog_path"])),
        "search_path": str(_resolve(cfg["data"]["search_path"])),
        "embedding_model": embedding_model,
        "n_products": len(catalog),
        "n_search_rows": len(search),
        "n_embeddings": len(embeddings),
        "n_edges": len(edges),
    }
    with open(cache / "ready.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)


def prepare_data(
    catalog: pd.DataFrame,
    search: pd.DataFrame,
    cfg: dict,
    force: bool = False,
    refresh_features: bool = False,
) -> dict[str, object]:
    """
    Build or load cached: co_nav (full search), l3_map, attrs, embeddings.
    Cache invalidates automatically when catalog/search files or embedding model change.
    refresh_features: rebuild attrs/co-nav/l3_map and reuse cached embeddings if present.
    """
    cache = _cache_dir(cfg)
    marker = cache / "ready.json"
    mcfg = cfg["model"]
    embeddings_path = cache / "embeddings.joblib"

    if not force and not refresh_features and marker.exists():
        with open(marker, encoding="utf-8") as f:
            meta = json.load(f)
        print(f"Loading cached features -> {cache}")
        print(
            f"  built {meta['created_at']} | "
            f"{meta['n_products']:,} products | {meta['n_embeddings']:,} embeddings | "
            f"{meta['n_edges']:,} co-nav edges"
        )
        return {
            "l3_map": joblib.load(cache / "l3_map.joblib"),
            "attrs": joblib.load(cache / "attrs.joblib"),
            "embedding_model": meta["embedding_model"],
            "embeddings": joblib.load(cache / "embeddings.joblib"),
            "edges": joblib.load(cache / "edges.joblib"),
            "pair_counts": joblib.load(cache / "pair_counts.joblib"),
            "out_totals": joblib.load(cache / "out_totals.joblib"),
        }

    if refresh_features and not force and marker.exists() and embeddings_path.exists():
        with open(marker, encoding="utf-8") as f:
            meta = json.load(f)
        print(f"Refreshing features (reusing cached embeddings) -> {cache}")
        edges, pair_counts, out_totals = build_co_nav(search)
        l3_map = build_l3_map(catalog, search)
        attrs = build_product_attrs(catalog, search)
        embeddings = joblib.load(embeddings_path)
        embedding_model = meta["embedding_model"]
        _write_feature_cache(
            cache, cfg,
            l3_map=l3_map, attrs=attrs, embeddings=embeddings,
            embedding_model=embedding_model, edges=edges,
            pair_counts=pair_counts, out_totals=out_totals,
            catalog=catalog, search=search,
        )
        print(f"  refreshed attrs/co-nav | reused {len(embeddings):,} embeddings")
        return {
            "l3_map": l3_map,
            "attrs": attrs,
            "embedding_model": embedding_model,
            "embeddings": embeddings,
            "edges": edges,
            "pair_counts": pair_counts,
            "out_totals": out_totals,
        }

    print("Building features (first run — saved to cache for next time)...")
    edges, pair_counts, out_totals = build_co_nav(search)
    l3_map = build_l3_map(catalog, search)
    attrs = build_product_attrs(catalog, search)
    embedding_model, embeddings = build_embeddings(
        catalog, attrs, mcfg["embedding_model"], mcfg["embedding_batch_size"],
    )
    _write_feature_cache(
        cache, cfg,
        l3_map=l3_map, attrs=attrs, embeddings=embeddings,
        embedding_model=embedding_model, edges=edges,
        pair_counts=pair_counts, out_totals=out_totals,
        catalog=catalog, search=search,
    )
    print(f"Saved feature cache -> {cache}")

    return {
        "l3_map": l3_map,
        "attrs": attrs,
        "embedding_model": embedding_model,
        "embeddings": embeddings,
        "edges": edges,
        "pair_counts": pair_counts,
        "out_totals": out_totals,
    }


def build_l3_activity(search: pd.DataFrame) -> dict[str, float]:
    clicks = search.groupby("previous_category_level3")["count"].sum()
    if clicks.empty:
        return {}
    cap = float(clicks.quantile(0.9)) or 1.0
    return {l3: min(1.0, cnt / cap) for l3, cnt in clicks.items()}


def _is_valid_number(x) -> bool:
    if x is None or (isinstance(x, str) and not str(x).strip()):
        return False
    try:
        v = float(x)
        return not (np.isnan(v) or np.isinf(v))
    except (TypeError, ValueError):
        return False


def _safe_ratio(a: float | None, b: float | None) -> float:
    if not _is_valid_number(a) or not _is_valid_number(b):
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
    pkg_ratio = _safe_ratio(pa.get("package_size"), pb.get("package_size"))
    price_ratio = _safe_ratio(pa.get("list_price"), pb.get("list_price"))
    sub_a = str(pa.get("subcategory", "")).strip()
    sub_b = str(pb.get("subcategory", "")).strip()

    return {
        "text_sim": _embedding_sim(a, b, attrs, embeddings, embedding_model),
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
            _is_valid_number(pa.get("package_size")) and _is_valid_number(pb.get("package_size"))
        ),
        "has_price": float(
            _is_valid_number(pa.get("list_price")) and _is_valid_number(pb.get("list_price"))
        ),
    }


def _feature_matrix(pairs: pd.DataFrame) -> np.ndarray:
    X = pairs[FEATURE_NAMES].astype(float).fillna(0.0)
    if X.isna().any().any():
        bad = X.columns[X.isna().any()].tolist()
        raise ValueError(f"NaN features remain after cleanup: {bad}")
    return X.values


def features_to_array(feats: dict[str, float]) -> np.ndarray:
    row = [float(feats.get(n, 0.0) or 0.0) for n in FEATURE_NAMES]
    arr = np.array([row], dtype=float)
    return np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)


def _split_cache_path(cfg: dict) -> Path:
    m = cfg["model"]
    tag = (
        f"rs{m['random_state']}_ts{m['test_size']}_l3{m['max_pairs_per_l3']}"
        f"_lbl{m.get('label_scheme', 'v2')}_{FEATURE_VERSION}"
        f"_hn{m['hard_neg_per_l3']}_hl{m.get('hard_neg_lookalike_per_l3', 15)}"
        f"_xr{int(float(m.get('max_cross_l3_neg_ratio', 2)) * 10)}"
    )
    return _cache_dir(cfg) / f"split_{tag}"


def prepare_split_pairs(
    catalog: pd.DataFrame,
    search: pd.DataFrame,
    prep: dict[str, object],
    cfg: dict,
    force: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict, dict]:
    """Build or load cached labeled train/test pairs from search split."""
    mcfg = cfg["model"]
    scache = _split_cache_path(cfg)
    marker = scache / "ready.json"

    if not force and marker.exists():
        with open(marker, encoding="utf-8") as f:
            meta = json.load(f)
        print(f"Loading cached train/test pairs -> {scache}")
        print(f"  {meta['n_train_pairs']:,} train pairs | {meta['n_test_pairs']:,} test pairs")
        return (
            joblib.load(scache / "pairs_train.joblib"),
            joblib.load(scache / "pairs_test.joblib"),
            joblib.load(scache / "edges_test.joblib"),
            joblib.load(scache / "pc_test.joblib"),
            joblib.load(scache / "out_test.joblib"),
        )

    l3_map = prep["l3_map"]
    attrs = prep["attrs"]
    embeddings = prep["embeddings"]
    embedding_model = prep["embedding_model"]

    train_search, test_search = train_test_split(
        search,
        test_size=mcfg["test_size"],
        random_state=mcfg["random_state"],
    )
    train_search = train_search.reset_index(drop=True)
    test_search = test_search.reset_index(drop=True)
    print(f"Search split: {len(train_search):,} train rows, {len(test_search):,} test rows")

    edges_train, pc_train, out_train = build_co_nav(train_search)
    edges_test, pc_test, out_test = build_co_nav(test_search)

    print("Building labeled pairs (saved to cache for next time)...")
    label_cfg = _label_config(mcfg)
    pair_kw = {
        "label_cfg": label_cfg,
        "hard_neg_max_text_sim": mcfg["hard_neg_max_text_sim"],
    }
    pairs_train = build_training_pairs(
        edges_train, attrs, pc_train, out_train, embeddings, embedding_model, l3_map,
        catalog=catalog,
        max_pairs_per_l3=mcfg["max_pairs_per_l3"],
        hard_neg_per_l3=mcfg["hard_neg_per_l3"],
        hard_neg_lookalike_per_l3=mcfg.get("hard_neg_lookalike_per_l3", 15),
        max_cross_l3_neg_ratio=mcfg.get("max_cross_l3_neg_ratio", 2.0),
        seed=mcfg["random_state"],
        **pair_kw,
    )
    pairs_test = build_training_pairs(
        edges_test, attrs, pc_test, out_test, embeddings, embedding_model, l3_map,
        max_pairs_per_l3=None,
        hard_neg_per_l3=0,
        hard_neg_lookalike_per_l3=0,
        max_cross_l3_neg_ratio=None,
        seed=mcfg["random_state"],
        **pair_kw,
    )

    scache.mkdir(parents=True, exist_ok=True)
    joblib.dump(pairs_train, scache / "pairs_train.joblib")
    joblib.dump(pairs_test, scache / "pairs_test.joblib")
    joblib.dump(edges_test, scache / "edges_test.joblib")
    joblib.dump(pc_test, scache / "pc_test.joblib")
    joblib.dump(out_test, scache / "out_test.joblib")
    meta = {
        "n_train_pairs": len(pairs_train),
        "n_test_pairs": len(pairs_test),
        "n_train_hard_neg": int(pairs_train["hard_neg"].sum()) if "hard_neg" in pairs_train.columns else 0,
        "search_train_rows": len(train_search),
        "search_test_rows": len(test_search),
    }
    with open(marker, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    print(f"Saved pair cache -> {scache}")

    return pairs_train, pairs_test, edges_test, pc_test, out_test


def compute_confidence(feats: dict[str, float], l3: str, l3_activity: dict[str, float]) -> float:
    co_nav_support = min(1.0, feats["co_nav_count"] / 3.0)
    coverage = np.mean([feats["has_description"], feats["has_package"], feats["has_price"]])
    spec_agreement = np.mean([
        feats["package_size_ratio"], feats["price_ratio"], feats["package_unit_match"],
    ])
    l3_act = l3_activity.get(l3, 0.0)
    score = 0.35 * co_nav_support + 0.25 * coverage + 0.25 * spec_agreement + 0.15 * l3_act
    return float(np.clip(score, 0.0, 1.0))


# ---------------------------------------------------------------------------
# Weak labels + training
# ---------------------------------------------------------------------------

def _label_config(mcfg: dict) -> dict:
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


def _weak_label(same_l3: bool, feats: dict[str, float], lc: dict) -> int | None:
    """1=substitute, 0=not, None=ambiguous (skip).

    Positive: same L3 + behavioral substitute signal OR catalog+behavior alignment.
    Negative: cross-L3, or same-L3 but spec/behavior says not interchangeable.
    """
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


def _products_by_l3(catalog: pd.DataFrame) -> dict[str, list[str]]:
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
    for l3, pids in _products_by_l3(catalog).items():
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
            if _embedding_sim(a, b, attrs, embeddings, embedding_model) >= max_text_sim:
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

    for l3, pids in _products_by_l3(catalog).items():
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


def _subsample_cross_l3_negatives(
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


def _cap_pairs_per_l3(df: pd.DataFrame, max_pairs_per_l3: int, seed: int) -> pd.DataFrame:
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
    lc = label_cfg or _label_config({})
    rows = []
    for r in edges.itertuples():
        a, b = r.previous_product_id, r.next_product_id
        same_l3 = r.previous_category_level3 == r.next_category_level3
        feats = pair_features(a, b, attrs, pair_counts, out_totals, embeddings, embedding_model)
        label = _weak_label(same_l3, feats, lc)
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
        df = _subsample_cross_l3_negatives(df, max_cross_l3_neg_ratio, seed)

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

    return _cap_pairs_per_l3(df, max_pairs_per_l3, seed)


def _build_classifier(cfg: dict) -> Pipeline:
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
    if name == "xgboost":
        from xgboost import XGBClassifier
        return Pipeline([
            ("clf", XGBClassifier(
                n_estimators=mcfg.get("xgb_n_estimators", 100),
                max_depth=mcfg.get("xgb_max_depth", 5),
                learning_rate=mcfg.get("xgb_learning_rate", 0.1),
                subsample=mcfg.get("xgb_subsample", 0.8),
                colsample_bytree=mcfg.get("xgb_colsample_bytree", 0.8),
                random_state=rs,
                eval_metric="logloss",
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
    l3_activity = build_l3_activity(search)  # fast; uses full search

    X_train = _feature_matrix(pairs_train)
    y_train = pairs_train["label"].values
    X_test = _feature_matrix(pairs_test)
    y_test = pairs_test["label"].values

    pipeline = _build_classifier(cfg)
    print(f"Classifier: {mcfg.get('classifier', 'decision_tree')}")
    if mcfg.get("classifier") == "xgboost":
        n_pos = int((y_train == 1).sum())
        n_neg = int((y_train == 0).sum())
        if n_pos > 0:
            pipeline.named_steps["clf"].set_params(scale_pos_weight=n_neg / n_pos)
    pipeline.fit(X_train, y_train)

    train_proba = pipeline.predict_proba(X_train)[:, 1]
    decision_threshold = _tune_f1_threshold(train_proba, y_train)
    print(f"F1-tuned decision threshold (train): {decision_threshold:.2f}")

    train_metrics = _metrics(pipeline, X_train, y_train, threshold=decision_threshold)
    test_metrics = _metrics(pipeline, X_test, y_test, threshold=decision_threshold)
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

    # Ranking check on held-out same-L3 test pairs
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
    spearman = 0.0
    if len(rank_df) > 1:
        spearman = float(
            rank_df["substitute_score"].corr(np.log1p(rank_df["co_nav_count"]), method="spearman")
        )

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

    model_path = _resolve(mcfg["path"])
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
        "test_spearman_score_vs_log_co_nav": spearman,
        "top_5_test_pairs": rank_df.head(5).to_dict("records") if len(rank_df) else [],
    }
    with open(eval_dir / "eval_summary.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print(f"\nSaved model -> {model_path}")
    print(f"Train pairs: {len(pairs_train):,} (+{train_metrics['positives']} / -{train_metrics['negatives']})")
    print(f"Test pairs:  {len(pairs_test):,} (+{test_metrics['positives']} / -{test_metrics['negatives']})")
    _print_metrics(train_metrics, "Train (search split)")
    _print_metrics(test_metrics, "Test (search split)")
    print(f"  test spearman(score, log co-nav): {spearman:.4f}")
    print(f"Saved -> {eval_dir / 'eval_summary.json'}")
    return bundle


def _tune_f1_threshold(proba: np.ndarray, y: np.ndarray) -> float:
    best_t, best_f1 = 0.5, 0.0
    for t in np.arange(0.35, 0.76, 0.01):
        pred = (proba >= t).astype(int)
        f1 = f1_score(y, pred, zero_division=0)
        if f1 > best_f1:
            best_f1, best_t = f1, float(t)
    return best_t


def _metrics(pipeline, X, y, threshold: float = 0.5) -> dict:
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


def _print_metrics(m: dict, title: str) -> None:
    print(f"\n{title}:")
    if "decision_threshold" in m:
        print(f"  threshold: {m['decision_threshold']:.2f}")
    for k in ("auc", "avg_precision", "precision", "recall", "f1"):
        if k in m:
            print(f"  {k}: {m[k]:.4f}")


# ---------------------------------------------------------------------------
# Scoring + explanation
# ---------------------------------------------------------------------------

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
    explanation = _explain(feats, bundle, l3_a, sub_score, confidence)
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


def _feature_contributions(feats: dict, bundle: dict) -> np.ndarray:
    clf = bundle["pipeline"].named_steps["clf"]
    x = features_to_array(feats)
    scaler = bundle["pipeline"].named_steps.get("scaler")
    if scaler is not None:
        x = scaler.transform(x)
        return clf.coef_[0] * x[0]
    return clf.feature_importances_ * x[0]


def _explain(feats: dict, bundle: dict, l3: str, sub_score: float, confidence: float) -> str:
    contrib = _feature_contributions(feats, bundle)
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


def _sample_test_examples(pairs_test: pd.DataFrame, n: int, seed: int) -> pd.DataFrame:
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
    _, pairs_test, edges_test, pc_test, out_test = prepare_split_pairs(
        catalog, search, prep, cfg, force=False,
    )

    X_test = _feature_matrix(pairs_test)
    y_test = pairs_test["label"].values
    threshold = bundle.get("decision_threshold", 0.5)
    test_metrics = _metrics(bundle["pipeline"], X_test, y_test, threshold=threshold)
    test_metrics.update({
        "pairs": int(len(pairs_test)),
        "positives": int((pairs_test["label"] == 1).sum()),
        "negatives": int((pairs_test["label"] == 0).sum()),
    })

    same_l3_test = edges_test[
        edges_test["previous_category_level3"] == edges_test["next_category_level3"]
    ]
    spearman = 0.0
    if len(same_l3_test) > 1:
        scores = []
        for r in same_l3_test.itertuples():
            feats = pair_features(
                r.previous_product_id, r.next_product_id,
                bundle["attrs"], pc_test, out_test,
                bundle["embeddings"], bundle["embedding_model"],
            )
            sc = float(bundle["pipeline"].predict_proba(features_to_array(feats))[0, 1])
            scores.append(sc)
        spearman = float(
            pd.Series(scores, index=same_l3_test.index).corr(
                np.log1p(same_l3_test["count"]), method="spearman"
            )
        )

    samples = _sample_test_examples(pairs_test, n_examples, mcfg["random_state"])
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
        "test_spearman_same_l3": spearman,
        "random_examples": examples,
    }

    eval_dir = ARTIFACTS / "eval"
    eval_dir.mkdir(parents=True, exist_ok=True)
    with open(eval_dir / "eval_test_only.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print(f"\nTest-only evaluation ({len(pairs_test):,} pairs)")
    _print_metrics(test_metrics, "Test metrics")
    print(f"  spearman(same-L3 score vs log co-nav): {spearman:.4f}")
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


def load_model(path: str | None = None, cfg: dict | None = None) -> dict:
    if cfg is None:
        cfg = load_config()
    p = path or cfg["model"]["path"]
    bundle = joblib.load(_resolve(p))
    if "embeddings" not in bundle:
        raise ValueError("Saved model uses old TF-IDF text features — retrain: python run.py train")
    return bundle


# ---------------------------------------------------------------------------
# Synthetic data (optional demo)
# ---------------------------------------------------------------------------

def generate_synthetic_data(
    catalog_path: str = "data/catalog.csv",
    search_path: str = "data/search.csv",
    n_products: int = 300,
    n_rows: int = 5000,
    seed: int = 42,
) -> None:
    rng = np.random.default_rng(seed)
    tax = [
        {"category": f"CAT_{i:02d}", "subcategory": f"SUB_{i:02d}", "category_level3_name": f"L3_{i:03d}"}
        for i in range(1, 16)
    ]
    catalog_rows = []
    for i in range(n_products):
        t = tax[rng.integers(0, len(tax))]
        pkg = float(rng.choice([50, 100, 250]))
        catalog_rows.append({
            "product_id": f"P{i:05d}",
            "product_title": f"Item {i} {t['category_level3_name']}",
            "manufacturer_name": f"MFG_{rng.integers(1, 5):02d}",
            "brand_name": f"BRD_{rng.integers(1, 5):02d}",
            **t,
            "product_description": f"Product in {t['subcategory']}.",
            "package_size": pkg, "package_unit": "mL",
            "catalog_number": f"CN-{i}", "list_price": round(float(rng.uniform(10, 200)), 2),
        })
    catalog = pd.DataFrame(catalog_rows)
    idx = catalog.set_index("product_id")
    search_rows = []
    for _ in range(n_rows):
        prev_id = str(rng.choice(catalog["product_id"]))
        prev = idx.loc[prev_id]
        same = catalog[catalog["category_level3_name"] == prev["category_level3_name"]]
        next_id = str(rng.choice(same["product_id"])) if len(same) > 1 and rng.random() < 0.7 else str(rng.choice(catalog["product_id"]))
        nxt = idx.loc[next_id]
        search_rows.append({
            "user_id": f"U{rng.integers(1, 100):03d}", "search_term": "test",
            "previous_product_id": prev_id, "previous_product_viewed": prev["product_title"],
            "previous_category": prev["category"], "previous_subcategory": prev["subcategory"],
            "previous_category_level3": prev["category_level3_name"],
            "previous_manufacturer": prev["manufacturer_name"], "previous_brand": prev["brand_name"],
            "previous_list_price": prev["list_price"],
            "next_product_id": next_id, "next_product_viewed": nxt["product_title"],
            "next_category": nxt["category"], "next_subcategory": nxt["subcategory"],
            "next_category_level3": nxt["category_level3_name"],
            "next_manufacturer": nxt["manufacturer_name"], "next_brand": nxt["brand_name"],
            "next_list_price": nxt["list_price"],
            "count": int(rng.integers(1, 10)),
        })
    out_cat, out_search = _resolve(catalog_path), _resolve(search_path)
    out_cat.parent.mkdir(parents=True, exist_ok=True)
    catalog.to_csv(out_cat, index=False)
    pd.DataFrame(search_rows).to_csv(out_search, index=False)
    print(f"Wrote {len(catalog)} products, {len(search_rows)} search rows")
