"""Feature and pair caching."""

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import joblib
import pandas as pd
from sklearn.model_selection import train_test_split

from substitute.constants import FEATURE_VERSION
from substitute.data.loaders import resolve_path
from substitute.data.prep import build_co_nav, build_l3_map, build_product_attrs
from substitute.features.embeddings import build_embeddings
from substitute.labels.weak import build_training_pairs, label_config


def file_fingerprint(path: str) -> str:
    p = resolve_path(path)
    if not p.exists():
        raise FileNotFoundError(f"Data file not found: {p}")
    st = p.stat()
    return f"{st.st_size}:{int(st.st_mtime)}"


def cache_key(cfg: dict) -> str:
    raw = "|".join([
        str(resolve_path(cfg["data"]["catalog_path"])),
        file_fingerprint(cfg["data"]["catalog_path"]),
        str(resolve_path(cfg["data"]["search_path"])),
        file_fingerprint(cfg["data"]["search_path"]),
        cfg["model"]["embedding_model"],
    ])
    return hashlib.sha256(raw.encode()).hexdigest()[:16]


def cache_dir(cfg: dict) -> Path:
    return resolve_path(cfg["model"]["cache_dir"]) / cache_key(cfg)


def write_feature_cache(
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
        "catalog_path": str(resolve_path(cfg["data"]["catalog_path"])),
        "search_path": str(resolve_path(cfg["data"]["search_path"])),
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
    cache = cache_dir(cfg)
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
        write_feature_cache(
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
    write_feature_cache(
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


def split_cache_path(cfg: dict) -> Path:
    m = cfg["model"]
    tag = (
        f"rs{m['random_state']}_ts{m['test_size']}_l3{m['max_pairs_per_l3']}"
        f"_lbl{m.get('label_scheme', 'v2')}_{FEATURE_VERSION}"
        f"_hn{m['hard_neg_per_l3']}_hl{m.get('hard_neg_lookalike_per_l3', 15)}"
        f"_xr{int(float(m.get('max_cross_l3_neg_ratio', 2)) * 10)}"
    )
    return cache_dir(cfg) / f"split_{tag}"


def prepare_split_pairs(
    catalog: pd.DataFrame,
    search: pd.DataFrame,
    prep: dict[str, object],
    cfg: dict,
    force: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict, dict]:
    """Build or load cached labeled train/test pairs from search split."""
    mcfg = cfg["model"]
    scache = split_cache_path(cfg)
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
    lc = label_config(mcfg)
    pair_kw = {
        "label_cfg": lc,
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
