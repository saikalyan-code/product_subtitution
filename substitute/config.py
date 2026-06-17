"""Configuration loading."""

import os
from pathlib import Path

import yaml
from dotenv import load_dotenv

from substitute.constants import DEFAULT_EMBEDDING_MODEL, ROOT


def load_config(path: str | Path | None = None) -> dict:
    load_dotenv(ROOT / ".env")
    cfg_path = Path(path) if path else ROOT / "config.yaml"
    with open(cfg_path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    cfg["data"]["catalog_path"] = os.getenv("CATALOG_PATH", cfg["data"]["catalog_path"])
    cfg["data"]["search_path"] = os.getenv("SEARCH_PATH", cfg["data"]["search_path"])
    cfg.setdefault("model", {})
    m = cfg["model"]
    m.setdefault("path", "artifacts/model.joblib")
    m.setdefault("min_text_sim", 0.7)
    m.setdefault("max_pairs_per_l3", 100)
    m.setdefault("test_size", 0.2)
    m.setdefault("random_state", 42)
    m.setdefault("embedding_model", DEFAULT_EMBEDDING_MODEL)
    m.setdefault("embedding_batch_size", 256)
    m.setdefault("cache_dir", "artifacts/cache")
    m.setdefault("force_rebuild", False)
    m.setdefault("refresh_pairs", False)
    m.setdefault("hard_neg_per_l3", 25)
    m.setdefault("hard_neg_max_text_sim", 0.4)
    m.setdefault("hard_neg_lookalike_per_l3", 15)
    m.setdefault("label_scheme", "v2")
    m.setdefault("label_pos_min_co_nav", 2)
    m.setdefault("label_pos_min_co_nav_share", 0.08)
    m.setdefault("label_pos_catalog_text_sim", 0.65)
    m.setdefault("label_pos_catalog_pkg", 0.8)
    m.setdefault("label_pos_catalog_price", 0.35)
    m.setdefault("label_neg_low_text_sim", 0.5)
    m.setdefault("label_neg_lookalike_text_sim", 0.55)
    m.setdefault("label_neg_lookalike_max_pkg", 0.6)
    m.setdefault("label_neg_lookalike_max_price", 0.25)
    m.setdefault("max_cross_l3_neg_ratio", 2.0)
    m.setdefault("classifier", "decision_tree")
    m.setdefault("rf_n_estimators", 100)
    m.setdefault("rf_max_depth", 12)
    m.setdefault("dt_max_depth", 8)
    m.setdefault("dt_min_samples_leaf", 20)
    return cfg
