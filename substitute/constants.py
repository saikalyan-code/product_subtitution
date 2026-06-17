"""Shared constants and paths."""

from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
ARTIFACTS = ROOT / "artifacts"
DEFAULT_EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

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
