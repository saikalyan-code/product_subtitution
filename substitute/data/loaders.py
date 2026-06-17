"""CSV loaders and path helpers."""

from pathlib import Path

import pandas as pd

from substitute.constants import CATALOG_COLS, ROOT, SEARCH_COLS


def norm_product_id(x) -> str:
    """68177431.0 (float CSV) -> 68177431 to match catalog ids."""
    s = str(x).strip()
    if s.endswith(".0"):
        try:
            return str(int(float(s)))
        except ValueError:
            pass
    return s


def resolve_path(p: str) -> Path:
    path = Path(p)
    return path if path.is_absolute() else ROOT / path


def load_catalog(path: str) -> pd.DataFrame:
    df = pd.read_csv(resolve_path(path))
    missing = [c for c in CATALOG_COLS if c not in df.columns]
    if missing:
        raise ValueError(f"catalog missing columns: {missing}")
    df["product_id"] = df["product_id"].map(norm_product_id)
    df["product_description"] = df["product_description"].fillna(df["product_title"])
    for col in ("package_size", "list_price"):
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    return df.drop_duplicates("product_id").reset_index(drop=True)


def load_search(path: str) -> pd.DataFrame:
    df = pd.read_csv(resolve_path(path))
    missing = [c for c in SEARCH_COLS if c not in df.columns]
    if missing:
        raise ValueError(f"search missing columns: {missing}")
    df["previous_product_id"] = df["previous_product_id"].map(norm_product_id)
    df["next_product_id"] = df["next_product_id"].map(norm_product_id)
    df["count"] = pd.to_numeric(df["count"], errors="coerce").fillna(1).astype(int)
    return df[df["previous_product_id"] != df["next_product_id"]].reset_index(drop=True)
