"""Co-navigation, product attributes, and L3 activity."""

import numpy as np
import pandas as pd

from substitute.features.embeddings import build_embeddings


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


def build_l3_activity(search: pd.DataFrame) -> dict[str, float]:
    clicks = search.groupby("previous_category_level3")["count"].sum()
    if clicks.empty:
        return {}
    cap = float(clicks.quantile(0.9)) or 1.0
    return {l3: min(1.0, cnt / cap) for l3, cnt in clicks.items()}
