"""Optional synthetic demo data."""

import numpy as np
import pandas as pd

from substitute.data.loaders import resolve_path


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
    out_cat, out_search = resolve_path(catalog_path), resolve_path(search_path)
    out_cat.parent.mkdir(parents=True, exist_ok=True)
    catalog.to_csv(out_cat, index=False)
    pd.DataFrame(search_rows).to_csv(out_search, index=False)
    print(f"Wrote {len(catalog)} products, {len(search_rows)} search rows")
