"""Train on catalog + search CSVs. Splits search data into train/test."""

import argparse

from substitute import load_catalog, load_config, load_search, train


def _apply_paths(cfg: dict, catalog: str | None, search: str | None) -> dict:
    if catalog:
        cfg["data"]["catalog_path"] = catalog
    if search:
        cfg["data"]["search_path"] = search
    return cfg


def main():
    parser = argparse.ArgumentParser(
        description="Train substitute model (splits search_data into train/test)",
    )
    parser.add_argument("--catalog", default=None, help="Path to product_catalog CSV")
    parser.add_argument("--search", default=None, help="Path to search_data CSV")
    parser.add_argument("--rebuild", action="store_true",
                        help="Full rebuild: embeddings + attrs + pairs (~12+ min)")
    parser.add_argument("--rebuild-pairs", action="store_true",
                        help="Rebuild attrs and pairs only; reuse cached embeddings")
    args = parser.parse_args()

    cfg = _apply_paths(load_config(), args.catalog, args.search)
    if args.rebuild and args.rebuild_pairs:
        parser.error("Use only one of --rebuild or --rebuild-pairs")
    if args.rebuild:
        cfg["model"]["force_rebuild"] = True
    elif args.rebuild_pairs:
        cfg["model"]["refresh_pairs"] = True
    catalog_path = cfg["data"]["catalog_path"]
    search_path = cfg["data"]["search_path"]
    print(f"Catalog: {catalog_path}")
    print(f"Search:  {search_path}")

    catalog = load_catalog(catalog_path)
    search = load_search(search_path)
    print(f"Loaded {len(catalog):,} products, {len(search):,} search rows")

    train(catalog, search, cfg)


if __name__ == "__main__":
    main()
