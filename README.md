# Product Substitute — Assignment

## Files

| File | Purpose |
|------|---------|
| `substitute.py` | Load data, train model, evaluate on search split |
| `eda.py` | Simple stats (taxonomy, co-nav, same L3 pairs) |
| `run.py` | Train on your CSVs (splits search data train/test) |
| `config.yaml` | CSV paths + model settings |

## Setup

Point to your real CSVs via **one** of:

1. **`config.yaml`** (default):
   ```yaml
   data:
     catalog_path: "data/product_catalog.csv"
     search_path: "data/search_data.csv"
   ```

2. **`.env`** (copy from `.env.example`)

3. **CLI flags**:
   ```bash
   python run.py --catalog "D:\path\product_catalog.csv" --search "D:\path\search_data.csv"
   ```

## Run

```bash
pip install -r requirements.txt
python run.py
```

This will:
1. Load `product_catalog.csv` + `search_data.csv`
2. **Build or load cached features** (`co_nav`, `l3_map`, `attrs`, `embeddings`) — first run is slow, later runs are fast
3. Split **search rows** 80/20 into train / test
4. Train logistic model on train pairs
5. Print test metrics and save `artifacts/eval/eval_summary.json`

Cache lives in `artifacts/cache/<hash>/`. Rebuild with `python run.py --rebuild` or set `force_rebuild: true` in config. Cache auto-invalidates when CSV files or embedding model change.

`python run.py` trains; `python evaluate.py` evaluates test data only.

## Evaluate (test split only)

```bash
python evaluate.py
python evaluate.py --examples 15 --catalog path/to/catalog.csv --search path/to/search.csv
```

Outputs:
- Test metrics (AUC, precision, recall, F1) on held-out 20% search pairs
- Random examples with **substitute score**, **confidence score**, **explanation**
- Saves `artifacts/eval/eval_test_only.json`

Requires a trained model (`python run.py` first).
