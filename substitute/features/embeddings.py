"""Text embeddings for product similarity."""

import numpy as np

_embedder_cache: dict[str, object] = {}


def get_embedder(model_name: str):
    if model_name not in _embedder_cache:
        from sentence_transformers import SentenceTransformer
        _embedder_cache[model_name] = SentenceTransformer(model_name)
    return _embedder_cache[model_name]


def product_text(attrs: dict[str, dict], pid: str) -> str:
    a = attrs.get(pid, {})
    return f"{a.get('title', '')} {a.get('description', '')}".strip()


def embedding_sim(
    a: str,
    b: str,
    attrs: dict[str, dict],
    embeddings: dict[str, np.ndarray],
    model_name: str,
) -> float:
    if a in embeddings and b in embeddings:
        sim = float(np.dot(embeddings[a], embeddings[b]))
        return 0.0 if np.isnan(sim) else sim
    embedder = get_embedder(model_name)
    ta, tb = product_text(attrs, a), product_text(attrs, b)
    if not ta or not tb:
        return 0.0
    va, vb = embedder.encode([ta, tb], normalize_embeddings=True)
    sim = float(np.dot(va, vb))
    return 0.0 if np.isnan(sim) else sim


def build_embeddings(
    catalog,
    attrs: dict[str, dict],
    model_name: str,
    batch_size: int = 256,
) -> tuple[str, dict[str, np.ndarray]]:
    texts, pids = [], []
    seen: set[str] = set()
    for pid, a in attrs.items():
        text = product_text(attrs, pid)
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
    embedder = get_embedder(model_name)
    matrix = embedder.encode(texts, batch_size=batch_size, show_progress_bar=True, normalize_embeddings=True)
    embeddings = {pid: matrix[i] for i, pid in enumerate(pids)}
    return model_name, embeddings
