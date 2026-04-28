import pickle
import faiss
import numpy as np
from datetime import datetime
from fastembed import TextEmbedding

# -------------------------
# INIT EMBEDDING MODEL
# -------------------------
embed_model = TextEmbedding()


def embed_query(q: str):
    """
    fastembed returns generator → convert to numpy float32 vector
    """
    return np.array(list(embed_model.embed([q]))).astype("float32")


# -------------------------
# HYBRID SEARCH FUNCTION
# -------------------------
def search(query, filters=None, k=5):

    # -------------------------
    # LOAD INDEX + METADATA
    # -------------------------
    index_path = "data/faiss_index/index.faiss"
    meta_path = "data/processed/meta.pkl"
    bm25_path = "data/bm25.pkl"

    index = faiss.read_index(index_path)

    meta = pickle.load(open(meta_path, "rb"))
    bm25 = pickle.load(open(bm25_path, "rb"))

    # -------------------------
    # EMBEDDING SEARCH
    # -------------------------
    q_emb = embed_query(query)

    D, I = index.search(q_emb, k * 2)

    vector_scores = {
        idx: float(-D[0][pos])
        for pos, idx in enumerate(I[0])
    }

    bm25_scores = bm25.get_scores(query.split())

    # -------------------------
    # SAFE NORMALIZATION
    # -------------------------
    max_vec = max(vector_scores.values()) if vector_scores else 1e-9
    max_bm = max(bm25_scores) if len(bm25_scores) > 0 else 1e-9

    if max_vec == 0:
        max_vec = 1e-9

    if max_bm == 0:
        max_bm = 1e-9

    # -------------------------
    # HYBRID SCORING
    # -------------------------
    combined = {}

    for i in range(len(meta)):
        vec_score = vector_scores.get(i, 0) / max_vec
        bm_score = bm25_scores[i] / max_bm

        combined[i] = 0.7 * vec_score + 0.3 * bm_score

    # -------------------------
    # RANK RESULTS
    # -------------------------
    ranked = sorted(combined.items(), key=lambda x: x[1], reverse=True)
    results = [meta[i] for i, _ in ranked]

    # -------------------------
    # FILTERING
    # -------------------------
    if filters:

        if "source" in filters:
            results = [r for r in results if r.get("source") == filters["source"]]

        if "sentiment" in filters:
            results = [r for r in results if r.get("sentiment") == filters["sentiment"]]

        if "start_date" in filters:
            results = [
                r for r in results
                if datetime.fromisoformat(r["posted_at"]) >= filters["start_date"]
            ]

        if "end_date" in filters:
            results = [
                r for r in results
                if datetime.fromisoformat(r["posted_at"]) <= filters["end_date"]
            ]

    # -------------------------
    # RETURN TOP-K
    # -------------------------
    return results[:k], len(results)