
import json
import pickle
import os
import numpy as np
import faiss
from datetime import datetime
from fastembed import TextEmbedding
from chunker import chunk_text

# -----------------------------
# INIT EMBEDDING MODEL
# -----------------------------
embed_model = TextEmbedding()

def embed(texts):
    return np.array(list(embed_model.embed(texts))).astype("float32")


# -----------------------------
# INGEST PIPELINE
# -----------------------------
def ingest():
    print("\n🚀 INGESTION STARTED")

    # Ensure directories exist
    os.makedirs("data/faiss_index", exist_ok=True)
    os.makedirs("data/processed", exist_ok=True)

    # Load raw docs
    raw_path = "data/raw_docs.json"

    if not os.path.exists(raw_path):
        print("❌ raw_docs.json NOT FOUND. Run generator.py first.")
        return

    docs = json.load(open(raw_path, "r"))
    print(f"📄 Total docs loaded: {len(docs)}")

    # Load existing metadata (for incremental ingestion)
    meta_path = "data/processed/meta.pkl"
    old_meta = []

    if os.path.exists(meta_path):
        old_meta = pickle.load(open(meta_path, "rb"))

    old_ids = set(d["id"] for d in old_meta)
    new_docs = [d for d in docs if d["id"] not in old_ids]

    print(f"🆕 New docs detected: {len(new_docs)}")

    if not new_docs:
        print("✅ No new documents. Skipping ingestion.")
        return

    # -----------------------------
    # CHUNKING
    # -----------------------------
    chunks = []
    meta = []

    for d in new_docs:
        for c in chunk_text(d["body"], 200, 50):
            chunks.append(c)
            meta.append({**d, "chunk": c})

    print(f"✂️ Total chunks created: {len(chunks)}")

    # -----------------------------
    # EMBEDDING
    # -----------------------------
    print("🔢 Generating embeddings...")
    emb = embed(chunks)

    # -----------------------------
    # FAISS INDEX
    # -----------------------------
    index_path = "data/faiss_index/index.faiss"

    if os.path.exists(index_path):
        print("📦 Loading existing FAISS index...")
        index = faiss.read_index(index_path)
    else:
        print("🆕 Creating new FAISS index...")
        index = faiss.IndexFlatL2(emb.shape[1])

    index.add(emb)
    faiss.write_index(index, index_path)

    print("💾 FAISS index updated")

    # -----------------------------
    # UPDATE METADATA
    # -----------------------------
    all_meta = old_meta + meta
    pickle.dump(all_meta, open(meta_path, "wb"))

    print("💾 Metadata updated")

    # -----------------------------
    # BM25 INDEX
    # -----------------------------
    from rank_bm25 import BM25Okapi

    bm25 = BM25Okapi([m["chunk"].split() for m in all_meta])
    pickle.dump(bm25, open("data/bm25.pkl", "wb"))

    print("🔎 BM25 index rebuilt")

    print("🎉 INGESTION COMPLETE\n")


# -----------------------------
# RUN
# -----------------------------
if __name__ == "__main__":
    ingest()