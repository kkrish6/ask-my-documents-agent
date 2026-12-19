"""Step 3: turn the chunks into vectors and save a local index.

Run:  python index.py

Reads data/chunks.json, writes data/index.npz (the vectors) and
data/index_meta.json (which embedding backend built them).

No cloud service is involved. If you have pulled an Ollama embedding model
(`ollama pull nomic-embed-text`) it is used automatically; otherwise the
built-in TF-IDF vectorizer runs, which needs no download at all.
"""

from __future__ import annotations

import datetime
import json
import sys

import numpy as np

import config
import embedding


def build_index(chunks: list[dict]) -> tuple[object, dict]:
    """Embed the chunks and return (vectors, metadata). Used by main() and the smoke test."""
    texts = [chunk["text"] for chunk in chunks]
    embedder, backend = embedding.get_embedder()
    if backend == "tfidf":
        embedder.fit(texts)
    vectors = embedder.transform(texts)
    meta = {
        "backend": backend,
        "model": config.EMBED_MODEL if backend == "ollama" else "tfidf",
        "count": len(chunks),
        "dim": int(vectors.shape[1]) if vectors.size else 0,
        "chunk_ids": [chunk["id"] for chunk in chunks],
        "built_at": datetime.datetime.now().isoformat(timespec="seconds"),
    }
    if backend == "tfidf":
        meta.update(embedder.to_dict())
    return vectors, meta


def main() -> int:
    if not config.CHUNKS_JSON.exists():
        print(f"Missing {config.CHUNKS_JSON}. Run: python ingest.py then python chunk.py")
        return 1

    chunks = json.loads(config.CHUNKS_JSON.read_text(encoding="utf-8"))
    if not chunks:
        print("chunks.json is empty. Re-run ingest.py and chunk.py.")
        return 1

    vectors, meta = build_index(chunks)
    backend = meta["backend"]

    if backend == "tfidf" and config.EMBED_BACKEND != "tfidf":
        print(f"Ollama embedding model '{config.EMBED_MODEL}' is not available, so the "
              "built-in TF-IDF vectorizer is used.")
        print(f"  For semantic search: ollama pull {config.EMBED_MODEL} && python index.py")

    config.ensure_data_dir()
    np.savez_compressed(config.INDEX_NPZ, vectors=vectors)
    config.INDEX_META_JSON.write_text(json.dumps(meta), encoding="utf-8")

    print(f"Indexed {len(chunks)} chunks with backend={backend} (vector size {meta['dim']}).")
    print(f"Wrote {config.INDEX_NPZ} and {config.INDEX_META_JSON}.")
    print("Next: python retrieve.py \"your question\"  (or skip straight to answer.py)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
