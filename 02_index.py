"""Stage 2: embed the chunks and store them in Chroma.

Run:  python 02_index.py

Rebuilds the collection from data/chunks.json every time, so the store always
matches the chunks file - no stale pages left behind.

Embeddings come from Ollama (`ollama pull embeddinggemma`) when it is
available; otherwise the built-in TF-IDF vectorizer is used, which needs no
download at all. Either way the store is the same Chroma collection.
"""

from __future__ import annotations

import datetime
import json
import sys

import config
import embed


def main() -> int:
    if not config.CHUNKS_JSON.exists():
        print(f"Missing {config.CHUNKS_JSON}. Run: python 01_ingest.py")
        return 1

    chunks = json.loads(config.CHUNKS_JSON.read_text(encoding="utf-8"))
    if not chunks:
        print("chunks.json is empty. Re-run 01_ingest.py.")
        return 1

    backend = embed.pick_backend()
    if backend == "tfidf" and config.EMBED_BACKEND != "tfidf":
        print(f"Ollama embedding model '{config.EMBED_MODEL}' is not available, so the "
              "built-in TF-IDF vectorizer is used.")
        print(f"  For semantic search: ollama pull {config.EMBED_MODEL} && python 02_index.py")

    model = None
    if backend == "tfidf":
        model = embed.TfidfModel().fit([chunk["text"] for chunk in chunks])
        config.ensure_data_dir()
        model.save(config.TFIDF_JSON)

    collection = embed.get_collection(backend, rebuild=True)
    collection.add(
        ids=[chunk["id"] for chunk in chunks],
        documents=[chunk["text"] for chunk in chunks],
        metadatas=[{"source": chunk["source"], "page": chunk["page"]} for chunk in chunks],
    )

    config.ensure_data_dir()
    config.INDEX_META_JSON.write_text(
        json.dumps(
            {
                "backend": backend,
                "model": config.EMBED_MODEL if backend == "ollama" else "tfidf",
                "count": collection.count(),
                "chunk_ids": [chunk["id"] for chunk in chunks],
                "built_at": datetime.datetime.now().isoformat(timespec="seconds"),
            }
        ),
        encoding="utf-8",
    )
    print(f"Indexed {collection.count()} chunks with backend={backend} in {config.CHROMA_DIR}.")
    print("Next: python 03_retrieve.py \"your question\"")
    return 0


if __name__ == "__main__":
    sys.exit(main())
