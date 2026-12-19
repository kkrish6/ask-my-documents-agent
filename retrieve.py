"""Step 4: find the chunks that best match a question.

Run:  python retrieve.py "how many leave days do I get?"
      python retrieve.py "on-call escalation" --k 3 --json

This is the retrieval half of the agent, usable on its own while you tune
chunk size or check why an answer went wrong.
"""

from __future__ import annotations

import argparse
import json
import sys

import numpy as np

import config
import embedding


class IndexMissing(RuntimeError):
    pass


def load_index() -> tuple[list[dict], dict, object, np.ndarray]:
    """Load chunks, metadata, a matching embedder and the vectors."""
    if not config.INDEX_NPZ.exists() or not config.INDEX_META_JSON.exists():
        raise IndexMissing("No index yet. Run: python ingest.py && python chunk.py && python index.py")
    if not config.CHUNKS_JSON.exists():
        raise IndexMissing("data/chunks.json is missing. Re-run chunk.py and index.py")

    meta = json.loads(config.INDEX_META_JSON.read_text(encoding="utf-8"))
    chunks = json.loads(config.CHUNKS_JSON.read_text(encoding="utf-8"))
    vectors = np.load(config.INDEX_NPZ)["vectors"]

    if meta.get("chunk_ids") != [chunk["id"] for chunk in chunks]:
        raise IndexMissing("chunks.json changed since the index was built. Re-run: python index.py")
    if len(chunks) != len(vectors):
        raise IndexMissing("Index and chunks are out of sync. Re-run: python index.py")

    if meta["backend"] == "tfidf":
        embedder = embedding.TfidfModel.from_dict(meta)
    else:
        embedder = embedding.OllamaEmbedder(model=meta.get("model", config.EMBED_MODEL))
    return chunks, meta, embedder, vectors


def search(query: str, k: int = config.TOP_K) -> list[dict]:
    """Return the top-k chunks as dicts with a similarity score."""
    chunks, _meta, embedder, vectors = load_index()
    query_vector = embedder.transform([query])
    if query_vector.size == 0:
        return []
    scores = vectors @ query_vector[0]
    order = np.argsort(scores)[::-1][: max(1, k)]
    hits = []
    for position in order:
        chunk = chunks[int(position)]
        hits.append(
            {
                "id": chunk["id"],
                "source": chunk["source"],
                "page": chunk["page"],
                "score": float(scores[int(position)]),
                "text": chunk["text"],
                "label": f"[{chunk['source']} p.{chunk['page']}]",
            }
        )
    return hits


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Search your indexed documents.")
    parser.add_argument("question", help="what to search for")
    parser.add_argument("--k", type=int, default=config.TOP_K, help="how many chunks to show")
    parser.add_argument("--json", action="store_true", help="print JSON instead of text")
    args = parser.parse_args(argv)

    try:
        hits = search(args.question, args.k)
    except IndexMissing as exc:
        print(exc)
        return 1
    except embedding.EmbeddingUnavailable as exc:
        print(f"Embedding model unavailable ({exc}). Re-run: python index.py")
        return 1

    if args.json:
        print(json.dumps(hits, indent=2))
        return 0

    if not hits:
        print("No matches.")
        return 0
    for rank, hit in enumerate(hits, start=1):
        snippet = hit["text"][:300] + ("..." if len(hit["text"]) > 300 else "")
        print(f"{rank}. {hit['label']}  score={hit['score']:.3f}")
        print(f"   {snippet}\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
