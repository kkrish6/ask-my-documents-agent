"""Cosine search over the Chroma collection.

Used by 03_retrieve.py (to inspect raw hits), 04_answer.py and the agent's
document tool. Chroma returns a cosine distance, so similarity = 1 - distance.
"""

from __future__ import annotations

import config
import embed


def search(question: str, k: int | None = None) -> list[dict]:
    meta = embed.read_index_meta()
    collection = embed.get_collection(meta["backend"], meta.get("model"))
    hits = collection.query(query_texts=[question], n_results=max(1, k or config.TOP_K))
    results = []
    for chunk_id, text, row, distance in zip(
        hits["ids"][0], hits["documents"][0], hits["metadatas"][0], hits["distances"][0]
    ):
        page = int(row["page"])
        results.append(
            {
                "id": chunk_id,
                "text": text,
                "source": row["source"],
                "page": page,
                "distance": float(distance),
                "score": max(0.0, 1.0 - float(distance)),
                "label": f"[{row['source']} p.{page}]",
            }
        )
    return results
