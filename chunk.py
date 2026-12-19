"""Step 2: cut each page into overlapping chunks.

Run:  python chunk.py

Reads data/extracted.json and writes data/chunks.json. Every chunk keeps its
source file and page number, so an answer can cite "handbook.pdf p.3".
"""

from __future__ import annotations

import json
import sys

import config


def chunk_words(words: list[str], size: int, overlap: int) -> list[list[str]]:
    if size <= 0:
        raise ValueError("CHUNK_WORDS must be positive")
    overlap = max(0, min(overlap, size - 1))
    step = size - overlap
    chunks = []
    start = 0
    while start < len(words):
        piece = words[start : start + size]
        if piece:
            chunks.append(piece)
        if start + size >= len(words):
            break
        start += step
    return chunks


def build_chunks(documents: list[dict]) -> list[dict]:
    chunks = []
    for document in documents:
        source = document["source"]
        for page in document["pages"]:
            words = page["text"].split()
            if not words:
                continue
            for index, piece in enumerate(chunk_words(words, config.CHUNK_WORDS, config.CHUNK_OVERLAP), start=1):
                if len(piece) < 12:  # ignore trailing slivers
                    continue
                chunks.append(
                    {
                        "id": f"{source}#p{page['page']}#c{index}",
                        "source": source,
                        "page": page["page"],
                        "text": " ".join(piece),
                        "words": len(piece),
                    }
                )
    return chunks


def main() -> int:
    if not config.EXTRACTED_JSON.exists():
        print(f"Missing {config.EXTRACTED_JSON}. Run: python ingest.py")
        return 1

    documents = json.loads(config.EXTRACTED_JSON.read_text(encoding="utf-8"))
    chunks = build_chunks(documents)
    if not chunks:
        print("No text to chunk. Do your PDFs have a text layer? Run ingest.py to check.")
        return 1

    config.ensure_data_dir()
    config.CHUNKS_JSON.write_text(json.dumps(chunks, indent=2), encoding="utf-8")

    by_source: dict[str, int] = {}
    for chunk in chunks:
        by_source[chunk["source"]] = by_source.get(chunk["source"], 0) + 1
    average = sum(chunk["words"] for chunk in chunks) / len(chunks)
    print(f"Wrote {config.CHUNKS_JSON}: {len(chunks)} chunks, average {average:.0f} words.")
    for source, count in sorted(by_source.items()):
        print(f"  {source}: {count} chunks")
    print("Next: python index.py")
    return 0


if __name__ == "__main__":
    sys.exit(main())
