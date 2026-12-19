"""Stage 1: every PDF in sample_docs/ becomes page-aware chunks.

Run:  python 01_ingest.py

Chunks never cross a page boundary. The page number is your citation, so a
chunk that spanned two pages could only cite one of them - and then the
citation would be wrong.

Writes data/chunks.json.
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

from pypdf import PdfReader

import config

STEP = max(1, config.CHUNK_CHARS - config.CHUNK_OVERLAP_CHARS)


def split(text: str) -> list[str]:
    text = re.sub(r"\s+", " ", text or "").strip()
    if not text:
        return []
    return [text[i : i + config.CHUNK_CHARS] for i in range(0, len(text), STEP)]


def build_chunks() -> list[dict]:
    chunks: list[dict] = []
    folder = config.docs_dir()
    pdfs = sorted(path for path in folder.rglob("*.pdf")) if folder.exists() else []
    if not pdfs:
        raise SystemExit(
            f"No PDFs found in {folder}. Put your PDFs in {config.MY_DOCS_DIR} "
            "(it is gitignored, so they stay local) and run this again."
        )
    print(f"Reading PDFs from {folder}")
    for pdf in pdfs:
        reader = PdfReader(str(pdf))
        page_chars = 0
        for page_no, page in enumerate(reader.pages, start=1):
            try:
                text = page.extract_text() or ""
            except Exception as exc:  # noqa: BLE001 - one bad page should not kill the run
                print(f"  ! page {page_no} of {pdf.name} could not be read: {exc}")
                text = ""
            page_chars += len(text)
            for n, piece in enumerate(split(text)):
                chunks.append(
                    {
                        "id": f"{pdf.stem}-{page_no}-{n}",
                        "text": piece,
                        "source": pdf.name,
                        "page": page_no,
                    }
                )
        print(f"  {pdf.name}: {len(reader.pages)} pages, {page_chars} characters")
        if page_chars == 0:
            print("    ! no text found - this PDF is probably a scan; "
                  "text extraction needs a real text layer")
    return chunks


def main() -> int:
    chunks = build_chunks()
    if not chunks:
        print("No text to chunk. Do your PDFs have a text layer?")
        return 1
    config.ensure_data_dir()
    config.CHUNKS_JSON.write_text(json.dumps(chunks, indent=1), encoding="utf-8")
    sources: dict[str, int] = {}
    for chunk in chunks:
        sources[chunk["source"]] = sources.get(chunk["source"], 0) + 1
    print(f"\nWrote {config.CHUNKS_JSON}: {len(chunks)} chunks")
    for source, count in sorted(sources.items()):
        print(f"  {source}: {count} chunks")
    print("Next: python 02_index.py")
    return 0


if __name__ == "__main__":
    sys.exit(main())
