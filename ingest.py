"""Step 1 of the pipeline: pull the text out of every PDF.

Run:  python ingest.py

Reads every .pdf in sample_docs/ (subfolders included) and writes one record per
document to data/extracted.json, keeping the text of each page separately so
later steps can cite page numbers.
"""

from __future__ import annotations

import json
import sys

from pypdf import PdfReader

import config


def find_pdfs() -> list:
    if not config.DOCS_DIR.exists():
        return []
    return sorted(path for path in config.DOCS_DIR.rglob("*") if path.suffix.lower() == ".pdf")


def extract_document(path) -> dict:
    reader = PdfReader(str(path))
    pages = []
    for number, page in enumerate(reader.pages, start=1):
        try:
            text = page.extract_text() or ""
        except Exception as exc:  # noqa: BLE001 - one bad page should not kill the run
            print(f"  ! page {number} of {path.name} could not be read: {exc}")
            text = ""
        pages.append({"page": number, "text": " ".join(text.split())})
    return {
        "source": str(path.relative_to(config.DOCS_DIR)),
        "pages": pages,
        "chars": sum(len(page["text"]) for page in pages),
        "size_bytes": path.stat().st_size,
        "mtime": path.stat().st_mtime,
    }


def main() -> int:
    pdfs = find_pdfs()
    if not pdfs:
        print(f"No PDFs found in {config.DOCS_DIR}.")
        print("Put a few PDFs there (the sample ones work) and run this again.")
        return 1

    config.ensure_data_dir()
    documents = []
    for path in pdfs:
        document = extract_document(path)
        documents.append(document)
        pages_with_text = sum(1 for page in document["pages"] if page["text"])
        print(f"  {document['source']}: {len(document['pages'])} pages, "
              f"{pages_with_text} with text, {document['chars']} characters")
        if document["chars"] == 0:
            print("    ! no text found - this PDF is probably a scan; "
                  "text extraction needs a real text layer")

    config.EXTRACTED_JSON.write_text(json.dumps(documents, indent=2), encoding="utf-8")
    total_pages = sum(len(document["pages"]) for document in documents)
    print(f"\nWrote {config.EXTRACTED_JSON} ({len(documents)} documents, {total_pages} pages).")
    print("Next: python chunk.py")
    return 0


if __name__ == "__main__":
    sys.exit(main())
