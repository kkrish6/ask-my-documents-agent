"""Settings for the ask-my-documents agent.

Every value can be overridden with an environment variable, so you can
experiment without editing the code.
"""

from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent

# Where your PDFs live. my_docs/ is for your own documents and is gitignored;
# sample_docs/ holds the committed placeholders. The pipeline reads my_docs/
# when it has any PDFs in it, and sample_docs/ otherwise.
MY_DOCS_DIR = Path(os.environ.get("MY_DOCS_DIR", ROOT / "my_docs"))
SAMPLE_DOCS_DIR = Path(os.environ.get("SAMPLE_DOCS_DIR", ROOT / "sample_docs"))

# Set DOCS_DIR to point the pipeline at one specific folder instead.
DOCS_DIR = Path(os.environ["DOCS_DIR"]) if os.environ.get("DOCS_DIR") else None
DATA_DIR = Path(os.environ.get("DATA_DIR", ROOT / "data"))
CHUNKS_JSON = DATA_DIR / "chunks.json"
TFIDF_JSON = DATA_DIR / "tfidf.json"
INDEX_META_JSON = DATA_DIR / "index_meta.json"
CHROMA_DIR = Path(os.environ.get("CHROMA_DIR", ROOT / ".chroma"))
COLLECTION = "docs"

# Chunking: characters per chunk and overlap, per page, never across pages.
CHUNK_CHARS = int(os.environ.get("CHUNK_CHARS", "900"))
CHUNK_OVERLAP_CHARS = int(os.environ.get("CHUNK_OVERLAP_CHARS", "150"))

# Retrieval.
TOP_K = int(os.environ.get("TOP_K", "4"))

# Refusal gate: below this similarity the agent refuses instead of guessing.
# 0.10 catches questions unrelated to your documents; it cannot catch a question
# that is close to the topic but absent from the text - the eval measures those.
MIN_DOC_SCORE = float(os.environ.get("MIN_DOC_SCORE", "0.10"))

# Local models through Ollama. Free, no API key.
CHAT_MODEL = os.environ.get("OLLAMA_MODEL", "qwen3.5:4b")
EMBED_MODEL = os.environ.get("EMBED_MODEL", "embeddinggemma")

# auto   -> Ollama embeddings if the model is pulled, else the built-in TF-IDF
# ollama -> require Ollama embeddings
# tfidf  -> always TF-IDF (no model download)
EMBED_BACKEND = os.environ.get("EMBED_BACKEND", "auto").strip().lower()

# Web tools. Set ALLOW_WEB=0 to keep the agent on your documents only.
ALLOW_WEB = os.environ.get("ALLOW_WEB", "1") not in {"0", "false", "False", "no"}

# The exact reply the model must give when the context does not answer.
REFUSAL_TOKEN = "NOT_IN_DOCS"


def docs_dir() -> Path:
    """The folder the pipeline reads PDFs from."""
    if DOCS_DIR is not None:
        return DOCS_DIR
    if MY_DOCS_DIR.exists() and any(MY_DOCS_DIR.rglob("*.pdf")):
        return MY_DOCS_DIR
    return SAMPLE_DOCS_DIR


def ensure_data_dir() -> Path:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    return DATA_DIR
