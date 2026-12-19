"""Settings for the ask-my-documents agent.

Everything here can be overridden with an environment variable, so you can
experiment without editing the code.
"""

from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent

# Where your PDFs live and where the pipeline writes its intermediate files.
DOCS_DIR = Path(os.environ.get("DOCS_DIR", ROOT / "sample_docs"))
DATA_DIR = Path(os.environ.get("DATA_DIR", ROOT / "data"))

EXTRACTED_JSON = DATA_DIR / "extracted.json"
CHUNKS_JSON = DATA_DIR / "chunks.json"
INDEX_NPZ = DATA_DIR / "index.npz"
INDEX_META_JSON = DATA_DIR / "index_meta.json"

# Chunking: how many words per chunk, and how many words consecutive chunks share.
CHUNK_WORDS = int(os.environ.get("CHUNK_WORDS", "90"))
CHUNK_OVERLAP = int(os.environ.get("CHUNK_OVERLAP", "25"))

# Retrieval.
TOP_K = int(os.environ.get("TOP_K", "5"))

# Refusal gate: if the best document match scores below this, the agent refuses
# instead of inventing an answer. The default is calibrated for the built-in
# TF-IDF backend; see README for the Ollama embedding backend.
MIN_DOC_SCORE = float(os.environ.get("MIN_DOC_SCORE", "0.15"))

# Local model, through Ollama (free, runs on your laptop, no API key).
OLLAMA_URL = os.environ.get("OLLAMA_URL", "http://localhost:11434")
OLLAMA_MODEL = os.environ.get("OLLAMA_MODEL", "llama3.2")
EMBED_MODEL = os.environ.get("EMBED_MODEL", "nomic-embed-text")

# auto  -> use Ollama embeddings if the model is available, else TF-IDF
# ollama-> require Ollama embeddings
# tfidf -> always use the built-in TF-IDF vectorizer (no model download)
EMBED_BACKEND = os.environ.get("EMBED_BACKEND", "auto").strip().lower()

# Web tools. Set ALLOW_WEB=0 to keep the agent on your documents only.
ALLOW_WEB = os.environ.get("ALLOW_WEB", "1") not in {"0", "false", "False", "no"}


def ensure_data_dir() -> Path:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    return DATA_DIR
