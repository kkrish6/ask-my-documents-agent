"""Embeddings for the document index.

Two backends, both free and local:

* ``ollama`` - real sentence embeddings from a local Ollama model
  (``ollama pull nomic-embed-text``). Better at matching meaning.
* ``tfidf``  - a small TF-IDF vectorizer built on the spot with numpy.
  No model download, no server, works everywhere. Matches words, not meaning.

``get_embedder`` picks one. The backend name is written into the index so
retrieval always uses the same one that built it.
"""

from __future__ import annotations

import math
import re
from collections import Counter

import numpy as np
import requests

import config

TOKEN_RE = re.compile(r"[a-z0-9]+")

STOPWORDS = set(
    """a an the and or of to in on for with is are was were be been being it its
    this that these those as at by from not no do does did can could should
    would will may might must if then than so such there their they them he she
    we you i our your his her about into over under again further once here
    what how who whom whose when where which why whether many much often
    tell give please explain show need want used use""".split()
)


class EmbeddingUnavailable(RuntimeError):
    """Raised when the Ollama embedding model cannot be reached."""


def _stem(token: str) -> str:
    """Crude suffix stripping so "cleaned", "cleaning" and "clean" match.

    Not a real stemmer: it only needs to be applied the same way to documents
    and to queries, which it is.
    """
    if len(token) > 5 and token.endswith("ing"):
        token = token[:-3]
    elif len(token) > 4 and token.endswith("ed"):
        token = token[:-2]
    elif len(token) > 4 and token.endswith("es"):
        token = token[:-2]
    elif len(token) > 4 and token.endswith("s") and not token.endswith("ss"):
        token = token[:-1]
    if len(token) > 4 and token.endswith("e"):
        token = token[:-1]
    return token


def tokenize(text: str) -> list[str]:
    """Lowercase word tokens, minus stopwords, lightly stemmed."""
    out = []
    for token in TOKEN_RE.findall(text.lower()):
        if token in STOPWORDS or len(token) < 2:
            continue
        out.append(_stem(token))
    return out


class TfidfModel:
    """Minimal TF-IDF vectorizer: fit on the chunks, transform queries later."""

    def __init__(self) -> None:
        self.vocab: dict[str, int] = {}
        self.idf: np.ndarray | None = None

    def fit(self, documents: list[str]) -> "TfidfModel":
        document_frequency: Counter[str] = Counter()
        for document in documents:
            document_frequency.update(set(tokenize(document)))
        terms = sorted(document_frequency)
        self.vocab = {term: index for index, term in enumerate(terms)}
        total = max(len(documents), 1)
        self.idf = np.array(
            [math.log((1 + total) / (1 + document_frequency[t])) + 1.0 for t in terms],
            dtype=np.float32,
        )
        return self

    def transform(self, documents: list[str]) -> np.ndarray:
        if self.idf is None:
            raise RuntimeError("TfidfModel.fit() must run before transform()")
        matrix = np.zeros((len(documents), len(self.vocab)), dtype=np.float32)
        for row, document in enumerate(documents):
            counts = Counter(tokenize(document))
            for term, count in counts.items():
                column = self.vocab.get(term)
                if column is None:
                    continue
                matrix[row, column] = (1.0 + math.log(count)) * self.idf[column]
        return _l2_normalize(matrix)

    def to_dict(self) -> dict:
        idf = self.idf if self.idf is not None else []
        return {"vocab": list(self.vocab.keys()), "idf": [float(value) for value in idf]}

    @classmethod
    def from_dict(cls, payload: dict) -> "TfidfModel":
        model = cls()
        model.vocab = {term: index for index, term in enumerate(payload["vocab"])}
        model.idf = np.array(payload["idf"], dtype=np.float32)
        return model


class OllamaEmbedder:
    """Sentence embeddings from a local Ollama model."""

    def __init__(self, model: str = config.EMBED_MODEL, url: str = config.OLLAMA_URL) -> None:
        self.model = model
        self.url = url.rstrip("/")

    def available(self) -> bool:
        try:
            response = requests.get(f"{self.url}/api/tags", timeout=3)
            response.raise_for_status()
            tags = response.json().get("models", [])
        except Exception:
            return False
        names = {item.get("name", "").split(":")[0] for item in tags}
        return self.model.split(":")[0] in names

    def transform(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, 0), dtype=np.float32)
        try:
            response = requests.post(
                f"{self.url}/api/embed",
                json={"model": self.model, "input": texts},
                timeout=120,
            )
            if response.status_code == 200:
                embeddings = response.json().get("embeddings")
                if embeddings:
                    return _l2_normalize(np.array(embeddings, dtype=np.float32))
            # Older Ollama builds only have /api/embeddings, one text at a time.
            rows = []
            for text in texts:
                single = requests.post(
                    f"{self.url}/api/embeddings",
                    json={"model": self.model, "prompt": text},
                    timeout=120,
                )
                single.raise_for_status()
                rows.append(single.json()["embedding"])
            return _l2_normalize(np.array(rows, dtype=np.float32))
        except Exception as exc:  # noqa: BLE001 - any failure means "use the fallback"
            raise EmbeddingUnavailable(str(exc)) from exc


def _l2_normalize(matrix: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return (matrix / norms).astype(np.float32)


def get_embedder(prefer: str | None = None) -> tuple[object, str]:
    """Return ``(embedder, backend_name)``.

    ``prefer`` is "auto", "ollama" or "tfidf" (defaults to config.EMBED_BACKEND).
    With "auto", Ollama is used when its embedding model is pulled, otherwise
    the built-in TF-IDF vectorizer keeps the pipeline running.
    """
    choice = (prefer or config.EMBED_BACKEND or "auto").lower()
    if choice not in {"auto", "ollama", "tfidf"}:
        raise ValueError(f"Unknown EMBED_BACKEND {choice!r}; use auto, ollama or tfidf")

    if choice == "tfidf":
        return TfidfModel(), "tfidf"

    ollama = OllamaEmbedder()
    if choice == "ollama":
        return ollama, "ollama"
    if ollama.available():
        return ollama, "ollama"
    return TfidfModel(), "tfidf"
