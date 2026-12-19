"""Embeddings and the Chroma vector store, in one place.

The store is a Chroma collection on disk (.chroma/). Chroma needs an
embedding function attached to the collection, so the index and every
question are embedded the same way. Mismatched embedding models produce
nonsense similarity scores, and they fail quietly - which is why the
backend is written into data/index_meta.json when the index is built.

Two backends, both free and local:

* ollama - sentence embeddings from a local model (`ollama pull embeddinggemma`)
* tfidf  - a small TF-IDF vectorizer in numpy, no download, matches words
"""

from __future__ import annotations

import json
import math
import re
from collections import Counter

import chromadb
import numpy as np
from chromadb import Documents, EmbeddingFunction

import config

try:  # older Chroma versions have no registry
    from chromadb.utils.embedding_functions import register_embedding_function
except ImportError:  # pragma: no cover
    def register_embedding_function(cls):
        return cls


TOKEN_RE = re.compile(r"[a-z0-9]+")
STOPWORDS = set(
    """a an the and or of to in on for with is are was were be been being it its
    this that these those as at by from not no do does did can could should
    would will may might must if then than so such there their they them he she
    we you i our your his her about into over under again further once here
    what how who whom whose when where which why whether many much often
    tell give please explain show need want used use""".split()
)


def _stem(token: str) -> str:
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
    return [_stem(t) for t in TOKEN_RE.findall((text or "").lower()) if t not in STOPWORDS and len(t) > 1]


class TfidfModel:
    """Fit on the chunks once, reuse for questions."""

    def __init__(self) -> None:
        self.vocab: dict[str, int] = {}
        self.idf: np.ndarray | None = None

    def fit(self, documents: list[str]) -> "TfidfModel":
        frequency: Counter[str] = Counter()
        for document in documents:
            frequency.update(set(tokenize(document)))
        terms = sorted(frequency)
        self.vocab = {term: index for index, term in enumerate(terms)}
        total = max(len(documents), 1)
        self.idf = np.array(
            [math.log((1 + total) / (1 + frequency[t])) + 1.0 for t in terms], dtype=np.float32
        )
        return self

    def transform(self, documents: list[str]) -> np.ndarray:
        if self.idf is None:
            raise RuntimeError("TfidfModel.fit() must run before transform()")
        matrix = np.zeros((len(documents), len(self.vocab)), dtype=np.float32)
        for row, document in enumerate(documents):
            for term, count in Counter(tokenize(document)).items():
                column = self.vocab.get(term)
                if column is not None:
                    matrix[row, column] = (1.0 + math.log(count)) * self.idf[column]
        norms = np.linalg.norm(matrix, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        return (matrix / norms).astype(np.float32)

    def save(self, path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {"vocab": list(self.vocab.keys()), "idf": [float(v) for v in (self.idf if self.idf is not None else [])]}
        path.write_text(json.dumps(payload), encoding="utf-8")

    @classmethod
    def load(cls, path) -> "TfidfModel":
        payload = json.loads(path.read_text(encoding="utf-8"))
        model = cls()
        model.vocab = {term: index for index, term in enumerate(payload["vocab"])}
        model.idf = np.array(payload["idf"], dtype=np.float32)
        return model


@register_embedding_function
class OllamaEmbedding(EmbeddingFunction):
    def __init__(self, model: str = config.EMBED_MODEL) -> None:
        self.model = model

    def __call__(self, input: Documents) -> list[list[float]]:  # noqa: A002 - Chroma's name
        import ollama  # noqa: PLC0415

        reply = ollama.embed(model=self.model, input=list(input))
        embeddings = reply.get("embeddings") if isinstance(reply, dict) else getattr(reply, "embeddings", None)
        if not embeddings:
            raise RuntimeError(f"Ollama returned no embeddings for model {self.model}")
        return [list(map(float, vector)) for vector in embeddings]

    @staticmethod
    def name() -> str:
        return "ollama-embedding"

    def get_config(self) -> dict:
        return {"model": self.model}

    @staticmethod
    def build_from_config(config_dict: dict) -> "OllamaEmbedding":
        return OllamaEmbedding(config_dict.get("model", config.EMBED_MODEL))


@register_embedding_function
class TfidfEmbedding(EmbeddingFunction):
    def __init__(self, model: TfidfModel | None = None) -> None:
        self.model = model or TfidfModel.load(config.TFIDF_JSON)

    def __call__(self, input: Documents) -> list[list[float]]:  # noqa: A002 - Chroma's name
        return self.model.transform(list(input)).tolist()

    @staticmethod
    def name() -> str:
        return "tfidf"

    def get_config(self) -> dict:
        return {}

    @staticmethod
    def build_from_config(config_dict: dict) -> "TfidfEmbedding":
        return TfidfEmbedding()


def ollama_available(model: str = config.EMBED_MODEL) -> bool:
    try:
        import ollama  # noqa: PLC0415

        names = set()
        for item in ollama.list().models:
            name = getattr(item, "model", None) or getattr(item, "name", "") or ""
            names.add(name)
            names.add(name.split(":")[0])
        return model in names or f"{model}:latest" in names or model.split(":")[0] in names
    except Exception:  # noqa: BLE001
        return False


def pick_backend(prefer: str | None = None) -> str:
    choice = (prefer or config.EMBED_BACKEND or "auto").lower()
    if choice not in {"auto", "ollama", "tfidf"}:
        raise ValueError(f"Unknown EMBED_BACKEND {choice!r}; use auto, ollama or tfidf")
    if choice == "tfidf":
        return "tfidf"
    if choice == "ollama":
        return "ollama"
    return "ollama" if ollama_available() else "tfidf"


def get_client() -> chromadb.ClientAPI:
    config.CHROMA_DIR.mkdir(parents=True, exist_ok=True)
    return chromadb.PersistentClient(path=str(config.CHROMA_DIR))


def get_collection(backend: str, model: str | None = None, rebuild: bool = False):
    client = get_client()
    if rebuild:
        try:
            client.delete_collection(config.COLLECTION)
        except Exception:  # noqa: BLE001 - nothing to delete on the first run
            pass
    embedding_function = (
        TfidfEmbedding() if backend == "tfidf" else OllamaEmbedding(model or config.EMBED_MODEL)
    )
    return client.get_or_create_collection(
        name=config.COLLECTION,
        embedding_function=embedding_function,
        metadata={"hnsw:space": "cosine"},
    )


def read_index_meta() -> dict:
    if not config.INDEX_META_JSON.exists():
        raise FileNotFoundError(
            "No index yet. Run: python 01_ingest.py then python 02_index.py"
        )
    return json.loads(config.INDEX_META_JSON.read_text(encoding="utf-8"))
