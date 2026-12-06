"""Embed texts with an Ollama embedding model, adding its query or document prefix."""

from typing import Literal

import numpy as np
import ollama

PREFIXES = {
    "nomic-embed-text": ("search_query: ", "search_document: "),
    "embeddinggemma": ("task: search result | query: ", "title: none | text: "),
    "qwen3-embedding:0.6b": (
        (
            "Instruct: Given a web search query, retrieve relevant passages that "
            "answer the query\nQuery: "
        ),
        "",
    ),
}

DEFAULT_MODEL = "embeddinggemma"

# Texts per request to Ollama. One request with 483 texts failed with an EOF
# from the runner (6 Dec 2026, root cause not found); 194 always worked.
BATCH_SIZE = 64


def embed(
    texts: list[str],
    kind: Literal["query", "document"],
    model: str = DEFAULT_MODEL,
    embed_fn=ollama.embed,
) -> np.ndarray:
    """Return one unit-length row per text, shape (len(texts), dimension).

    `kind` picks the model's query or document prefix. Texts are sent in batches
    of BATCH_SIZE, in order. Raises ValueError on an unknown model or kind, an
    empty list, a batch answered with the wrong number of vectors, or vectors
    that are not unit length.
    """
    if model not in PREFIXES:
        raise ValueError(f"no prefixes known for model {model!r}")
    if kind not in ("query", "document"):
        raise ValueError(f"kind must be 'query' or 'document', got {kind!r}")
    if not texts:
        raise ValueError("texts is empty")
    query_prefix, document_prefix = PREFIXES[model]
    prefix = query_prefix if kind == "query" else document_prefix
    rows = []
    for start in range(0, len(texts), BATCH_SIZE):
        batch = [prefix + t for t in texts[start : start + BATCH_SIZE]]
        response = embed_fn(model=model, input=batch, truncate=False)
        if len(response.embeddings) != len(batch):
            raise ValueError(
                f"sent {len(batch)} texts, got {len(response.embeddings)} vectors"
            )
        rows.extend(response.embeddings)
    vectors = np.array(rows)
    norms = np.linalg.norm(vectors, axis=1)
    if not np.allclose(norms, 1.0, atol=1e-3):
        raise ValueError(
            f"expected unit vectors, norms range {norms.min():.4f} to {norms.max():.4f}"
        )
    return vectors


def model_digest(model: str, list_fn=ollama.list) -> str:
    """Digest of a pulled model, as `ollama list` reports it; "x" also matches "x:latest".

    Raises ValueError if the model is not pulled.
    """
    for m in list_fn().models:
        if m.model in (model, f"{model}:latest"):
            return m.digest
    raise ValueError(f"model {model!r} not found by ollama list")
