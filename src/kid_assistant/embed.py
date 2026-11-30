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


def embed(
    texts: list[str],
    kind: Literal["query", "document"],
    model: str = DEFAULT_MODEL,
    embed_fn=ollama.embed,
) -> np.ndarray:
    """Return one unit-length row per text, shape (len(texts), dimension).

    `kind` picks the model's query or document prefix. Raises ValueError on an
    unknown model or kind, an empty list, or vectors that are not unit length.
    """
    if model not in PREFIXES:
        raise ValueError(f"no prefixes known for model {model!r}")
    if kind not in ("query", "document"):
        raise ValueError(f"kind must be 'query' or 'document', got {kind!r}")
    if not texts:
        raise ValueError("texts is empty")
    query_prefix, document_prefix = PREFIXES[model]
    prefix = query_prefix if kind == "query" else document_prefix
    response = embed_fn(model=model, input=[prefix + t for t in texts], truncate=False)
    vectors = np.array(response.embeddings)
    norms = np.linalg.norm(vectors, axis=1)
    if not np.allclose(norms, 1.0, atol=1e-3):
        raise ValueError(
            f"expected unit vectors, norms range {norms.min():.4f} to {norms.max():.4f}"
        )
    return vectors
