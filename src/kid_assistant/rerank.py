"""Rerank retrieved chunks with a cross-encoder (optional `rerank` dependency group)."""

from collections.abc import Callable, Sequence

import numpy as np

RERANK_MODEL = "cross-encoder/ms-marco-MiniLM-L6-v2"
RERANK_DEPTH = 20
RERANK_DEVICE = "cpu"

type PredictFn = Callable[[list[tuple[str, str]]], np.ndarray]


def load_predict(model: str = RERANK_MODEL, device: str = RERANK_DEVICE) -> PredictFn:
    # Imported here so the package still imports without the optional group (and in CI).
    from sentence_transformers import CrossEncoder

    # CPU on purpose: the step 4 container cannot use the Apple GPU.
    return CrossEncoder(model, device=device).predict


def rerank(
    question: str, texts: Sequence[str], predict_fn: PredictFn
) -> tuple[np.ndarray, np.ndarray]:
    """Return (indices into texts, scores), best first; ties keep input order."""
    if not texts:
        raise ValueError("no texts to rerank")
    scores = np.asarray(predict_fn([(question, t) for t in texts]), dtype=np.float64)
    if scores.shape != (len(texts),):
        raise ValueError(f"expected {len(texts)} scores, got shape {scores.shape}")
    order = np.argsort(-scores, kind="stable")
    return order, scores[order]
