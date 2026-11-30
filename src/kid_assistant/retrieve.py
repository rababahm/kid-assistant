"""Rank passage embeddings against a query embedding."""

import numpy as np


def top_k(
    query: np.ndarray, matrix: np.ndarray, k: int
) -> tuple[np.ndarray, np.ndarray]:
    """Indices and scores of the k rows of `matrix` most similar to `query`.

    Assumes unit-length vectors, so the dot product is the cosine.
    Returns fewer than k results when `matrix` has fewer than k rows.
    Ties keep index order: the row indexed first ranks first.
    """
    if k < 1:
        raise ValueError(f"k must be at least 1, got {k}")
    if query.ndim != 1 or matrix.ndim != 2:
        raise ValueError(
            f"need a 1-D query and a 2-D matrix, got {query.shape}, {matrix.shape}"
        )
    scores = matrix @ query
    order = np.argsort(-scores, kind="stable")[:k]
    return order, scores[order]
