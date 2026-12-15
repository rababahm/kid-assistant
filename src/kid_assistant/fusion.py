"""Reciprocal rank fusion (Cormack, Clarke and Buettcher, SIGIR 2009).

Each ranking is a sequence of item ids, best first. An item's fused score is the sum,
over the rankings that contain it, of 1 / (k + rank), with rank counted from 1. An
item missing from a ranking gets nothing from it. Only ranks are used, so rankers
whose scores live on different scales (a cosine, a BM25 score) are combined without
calibration or weights. k = 60 flattens the top: rank 1 and rank 3 differ little,
so an item ranked well by both rankers beats one ranked first by only one.
"""

from collections.abc import Hashable, Sequence

RRF_K = 60


def rrf[Item: Hashable](
    rankings: Sequence[Sequence[Item]], k: int = RRF_K
) -> tuple[list[Item], list[float]]:
    """Fuse rankings; return items and scores, best first.

    Ties keep the order in which items first appear (first ranking first).
    """
    if not rankings:
        raise ValueError("no rankings to fuse")
    if k < 0:
        raise ValueError(f"k must be >= 0, got {k}")
    scores: dict[Item, float] = {}
    for n, ranking in enumerate(rankings):
        if len(set(ranking)) != len(ranking):
            raise ValueError(f"ranking {n} repeats an item")
        for rank, item in enumerate(ranking, start=1):
            scores[item] = scores.get(item, 0.0) + 1.0 / (k + rank)
    items = sorted(scores, key=lambda item: -scores[item])  # stable sort
    return items, [scores[item] for item in items]
