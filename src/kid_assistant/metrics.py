"""Retrieval metrics on ranked (kid_id, page) lists.

Conventions (decided 1 Dec 2026, see questions/README.md for the evidence rule):

- A relevant item is a (kid_id, page) pair. The right page of the wrong fund is a miss.
- Evidence rule: for each kid_id in the gold evidence, any one of its pages is enough;
  every kid_id is required. With evidence_match "any", any one listed page is enough.
- The ranked list is de-duplicated before scoring, keeping the first occurrence.
  "Top k" means the first k distinct pages.
- hit@k: 1 if the question is covered by the top k, else 0.
- recall@k: fraction of required kid_ids covered by the top k
  (equals hit@k for single-fund questions).
- Reciprocal rank: 1 / rank at which the question first becomes covered; 0 if never.
- Unanswerable questions are excluded; callers must not pass them.
- precision@k is not computed: with several valid pages per fund, its maximum depends
  on how many pages the gold lists, not on retrieval quality.
"""

from collections.abc import Iterable, Sequence

Page = tuple[str, int]
MATCH_MODES = ("each_kid", "any")


def _check_pages(items: Iterable[Page], name: str) -> None:
    for item in items:
        if not (
            isinstance(item, tuple)
            and len(item) == 2
            and isinstance(item[0], str)
            and isinstance(item[1], int)
        ):
            raise ValueError(
                f"{name} must hold (kid_id: str, page: int) tuples, got {item!r}"
            )


def dedupe(ranked: Sequence[Page]) -> list[Page]:
    """Remove repeated pages, keeping the first occurrence and the order."""
    _check_pages(ranked, "ranked")
    return list(dict.fromkeys(ranked))  # dict keys keep insertion order and are unique


def covered(
    retrieved: Iterable[Page], gold: Iterable[Page], match: str = "each_kid"
) -> bool:
    """True if the retrieved pages are enough to answer under the evidence rule."""
    retrieved, gold = list(retrieved), list(gold)
    _check_pages(retrieved, "retrieved")  # before set(): a list item is unhashable
    _check_pages(gold, "gold")
    retrieved, gold = set(retrieved), set(gold)
    if not gold:
        raise ValueError(
            "gold is empty: unanswerable questions have no retrieval metrics"
        )
    if match not in MATCH_MODES:
        raise ValueError(f"match must be one of {MATCH_MODES}, got {match!r}")
    found = retrieved & gold
    if match == "any":
        return bool(found)
    required_kids = {kid for kid, _ in gold}
    return {kid for kid, _ in found} == required_kids


def hit_at_k(
    ranked: Sequence[Page], gold: Iterable[Page], k: int, match: str = "each_kid"
) -> bool:
    """True if the first k distinct pages of the ranking cover the gold."""
    if k < 1:
        raise ValueError(f"k must be at least 1, got {k}")
    return covered(dedupe(ranked)[:k], gold, match)
