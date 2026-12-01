import pytest

from kid_assistant.metrics import (
    covered,
    dedupe,
    hit_at_k,
    recall_at_k,
    reciprocal_rank,
)

A, B = "fund_a", "fund_b"
WARM_UP = [(A, 3), (A, 3), (A, 1), (A, 2), (A, 5)]


def test_dedupe_keeps_first_occurrence_and_order():
    assert dedupe(WARM_UP) == [(A, 3), (A, 1), (A, 2), (A, 5)]


def test_dedupe_same_page_of_two_funds_is_not_a_duplicate():
    assert dedupe([(A, 3), (B, 3)]) == [(A, 3), (B, 3)]


def test_dedupe_empty():
    assert dedupe([]) == []


@pytest.mark.parametrize(
    ("retrieved", "gold", "match", "expected"),
    [
        (
            [(A, 3)],
            [(A, 2), (A, 3)],
            "each_kid",
            True,
        ),  # any page of the fund is enough
        ([(B, 3)], [(A, 3)], "each_kid", False),  # right page, wrong fund
        ([(A, 3)], [(A, 3), (B, 3)], "each_kid", False),  # comparison: fund B missing
        ([(A, 3), (B, 1)], [(A, 3), (B, 3)], "each_kid", False),  # fund B, wrong page
        (
            [(A, 3), (B, 3)],
            [(A, 3), (B, 3)],
            "each_kid",
            True,
        ),  # comparison: both funds
        ([(B, 1)], [(A, 1), (B, 1)], "each_kid", False),  # dev-018 shape, default rule
        ([(B, 1)], [(A, 1), (B, 1)], "any", True),  # dev-018 shape, "any"
        ([], [(A, 1)], "each_kid", False),  # nothing retrieved
    ],
)
def test_covered(retrieved, gold, match, expected):
    assert covered(retrieved, gold, match) is expected


@pytest.mark.parametrize(("k", "expected"), [(1, True), (5, True)])
def test_hit_at_k_warm_up(k, expected):
    assert hit_at_k(WARM_UP, [(A, 2), (A, 3)], k) is expected


def test_hit_at_k_counts_distinct_pages_not_chunks():
    ranked = [(A, 1), (A, 1), (A, 1), (A, 3)]
    assert dedupe(ranked)[:2] == [
        (A, 1),
        (A, 3),
    ]  # precondition: gold is 2nd distinct page
    assert hit_at_k(ranked, [(A, 3)], k=2) is True


def test_hit_at_k_gold_just_outside_k():
    assert hit_at_k([(A, 1), (A, 2), (A, 3)], [(A, 3)], k=2) is False


def test_hit_at_k_larger_than_list():
    assert hit_at_k([(A, 3)], [(A, 3)], k=10) is True


@pytest.mark.parametrize("k", [0, -1])
def test_hit_at_k_rejects_bad_k(k):
    with pytest.raises(ValueError, match="k must be at least 1"):
        hit_at_k(WARM_UP, [(A, 3)], k)


def test_covered_rejects_empty_gold():
    with pytest.raises(ValueError, match="gold is empty"):
        covered([(A, 3)], [])


def test_covered_rejects_unknown_match():
    with pytest.raises(ValueError, match="match must be one of"):
        covered([(A, 3)], [(A, 3)], match="all")


@pytest.mark.parametrize(
    "bad",
    [[(A, "3")], [[A, 3]], [(A,)]],  # page as str, list not tuple, missing page
)
def test_rejects_malformed_pages(bad):
    with pytest.raises(ValueError, match=r"\(kid_id: str, page: int\) tuples"):
        dedupe(bad)
    with pytest.raises(ValueError, match=r"\(kid_id: str, page: int\) tuples"):
        covered(bad, [(A, 3)])
    with pytest.raises(ValueError, match=r"\(kid_id: str, page: int\) tuples"):
        covered([(A, 3)], bad)


def test_reciprocal_rank_warm_up():
    assert reciprocal_rank(WARM_UP, [(A, 2), (A, 3)]) == 1.0


def test_reciprocal_rank_duplicates_do_not_take_a_rank():
    ranked = [(A, 1), (A, 1), (A, 2), (A, 3)]
    assert reciprocal_rank(ranked, [(A, 3)]) == pytest.approx(1 / 3)


def test_reciprocal_rank_never_covered():
    assert reciprocal_rank([(A, 1), (A, 2)], [(A, 3)]) == 0.0


def test_reciprocal_rank_comparison_waits_for_last_fund():
    ranked = [(A, 3), (A, 1), (B, 3)]
    assert reciprocal_rank(ranked, [(A, 3), (B, 3)]) == pytest.approx(1 / 3)


def test_reciprocal_rank_rejects_empty_gold_even_with_empty_ranking():
    with pytest.raises(ValueError, match="gold is empty"):
        reciprocal_rank([], [])


COMPARISON_RANKED = [(A, 3), (A, 1), (B, 3)]
COMPARISON_GOLD = [(A, 3), (B, 3)]


def test_recall_at_k_warm_up():
    assert recall_at_k(WARM_UP, [(A, 2), (A, 3)], k=5) == 1.0


def test_recall_at_k_comparison_one_fund_of_two():
    assert recall_at_k(COMPARISON_RANKED, COMPARISON_GOLD, k=2) == 0.5
    assert hit_at_k(COMPARISON_RANKED, COMPARISON_GOLD, k=2) is False


def test_recall_at_k_comparison_both_funds():
    assert recall_at_k(COMPARISON_RANKED, COMPARISON_GOLD, k=3) == 1.0


def test_recall_at_k_never_covered():
    assert recall_at_k([(A, 1), (A, 2)], [(A, 3)], k=5) == 0.0


@pytest.mark.parametrize(("match", "expected"), [("each_kid", 0.5), ("any", 1.0)])
def test_recall_at_k_dev_018_shape(match, expected):
    assert recall_at_k([(B, 1)], [(A, 1), (B, 1)], k=5, match=match) == expected


@pytest.mark.parametrize("k", [0, -1])
def test_recall_at_k_rejects_bad_k(k):
    with pytest.raises(ValueError, match="k must be at least 1"):
        recall_at_k(WARM_UP, [(A, 3)], k)


def test_recall_at_k_rejects_unknown_match():
    with pytest.raises(ValueError, match="match must be one of"):
        recall_at_k(WARM_UP, [(A, 3)], k=5, match="all")
