import pytest

from kid_assistant.metrics import covered, dedupe, hit_at_k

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
