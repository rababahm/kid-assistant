from itertools import pairwise

import pytest

from kid_assistant.fusion import RRF_K, rrf


def test_one_ranking_keeps_its_order_with_reciprocal_scores():
    items, scores = rrf([[5, 2, 9]])
    assert items == [5, 2, 9]
    assert scores == pytest.approx([1 / 61, 1 / 62, 1 / 63])


def test_default_k_is_60():
    assert RRF_K == 60


def test_ranked_well_by_both_beats_first_in_one():
    # dev-026 shape: dense puts A first and P third; BM25 puts P first and A fourth.
    dense = ["A", "x", "P", "y"]
    bm25 = ["P", "z", "w", "A"]
    items, scores = rrf([dense, bm25])
    assert items[0] == "P"
    assert scores[0] == pytest.approx(1 / 63 + 1 / 61)
    assert items[1] == "A"
    assert scores[1] == pytest.approx(1 / 61 + 1 / 64)


def test_item_missing_from_a_ranking_gets_only_the_other_share():
    items, scores = rrf([["a", "b"], ["a"]])
    assert dict(zip(items, scores, strict=True))["b"] == pytest.approx(1 / 62)


def test_scores_are_sums_not_maxima():
    items, scores = rrf([["a", "b"], ["b", "a"], ["b", "a"]])
    assert items == ["b", "a"]
    assert scores[0] == pytest.approx(1 / 62 + 2 / 61)


def test_tie_keeps_first_appearance_order():
    items, scores = rrf([[7, 3], [3, 7]])
    assert scores[0] == scores[1]  # precondition: an exact tie
    assert items == [7, 3]  # 7 appears first, although 3 < 7


def test_k_decides_between_one_first_place_and_two_third_places():
    rankings = [["solo", "x", "both"], ["y", "z", "both"]]
    assert rrf(rankings, k=0)[0][0] == "solo"  # 1/1 beats 1/3 + 1/3
    assert rrf(rankings, k=60)[0][0] == "both"  # 2/63 beats 1/61


def test_scores_never_increase_down_the_list():
    _, scores = rrf([[1, 2, 3, 4], [4, 3, 2, 1], [2, 4]])
    assert all(a >= b for a, b in pairwise(scores))


def test_an_empty_ranking_contributes_nothing():
    assert rrf([[1, 2], []]) == rrf([[1, 2]])


@pytest.mark.parametrize(
    ("rankings", "k", "message"),
    [
        ([], 60, "no rankings"),
        ([[1, 2]], -1, "k must be"),
        ([[1, 2, 1]], 60, "repeats an item"),
    ],
)
def test_bad_input_raises(rankings, k, message):
    with pytest.raises(ValueError, match=message):
        rrf(rankings, k=k)
