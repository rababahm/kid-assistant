import numpy as np
import pytest

from kid_assistant.retrieve import top_k

M = np.array(
    [
        [1.0, 0.0, 0.0],
        [0.8, 0.6, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 0.6, 0.8],
    ]
)
Q = np.array([0.6, 0.8, 0.0])


def test_ranks_by_cosine():
    idx, scores = top_k(Q, M, k=4)
    np.testing.assert_array_equal(idx, [1, 2, 0, 3])
    np.testing.assert_allclose(scores, [0.96, 0.8, 0.6, 0.48])


def test_tie_keeps_index_order():
    m_extended = np.vstack([M, [0.8, 0.0, 0.6]])
    idx, scores = top_k(Q, m_extended, k=5)
    assert scores[3] == scores[4]
    np.testing.assert_array_equal(idx, [1, 2, 0, 3, 4])


def test_k_larger_than_rows_returns_all():
    idx, scores = top_k(Q, M, k=10)
    np.testing.assert_array_equal(idx, [1, 2, 0, 3])
    assert len(scores) == 4


@pytest.mark.parametrize("k", [0, -1])
def test_bad_k_raises(k):
    with pytest.raises(ValueError, match="k must be at least 1"):
        top_k(Q, M, k=k)


def test_2d_query_raises():
    with pytest.raises(ValueError, match="1-D query"):
        top_k(Q.reshape(3, 1), M, k=4)
