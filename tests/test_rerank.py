import numpy as np
import pytest

from kid_assistant.rerank import rerank

SCORES = {"a": 0.5, "b": 2.0, "c": -1.0, "d": 2.0}


class FakePredict:
    def __init__(self):
        self.calls = []

    def __call__(self, pairs):
        self.calls.append(list(pairs))
        return np.array([SCORES[t] for _, t in pairs], dtype=np.float32)


def test_orders_best_first_with_scores():
    order, scores = rerank("q", ["a", "b", "c"], FakePredict())
    assert order.tolist() == [1, 0, 2]
    assert scores.tolist() == [2.0, 0.5, -1.0]


def test_tie_keeps_input_order():
    assert SCORES["d"] == SCORES["b"]  # precondition: a real tie
    order, _ = rerank("q", ["d", "a", "b"], FakePredict())
    assert order.tolist() == [0, 2, 1]


def test_sends_question_with_each_text_in_order():
    fake = FakePredict()
    rerank("my question", ["c", "a"], fake)
    assert fake.calls == [[("my question", "c"), ("my question", "a")]]


def test_empty_texts_raise_before_model_call():
    def never(pairs):
        raise AssertionError("model called")

    with pytest.raises(ValueError, match="no texts"):
        rerank("q", [], never)


@pytest.mark.parametrize(
    "bad", [np.array([1.0]), np.array([[1.0], [2.0]])], ids=["too_few", "two_dim"]
)
def test_wrong_score_shape_raises(bad):
    with pytest.raises(ValueError, match="expected 2 scores"):
        rerank("q", ["a", "b"], lambda pairs: bad)
