from types import SimpleNamespace

import numpy as np
import pytest

from kid_assistant.embed import embed


class FakeEmbed:
    def __init__(self, vectors):
        self.vectors = vectors
        self.calls = []

    def __call__(self, model, input, truncate):
        self.calls.append({"model": model, "input": list(input), "truncate": truncate})
        return SimpleNamespace(embeddings=self.vectors)


def test_query_prefix_is_added():
    fake = FakeEmbed([[1.0, 0.0]])
    embed(["risk class?"], "query", model="embeddinggemma", embed_fn=fake)
    assert fake.calls[0]["input"] == ["task: search result | query: risk class?"]
    assert fake.calls[0]["truncate"] is False


def test_document_prefix_is_added():
    fake = FakeEmbed([[1.0, 0.0]])
    embed(["page text"], "document", model="embeddinggemma", embed_fn=fake)
    assert fake.calls[0]["input"] == ["title: none | text: page text"]


def test_qwen_documents_get_no_prefix():
    fake = FakeEmbed([[1.0, 0.0]])
    embed(["page text"], "document", model="qwen3-embedding:0.6b", embed_fn=fake)
    assert fake.calls[0]["input"] == ["page text"]


def test_returns_one_row_per_text():
    fake = FakeEmbed([[1.0, 0.0], [0.0, 1.0]])
    vectors = embed(["a", "b"], "document", embed_fn=fake)
    assert vectors.shape == (2, 2)
    np.testing.assert_allclose(vectors, [[1.0, 0.0], [0.0, 1.0]])


def test_non_unit_vectors_raise():
    fake = FakeEmbed([[3.0, 4.0]])
    with pytest.raises(ValueError, match="unit vectors"):
        embed(["a"], "query", embed_fn=fake)


@pytest.mark.parametrize(
    ("texts", "kind", "model", "message"),
    [
        (["a"], "query", "unknown-model", "no prefixes known"),
        (["a"], "question", "embeddinggemma", "kind must be"),
        ([], "query", "embeddinggemma", "texts is empty"),
    ],
)
def test_bad_input_raises_before_calling_the_model(texts, kind, model, message):
    fake = FakeEmbed([[1.0, 0.0]])
    with pytest.raises(ValueError, match=message):
        embed(texts, kind, model=model, embed_fn=fake)
    assert fake.calls == []
