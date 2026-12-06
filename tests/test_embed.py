from types import SimpleNamespace

import numpy as np
import pytest

from kid_assistant.embed import BATCH_SIZE, embed, model_digest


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


class OneHotEmbed:
    """Returns, for text "t<i>", the one-hot vector of position i, so order is visible."""

    def __init__(self, dimension):
        self.dimension = dimension
        self.calls = []

    def __call__(self, model, input, truncate):
        self.calls.append(list(input))
        rows = []
        for text in input:
            row = [0.0] * self.dimension
            row[int(text.rsplit("t", 1)[1])] = 1.0
            rows.append(row)
        return SimpleNamespace(embeddings=rows)


def test_texts_are_sent_in_batches_and_keep_their_order():
    n = 2 * BATCH_SIZE + 22
    fake = OneHotEmbed(dimension=n)
    vectors = embed([f"t{i}" for i in range(n)], "document", embed_fn=fake)
    assert [len(call) for call in fake.calls] == [BATCH_SIZE, BATCH_SIZE, 22]
    np.testing.assert_array_equal(vectors, np.eye(n))


def test_exactly_one_batch_is_one_call():
    fake = OneHotEmbed(dimension=BATCH_SIZE)
    embed([f"t{i}" for i in range(BATCH_SIZE)], "document", embed_fn=fake)
    assert len(fake.calls) == 1


def test_wrong_number_of_vectors_raises():
    fake = FakeEmbed([[1.0, 0.0]])
    with pytest.raises(ValueError, match="sent 2 texts, got 1 vectors"):
        embed(["a", "b"], "document", embed_fn=fake)


def fake_list(*tags):
    models = [SimpleNamespace(model=tag, digest=f"digest-of-{tag}") for tag in tags]
    return lambda: SimpleNamespace(models=models)


@pytest.mark.parametrize(
    ("model", "expected"),
    [
        ("embeddinggemma", "digest-of-embeddinggemma:latest"),
        ("qwen3-embedding:0.6b", "digest-of-qwen3-embedding:0.6b"),
    ],
)
def test_model_digest_finds_the_tag(model, expected):
    list_fn = fake_list(
        "nomic-embed-text:latest", "embeddinggemma:latest", "qwen3-embedding:0.6b"
    )
    assert model_digest(model, list_fn=list_fn) == expected


def test_model_digest_does_not_match_another_tag_of_the_same_model():
    with pytest.raises(ValueError, match="not found"):
        model_digest("qwen3-embedding", list_fn=fake_list("qwen3-embedding:0.6b"))


def test_model_digest_missing_model_raises():
    with pytest.raises(ValueError, match="'embeddinggemma' not found"):
        model_digest("embeddinggemma", list_fn=fake_list("nomic-embed-text:latest"))
