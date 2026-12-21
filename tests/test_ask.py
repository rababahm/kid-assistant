"""ask(): fund detection, filtered retrieval, prompt, citation check; no Ollama.

A real Chroma index in tmp_path with hand-made vectors; the query always embeds
to [0, 1], so the unfiltered ranking is beta p3 (1.0), alpha p2 (0.8), alpha p1 (0.0).
"""

import json
from types import SimpleNamespace

import chromadb
import numpy as np
import ollama
import pytest

from kid_assistant.answer import REFUSAL, Answer
from kid_assistant.ask import SYSTEM, ask
from kid_assistant.embed import DEFAULT_MODEL
from kid_assistant.extract import MODEL, OPTIONS
from kid_assistant.index import build_index


def chunk(kid_id, page, isin, fund, text):
    return {
        "kid_id": kid_id,
        "page": page,
        "section": "costs",
        "isin": isin,
        "fund": fund,
        "share_class": "A",
        "text": text,
    }


CHUNKS = [
    chunk("alpha", 1, "AA0000000001", "Fund Alpha", "Alpha objective text."),
    chunk("alpha", 2, "AA0000000001", "Fund Alpha", "Entry costs\n5.00% of the amount"),
    chunk("beta", 3, "BB0000000002", "Fund Beta", "Entry costs 1.00% of the amount"),
]
VECTORS = np.array([[1.0, 0.0], [0.6, 0.8], [0.0, 1.0]])
ALIASES = {"fund alpha": ("AA0000000001",)}
KNOWN = frozenset({"AA0000000001", "BB0000000002"})


def query_vector(texts, kind, model):
    assert (kind, model) == ("query", DEFAULT_MODEL)
    return np.array([[0.0, 1.0]])


def no_call(*args, **kwargs):
    raise AssertionError("must not be called")


class FakeChat:
    """Returns one fixed reply and records every call."""

    def __init__(self, content):
        self.content = content
        self.calls = []

    def __call__(self, **kwargs):
        self.calls.append(kwargs)
        return SimpleNamespace(
            message=SimpleNamespace(content=self.content),
            prompt_eval_count=1234,
            eval_count=56,
        )


def reply(citations, found=True, answer="Up to 5.00%."):
    cites = [{"block": b, "quote": q} for b, q in citations]
    return json.dumps({"citations": cites, "found": found, "answer": answer})


@pytest.fixture
def collection(tmp_path):
    client = chromadb.PersistentClient(path=str(tmp_path))
    return build_index(client, "test_ask", CHUNKS, VECTORS, DEFAULT_MODEL, "d")


def run(collection, question, chat, k=5, embed_fn=query_vector):
    return ask(question, collection, ALIASES, KNOWN, k=k, embed_fn=embed_fn, chat=chat)


def test_cited_answer_takes_page_and_isin_from_the_chunk(collection):
    chat = FakeChat(reply([(1, "Entry costs 5.00% of the amount")]))
    result = run(collection, "Entry costs of Fund Alpha?", chat)
    assert result.checked.found
    assert result.checked.answer == "Up to 5.00%."
    (cited,) = result.checked.citations
    assert (cited.kid_id, cited.page, cited.isin) == ("alpha", 2, "AA0000000001")
    assert result.error is None
    assert (result.prompt_tokens, result.output_tokens) == (1234, 56)
    assert set(result.seconds) == {"retrieve", "generate"}


def test_a_named_fund_filters_retrieval(collection):
    chat = FakeChat(reply([], found=False, answer=REFUSAL))
    result = run(collection, "Entry costs of Fund Alpha?", chat)
    assert result.detection.isins == ("AA0000000001",)
    # precondition: unfiltered, beta would rank first
    assert [c["kid_id"] for c in result.chunks] == ["alpha", "alpha"]
    assert [c["page"] for c in result.chunks] == [2, 1]


def test_no_fund_named_searches_everything_in_ranking_order(collection):
    chat = FakeChat(reply([], found=False, answer=REFUSAL))
    result = run(collection, "Which fund has entry costs?", chat)
    assert result.detection.isins == ()
    assert [(c["kid_id"], c["page"]) for c in result.chunks] == [
        ("beta", 3),
        ("alpha", 2),
        ("alpha", 1),
    ]
    user = chat.calls[0]["messages"][1]["content"]
    first_block = user.split('<document index="2">')[0]
    assert "Fund Beta" in first_block and "Fund Alpha" not in first_block


def test_k_limits_the_blocks_in_the_prompt(collection):
    chat = FakeChat(reply([], found=False, answer=REFUSAL))
    result = run(collection, "Which fund has entry costs?", chat, k=1)
    assert len(result.chunks) == 1
    user = chat.calls[0]["messages"][1]["content"]
    assert '<document index="1">' in user
    assert '<document index="2">' not in user


def test_the_model_call_uses_the_fixed_settings(collection):
    chat = FakeChat(reply([], found=False, answer=REFUSAL))
    run(collection, "Entry costs of Fund Alpha?", chat)
    (call,) = chat.calls
    assert call["model"] == MODEL
    assert call["options"] == OPTIONS
    assert call["think"] is False
    assert call["format"] == Answer.model_json_schema()
    system, user = call["messages"]
    assert system == {"role": "system", "content": SYSTEM}
    assert user["role"] == "user"
    assert user["content"].endswith("\n\nQuestion: Entry costs of Fund Alpha?")


def test_unknown_isin_refuses_before_any_model_call(collection):
    result = run(collection, "Entry costs of XS1234567890?", no_call, embed_fn=no_call)
    assert result.checked.answer == REFUSAL
    assert not result.checked.found
    assert result.detection.unknown_isins == ("XS1234567890",)
    assert result.error == "ISIN not in the index: XS1234567890"
    assert (result.chunks, result.user, result.raw) == ([], "", None)
    assert result.seconds["generate"] == 0.0


def test_invalid_reply_gives_the_refusal_and_keeps_the_raw_text(collection):
    chat = FakeChat("not json at all")
    result = run(collection, "Entry costs of Fund Alpha?", chat)
    assert result.checked.answer == REFUSAL
    assert result.error.startswith("invalid reply")
    assert result.raw == "not json at all"


def test_invented_quote_gives_the_refusal_with_the_reason(collection):
    chat = FakeChat(reply([(1, "Entry costs 0.00%")]))
    result = run(collection, "Entry costs of Fund Alpha?", chat)
    assert result.checked.answer == REFUSAL
    (dropped,) = result.checked.dropped
    assert (dropped.block, dropped.reason) == (1, "quote not in block")


def test_quote_from_the_sibling_fund_is_dropped(collection):
    # unfiltered, so beta's block is in the prompt; the quote is from beta but
    # cited as block 2 (alpha p2): chunk-level check drops it
    chat = FakeChat(reply([(2, "Entry costs 1.00% of the amount")]))
    result = run(collection, "Which fund has entry costs?", chat)
    assert result.checked.answer == REFUSAL
    assert result.checked.dropped[0].reason == "quote not in block"


def test_kept_citations_are_always_retrieved_pages(collection):
    chat = FakeChat(
        reply([(1, "Entry costs 1.00%"), (2, "5.00% of the amount"), (9, "x")])
    )
    result = run(collection, "Which fund has entry costs?", chat)
    retrieved = {(c["kid_id"], c["page"]) for c in result.chunks}
    assert result.checked.citations
    assert {(c.kid_id, c.page) for c in result.checked.citations} <= retrieved
    assert [d.reason for d in result.checked.dropped] == ["no such block"]


def test_k_below_one_raises_before_any_model_call(collection):
    with pytest.raises(ValueError, match="k must be at least 1"):
        run(collection, "anything", no_call, k=0, embed_fn=no_call)


class SequenceChat:
    """Returns the given replies in order (raises a reply that is an exception)."""

    def __init__(self, *contents):
        self.contents = list(contents)
        self.calls = []

    def __call__(self, **kwargs):
        self.calls.append(kwargs)
        content = self.contents[len(self.calls) - 1]
        if isinstance(content, Exception):
            raise content
        return SimpleNamespace(
            message=SimpleNamespace(content=content),
            prompt_eval_count=100,
            eval_count=10,
        )


NUMBER_400 = reply([(1, "5.00% of the amount")], answer="Up to 5.00%, at most 400 EUR.")
INVENTED = reply([(1, "Entry costs 0.00%")])


def test_failed_quotes_get_one_retry_that_can_rescue_the_answer(collection):
    chat = SequenceChat(
        reply([(1, "Entry costs 5.00% of the whole amount")]),
        reply([(1, "5.00% of the amount")]),
    )
    result = run(collection, "Entry costs of Fund Alpha?", chat)
    assert result.attempts == 2
    assert result.checked.found
    assert result.checked.answer == "Up to 5.00%."
    first, retry = chat.calls
    assert retry["messages"][:2] == first["messages"]
    assert retry["messages"][2] == {"role": "assistant", "content": result.raw}
    assert retry["messages"][3]["role"] == "user"
    assert "is not in that document" in retry["messages"][3]["content"]
    assert (result.prompt_tokens, result.output_tokens) == (200, 20)


def test_unsupported_numbers_are_flagged_without_a_retry(collection):
    chat = SequenceChat(NUMBER_400)
    result = run(collection, "Entry costs of Fund Alpha?", chat)
    assert (len(chat.calls), result.attempts) == (1, 1)
    assert result.checked.answer == "Up to 5.00%, at most 400 EUR."
    assert result.unsupported_numbers == (400.0,)


@pytest.mark.parametrize(
    "content",
    [reply([(1, "5.00% of the amount")]), reply([], found=False, answer=REFUSAL)],
    ids=["supported_answer", "model_refuses"],
)
def test_no_retry_when_nothing_is_wrong(collection, content):
    chat = SequenceChat(content)
    result = run(collection, "Entry costs of Fund Alpha?", chat)
    assert (len(chat.calls), result.attempts) == (1, 1)
    assert result.retry_feedback is None


def test_an_invalid_retry_keeps_the_first_result(collection):
    chat = SequenceChat(INVENTED, "not json")
    result = run(collection, "Entry costs of Fund Alpha?", chat)
    assert result.checked.answer == REFUSAL
    assert result.retry_error.startswith("invalid reply")
    assert result.raw_retry == "not json"


def test_a_failed_retry_call_keeps_the_first_result(collection):
    chat = SequenceChat(INVENTED, ollama.ResponseError("Insufficient Memory", 500))
    result = run(collection, "Entry costs of Fund Alpha?", chat)
    assert result.attempts == 2
    assert result.checked.answer == REFUSAL
    assert result.retry_error.startswith("retry call failed")
    assert result.raw_retry is None


class RecordingRerank:
    """Scores later blocks higher (reverses the dense order) and records the pairs."""

    def __init__(self):
        self.pairs = []

    def __call__(self, pairs):
        self.pairs.append(pairs)
        return np.arange(len(pairs), dtype=float)


def test_rerank_reorders_the_dense_pool_and_keeps_k(collection):
    chat = SequenceChat(reply([], found=False, answer=REFUSAL))
    scorer = RecordingRerank()
    question = "Which fund has entry costs?"
    result = ask(
        question,
        collection,
        ALIASES,
        KNOWN,
        k=2,
        embed_fn=query_vector,
        chat=chat,
        rerank_fn=scorer,
    )
    (pairs,) = scorer.pairs
    # the whole dense pool, in dense order (beta p3, alpha p2, alpha p1), with headers
    assert [q for q, _ in pairs] == [question] * 3
    assert pairs[0][1].startswith("Fund: Fund Beta")
    assert [(c["kid_id"], c["page"]) for c in result.chunks] == [
        ("alpha", 1),
        ("alpha", 2),
    ]
    assert [c["rerank_score"] for c in result.chunks] == [2.0, 1.0]
    assert "rerank" in result.seconds
