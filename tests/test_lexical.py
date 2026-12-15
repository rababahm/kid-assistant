import numpy as np
import pytest

from kid_assistant.lexical import (
    BM25_B,
    BM25_K1,
    BM25_METHOD,
    bm25_scores,
    build_bm25,
    tokenize,
)

TEXTS = [
    "Reference indicator: 40% ICE BofA Global Government Index, 20% €STR.",
    "Benchmark: Euro Short Term Rate (€STR). Used for performance measurement.",
    "The fund invests in global government and corporate bonds.",
    "The fund may invest in contingent convertible bonds (CoCos).",
]


@pytest.mark.parametrize(
    ("text", "tokens"),
    [
        ("€STR", ["str"]),
        ("1-3yr", ["3yr"]),
        ("0.20%", ["20"]),
        ("NASDAQ-100", ["nasdaq", "100"]),
        ("IE00B14X4S71", ["ie00b14x4s71"]),
        ("Fund's", ["fund"]),
        ("the of and", []),
    ],
)
def test_tokenizer_facts(text, tokens):
    assert tokenize(text) == tokens


def test_settings_reach_the_retriever():
    index = build_bm25(TEXTS)
    retriever = index.retriever
    assert (retriever.k1, retriever.b, retriever.method) == (
        BM25_K1,
        BM25_B,
        BM25_METHOD,
    )


def test_rare_words_rank_their_text_first():
    scores = bm25_scores(build_bm25(TEXTS), "Which index includes the ICE BofA?")
    assert int(np.argmax(scores)) == 0
    assert scores[0] > 2 * np.sort(scores)[-2]


def test_scores_cover_every_text_in_index_order_as_float64():
    question = "contingent convertible bonds"
    forward = bm25_scores(build_bm25(TEXTS), question)
    backward = bm25_scores(build_bm25(TEXTS[::-1]), question)
    assert forward.shape == (len(TEXTS),)
    assert forward.dtype == np.float64
    assert forward == pytest.approx(backward[::-1])


def test_unknown_words_score_zero():
    assert bm25_scores(build_bm25(TEXTS), "zebra xylophone") == pytest.approx(
        np.zeros(len(TEXTS))
    )


def test_question_with_no_tokens_scores_zero_everywhere():
    question = "Is it a, or the?"
    assert tokenize(question) == []  # precondition: nothing left to search
    scores = bm25_scores(build_bm25(TEXTS), question)
    assert scores.shape == (len(TEXTS),)
    assert not scores.any()


def test_empty_corpus_raises():
    with pytest.raises(ValueError, match="no texts"):
        build_bm25([])
