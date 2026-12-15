"""Keyword retrieval with BM25 (bm25s), built in memory from the chunk texts.

The index is rebuilt on every run from the texts the embedding model sees (context
header plus chunk text): 483 chunks take about a second, and there is no second
index on disk that could fall out of step with Chroma.

Tokeniser (bm25s defaults, pinned in tests): lowercase, tokens of two or more word
characters, English stopwords removed. So "€STR" becomes "str", "1-3yr" "3yr",
"0.20%" "20", "NASDAQ-100" "nasdaq" and "100", "fund's" "fund"; an ISIN stays one
token.
"""

from dataclasses import dataclass

import bm25s
import numpy as np

BM25_K1 = 1.5
BM25_B = 0.75
BM25_METHOD = "lucene"


@dataclass(frozen=True)
class Bm25Index:
    retriever: bm25s.BM25
    n_docs: int


def tokenize(text: str) -> list[str]:
    return bm25s.tokenize(text, return_ids=False, show_progress=False)[0]


def build_bm25(texts: list[str]) -> Bm25Index:
    if not texts:
        raise ValueError("no texts to index")
    retriever = bm25s.BM25(k1=BM25_K1, b=BM25_B, method=BM25_METHOD)
    retriever.index(bm25s.tokenize(texts, show_progress=False), show_progress=False)
    return Bm25Index(retriever, len(texts))


def bm25_scores(index: Bm25Index, question: str) -> np.ndarray:
    """BM25 score of every indexed text, in index order, as float64.

    A question with no indexable token (only stopwords or one-letter words) scores
    0 everywhere; bm25s itself raises IndexError on an empty query.
    """
    tokens = tokenize(question)
    if not tokens:
        return np.zeros(index.n_docs)
    return index.retriever.get_scores(tokens).astype(np.float64)
