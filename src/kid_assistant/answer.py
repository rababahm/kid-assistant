"""Answer a question from retrieved chunks, with every citation checked in code.

The model cites a block number and a quote; page and ISIN always come from the
chunk's metadata, never from the model.
"""

import re
from dataclasses import dataclass

from pydantic import BaseModel, Field

REFUSAL = "I cannot find the answer in the provided documents."
LIST_MARKER = re.compile(r"\(\d{1,2}\)")
NUMBER = re.compile(r"\d{1,3}(?:[ ,\u00a0\u202f]\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?")
ISIN = re.compile(r"\b[A-Z]{2}[A-Z0-9]{9}\d\b")


class Citation(BaseModel):
    block: int = Field(
        ge=1, description="Index of the <document> block the quote is copied from"
    )
    quote: str = Field(
        min_length=1,
        description=(
            "Words copied exactly from that block's <document_content>, "
            "never from the <source> line"
        ),
    )


class Answer(BaseModel):
    """Field order is generation order: quotes first, then the decision, then the answer."""

    citations: list[Citation] = Field(
        description=(
            "The quotes that answer the question, one per block used; "
            "empty if no matching document contains the answer"
        )
    )
    found: bool = Field(
        description="True only if a document about the fund in the question answers it"
    )
    answer: str = Field(
        description=f"One or two sentences; if found is false, exactly: {REFUSAL}"
    )


@dataclass(frozen=True)
class CheckedCitation:
    """A citation that passed the check: its block, and page and ISIN from the chunk."""

    block: int
    kid_id: str
    isin: str
    fund: str
    share_class: str
    page: int
    quote: str


@dataclass(frozen=True)
class Dropped:
    block: int
    quote: str
    reason: str


@dataclass(frozen=True)
class CheckedAnswer:
    found: bool
    answer: str
    citations: list[CheckedCitation]
    dropped: list[Dropped]


def squash(text: str) -> str:
    """Collapse line breaks and repeated spaces into single spaces."""
    return " ".join(text.split())


def quote_in(quote: str, text: str) -> bool:
    """Exact match after collapsing whitespace, list markers such as "(2)" ignored.

    Markers are removed on both sides, so no word can go missing (a dropped
    "not" still fails).
    """
    return squash(LIST_MARKER.sub(" ", quote)) in squash(LIST_MARKER.sub(" ", text))


def numbers(text: str) -> set[float]:
    """Numbers as values: "15,070", "15 070" and "15070" are one number; ISINs ignored.

    Values, not strings: "4%" and "4.00%" match, and so would "USD 4" and "4.00%".
    """
    text = ISIN.sub(" ", text)
    return {float(re.sub(r"[ ,\u00a0\u202f]", "", m)) for m in NUMBER.findall(text)}


def unsupported_numbers(
    answer: str, question: str, citations: list[CheckedCitation]
) -> list[float]:
    """Numbers in the answer found in no kept quote, in the question or in a cited
    fund's name and share class. Words such as "five" are not seen."""
    allowed = numbers(question)
    for c in citations:
        allowed |= numbers(c.quote) | numbers(f"{c.fund} {c.share_class}")
    return sorted(numbers(answer) - allowed)


def refusal(dropped: list[Dropped]) -> CheckedAnswer:
    return CheckedAnswer(found=False, answer=REFUSAL, citations=[], dropped=dropped)


def check_answer(reply: Answer, chunks: list[dict]) -> CheckedAnswer:
    """Keep citations whose quote is in the block they name; no citation left, no answer.

    chunks are the blocks in prompt order: block n is chunks[n - 1].
    """
    if not reply.found or reply.answer.strip() == REFUSAL:
        reason = "found is false" if not reply.found else "answer is the refusal"
        return refusal([Dropped(c.block, c.quote, reason) for c in reply.citations])
    kept, dropped = [], []
    for citation in reply.citations:
        if citation.block > len(chunks):
            dropped.append(Dropped(citation.block, citation.quote, "no such block"))
            continue
        chunk = chunks[citation.block - 1]
        if not quote_in(citation.quote, chunk["text"]):
            dropped.append(
                Dropped(citation.block, citation.quote, "quote not in block")
            )
            continue
        kept.append(
            CheckedCitation(
                block=citation.block,
                kid_id=chunk["kid_id"],
                isin=chunk["isin"],
                fund=chunk["fund"],
                share_class=chunk.get("share_class", ""),
                page=chunk["page"],
                quote=citation.quote,
            )
        )
    if not kept:
        return refusal(dropped)
    return CheckedAnswer(
        found=True, answer=reply.answer, citations=kept, dropped=dropped
    )
