"""Tests for the chat page's formatting; no Gradio needed."""

import subprocess
import sys

from kid_assistant.answer import REFUSAL, CheckedAnswer, CheckedCitation
from kid_assistant.app import format_reply
from kid_assistant.ask import AskResult
from kid_assistant.funds import Detection

ANSWER = "The total costs after one year are USD 642."
QUOTE = "Total costs USD 642"


def chunk(
    text=QUOTE, page=3, section="costs", score=0.661, share_class="P USD"
) -> dict:
    fields = {
        "kid_id": "gold_p",
        "isin": "XX0000000001",
        "fund": "Gold Fund",
        "share_class": share_class,
        "page": page,
        "section": section,
        "score": score,
        "text": text,
    }
    return {k: v for k, v in fields.items() if v is not None}  # as chunk_metadata


def cite(block: int, page: int = 3, quote: str = QUOTE) -> CheckedCitation:
    return CheckedCitation(
        block=block,
        kid_id="gold_p",
        isin="XX0000000001",
        fund="Gold Fund",
        share_class="P USD",
        page=page,
        quote=quote,
    )


def result(
    answer=ANSWER, citations=(), chunks=(), error=None, numbers=(), found=True
) -> AskResult:
    return AskResult(
        question="What are the total costs?",
        detection=Detection(isins=(), unknown_isins=(), matched=()),
        chunks=list(chunks),
        user="",
        raw=None,
        checked=CheckedAnswer(
            found=found, answer=answer, citations=list(citations), dropped=[]
        ),
        error=error,
        prompt_tokens=None,
        output_tokens=None,
        seconds={},
        unsupported_numbers=tuple(numbers),
    )


def test_answer_lists_kept_citations_like_the_command_line():
    citations = [cite(1, quote="Total costs\nUSD  642"), cite(3, page=2, quote="642")]
    answer_md, _ = format_reply(result(citations=citations))
    assert answer_md == (
        f"{ANSWER}\n\n**Sources**\n"
        '- Gold Fund P USD, page 3: "Total costs USD 642"\n'
        '- Gold Fund P USD, page 2: "642"'
    )


def test_refusal_is_the_sentence_alone():
    answer_md, _ = format_reply(result(answer=REFUSAL, found=False))
    assert answer_md == REFUSAL


def test_unsupported_numbers_add_one_check_line():
    answer_md, _ = format_reply(result(citations=[cite(1)], numbers=(4.0, 0.5)))
    assert answer_md.endswith("\n\n**Check:** numbers in no cited quote: 4, 0.5.")
    assert "4.0" not in answer_md


def test_passages_in_prompt_order_with_the_cited_block_marked():
    chunks = [chunk(), chunk(page=2, score=0.655), chunk(page=1, score=0.6)]
    _, passages = format_reply(result(citations=[cite(2, page=2)], chunks=chunks))
    headings = [line for line in passages.splitlines() if line.startswith("**[")]
    assert headings == [
        "**[1] Gold Fund P USD, page 3, costs** (score 0.661)",
        "**[2] Gold Fund P USD, page 2, costs** (score 0.655, cited)",
        "**[3] Gold Fund P USD, page 1, costs** (score 0.600)",
    ]


def test_one_passage_exact_text():
    _, passages = format_reply(result(chunks=[chunk()]))
    assert passages == (
        f"**[1] Gold Fund P USD, page 3, costs** (score 0.661)\n\n```text\n{QUOTE}\n```"
    )


def test_document_text_stays_inside_the_fence_unchanged():
    text = "# Heading\n<b>x</b> | a | b |"
    _, passages = format_reply(result(chunks=[chunk(text=text)]))
    assert passages.endswith(f"\n\n```text\n{text}\n```")
    assert passages.count("```") == 2


def test_missing_share_class_and_section():
    one = chunk(share_class=None, section=None, score=0.5)
    _, passages = format_reply(result(chunks=[one]))
    assert "share_class" not in one  # precondition: absent, as in Chroma metadata
    assert passages.splitlines()[0] == "**[1] Gold Fund, page 3, -** (score 0.500)"


def test_no_chunks_and_no_error_give_no_passages():
    assert format_reply(result(answer=REFUSAL, found=False)) == (REFUSAL, "")


def test_error_without_chunks_gives_the_note_alone():
    r = result(answer=REFUSAL, found=False, error="unknown ISIN XX9999999999")
    assert format_reply(r)[1] == "Note: unknown ISIN XX9999999999"


def test_error_comes_before_the_passages():
    _, passages = format_reply(result(chunks=[chunk()], error="invalid reply"))
    assert passages.startswith("Note: invalid reply\n\n**[1] ")


def test_importing_the_app_does_not_import_gradio():
    code = "import sys, kid_assistant.app; print('gradio' in sys.modules)"
    out = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True
    )
    assert out.stdout.strip() == "False"
