"""Citation check: a citation survives only if its quote is in the block it names."""

from kid_assistant.answer import (
    REFUSAL,
    Answer,
    CheckedCitation,
    Citation,
    check_answer,
    numbers,
    quote_in,
    unsupported_numbers,
)

GOLD_P = {
    "kid_id": "pictet_gold_p_usd",
    "isin": "CH0104850497",
    "fund": "Pictet CH Precious Metals Fund - Physical Gold",
    "share_class": "P USD",
    "page": 3,
    "text": "COSTS OVER TIME\nTotal costs USD 642 USD 1,212\nAnnual cost impact (*) 6.4%",
}
GOLD_I = {
    **GOLD_P,
    "kid_id": "pictet_gold_i_usd",
    "isin": "CH0104848269",
    "share_class": "I USD",
    "text": "COSTS OVER TIME\nTotal costs USD 627 USD 1,110\nAnnual cost impact (*) 6.3%",
}
GOLD_P_ENTRY = {
    **GOLD_P,
    "text": "Composition of Costs\nEntry costs Up to USD 500\nto a maximum of 5.00%.",
}
CHUNKS = [GOLD_P, GOLD_I, GOLD_P_ENTRY]


def answer(*citations: tuple[int, str], found: bool = True) -> Answer:
    return Answer(
        citations=[Citation(block=b, quote=q) for b, q in citations],
        found=found,
        answer="The total costs after one year are USD 642.",
    )


def test_quote_in_exact():
    assert quote_in("Total costs USD 642", GOLD_P["text"])


def test_quote_in_across_a_line_break():
    assert quote_in("COSTS OVER TIME Total costs", GOLD_P["text"])


def test_quote_in_ignores_repeated_spaces():
    assert quote_in("Total  costs   USD 642", GOLD_P["text"])


def test_quote_in_is_case_sensitive():
    assert not quote_in("total costs usd 642", GOLD_P["text"])


def test_quote_in_rejects_words_from_two_places():
    # Stitched across the interleaved row: every word is in the text, not in this order.
    assert "Composition" in GOLD_P_ENTRY["text"] and "5.00%." in GOLD_P_ENTRY["text"]
    assert not quote_in(
        "Composition of Costs to a maximum of 5.00%.", GOLD_P_ENTRY["text"]
    )


def test_valid_citation_gets_page_and_isin_from_the_chunk():
    checked = check_answer(answer((1, "Total costs USD 642")), CHUNKS)
    assert checked.found
    assert checked.answer == "The total costs after one year are USD 642."
    assert len(checked.citations) == 1
    cited = checked.citations[0]
    assert (cited.kid_id, cited.isin, cited.page) == (
        "pictet_gold_p_usd",
        "CH0104850497",
        3,
    )
    assert cited.quote == "Total costs USD 642"
    assert checked.dropped == []


def test_quote_from_another_block_is_dropped():
    # dev-005 with swapped blocks: the right line, attached to a block that lacks it.
    checked = check_answer(
        answer((1, "Total costs USD 642"), (3, "Total costs USD 642")), CHUNKS
    )
    assert [c.quote for c in checked.citations] == ["Total costs USD 642"]
    assert [(d.block, d.reason) for d in checked.dropped] == [(3, "quote not in block")]


def test_invented_quote_is_dropped():
    checked = check_answer(
        answer((1, "Total costs USD 642"), (1, "No entry costs apply")), CHUNKS
    )
    assert len(checked.citations) == 1
    assert [d.reason for d in checked.dropped] == ["quote not in block"]


def test_block_out_of_range_is_dropped():
    checked = check_answer(answer((1, "Total costs USD 642"), (4, "anything")), CHUNKS)
    assert len(checked.citations) == 1
    assert [(d.block, d.reason) for d in checked.dropped] == [(4, "no such block")]


def test_answer_with_no_surviving_citation_becomes_the_refusal():
    checked = check_answer(answer((2, "Total costs USD 642")), CHUNKS)
    assert not checked.found
    assert checked.answer == REFUSAL
    assert checked.citations == []
    assert [d.reason for d in checked.dropped] == ["quote not in block"]


def test_found_true_with_no_citations_becomes_the_refusal():
    checked = check_answer(answer(), CHUNKS)
    assert (checked.found, checked.answer, checked.citations) == (False, REFUSAL, [])


def test_found_false_is_the_refusal_whatever_else_the_reply_says():
    reply = answer((1, "Total costs USD 642"), found=False)
    checked = check_answer(reply, CHUNKS)
    assert (checked.found, checked.answer, checked.citations) == (False, REFUSAL, [])
    assert [d.reason for d in checked.dropped] == ["found is false"]


def test_refusal_text_with_found_true_is_the_refusal():
    reply = Answer(
        citations=[Citation(block=1, quote="Total costs USD 642")],
        found=True,
        answer=REFUSAL,
    )
    checked = check_answer(reply, CHUNKS)
    assert (checked.found, checked.answer, checked.citations) == (False, REFUSAL, [])


def test_refusal_has_one_exact_form():
    checked = check_answer(answer(found=False), CHUNKS)
    assert checked.answer == "I cannot find the answer in the provided documents."


def test_quote_in_ignores_list_markers():
    text = "via email; and/or\n(2) You may send your complaint in writing"
    assert quote_in("and/or You may send your complaint", text)


def test_quote_in_markers_never_drop_a_word():
    text = "We do not charge an entry fee (1) for this product."
    quote = "We do charge an entry fee"
    assert all(w in text.split() for w in quote.split())  # precondition
    assert not quote_in(quote, text)


def test_numbers_reads_thousands_and_ignores_isins():
    assert numbers("USD 15,070 or 15 070, 4.00% for LU0128496485") == {15070.0, 4.0}


def test_unsupported_numbers_flags_a_number_in_no_quote():
    cited = [
        CheckedCitation(
            block=1,
            kid_id="k",
            isin="FR0010135103",
            fund="Carmignac Patrimoine",
            share_class="A EUR Acc",
            page=3,
            quote="Entry costs Max. 4.00% of the amount you pay in",
        )
    ]
    answer = "A maximum of 4% of the amount paid in, with a cap of up to 400 EUR."
    assert unsupported_numbers(answer, "What are the entry costs?", cited) == [400.0]


def test_unsupported_numbers_allows_question_and_fund_name():
    cited = [
        CheckedCitation(
            block=1,
            kid_id="k",
            isin="IE00B14X4S71",
            fund="iShares $ Treasury Bond 1-3yr UCITS ETF",
            share_class="USD Dist",
            page=3,
            quote="Recommended holding period: 3 years",
        )
    ]
    answer = "For the 1-3yr ETF, hold it 3 years; the question said after 2 years."
    question = "Is 2 years enough?"
    assert unsupported_numbers(answer, question, cited) == []
