from pathlib import Path

import pytest

from kid_assistant.chunk import SECTIONS, load_kids, section_chunks

KEYS = [key for key, _ in SECTIONS]


def make_kid(*pages: str) -> dict:
    return {"meta": {"kid_id": "fake"}, "pages": list(pages)}


def test_heading_starts_new_chunk():
    kid = make_kid(
        "Key Information Document\nPurpose\nThis document helps.\nProduct\nFund X"
    )

    chunks = section_chunks(kid)

    assert [(c["page"], c["section"]) for c in chunks] == [
        (1, "purpose"),
        (1, "product"),
    ]
    assert chunks[0]["text"].startswith("Key Information Document")
    assert chunks[1]["text"].startswith("Product")


def test_section_crossing_page_break_creates_two_chunks():
    kid = make_kid(
        "Purpose\nThis document helps.\nWhat are the costs?\nCosts start here.",
        "Costs continue here.",
        "How can I complain?\nWrite to us.",
    )

    chunks = section_chunks(kid)

    assert [(c["page"], c["section"]) for c in chunks] == [
        (1, "purpose"),
        (1, "costs"),
        (2, "costs"),
        (3, "complain"),
    ]


def test_repeated_heading_does_not_start_new_chunk():
    kid = make_kid(
        "What are the costs?\n"
        "Some cost information.\n"
        "WHAT ARE THE COSTS? IF YOU EXIT AFTER 1 YEAR\n"
        "More cost information.\n"
        "How can I complain?\n"
        "Write to us."
    )

    chunks = section_chunks(kid)

    assert [(c["page"], c["section"]) for c in chunks] == [
        (1, "costs"),
        (1, "complain"),
    ]
    assert "WHAT ARE THE COSTS? IF YOU EXIT AFTER 1 YEAR" in chunks[0]["text"]
    assert "More cost information." in chunks[0]["text"]


def test_earlier_heading_does_not_start_new_chunk():
    kid = make_kid(
        "What are the costs?\n"
        "Some cost information.\n"
        "What happens if the manufacturer is unable to pay out?\n"
        "More cost information."
    )

    chunks = section_chunks(kid)

    assert [(c["page"], c["section"]) for c in chunks] == [(1, "costs")]
    assert "unable to pay out" in chunks[0]["text"]


def test_product_name_does_not_start_product_section():
    kid = make_kid(
        "Purpose\nProduct name: X\nMore purpose information.\nProduct\nFund X"
    )

    chunks = section_chunks(kid)

    assert [(c["page"], c["section"]) for c in chunks] == [
        (1, "purpose"),
        (1, "product"),
    ]
    assert "Product name: X" in chunks[0]["text"]
    assert chunks[1]["text"].startswith("Product\n")


def test_heading_with_trailing_text_starts_new_section():
    kid = make_kid(
        "Purpose\n"
        "This document helps.\n"
        "How long should I hold it and can I take money out early? "
        "Recommended holding period: 5 years"
    )

    chunks = section_chunks(kid)

    assert [(c["page"], c["section"]) for c in chunks] == [
        (1, "purpose"),
        (1, "holding"),
    ]
    assert "Recommended holding period: 5 years" in chunks[1]["text"]


def test_chunks_are_valid_and_nonempty():
    kid = make_kid(
        "Key Information Document\nPurpose\nThis document helps.\nProduct\nFund X",
        "   ",
        "How can I complain?\nWrite to us.",
    )

    chunks = section_chunks(kid)

    assert [(c["page"], c["section"]) for c in chunks] == [
        (1, "purpose"),
        (1, "product"),
        (3, "complain"),
    ]
    assert all(c["text"].strip() for c in chunks)
    assert all(c["page"] >= 1 for c in chunks)
    assert all(c["section"] in KEYS for c in chunks)
    assert all(c["kid_id"] == "fake" for c in chunks)


def test_all_nine_sections_found_in_each_dev_kid():
    if not Path("data/raw").exists():
        pytest.skip("data/raw/ is absent, as in CI")
    for kid in load_kids(Path("data/manifest.csv")):
        found = list(dict.fromkeys(c["section"] for c in section_chunks(kid)))
        assert found == KEYS, kid["meta"]["kid_id"]
