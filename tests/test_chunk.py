from pathlib import Path

import pytest

from kid_assistant.chunk import (
    CHUNKERS,
    SECTIONS,
    TITLES,
    chunk_kids,
    fixed_chunks,
    load_kids,
    section_chunks,
    with_header,
)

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


def line(i: int) -> str:
    """A 48-character line whose number can be read back: 'line 07 xxx...'."""
    return f"line {i:02d} " + "x" * 40


def first_line_numbers(chunks: list[dict]) -> list[int]:
    return [int(c["text"].split()[1]) for c in chunks]


def test_fixed_chunks_pack_lines_with_overlap():
    kid = make_kid("\n".join(line(i) for i in range(20)))

    chunks = fixed_chunks(kid, size=200, overlap=60)

    assert all(len(c["text"]) <= 200 for c in chunks)
    assert first_line_numbers(chunks) == [0, 3, 6, 9, 12, 15, 18]


def test_fixed_chunks_never_cross_a_page():
    kid = make_kid(
        "\n".join(line(i) for i in range(6)),
        "\n".join(line(i) for i in range(6, 12)),
    )

    chunks = fixed_chunks(kid, size=200, overlap=60)

    assert [c["page"] for c in chunks] == [1, 1, 2, 2]
    assert first_line_numbers(chunks) == [0, 3, 6, 9]


def test_fixed_chunks_label_section_of_first_line():
    kid = make_kid(
        "Purpose\n"
        + "\n".join(line(i) for i in range(4))
        + "\nWhat are the costs?\n"
        + "\n".join(line(i) for i in range(4, 8))
    )

    chunks = fixed_chunks(kid, size=200, overlap=60)

    assert [c["section"] for c in chunks] == ["purpose", "purpose", "costs"]
    assert "What are the costs?" in chunks[1]["text"]


def test_fixed_chunks_keep_a_long_line_whole():
    long_line = "y" * 300
    kid = make_kid(f"{line(0)}\n{long_line}\n{line(1)}")

    chunks = fixed_chunks(kid, size=200, overlap=60)

    assert [c["text"] for c in chunks] == [line(0), long_line, line(1)]


def test_fixed_chunks_skip_a_blank_page():
    kid = make_kid(line(0), "   ", line(1))

    chunks = fixed_chunks(kid, size=200, overlap=60)

    assert [c["page"] for c in chunks] == [1, 3]


@pytest.mark.parametrize(
    ("size", "overlap"), [(0, 0), (200, -1), (200, 200), (200, 300)]
)
def test_fixed_chunks_reject_bad_parameters(size, overlap):
    with pytest.raises(ValueError, match="size|overlap"):
        fixed_chunks(make_kid(line(0)), size=size, overlap=overlap)


def test_fixed_chunks_lose_no_line_in_dev_kids():
    if not Path("data/raw").exists():
        pytest.skip("data/raw/ is absent, as in CI")
    for kid in load_kids(Path("data/manifest.csv")):
        chunks = fixed_chunks(kid)
        for page, page_text in enumerate(kid["pages"], start=1):
            expected = {ln for ln in page_text.splitlines() if ln.strip()}
            found = {
                ln
                for c in chunks
                if c["page"] == page
                for ln in c["text"].splitlines()
                if ln.strip()
            }
            assert found == expected, (kid["meta"]["kid_id"], page)
        for c in chunks:
            assert len(c["text"]) <= 800 or "\n" not in c["text"]


def make_meta_kid(*pages: str) -> dict:
    meta = {
        "kid_id": "fake",
        "isin": "LU0000000001",
        "fund": "Fake Fund",
        "share_class": "A EUR",
        "provider": "Fake AM",
        "language": "en",
    }
    return {"meta": meta, "pages": list(pages)}


@pytest.mark.parametrize("chunker", sorted(CHUNKERS))
def test_chunk_kids_adds_metadata_to_every_chunk(chunker):
    kid = make_meta_kid("Purpose\nText.\nWhat are the costs?\nCosts.", "More costs.")

    chunks = chunk_kids([kid], chunker)

    assert chunks
    for c in chunks:
        assert c["isin"] == "LU0000000001"
        assert c["fund"] == "Fake Fund"
        assert c["provider"] == "Fake AM"
        assert c["language"] == "en"
        assert c["kid_id"] == "fake"
        assert c["page"] >= 1
        assert c["section"] is None if chunker == "page" else c["section"] in KEYS


def test_chunk_kids_rejects_unknown_chunker():
    with pytest.raises(ValueError, match="unknown chunker"):
        chunk_kids([make_meta_kid("Purpose")], "sentence")


def test_with_header_puts_fund_isin_and_section_first():
    chunk = chunk_kids([make_meta_kid("What are the costs?\nCosts.")], "section")[0]

    text = with_header(chunk)

    assert text == (
        "Fund: Fake Fund A EUR | ISIN: LU0000000001 | Section: What are the costs?\n"
        "What are the costs?\nCosts."
    )
    assert chunk["text"] == "What are the costs?\nCosts."


def test_with_header_omits_section_for_page_chunks():
    chunk = chunk_kids([make_meta_kid("Some text.")], "page")[0]

    assert (
        with_header(chunk) == "Fund: Fake Fund A EUR | ISIN: LU0000000001\nSome text."
    )


def test_titles_cover_every_section_in_order():
    assert list(TITLES) == KEYS
