"""Load KID PDFs and turn them into chunks with their kid_id, page and section."""

import csv
import hashlib
import re
from pathlib import Path

import pdfplumber

RAW_DIR = Path("data/raw")

# Mandated KID headings in regulation order, matched at the start of a stripped line.
SECTIONS = [
    ("purpose", r"purpose$"),
    ("product", r"product$"),
    ("what_is", r"what is this product"),
    ("risks", r"what are the risks"),
    ("unable_to_pay", r"what happens if"),
    ("costs", r"what are the costs"),
    ("holding", r"how long should i hold it"),
    ("complain", r"how can i complain"),
    ("other", r"other relevant information"),
]
PATTERNS = [re.compile(pattern, re.IGNORECASE) for _, pattern in SECTIONS]


FIXED_SIZE = 800
FIXED_OVERLAP = 200


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_kids(
    manifest: Path, split: str = "dev", raw_dir: Path = RAW_DIR
) -> list[dict]:
    """Each KID of one split as {"meta": manifest row, "pages": page texts}, hash-checked."""
    with open(manifest, newline="") as f:
        rows = [r for r in csv.DictReader(f) if r["split"] == split]
    kids = []
    for row in rows:
        pdf_path = raw_dir / f"{row['kid_id']}.pdf"
        if sha256(pdf_path) != row["sha256"]:
            raise ValueError(f"{pdf_path} does not match the manifest sha256")
        with pdfplumber.open(pdf_path) as pdf:
            pages = [page.extract_text(x_tolerance=2) or "" for page in pdf.pages]
        kids.append({"meta": row, "pages": pages})
    return kids


def page_chunks(kid: dict) -> list[dict]:
    """One chunk per page of one KID; pages are numbered from 1."""
    kid_id = kid["meta"]["kid_id"]
    return [
        {"kid_id": kid_id, "page": number, "text": text}
        for number, text in enumerate(kid["pages"], start=1)
    ]


def heading_index(line: str) -> int | None:
    """Position in SECTIONS of the heading this line starts with, or None."""
    stripped = line.strip()
    for i, pattern in enumerate(PATTERNS):
        if pattern.match(stripped):
            return i
    return None


def section_chunks(kid: dict) -> list[dict]:
    """Chunks of one KID, split at the mandated headings and at page breaks.

    A heading starts a new section only if it comes later in SECTIONS than the
    current one, so headings repeated inside tables are ignored. A section that
    runs onto the next page continues there under the same key: one page per chunk.
    """
    kid_id = kid["meta"]["kid_id"]
    chunks = []

    def emit(lines: list[str], page: int, current: int) -> None:
        text = "\n".join(lines)
        if text.strip():
            chunks.append(
                {
                    "kid_id": kid_id,
                    "page": page,
                    "section": SECTIONS[current][0],
                    "text": text,
                }
            )

    current = 0
    for page, page_text in enumerate(kid["pages"], start=1):
        lines = []
        for line in page_text.splitlines():
            i = heading_index(line)
            if i is not None and i > current:
                emit(lines, page, current)
                lines = []
                current = i
            lines.append(line)
        emit(lines, page, current)
    return chunks


def _joined_length(window: list[tuple[str, str]]) -> int:
    """Length of the window's lines joined with newlines."""
    return sum(len(line) for line, _ in window) + max(len(window) - 1, 0)


def _pack(
    labelled: list[tuple[str, str]], size: int, overlap: int
) -> list[list[tuple[str, str]]]:
    """Split one page's (line, section) pairs into overlapping windows of whole lines."""
    windows = []
    window = []
    for item in labelled:
        if window and _joined_length(window + [item]) > size:
            windows.append(window)
            tail = []
            for prev in reversed(window):
                if _joined_length([prev] + tail) > overlap:
                    break
                tail.insert(0, prev)
            window = tail if _joined_length(tail + [item]) <= size else []
        window.append(item)
    if window:
        windows.append(window)
    return windows


def fixed_chunks(
    kid: dict, size: int = FIXED_SIZE, overlap: int = FIXED_OVERLAP
) -> list[dict]:
    """Chunks of whole lines, at most `size` characters, within one page.

    Each chunk repeats the last lines of the previous one, up to `overlap`
    characters. A line longer than `size` is kept whole as its own chunk. The
    section is that of the chunk's first line, by the same order rule as
    section_chunks.
    """
    if size <= 0:
        raise ValueError(f"size must be positive, got {size}")
    if not 0 <= overlap < size:
        raise ValueError(f"overlap must be at least 0 and below size, got {overlap}")
    kid_id = kid["meta"]["kid_id"]
    chunks = []
    current = 0
    for page, page_text in enumerate(kid["pages"], start=1):
        labelled = []
        for line in page_text.splitlines():
            i = heading_index(line)
            if i is not None and i > current:
                current = i
            labelled.append((line, SECTIONS[current][0]))
        for window in _pack(labelled, size, overlap):
            text = "\n".join(line for line, _ in window)
            if text.strip():
                chunks.append(
                    {
                        "kid_id": kid_id,
                        "page": page,
                        "section": window[0][1],
                        "text": text,
                    }
                )
    return chunks


CHUNKERS = {"page": page_chunks, "section": section_chunks, "fixed": fixed_chunks}
META_FIELDS = ("isin", "fund", "share_class", "provider", "language")

TITLES = {
    "purpose": "Purpose",
    "product": "Product",
    "what_is": "What is this product?",
    "risks": "What are the risks and what could I get in return?",
    "unable_to_pay": "What happens if the manufacturer is unable to pay out?",
    "costs": "What are the costs?",
    "holding": "How long should I hold it and can I take money out early?",
    "complain": "How can I complain?",
    "other": "Other relevant information",
}


def chunk_kids(kids: list[dict], chunker: str) -> list[dict]:
    """Run one chunker on every KID and add the manifest fields to each chunk."""
    if chunker not in CHUNKERS:
        raise ValueError(f"unknown chunker {chunker!r}; choose from {sorted(CHUNKERS)}")
    chunks = []
    for kid in kids:
        meta = {field: kid["meta"][field] for field in META_FIELDS}
        for chunk in CHUNKERS[chunker](kid):
            chunks.append({**meta, "section": None, **chunk})
    return chunks


def with_header(chunk: dict) -> str:
    """Chunk text with fund, ISIN and section in front: for embedding only, never stored."""
    fund = f"{chunk['fund']} {chunk['share_class']}".strip()
    parts = [f"Fund: {fund}", f"ISIN: {chunk['isin']}"]
    if chunk["section"] is not None:
        parts.append(f"Section: {TITLES[chunk['section']]}")
    return " | ".join(parts) + "\n" + chunk["text"]
