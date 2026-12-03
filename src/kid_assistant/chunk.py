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
