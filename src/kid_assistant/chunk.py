"""Load KID PDFs and turn them into chunks with their kid_id and page."""

import csv
import hashlib
from pathlib import Path

import pdfplumber

RAW_DIR = Path("data/raw")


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
