"""Turn KID PDFs into chunks with their kid_id and page."""

import csv
import hashlib
import sys
from pathlib import Path

import pdfplumber


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def page_chunks(manifest: Path) -> list[dict]:
    """One chunk per page of each dev KID, hash-checked against the manifest."""
    with open(manifest, newline="") as f:
        rows = [r for r in csv.DictReader(f) if r["split"] == "dev"]
    chunks = []
    for row in rows:
        pdf_path = Path("data/raw") / f"{row['kid_id']}.pdf"
        if sha256(pdf_path) != row["sha256"]:
            sys.exit(f"{pdf_path} does not match the manifest sha256")
        with pdfplumber.open(pdf_path) as pdf:
            for number, page in enumerate(pdf.pages, start=1):
                text = page.extract_text(x_tolerance=2) or ""
                chunks.append({"kid_id": row["kid_id"], "page": number, "text": text})
    return chunks
