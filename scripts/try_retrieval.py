"""Run five free-form questions through the page retriever and print the top 5."""

import csv
from pathlib import Path

import pdfplumber

from kid_assistant.embed import embed
from kid_assistant.retrieve import top_k

QUESTIONS = [
    (
        "What is the recommended holding period of LU0128496485?",
        "pictet_st_mm_usd_p",
        [2, 3],
    ),
    (
        "What are the entry costs of Carmignac Patrimoine?",
        "carmignac_patrimoine_a_eur_acc",
        [3],
    ),
    (
        "Which fund tracks the Nasdaq-100 index?",
        "invesco_eqqq_nasdaq100_dist",
        [1],
    ),
    (
        "What is the investment objective of the iShares MSCI World ETF?",
        "ishares_msci_world_usd_acc",
        [1],
    ),
    (
        "What are the total costs after one year for Pictet Gold P USD?",
        "pictet_gold_p_usd",
        [3],
    ),
]


def dev_pages() -> list[dict]:
    with open("data/manifest.csv", newline="") as f:
        rows = [r for r in csv.DictReader(f) if r["split"] == "dev"]
    chunks = []
    for row in rows:
        pdf_path = Path("data/raw") / f"{row['kid_id']}.pdf"
        with pdfplumber.open(pdf_path) as pdf:
            for number, page in enumerate(pdf.pages, start=1):
                text = page.extract_text(x_tolerance=2) or ""
                chunks.append({"kid_id": row["kid_id"], "page": number, "text": text})
    return chunks


def main() -> None:
    chunks = dev_pages()
    matrix = embed([c["text"] for c in chunks], "document")
    print(f"{len(chunks)} pages, matrix {matrix.shape}")
    for question, gold_kid, gold_pages in QUESTIONS:
        query = embed([question], "query")[0]
        idx, scores = top_k(query, matrix, k=5)
        print(f"\nQ: {question}\n   gold: {gold_kid} pages {gold_pages}")
        for rank, (i, score) in enumerate(zip(idx, scores), start=1):
            c = chunks[i]
            hit = "*" if c["kid_id"] == gold_kid and c["page"] in gold_pages else " "
            snippet = " ".join(c["text"].split())[:80]
            print(f"{hit} {rank}. {score:.3f}  {c['kid_id']} p{c['page']}  {snippet}")


if __name__ == "__main__":
    main()
