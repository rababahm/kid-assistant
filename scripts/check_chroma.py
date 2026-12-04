"""Check that Chroma ranks the dev chunks like NumPy top_k, for every chunker.

Usage: uv run python scripts/check_chroma.py [--model <embedding model>]

Same document and query vectors go to both. For each question and chunker the
top 5 distinct pages are compared: identical, tie swap (pages whose scores
differ by less than TOL), or unexplained. Exit code 1 if anything is
unexplained. Dev only; builds collections in INDEX_DIR.
"""

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import chromadb
import ollama

from kid_assistant.chunk import CHUNKERS, chunk_kids, load_kids
from kid_assistant.embed import DEFAULT_MODEL, embed
from kid_assistant.index import (
    INDEX_DIR,
    build_index,
    chunk_ids,
    collection_name,
    search,
)
from kid_assistant.retrieve import top_k

MANIFEST = Path("data/manifest.csv")
QUESTIONS = Path("questions/dev.jsonl")
K = 5
TOL = 1e-5


def load_questions(path: Path) -> list[dict]:
    """All dev questions, answerable or not; stops on any non-dev line."""
    questions = [json.loads(line) for line in path.read_text().splitlines() if line]
    not_dev = [q["id"] for q in questions if q["split"] != "dev"]
    if not_dev:
        sys.exit(f"{path} has non-dev questions: {not_dev}")
    return questions


def model_digest(model: str) -> str:
    for m in ollama.list().models:
        if m.model in (model, f"{model}:latest"):
            return m.digest
    sys.exit(f"model {model!r} not found by ollama list")


def page_scores(ranked: list[tuple[tuple[str, int], float]]) -> dict:
    """Best score of each page, in rank order (first occurrence wins)."""
    best = {}
    for page, score in ranked:
        best.setdefault(page, score)
    return best


def compare(numpy_pages: dict, chroma_pages: dict) -> tuple[str, list[str]]:
    """Classify one question: identical, tie swap or unexplained, with reasons."""
    a = list(numpy_pages)[:K]
    b = list(chroma_pages)[:K]
    problems = []
    for page in b:
        if page not in numpy_pages:
            problems.append(f"{page} ranked by Chroma but unknown to NumPy")
        elif abs(chroma_pages[page] - numpy_pages[page]) >= TOL:
            problems.append(
                f"{page} score {chroma_pages[page]:.6f} vs {numpy_pages[page]:.6f}"
            )
    swaps = []
    for i, (pa, pb) in enumerate(zip(a, b, strict=True)):
        if pa == pb:
            continue
        gap = abs(numpy_pages[pa] - numpy_pages.get(pb, float("inf")))
        if gap < TOL:
            swaps.append(f"rank {i + 1}: {pa} / {pb}, gap {gap:.1e}")
        else:
            problems.append(f"rank {i + 1}: NumPy {pa}, Chroma {pb}, gap {gap:.1e}")
    if problems:
        return "unexplained", problems + swaps
    if swaps:
        return "tie swap", swaps
    return "identical", []


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", default=DEFAULT_MODEL, help="embedding model")
    args = parser.parse_args()

    questions = load_questions(QUESTIONS)
    digest = model_digest(args.model)
    kids = load_kids(MANIFEST)
    query_matrix = embed([q["question"] for q in questions], "query", model=args.model)
    client = chromadb.PersistentClient(path=INDEX_DIR)

    unexplained = 0
    for chunker in sorted(CHUNKERS):
        chunks = chunk_kids(kids, chunker)
        doc_matrix = embed([c["text"] for c in chunks], "document", model=args.model)
        name = collection_name(chunker, args.model, header=False)
        collection = build_index(client, name, chunks, doc_matrix, args.model, digest)
        page_of = {
            cid: (c["kid_id"], c["page"])
            for cid, c in zip(chunk_ids(chunks), chunks, strict=True)
        }

        outcomes = Counter()
        for question, query in zip(questions, query_matrix, strict=True):
            idx, scores = top_k(query, doc_matrix, k=len(chunks))
            numpy_pages = page_scores(
                [
                    ((chunks[i]["kid_id"], chunks[i]["page"]), s)
                    for i, s in zip(idx, scores)
                ]
            )
            chroma_pages = page_scores(
                [(page_of[cid], s) for cid, s in search(collection, query, args.model)]
            )
            outcome, notes = compare(numpy_pages, chroma_pages)
            outcomes[outcome] += 1
            for note in notes:
                print(f"  {chunker:<8} {question['id']}  {outcome}: {note}")
        unexplained += outcomes["unexplained"]
        print(
            f"{chunker:<8} {len(chunks)} chunks, {len(questions)} questions: "
            f"identical {outcomes['identical']}, tie swap {outcomes['tie swap']}, "
            f"unexplained {outcomes['unexplained']}"
        )
    sys.exit(1 if unexplained else 0)


if __name__ == "__main__":
    main()
