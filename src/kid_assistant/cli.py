"""The `kid` command: build the retrieval index and search it.

    kid index                       index the 20 English KIDs (dev and test)
    kid search "..." [--isin X] [-k 5]

The configuration is the one chosen in docs/decisions.md section 4: fixed
chunks with the context header, embedded with embeddinggemma.
"""

import argparse
import sys
from pathlib import Path
from time import perf_counter
from typing import NoReturn

import chromadb

from kid_assistant.chunk import chunk_kids, load_kids, with_header
from kid_assistant.embed import DEFAULT_MODEL, embed, model_digest
from kid_assistant.index import INDEX_DIR, build_index, collection_name, search

MANIFEST = Path("data/manifest.csv")
SPLITS = ("dev", "test")  # the 20 English KIDs; fr_stretch stays out
CHUNKER = "fixed"
HEADER = True
MODEL = DEFAULT_MODEL
COLLECTION = collection_name(CHUNKER, MODEL, HEADER)
SNIPPET = 120


def fail(message: str) -> NoReturn:
    print(f"kid: {message}", file=sys.stderr)
    sys.exit(2)


def top_chunks(collection, ranked: list[tuple[str, float]], k: int) -> list[dict]:
    """The first k ranked ids with their metadata and text, in ranking order.

    collection.get does not promise any order, so results are re-ordered by id.
    """
    best = ranked[:k]
    if not best:
        return []
    got = collection.get(
        ids=[chunk_id for chunk_id, _ in best], include=["metadatas", "documents"]
    )
    by_id = {
        chunk_id: {**meta, "text": text}
        for chunk_id, meta, text in zip(
            got["ids"], got["metadatas"], got["documents"], strict=True
        )
    }
    return [{**by_id[chunk_id], "score": score} for chunk_id, score in best]


def format_hit(rank: int, hit: dict) -> str:
    fund = f"{hit['fund']} {hit.get('share_class', '')}".strip()
    snippet = " ".join(hit["text"].split())[:SNIPPET]
    return (
        f"{rank}  {hit['score']:.3f}  {fund}  p{hit['page']}  "
        f"{hit.get('section', '-')}\n   {snippet}"
    )


def run_index(client) -> None:
    start = perf_counter()
    try:
        kids = [kid for split in SPLITS for kid in load_kids(MANIFEST, split=split)]
    except FileNotFoundError as error:
        fail(f"{error.filename} is missing; run scripts/download_kids.py first")
    chunks = chunk_kids(kids, CHUNKER)
    digest = model_digest(MODEL)
    texts = [with_header(c) if HEADER else c["text"] for c in chunks]
    vectors = embed(texts, "document", model=MODEL)
    collection = build_index(client, COLLECTION, chunks, vectors, MODEL, digest)
    print(
        f"{COLLECTION}: {len(kids)} KIDs, {collection.count()} chunks, "
        f"{perf_counter() - start:.0f} s, in {INDEX_DIR}/"
    )


def run_search(client, question: str, isins: list[str] | None, k: int) -> None:
    try:
        collection = client.get_collection(COLLECTION)
    except chromadb.errors.NotFoundError:
        fail(f"no index {COLLECTION!r}; run `kid index` first")
    if collection.metadata["digest"] != model_digest(MODEL):
        fail(f"{MODEL} changed since the index was built; run `kid index` again")
    query = embed([question], "query", model=MODEL)[0]
    ranked = search(collection, query, MODEL, isins)
    for rank, hit in enumerate(top_chunks(collection, ranked, k), start=1):
        print(format_hit(rank, hit))


def main(argv: list[str] | None = None, client=None) -> None:
    parser = argparse.ArgumentParser(prog="kid", description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("index", help="build the index from the manifest")
    search_parser = commands.add_parser("search", help="print the best chunks")
    search_parser.add_argument("question")
    search_parser.add_argument(
        "--isin", action="append", help="only this fund; repeat for several"
    )
    search_parser.add_argument("-k", type=int, default=5, help="chunks to print")
    args = parser.parse_args(argv)
    if args.command == "search" and args.k < 1:
        parser.error("-k must be at least 1")

    if client is None:
        client = chromadb.PersistentClient(path=INDEX_DIR)
    if args.command == "index":
        run_index(client)
    else:
        run_search(client, args.question, args.isin, args.k)
