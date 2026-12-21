"""The `kid` command: build the retrieval index, search it, ask it.

    kid index                       index the 20 English KIDs (dev and test)
    kid search "..." [--isin X] [-k 5]
    kid ask "..." [-k 5] [--rerank] cited answer or the fixed refusal
    kid app [-k 5]                  chat page (uv run --group app kid app)

The configuration is read from config.toml (the choice of docs/decisions.md
sections 3 to 5: fixed chunks with the context header, embedded with
embeddinggemma, dense retrieval with the fund filter, k = 5, no reranker).
Every `kid ask` and every answer on the chat page appends one JSON line to
traces/ask.jsonl (ignored by Git), with the configuration and its sha256.
"""

import argparse
import json
import os
import subprocess
import sys
import urllib.request
from pathlib import Path
from time import perf_counter
from typing import NoReturn

import chromadb
import ollama

from kid_assistant.answer import squash
from kid_assistant.app import build_app, load_gradio
from kid_assistant.ask import MAX_ATTEMPTS, SYSTEM_SHA256, AskResult, ask, trace_record
from kid_assistant.chunk import chunk_kids, load_kids, with_header
from kid_assistant.config import load_config
from kid_assistant.embed import embed, model_digest
from kid_assistant.extract import MODEL as GENERATION_MODEL
from kid_assistant.extract import OPTIONS
from kid_assistant.funds import ALIASES, indexed_isins, load_aliases
from kid_assistant.index import (
    INDEX_DIR,
    build_index,
    collection_name,
    search,
    top_chunks,
)
from kid_assistant.rerank import RERANK_DEPTH, RERANK_DEVICE, RERANK_MODEL, load_predict

MANIFEST = Path("data/manifest.csv")
SPLITS = ("dev", "test")  # the 20 English KIDs; fr_stretch stays out
CONFIG, CONFIG_SHA256 = load_config()
CHUNKER = CONFIG.retrieval.chunker
HEADER = CONFIG.retrieval.header
MODEL = CONFIG.retrieval.embedding_model
COLLECTION = collection_name(CHUNKER, MODEL, HEADER)
SNIPPET = 120
TRACE_FILE = Path("traces/ask.jsonl")
MATCHING_RULE = "A2: substring after collapsing whitespace, list markers removed"


def fail(message: str) -> NoReturn:
    print(f"kid: {message}", file=sys.stderr)
    sys.exit(2)


def format_hit(rank: int, hit: dict) -> str:
    fund = f"{hit['fund']} {hit.get('share_class', '')}".strip()
    snippet = " ".join(hit["text"].split())[:SNIPPET]
    return (
        f"{rank}  {hit['score']:.3f}  {fund}  p{hit['page']}  "
        f"{hit.get('section', '-')}\n   {snippet}"
    )


def open_index(client):
    """The product collection, refused if missing or built with other weights."""
    try:
        collection = client.get_collection(COLLECTION)
    except chromadb.errors.NotFoundError:
        fail(f"no index {COLLECTION!r}; run `kid index` first")
    if collection.metadata["digest"] != model_digest(MODEL):
        fail(f"{MODEL} changed since the index was built; run `kid index` again")
    return collection


def ollama_version() -> str | None:
    """The Ollama server's version; None if it cannot be read."""
    host = os.environ.get("OLLAMA_HOST", "127.0.0.1:11434")
    if "://" not in host:
        host = f"http://{host}"
    try:
        with urllib.request.urlopen(f"{host}/api/version", timeout=2) as response:
            return json.load(response)["version"]
    except (OSError, ValueError, KeyError):
        return None


def git_commit() -> str | None:
    """Short commit hash, with "-dirty" if tracked files have changed."""
    try:
        commit = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
        changed = subprocess.run(
            ["git", "status", "--porcelain", "--untracked-files=no"],
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None
    return f"{commit}-dirty" if changed else commit


def print_answer(result: AskResult) -> None:
    """Answer and kept citations on stdout; everything else on stderr."""
    print(result.checked.answer)
    for c in result.checked.citations:
        fund = f"{c.fund} {c.share_class}".strip()
        print(f'  {fund}, page {c.page}: "{squash(c.quote)}"')
    for d in result.checked.dropped:
        print(f'kid: dropped [{d.block}] {d.reason}: "{d.quote}"', file=sys.stderr)
    if result.error:
        print(f"kid: {result.error}", file=sys.stderr)
    if result.attempts > 1:
        note = (
            f"; retry reply unusable: {result.retry_error}"
            if result.retry_error
            else ""
        )
        print(f"kid: retried once{note}", file=sys.stderr)
    if result.unsupported_numbers:
        listed = ", ".join(f"{n:g}" for n in result.unsupported_numbers)
        print(f"kid: numbers in no kept quote: {listed}", file=sys.stderr)
    times = ", ".join(f"{stage} {s:.1f} s" for stage, s in result.seconds.items())
    print(f"kid: {times}; trace in {TRACE_FILE}", file=sys.stderr)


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
    collection = open_index(client)
    query = embed([question], "query", model=MODEL)[0]
    ranked = search(collection, query, MODEL, isins)
    for rank, hit in enumerate(top_chunks(collection, ranked, k), start=1):
        print(format_hit(rank, hit))


def answer_and_trace(collection, question: str, k: int, rerank_fn=None) -> AskResult:
    """Run ask() and append one trace line; shared by kid ask and the chat page."""
    result = ask(
        question,
        collection,
        load_aliases(ALIASES, MANIFEST),
        indexed_isins(MANIFEST, SPLITS),
        k=k,
        embed_fn=embed,
        chat=ollama.chat,
        rerank_fn=rerank_fn,
        embedding_model=MODEL,
    )
    config = {
        "generation_model": GENERATION_MODEL,
        "generation_digest": model_digest(GENERATION_MODEL),
        "options": OPTIONS,
        "embedding_model": MODEL,
        "embedding_digest": collection.metadata["digest"],
        "collection": COLLECTION,
        "k": k,
        "retriever": "dense with the fund filter",
        "rerank": (
            {"model": RERANK_MODEL, "depth": RERANK_DEPTH, "device": RERANK_DEVICE}
            if rerank_fn is not None
            else None
        ),
        "config_file": CONFIG.model_dump(),
        "config_sha256": CONFIG_SHA256,
        "matching_rule": MATCHING_RULE,
        "max_attempts": MAX_ATTEMPTS,
        "system_sha256": SYSTEM_SHA256,
        "ollama_version": ollama_version(),
        "git_commit": git_commit(),
    }
    TRACE_FILE.parent.mkdir(parents=True, exist_ok=True)
    with TRACE_FILE.open("a", encoding="utf-8") as f:
        f.write(json.dumps(trace_record(result, config), ensure_ascii=False) + "\n")
    return result


def run_ask(client, question: str, k: int, rerank: bool = False) -> None:
    collection = open_index(client)
    rerank_fn = None
    if rerank:
        try:
            rerank_fn = load_predict()
        except ImportError:
            fail("--rerank needs the optional group: uv run --group rerank kid ask ...")
    print_answer(answer_and_trace(collection, question, k, rerank_fn))


def run_app(client, k: int) -> None:
    """The chat page; refused before the index is opened if Gradio is missing."""
    try:
        gr = load_gradio()
    except ImportError:
        fail("the chat page needs the optional group: uv run --group app kid app")
    collection = open_index(client)
    rerank_fn = None
    if CONFIG.rerank.enabled:
        try:
            rerank_fn = load_predict()
        except ImportError:
            fail("config.toml enables the reranker: add --group rerank")
    page = build_app(
        gr, lambda question: answer_and_trace(collection, question, k, rerank_fn)
    )
    page.launch()


def main(argv: list[str] | None = None, client=None) -> None:
    parser = argparse.ArgumentParser(prog="kid", description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("index", help="build the index from the manifest")
    search_parser = commands.add_parser("search", help="print the best chunks")
    search_parser.add_argument("question")
    search_parser.add_argument(
        "--isin", action="append", help="only this fund; repeat for several"
    )
    search_parser.add_argument(
        "-k", type=int, default=CONFIG.retrieval.k, help="chunks to print"
    )
    ask_parser = commands.add_parser("ask", help="answer with checked citations")
    ask_parser.add_argument("question")
    ask_parser.add_argument(
        "-k", type=int, default=CONFIG.retrieval.k, help="chunks in the prompt"
    )
    ask_parser.add_argument(
        "--rerank",
        action="store_true",
        help=f"rerank the top {RERANK_DEPTH} chunks with {RERANK_MODEL} "
        "(also on if config.toml says so)",
    )
    app_parser = commands.add_parser("app", help="open the chat page (--group app)")
    app_parser.add_argument(
        "-k", type=int, default=CONFIG.retrieval.k, help="chunks in the prompt"
    )
    args = parser.parse_args(argv)
    if args.command in ("search", "ask", "app") and args.k < 1:
        parser.error("-k must be at least 1")

    if client is None:
        client = chromadb.PersistentClient(path=INDEX_DIR)
    if args.command == "index":
        run_index(client)
    elif args.command == "search":
        run_search(client, args.question, args.isin, args.k)
    elif args.command == "ask":
        run_ask(client, args.question, args.k, args.rerank or CONFIG.rerank.enabled)
    else:
        run_app(client, args.k)
