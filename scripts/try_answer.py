"""Answer one dev question from the retrieved chunks and print everything.

Week 4 task 1: free-text answer, no schema, no checks.
Week 4 task 2 (--structured): reply constrained to the Answer schema, then every
citation checked by check_answer.

    uv run python scripts/try_answer.py [dev-005] [-k 5] [--swap] [--structured]
"""

import argparse
import json
import sys
from pathlib import Path
from time import perf_counter

import chromadb
import ollama
from pydantic import ValidationError

from kid_assistant.answer import REFUSAL, Answer, check_answer
from kid_assistant.cli import COLLECTION, top_chunks
from kid_assistant.cli import MODEL as EMBED_MODEL
from kid_assistant.embed import embed, model_digest
from kid_assistant.extract import MODEL, OPTIONS
from kid_assistant.index import INDEX_DIR, search

QUESTIONS = Path("questions/dev.jsonl")

SYSTEM = """\
You answer questions about investment funds using only the passages in <documents>. \
Each passage comes from a fund's Key Information Document (KID).

1. Use only the text inside <documents>. Do not use outside knowledge, even if you \
think you know the answer.
2. Each document has a <source> line giving its fund, share class, ISIN and page. \
If the question names a fund, share class or ISIN, use only documents whose source \
matches it. Documents for other share classes of the same fund can look almost \
identical; never use them to answer.
3. If no matching document contains the answer, or the question asks for advice or \
an opinion, reply with exactly this sentence and nothing else:
I cannot find the answer in the provided documents.
4. Otherwise, answer in one or two sentences.
5. After the answer, list each document you used on its own line, in this format:
[index] page N: "quote"
The quote must be copied word for word from that document's <document_content>, \
never from the <source> line."""

# Rules 1 and 2 as above; 3 to 5 rewritten for the JSON reply.
SYSTEM_STRUCTURED = f"""\
You answer questions about investment funds using only the passages in <documents>. \
Each passage comes from a fund's Key Information Document (KID).

1. Use only the text inside <documents>. Do not use outside knowledge, even if you \
think you know the answer.
2. Each document has a <source> line giving its fund, share class, ISIN and page. \
If the question names a fund, share class or ISIN, use only documents whose source \
matches it. Documents for other share classes of the same fund can look almost \
identical; never use them to answer.
3. If no matching document contains the answer, or the question asks for advice or \
an opinion, set found to false, leave citations empty, and set answer to exactly:
{REFUSAL}
4. Otherwise set found to true and answer in one or two sentences.
5. In citations, give the index of each document you used and a quote copied word \
for word from its <document_content>, never from the <source> line.

Reply with one JSON object matching this schema:
{json.dumps(Answer.model_json_schema())}"""


def load_question(qid: str) -> dict:
    for line in QUESTIONS.read_text(encoding="utf-8").splitlines():
        question = json.loads(line)
        if question["id"] == qid:
            if question["split"] != "dev":
                sys.exit(f"{qid} is not a dev question")
            return question
    sys.exit(f"no question {qid!r} in {QUESTIONS}")


def source_line(chunk: dict) -> str:
    share_class = chunk.get("share_class") or "-"  # VanEck prints none
    return (
        f"Fund: {chunk['fund']} | Share class: {share_class} | "
        f"ISIN: {chunk['isin']} | Page: {chunk['page']}"
    )


def build_prompt(question: str, chunks: list[dict]) -> tuple[str, str]:
    """System message (fixed rules), user message (documents first, question last)."""
    blocks = [
        f'<document index="{n}">\n'
        f"<source>{source_line(chunk)}</source>\n"
        f"<document_content>\n{chunk['text']}\n</document_content>\n"
        "</document>"
        for n, chunk in enumerate(chunks, start=1)
    ]
    documents = "<documents>\n" + "\n".join(blocks) + "\n</documents>"
    return SYSTEM, f"{documents}\n\nQuestion: {question}"


def retrieve(question: str, k: int) -> list[dict]:
    client = chromadb.PersistentClient(path=INDEX_DIR)
    try:
        collection = client.get_collection(COLLECTION)
    except chromadb.errors.NotFoundError:
        sys.exit(f"no index {COLLECTION!r}; run `uv run kid index` first")
    if collection.metadata["digest"] != model_digest(EMBED_MODEL):
        sys.exit(f"{EMBED_MODEL} changed since the index was built; run `kid index`")
    query = embed([question], "query", model=EMBED_MODEL)[0]
    return top_chunks(collection, search(collection, query, EMBED_MODEL), k)


def print_checked(raw: str, chunks: list[dict]) -> None:
    try:
        reply = Answer.model_validate_json(raw)
    except ValidationError as error:
        print(f"\n=== invalid reply\n{error}")
        return
    checked = check_answer(reply, chunks)
    print(f"\n=== checked: found {checked.found}\n{checked.answer}")
    for c in checked.citations:
        print(f'   kept     {c.kid_id} p{c.page}: "{c.quote}"')
    for d in checked.dropped:
        print(f'   dropped  [{d.block}] {d.reason}: "{d.quote}"')


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("id", nargs="?", default="dev-005")
    parser.add_argument("-k", type=int, default=5, help="chunks in the prompt")
    parser.add_argument(
        "--swap", action="store_true", help="swap the first two blocks (order test)"
    )
    parser.add_argument(
        "--structured", action="store_true", help="JSON reply and citation check"
    )
    args = parser.parse_args()

    question = load_question(args.id)
    chunks = retrieve(question["question"], args.k)
    if args.swap:
        if len(chunks) < 2:
            sys.exit("--swap needs at least two chunks")
        chunks[0], chunks[1] = chunks[1], chunks[0]
    system, user = build_prompt(question["question"], chunks)

    print("=== retrieved")
    for n, chunk in enumerate(chunks, start=1):
        print(f"[{n}] {chunk['score']:.3f}  {chunk['kid_id']}  p{chunk['page']}")
    print("\n=== user message\n" + user)

    if args.structured:
        system = SYSTEM_STRUCTURED
    start = perf_counter()
    response = ollama.chat(
        model=MODEL,
        messages=[
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
        format=Answer.model_json_schema() if args.structured else None,
        think=False,
        options=OPTIONS,
    )
    seconds = perf_counter() - start

    print("\n=== reply\n" + response.message.content)
    if args.structured:
        print_checked(response.message.content, chunks)
    print(
        f"\n=== {MODEL}: prompt {response.prompt_eval_count} tokens, "
        f"output {response.eval_count} tokens, {seconds:.1f} s"
    )
    # Shown to you after the reply; never part of the prompt.
    print(f"=== reference: {question['reference_answer']}  {question['evidence']}")


if __name__ == "__main__":
    main()
