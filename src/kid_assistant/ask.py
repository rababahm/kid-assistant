"""Answer a question from the index: the prompt and the pipeline.

The system message holds the fixed rules (the same for every question, so its
prefix can be reused from the KV cache); the user message is built per
question, documents first and the question last.
"""

import hashlib
import json
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from time import perf_counter

import ollama
from pydantic import ValidationError

from kid_assistant.answer import REFUSAL, Answer, CheckedAnswer, check_answer, refusal
from kid_assistant.embed import DEFAULT_MODEL, embed
from kid_assistant.extract import MODEL, OPTIONS
from kid_assistant.funds import Detection, detect
from kid_assistant.index import search, top_chunks

SYSTEM = f"""\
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

# Recorded in every trace, so a prompt change can never go unnoticed.
SYSTEM_SHA256 = hashlib.sha256(SYSTEM.encode()).hexdigest()


def source_line(chunk: dict) -> str:
    share_class = chunk.get("share_class") or "-"  # VanEck prints none
    return (
        f"Fund: {chunk['fund']} | Share class: {share_class} | "
        f"ISIN: {chunk['isin']} | Page: {chunk['page']}"
    )


def build_user(question: str, chunks: list[dict]) -> str:
    """User message: one block per chunk in ranking order, then the question."""
    blocks = [
        f'<document index="{n}">\n'
        f"<source>{source_line(chunk)}</source>\n"
        f"<document_content>\n{chunk['text']}\n</document_content>\n"
        "</document>"
        for n, chunk in enumerate(chunks, start=1)
    ]
    documents = "<documents>\n" + "\n".join(blocks) + "\n</documents>"
    return f"{documents}\n\nQuestion: {question}"


@dataclass(frozen=True)
class AskResult:
    """Everything one call produced: what the trace records and the CLI prints."""

    question: str
    detection: Detection
    chunks: list[dict]  # the blocks in prompt order, each with its score
    user: str  # the user message sent; "" if the model was not called
    raw: str | None  # the model's reply as received; None if not called
    checked: CheckedAnswer
    error: str | None  # why the model was not called, or why its reply was unusable
    prompt_tokens: int | None
    output_tokens: int | None
    seconds: dict[str, float]  # "retrieve" and "generate"


def ask(
    question: str,
    collection,
    aliases: dict[str, tuple[str, ...]],
    known_isins: frozenset[str],
    k: int = 5,
    embed_fn=embed,
    chat=ollama.chat,
) -> AskResult:
    """Detect the fund, retrieve k chunks, generate, check every citation.

    The collection, the embedding function and the chat function are passed in,
    so tests run with a tmp_path index and fakes, without Ollama. Opening the
    collection and checking the model digest are the caller's job.
    """
    if k < 1:
        raise ValueError(f"k must be at least 1, got {k}")
    start = perf_counter()
    detection = detect(question, aliases, known_isins)

    def refused(error: str, chunks: list[dict]) -> AskResult:
        """The fixed refusal without calling the model."""
        return AskResult(
            question=question,
            detection=detection,
            chunks=chunks,
            user="",
            raw=None,
            checked=refusal([]),
            error=error,
            prompt_tokens=None,
            output_tokens=None,
            seconds={"retrieve": perf_counter() - start, "generate": 0.0},
        )

    if detection.unknown_isins:
        return refused(
            f"ISIN not in the index: {', '.join(detection.unknown_isins)}", []
        )

    query = embed_fn([question], "query", model=DEFAULT_MODEL)[0]
    ranked = search(collection, query, DEFAULT_MODEL, list(detection.isins))
    chunks = top_chunks(collection, ranked, k)
    retrieved = perf_counter()
    if not chunks:
        return refused("no chunk retrieved", chunks)

    user = build_user(question, chunks)
    response = chat(
        model=MODEL,
        messages=[
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": user},
        ],
        format=Answer.model_json_schema(),
        think=False,
        options=OPTIONS,
    )
    seconds = {"retrieve": retrieved - start, "generate": perf_counter() - retrieved}
    raw = response.message.content

    try:
        reply = Answer.model_validate_json(raw)
    except ValidationError as invalid:
        checked = refusal([])
        error = f"invalid reply: {invalid.error_count()} validation error(s)"
    else:
        checked = check_answer(reply, chunks)
        error = None

    return AskResult(
        question=question,
        detection=detection,
        chunks=chunks,
        user=user,
        raw=raw,
        checked=checked,
        error=error,
        prompt_tokens=response.prompt_eval_count,
        output_tokens=response.eval_count,
        seconds=seconds,
    )


def trace_record(result: AskResult, config: dict) -> dict:
    """One JSON-ready trace line: what went in, what came out, and the set-up."""
    return {
        "time": datetime.now(UTC).isoformat(timespec="seconds"),
        "question": result.question,
        "detection": asdict(result.detection),
        "retrieved": [
            {
                "kid_id": c["kid_id"],
                "isin": c["isin"],
                "page": c["page"],
                "section": c.get("section"),
                "score": float(c["score"]),
            }
            for c in result.chunks
        ],
        "user": result.user,
        "raw": result.raw,
        "checked": asdict(result.checked),
        "error": result.error,
        "prompt_tokens": result.prompt_tokens,
        "output_tokens": result.output_tokens,
        "seconds": {stage: round(s, 3) for stage, s in result.seconds.items()},
        "config": config,
    }
