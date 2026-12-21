"""Answer a question from the index: the prompt and the pipeline.

The system message holds the fixed rules (the same for every question, so its
prefix can be reused from the KV cache); the user message is built per
question, documents first and the question last.

One retry, as in extraction: if the model answered but every quote was dropped,
it gets its reply back with each failed quote named. Numbers in the answer that
no kept quote supports are flagged in the result, not retried (a retry fixed
none of them on the dev questions, 21 Dec). A failed retry call (an Ollama error)
or an invalid retry reply keeps the first result, with the reason recorded.
"""

import hashlib
import json
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from time import perf_counter

import ollama
from pydantic import ValidationError

from kid_assistant.answer import (
    REFUSAL,
    Answer,
    CheckedAnswer,
    check_answer,
    refusal,
    unsupported_numbers,
)
from kid_assistant.chunk import with_header
from kid_assistant.embed import DEFAULT_MODEL, embed
from kid_assistant.extract import MODEL, OPTIONS
from kid_assistant.funds import Detection, detect
from kid_assistant.index import search, top_chunks
from kid_assistant.rerank import RERANK_DEPTH, rerank

MAX_ATTEMPTS = 2  # one retry, as in extraction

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

QUOTE_REASONS = ("quote not in block", "no such block")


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


def check_reply(raw: str, chunks: list[dict]) -> tuple[CheckedAnswer, str | None]:
    """Validate and check one reply; an invalid reply is the refusal with an error."""
    try:
        reply = Answer.model_validate_json(raw)
    except ValidationError as invalid:
        return refusal(
            []
        ), f"invalid reply: {invalid.error_count()} validation error(s)"
    return check_answer(reply, chunks), None


def flagged_numbers(question: str, checked: CheckedAnswer) -> tuple[float, ...]:
    if checked.answer == REFUSAL:
        return ()
    return tuple(unsupported_numbers(checked.answer, question, checked.citations))


def retry_feedback(checked: CheckedAnswer) -> str | None:
    """The message naming each failed quote, or None if no retry is needed.

    A retry is needed only when the model answered and the check dropped every
    quote; a refusal by the model itself is final.
    """
    quotes_failed = (
        checked.answer == REFUSAL
        and checked.dropped
        and all(d.reason in QUOTE_REASONS for d in checked.dropped)
    )
    if not quotes_failed:
        return None
    problems = []
    for d in checked.dropped:
        if d.reason == "no such block":
            problems.append(f"- There is no document {d.block}.")
        else:
            problems.append(
                f'- The quote for document {d.block} is not in that document: "{d.quote}". '
                "Copy the words of one line exactly as printed in its "
                "<document_content>; do not join words from different lines."
            )
    return "\n".join(
        [
            "Your reply cannot be accepted as it is:",
            *problems,
            "Reply again with one JSON object matching the schema.",
        ]
    )


@dataclass(frozen=True)
class AskResult:
    """Everything one call produced: what the trace records and the CLI prints."""

    question: str
    detection: Detection
    chunks: list[dict]  # the blocks in prompt order, each with its score
    user: str  # the user message sent; "" if the model was not called
    raw: str | None  # the model's first reply as received; None if not called
    checked: CheckedAnswer
    error: str | None  # why the model was not called, or why its reply was unusable
    prompt_tokens: int | None
    output_tokens: int | None
    seconds: dict[str, float]  # "retrieve", "generate" (both calls), "rerank" if used
    attempts: int = 0  # model calls made
    retry_feedback: str | None = None
    raw_retry: str | None = None
    retry_error: str | None = None  # the retry failed or was invalid; first result kept
    unsupported_numbers: tuple[
        float, ...
    ] = ()  # in the final answer, no quote has them


def ask(
    question: str,
    collection,
    aliases: dict[str, tuple[str, ...]],
    known_isins: frozenset[str],
    k: int = 5,
    embed_fn=embed,
    chat=ollama.chat,
    rerank_fn=None,
    rerank_depth: int = RERANK_DEPTH,
    embedding_model: str = DEFAULT_MODEL,
) -> AskResult:
    """Detect the fund, retrieve k chunks, generate, check, retry once if needed.

    The collection, the embedding function and the chat function are passed in,
    so tests run with a tmp_path index and fakes, without Ollama. Opening the
    collection and checking the model digest are the caller's job. With
    rerank_fn (a cross-encoder's predict), the first rerank_depth chunks of the
    dense ranking are rescored on header plus text and the best k kept.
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

    query = embed_fn([question], "query", model=embedding_model)[0]
    ranked = search(collection, query, embedding_model, list(detection.isins))
    timings = {}
    if rerank_fn is None:
        chunks = top_chunks(collection, ranked, k)
    else:
        pool = top_chunks(collection, ranked, max(k, rerank_depth))
        reranking = perf_counter()
        chunks = []
        if pool:
            texts = [with_header(c) for c in pool]
            order, scores = rerank(question, texts, rerank_fn)
            chunks = [
                {**pool[j], "rerank_score": float(s)}
                for j, s in zip(order[:k], scores[:k], strict=True)
            ]
        timings["rerank"] = perf_counter() - reranking
    retrieved = perf_counter()
    if not chunks:
        return refused("no chunk retrieved", chunks)

    def generate(messages: list[dict]):
        return chat(
            model=MODEL,
            messages=messages,
            format=Answer.model_json_schema(),
            think=False,
            options=OPTIONS,
        )

    user = build_user(question, chunks)
    messages = [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": user},
    ]
    response = generate(messages)
    raw = response.message.content
    prompt_tokens, output_tokens = response.prompt_eval_count, response.eval_count
    checked, error = check_reply(raw, chunks)
    attempts = 1

    feedback = retry_feedback(checked) if error is None else None
    raw_retry = retry_error = None
    if feedback is not None and attempts < MAX_ATTEMPTS:
        attempts += 1
        try:
            retry = generate(
                [
                    *messages,
                    {"role": "assistant", "content": raw},
                    {"role": "user", "content": feedback},
                ]
            )
        except (ollama.ResponseError, ConnectionError) as failed:
            retry_error = f"retry call failed: {failed}"
        else:
            raw_retry = retry.message.content
            prompt_tokens = (prompt_tokens or 0) + (retry.prompt_eval_count or 0)
            output_tokens = (output_tokens or 0) + (retry.eval_count or 0)
            checked_retry, retry_error = check_reply(raw_retry, chunks)
            if retry_error is None:
                checked = checked_retry
    numbers = flagged_numbers(question, checked)

    return AskResult(
        question=question,
        detection=detection,
        chunks=chunks,
        user=user,
        raw=raw,
        checked=checked,
        error=error,
        prompt_tokens=prompt_tokens,
        output_tokens=output_tokens,
        seconds={
            "retrieve": retrieved - start,
            "generate": perf_counter() - retrieved,
            **timings,
        },
        attempts=attempts,
        retry_feedback=feedback,
        raw_retry=raw_retry,
        retry_error=retry_error,
        unsupported_numbers=numbers,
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
                "rerank_score": c.get("rerank_score"),
            }
            for c in result.chunks
        ],
        "user": result.user,
        "raw": result.raw,
        "checked": asdict(result.checked),
        "error": result.error,
        "attempts": result.attempts,
        "retry_feedback": result.retry_feedback,
        "raw_retry": result.raw_retry,
        "retry_error": result.retry_error,
        "unsupported_numbers": list(result.unsupported_numbers),
        "prompt_tokens": result.prompt_tokens,
        "output_tokens": result.output_tokens,
        "seconds": {stage: round(s, 3) for stage, s in result.seconds.items()},
        "config": config,
    }
