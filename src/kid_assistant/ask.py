"""Answer a question from the index: the prompt, and the pipeline (next step).

The system message holds the fixed rules (the same for every question, so its
prefix can be reused from the KV cache); the user message is built per
question, documents first and the question last.
"""

import json

from kid_assistant.answer import REFUSAL, Answer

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
