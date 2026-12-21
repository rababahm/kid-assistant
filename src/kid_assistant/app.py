"""The chat page: `kid app` (needs the optional group: uv run --group app kid app).

format_reply turns one AskResult into the two Markdown strings the page shows.
Gradio is imported only by load_gradio, so this module and its tests run in CI
without the app group.
"""

import os
from collections.abc import Callable

from kid_assistant.answer import squash
from kid_assistant.ask import AskResult

TITLE = "KID assistant"
DESCRIPTION = (
    "Questions about 20 fund Key Information Documents. Answers cite fund and page, "
    "or say they cannot be found. One question at a time: earlier turns are not used."
)
EXAMPLES = [
    "What are the total costs after one year for Pictet Gold P USD?",
    "What is the risk indicator of the Amundi MSCI Emerging Markets ETF?",
]


def source_name(fund: str, share_class: str | None) -> str:
    return f"{fund} {share_class or ''}".strip()


def format_reply(result: AskResult) -> tuple[str, str]:
    """(answer_md, passages_md); document text is shown fenced, never as Markdown."""
    checked = result.checked
    parts = [checked.answer]
    if checked.citations:
        lines = []
        for c in checked.citations:
            name = source_name(c.fund, c.share_class)
            lines.append(f'- {name}, page {c.page}: "{squash(c.quote)}"')
        parts.append("**Sources**\n" + "\n".join(lines))
    if result.unsupported_numbers:
        listed = ", ".join(f"{n:g}" for n in result.unsupported_numbers)
        parts.append(f"**Check:** numbers in no cited quote: {listed}.")
    answer_md = "\n\n".join(parts)

    cited = {c.block for c in checked.citations}
    blocks = []
    if result.error:
        blocks.append(f"Note: {result.error}")
    for i, chunk in enumerate(result.chunks, start=1):
        name = source_name(chunk["fund"], chunk.get("share_class"))
        mark = ", cited" if i in cited else ""
        heading = (
            f"**[{i}] {name}, page {chunk['page']}, {chunk.get('section') or '-'}** "
            f"(score {chunk['score']:.3f}{mark})"
        )
        blocks.append(f"{heading}\n\n```text\n{chunk['text']}\n```")
    return answer_md, "\n\n".join(blocks)


def load_gradio():
    """The gradio module with analytics off; ImportError without the app group."""
    os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")
    import gradio

    if gradio.__file__ is None:  # an empty folder left by an uninstall (hash_seed.txt)
        raise ImportError("gradio is not installed")
    return gradio


def build_app(gr, answer_fn: Callable[[str], AskResult]):
    """The page: one chat message per answer, the passages in a fold-out."""

    def respond(message: str, history: list) -> list:
        answer_md, passages_md = format_reply(answer_fn(message))
        replies = [gr.ChatMessage(role="assistant", content=answer_md)]
        if passages_md:
            replies.append(
                gr.ChatMessage(
                    role="assistant",
                    content=passages_md,
                    metadata={"title": "Retrieved passages", "status": "done"},
                )
            )
        return replies

    return gr.ChatInterface(
        respond, title=TITLE, description=DESCRIPTION, examples=EXAMPLES
    )
