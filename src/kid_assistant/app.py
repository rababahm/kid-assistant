"""The chat page: `kid app` (needs the optional group: uv run --group app kid app).

format_reply turns one AskResult into the two Markdown strings the page shows.
It imports nothing from Gradio, so it is tested in CI without the app group.
"""

from kid_assistant.answer import squash
from kid_assistant.ask import AskResult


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
