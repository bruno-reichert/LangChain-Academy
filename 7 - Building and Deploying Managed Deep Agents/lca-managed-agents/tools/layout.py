import textwrap
from langchain.tools import tool


@tool
def wrap_text(text: str, font_size: int, max_width: int = 888) -> str:
    """Split text into lines that fit a width, so you never count characters yourself.

    Args:
        text: The exact text to wrap.
        font_size: The font size in px.
        max_width: The available width in px.
    """
    chars_per_line = max(10, int(max_width / font_size * 1.8))
    return "\n".join(textwrap.wrap(text, width=chars_per_line))