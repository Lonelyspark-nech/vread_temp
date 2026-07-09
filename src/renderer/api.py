from __future__ import annotations

from typing import List

from PIL import Image

from .text_to_image import DEFAULT_MARGIN_RATIO, text_to_image


def render_code_to_images(
    code: str,
    language: str = "python",
    enable_syntax_highlight: bool = True,
    theme: str = "modern",
    width: int = 1024,
    height: int = 1024,
    font_size: int = 32,
) -> List[Image.Image]:
    """Render code with the fixed-layout behavior used by prior experiments."""
    return text_to_image(
        code,
        width=width,
        height=height,
        font_size=font_size,
        line_height=1.0,
        margin_px=int(width * DEFAULT_MARGIN_RATIO),
        preserve_newlines=True,
        enable_syntax_highlight=enable_syntax_highlight,
        language=language,
        theme=theme,
    )
