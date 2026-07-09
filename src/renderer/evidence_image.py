from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from pygments.lexers import get_lexer_by_name
from pygments.styles import get_style_by_name

from .render_longbench_plain import load_font, render_text_images, resolve_font_path


def render_textual_evidence_images(
    textual_evidence: str,
    output_dir: str | Path,
    *,
    width: int,
    height: int,
    font_size: int,
    line_height: int,
    margin: int,
    font_path: str = "",
    lexer_name: str = "python",
    style_name: str = "default",
) -> dict[str, Any]:
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    resolved_font_path = resolve_font_path(font_path)
    font = load_font(resolved_font_path, font_size)
    lexer = get_lexer_by_name(lexer_name)
    style = get_style_by_name(style_name)
    images = render_text_images(
        textual_evidence,
        width=width,
        height=height,
        font=font,
        margin=margin,
        line_height=line_height,
        lexer=lexer,
        style=style,
    )
    image_paths: list[str] = []
    for page_idx, image in enumerate(images, start=1):
        path = output / f"evidence_page_{page_idx:03d}.png"
        image.save(path)
        image_paths.append(str(path))
    manifest = {
        "render_mode": "textual_evidence_images",
        "source_text": textual_evidence,
        "source_text_chars": len(textual_evidence),
        "image_paths": image_paths,
        "num_images": len(image_paths),
        "render_config": {
            "width": width,
            "height": height,
            "font_size": font_size,
            "line_height": line_height,
            "margin": margin,
            "font_path": resolved_font_path,
            "syntax_highlight": True,
            "lexer": lexer_name,
            "style": style_name,
        },
    }
    (output / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return manifest
