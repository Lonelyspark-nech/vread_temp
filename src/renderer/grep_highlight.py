from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from PIL import Image, ImageColor, ImageDraw

from .text_to_image import (
    DEFAULT_MARGIN_RATIO,
    TYPOGRAPHIC_REPLACEMENTS,
    get_font,
    parse_code_with_syntax_highlighting,
)


GREP_LINE_RE = re.compile(r"^(\d+)([:-])(.*)$")
FONT_SIZE_RE = re.compile(r"(?:^|_)fs(\d+)(?:_|$)")


def retained_line_sets(evidence_info: dict[str, Any]) -> tuple[set[int], set[int]]:
    matched: set[int] = set()
    context: set[int] = set()
    for fragment in evidence_info.get("retained_fragments", []):
        if fragment.get("deprecated"):
            continue
        results = fragment.get("grep_results")
        if not isinstance(results, list):
            results = [fragment]
        for result in results:
            if result.get("status") != "matched":
                continue
            for raw_line in str(result.get("stdout", "")).splitlines():
                match = GREP_LINE_RE.match(raw_line)
                if not match:
                    continue
                line_no = int(match.group(1))
                if match.group(2) == ":":
                    matched.add(line_no)
                else:
                    context.add(line_no)
    context.difference_update(matched)
    return matched, context


def _render_config(
    image_root: str | Path,
    image_paths: list[str],
    font_size_override: int = 0,
    language_override: str = "",
    theme_override: str = "",
) -> dict[str, Any]:
    root = Path(image_root)
    manifest_path = root / "manifest.json"
    manifest: dict[str, Any] = {}
    if manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("renderer") == "plain_text_cjk":
        raise ValueError(
            "grep highlighted images currently require the code renderer; "
            "plain_text_cjk layout support has not been added yet"
        )
    if not image_paths:
        raise ValueError("Cannot render grep highlights without original images")
    width, height = Image.open(image_paths[0]).size
    font_size = int(font_size_override or manifest.get("font_size") or 0)
    if not font_size:
        match = FONT_SIZE_RE.search(root.name)
        if match:
            font_size = int(match.group(1))
    if not font_size and (width, height) == (1280, 1920):
        font_size = 32
    if not font_size:
        raise ValueError(
            f"Cannot infer font size for {root}; provide --grep-highlight-font-size"
        )
    return {
        "width": int(manifest.get("width") or width),
        "height": int(manifest.get("height") or height),
        "font_size": font_size,
        "language": language_override or str(manifest.get("language") or "python"),
        "theme": theme_override or str(manifest.get("theme") or "modern"),
        "manifest_path": str(manifest_path) if manifest_path.is_file() else "",
    }


def _target_rows(
    text: str,
    config: dict[str, Any],
    matched_lines: set[int],
    context_lines: set[int],
) -> list[dict[str, Any]]:
    width = config["width"]
    height = config["height"]
    font_size = config["font_size"]
    margin_px = int(width * DEFAULT_MARGIN_RATIO)
    line_height_px = font_size
    text_area_width = width - 2 * margin_px
    text_area_height = height - 2 * margin_px
    max_lines_per_page = max(1, text_area_height // line_height_px)
    font = get_font(font_size)
    probe = Image.new("RGB", (width, height), "white")
    probe_draw = ImageDraw.Draw(probe)

    tokens = parse_code_with_syntax_highlighting(
        text,
        language=config["language"],
        theme=config["theme"],
    )
    processed_tokens: list[tuple[str, str]] = []
    for token_text, token_color in tokens:
        processed = token_text.replace("\t", "    ")
        for original, replacement in TYPOGRAPHIC_REPLACEMENTS.items():
            processed = processed.replace(original, replacement)
        processed_tokens.append((processed, token_color))

    rows: list[dict[str, Any]] = []
    page_index = 1
    visual_line = 0
    source_line = 1
    current_x = margin_px
    current_y = margin_px
    row_source_line = source_line
    row_segments: list[tuple[float, str, tuple[int, int, int]]] = []

    def flush_row() -> None:
        nonlocal row_segments
        if row_source_line in matched_lines or row_source_line in context_lines:
            rows.append(
                {
                    "source_line": row_source_line,
                    "page": page_index,
                    "visual_line": visual_line + 1,
                    "bbox": [
                        margin_px,
                        current_y,
                        width - margin_px,
                        current_y + line_height_px,
                    ],
                    "matched": row_source_line in matched_lines,
                    "context": row_source_line in context_lines,
                    "segments": row_segments,
                }
            )
        row_segments = []

    def advance_row(next_source_line: int) -> None:
        nonlocal current_x, current_y, visual_line, page_index, row_source_line
        flush_row()
        visual_line += 1
        current_x = margin_px
        current_y += line_height_px
        if visual_line >= max_lines_per_page:
            page_index += 1
            visual_line = 0
            current_y = margin_px
        row_source_line = next_source_line

    for token_text, token_color in processed_tokens:
        color = ImageColor.getrgb(token_color)
        for char in token_text:
            if char == "\n":
                source_line += 1
                advance_row(source_line)
                continue
            char_width = probe_draw.textlength(char, font=font)
            if current_x + char_width > margin_px + text_area_width and current_x > margin_px:
                advance_row(source_line)
            row_segments.append((current_x, char, color))
            current_x += char_width
    if row_segments:
        flush_row()
    return rows


def render_incremental_highlights(
    *,
    full_text: str,
    evidence_info: dict[str, Any],
    image_root: str | Path,
    original_images: list[str],
    output_dir: str | Path,
    font_size_override: int = 0,
    language_override: str = "",
    theme_override: str = "",
    highlight_context: bool = False,
) -> dict[str, Any]:
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    for stale_path in output.glob("page_*_highlighted.png"):
        stale_path.unlink()
    matched_lines, context_lines = retained_line_sets(evidence_info)
    config = _render_config(
        image_root,
        original_images,
        font_size_override=font_size_override,
        language_override=language_override,
        theme_override=theme_override,
    )
    rendered_context_lines = context_lines if highlight_context else set()
    rows = _target_rows(full_text, config, matched_lines, rendered_context_lines)
    rows_by_page: dict[int, list[dict[str, Any]]] = {}
    for row in rows:
        rows_by_page.setdefault(int(row["page"]), []).append(row)

    final_images = list(original_images)
    replacements: list[dict[str, Any]] = []
    font = get_font(config["font_size"])
    for page_number, page_rows in sorted(rows_by_page.items()):
        if page_number < 1 or page_number > len(original_images):
            raise ValueError(
                f"Highlight mapping produced page {page_number}, but only "
                f"{len(original_images)} original image(s) exist"
            )
        original_path = Path(original_images[page_number - 1])
        image = Image.open(original_path).convert("RGB")
        if image.size != (config["width"], config["height"]):
            raise ValueError(
                f"Image size mismatch for {original_path}: {image.size} != "
                f"{(config['width'], config['height'])}"
            )
        draw = ImageDraw.Draw(image)
        for row in page_rows:
            fill = "#FFD45C" if row["matched"] else "#FFF4BF"
            draw.rectangle(tuple(row["bbox"]), fill=fill)
            for x, char, color in row["segments"]:
                draw.text((x, row["bbox"][1]), char, font=font, fill=color)
        highlighted_path = output / f"page_{page_number:03d}_highlighted.png"
        image.save(highlighted_path)
        final_images[page_number - 1] = str(highlighted_path)
        replacements.append(
            {
                "page": page_number,
                "original_path": str(original_path),
                "highlighted_path": str(highlighted_path),
                "source_lines": sorted({int(row["source_line"]) for row in page_rows}),
                "num_visual_rows": len(page_rows),
            }
        )

    serializable_rows = [
        {key: value for key, value in row.items() if key != "segments"}
        for row in rows
    ]
    manifest = {
        "render_mode": "incremental_changed_pages_only",
        "render_config": config,
        "matched_source_lines": sorted(matched_lines),
        "context_source_lines": sorted(context_lines),
        "rendered_context_source_lines": sorted(rendered_context_lines),
        "highlight_context": highlight_context,
        "highlighted_visual_rows": serializable_rows,
        "original_image_paths": original_images,
        "final_image_paths": final_images,
        "replacements": replacements,
        "num_original_pages": len(original_images),
        "num_changed_pages": len(replacements),
    }
    (output / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return manifest
