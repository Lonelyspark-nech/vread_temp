from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw, ImageFont
from pygments import lex
from pygments.lexers import get_lexer_by_name
from pygments.styles import get_style_by_name
from pygments.token import Token


DEFAULT_FONT_CANDIDATES = [
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc",
    "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
]


def load_records(path: Path) -> list[dict[str, Any]]:
    if path.suffix.lower() == ".jsonl":
        return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, list):
        raise ValueError(f"Expected a JSON list: {path}")
    return data


def resolve_font_path(font_path: str) -> str:
    if font_path:
        path = Path(font_path)
        if not path.is_file():
            raise FileNotFoundError(f"Font file does not exist: {font_path}")
        return str(path)
    for candidate in DEFAULT_FONT_CANDIDATES:
        if Path(candidate).is_file():
            return candidate
    raise FileNotFoundError("No usable font found; pass --font-path explicitly.")


def load_font(font_path: str, font_size: int) -> ImageFont.FreeTypeFont:
    return ImageFont.truetype(font_path, font_size)


def image_paths(item_dir: Path) -> list[Path]:
    exts = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}
    return sorted(path for path in item_dir.iterdir() if path.is_file() and path.suffix.lower() in exts)


def split_line_to_width(line: str, draw: ImageDraw.ImageDraw, font: ImageFont.FreeTypeFont, width: int) -> list[str]:
    if not line:
        return [""]
    chunks: list[str] = []
    remaining = line
    while remaining:
        if draw.textlength(remaining, font=font) <= width:
            chunks.append(remaining)
            break
        lo, hi = 1, len(remaining)
        while lo < hi:
            mid = (lo + hi + 1) // 2
            if draw.textlength(remaining[:mid], font=font) <= width:
                lo = mid
            else:
                hi = mid - 1
        if lo <= 0:
            lo = 1
        chunks.append(remaining[:lo])
        remaining = remaining[lo:]
    return chunks


def wrap_text(text: str, draw: ImageDraw.ImageDraw, font: ImageFont.FreeTypeFont, width: int) -> list[str]:
    wrapped: list[str] = []
    for line in text.replace("\t", "    ").splitlines():
        wrapped.extend(split_line_to_width(line, draw, font, width))
    if text.endswith("\n"):
        wrapped.append("")
    return wrapped


def color_for_token(token_type: Token, style: Any) -> tuple[int, int, int]:
    current = token_type
    while current is not Token:
        color = style.style_for_token(current).get("color")
        if color:
            return tuple(int(color[i : i + 2], 16) for i in (0, 2, 4))
        current = current.parent
    color = style.style_for_token(Token).get("color")
    if color:
        return tuple(int(color[i : i + 2], 16) for i in (0, 2, 4))
    return (0, 0, 0)


def line_segments(
    line: str,
    lexer: Any | None,
    style: Any | None,
) -> list[tuple[str, tuple[int, int, int]]]:
    line = line.replace("\t", "    ")
    if lexer is None or style is None:
        return [(line, (0, 0, 0))]
    segments: list[tuple[str, tuple[int, int, int]]] = []
    for token_type, token_text in lex(line, lexer):
        token_text = token_text.replace("\t", "    ").replace("\n", "")
        if not token_text:
            continue
        segments.append((token_text, color_for_token(token_type, style)))
    return segments or [("", (0, 0, 0))]


def split_segment_text(
    text: str,
    color: tuple[int, int, int],
    draw: ImageDraw.ImageDraw,
    font: ImageFont.FreeTypeFont,
    max_width: int,
) -> list[tuple[str, tuple[int, int, int]]]:
    if not text:
        return [("", color)]
    pieces: list[tuple[str, tuple[int, int, int]]] = []
    remaining = text
    while remaining:
        if draw.textlength(remaining, font=font) <= max_width:
            pieces.append((remaining, color))
            break
        lo, hi = 1, len(remaining)
        while lo < hi:
            mid = (lo + hi + 1) // 2
            if draw.textlength(remaining[:mid], font=font) <= max_width:
                lo = mid
            else:
                hi = mid - 1
        pieces.append((remaining[: max(1, lo)], color))
        remaining = remaining[max(1, lo) :]
    return pieces


def wrap_segments(
    segments: list[tuple[str, tuple[int, int, int]]],
    draw: ImageDraw.ImageDraw,
    font: ImageFont.FreeTypeFont,
    width: int,
) -> list[list[tuple[str, tuple[int, int, int]]]]:
    if not segments:
        return [[("", (0, 0, 0))]]
    lines: list[list[tuple[str, tuple[int, int, int]]]] = [[]]
    current_width = 0.0
    for text, color in segments:
        buffer = ""
        buffer_width = 0.0
        for char in text:
            char_width = draw.textlength(char, font=font)
            if current_width + buffer_width + char_width > width and (buffer or lines[-1]):
                if buffer:
                    lines[-1].append((buffer, color))
                lines.append([])
                current_width = 0.0
                buffer = ""
                buffer_width = 0.0
            buffer += char
            buffer_width += char_width
        if buffer:
            lines[-1].append((buffer, color))
            current_width += buffer_width
    return [line if line else [("", (0, 0, 0))] for line in lines]


def prepare_visual_lines(
    text: str,
    draw: ImageDraw.ImageDraw,
    font: ImageFont.FreeTypeFont,
    width: int,
    lexer: Any | None,
    style: Any | None,
) -> list[list[tuple[str, tuple[int, int, int]]]]:
    visual_lines: list[list[tuple[str, tuple[int, int, int]]]] = []
    for line in text.splitlines():
        visual_lines.extend(wrap_segments(line_segments(line, lexer, style), draw, font, width))
    if text.endswith("\n"):
        visual_lines.append([("", (0, 0, 0))])
    return visual_lines


def render_text_images(
    text: str,
    width: int,
    height: int,
    font: ImageFont.FreeTypeFont,
    margin: int,
    line_height: int,
    lexer: Any | None = None,
    style: Any | None = None,
) -> list[Image.Image]:
    probe = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(probe)
    text_width = max(1, width - 2 * margin)
    text_height = max(1, height - 2 * margin)
    max_lines = max(1, text_height // line_height)
    lines = prepare_visual_lines(text, draw, font, text_width, lexer, style)
    pages: list[Image.Image] = []
    for start in range(0, len(lines), max_lines):
        image = Image.new("RGB", (width, height), "white")
        page_draw = ImageDraw.Draw(image)
        y = margin
        for line in lines[start : start + max_lines]:
            x = margin
            for segment, color in line:
                page_draw.text((x, y), segment, fill=color, font=font)
                x += page_draw.textlength(segment, font=font)
            y += line_height
        pages.append(image)
    return pages


def main() -> None:
    parser = argparse.ArgumentParser(description="Render LongBench contexts as plain text images with CJK font support.")
    parser.add_argument("--data-path", required=True)
    parser.add_argument("--output-root", required=True)
    parser.add_argument("--width", type=int, required=True)
    parser.add_argument("--height", type=int, required=True)
    parser.add_argument("--font-size", type=int, required=True)
    parser.add_argument("--font-path", default="")
    parser.add_argument("--margin", type=int, default=4)
    parser.add_argument("--line-height", type=int, default=0, help="0 means font_size + 2.")
    parser.add_argument("--syntax-highlight", action="store_true")
    parser.add_argument("--lexer", default="python", help="Pygments lexer name used when --syntax-highlight is set.")
    parser.add_argument("--style", default="default", help="Pygments style name used when --syntax-highlight is set.")
    parser.add_argument(
        "--context-field",
        default="context",
        help="Record field containing the text to render.",
    )
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    data_path = Path(args.data_path)
    output_root = Path(args.output_root)
    output_root.mkdir(parents=True, exist_ok=True)
    records = load_records(data_path)
    if args.limit > 0:
        records = records[: args.limit]

    font_path = resolve_font_path(args.font_path)
    font = load_font(font_path, args.font_size)
    line_height = args.line_height or (args.font_size + 2)
    lexer = get_lexer_by_name(args.lexer) if args.syntax_highlight else None
    style = get_style_by_name(args.style) if args.syntax_highlight else None
    manifest: list[dict[str, Any]] = []

    for idx, sample in enumerate(records, start=1):
        item_id = f"{idx:04d}"
        item_dir = output_root / f"item_{item_id}"
        if item_dir.exists() and args.force:
            shutil.rmtree(item_dir)
        item_dir.mkdir(parents=True, exist_ok=True)

        context = str(sample.get(args.context_field, ""))
        (item_dir / "context.txt").write_text(context, encoding="utf-8")

        existing = image_paths(item_dir)
        if existing:
            pages = existing
            skipped = True
        elif context.strip():
            images = render_text_images(
                context,
                width=args.width,
                height=args.height,
                font=font,
                margin=args.margin,
                line_height=line_height,
                lexer=lexer,
                style=style,
            )
            pages = []
            for page_idx, image in enumerate(images, start=1):
                path = item_dir / f"page_{page_idx:03d}.png"
                image.save(path)
                pages.append(path)
            skipped = False
        else:
            pages = []
            skipped = True

        manifest.append(
            {
                "index": idx,
                "item_id": item_id,
                "num_pages": len(pages),
                "pages": [str(path) for path in pages],
                "skipped_existing": skipped,
            }
        )
        print(f"[{idx}/{len(records)}] item_{item_id}: {len(pages)} page(s)")

    (output_root / "manifest.json").write_text(
        json.dumps(
            {
                "data_path": str(data_path),
                "renderer": "plain_text_cjk",
                "width": args.width,
                "height": args.height,
                "font_size": args.font_size,
                "font_path": font_path,
                "margin": args.margin,
                "line_height": line_height,
                "syntax_highlight": bool(args.syntax_highlight),
                "lexer": args.lexer if args.syntax_highlight else "",
                "style": args.style if args.syntax_highlight else "",
                "context_field": args.context_field,
                "total_records": len(records),
                "items": manifest,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"Done: {output_root}")


if __name__ == "__main__":
    main()
