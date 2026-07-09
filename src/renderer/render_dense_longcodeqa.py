from __future__ import annotations

import argparse
import json
import re
import shutil
from pathlib import Path
from typing import Any

from .text_to_image import DEFAULT_MARGIN_RATIO, text_to_image


PROJECT_ROOT = Path(__file__).resolve().parents[2]
IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}


def load_records(path: Path) -> list[dict[str, Any]]:
    if path.suffix.lower() == ".jsonl":
        return [
            json.loads(line)
            for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, list):
        raise ValueError(f"Expected a JSON list: {path}")
    return data


def image_paths(item_dir: Path) -> list[Path]:
    return sorted(
        path
        for path in item_dir.iterdir()
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    )


def dense_plain_text(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Render LongCodeQA as dense plain text without code formatting."
    )
    parser.add_argument(
        "--data-path",
        default=str(PROJECT_ROOT / "data" / "LongCodeQA_processed.json"),
    )
    parser.add_argument("--output-root", required=True)
    parser.add_argument("--width", type=int, default=512)
    parser.add_argument("--height", type=int, default=768)
    parser.add_argument("--font-size", type=int, default=14)
    parser.add_argument(
        "--margin",
        type=int,
        default=-1,
        help="Page margin in pixels; negative uses 1%% of width.",
    )
    parser.add_argument(
        "--line-height",
        type=int,
        default=0,
        help="Line height in pixels; 0 uses font size.",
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

    manifest: list[dict[str, Any]] = []
    for idx, sample in enumerate(records, start=1):
        item_id = f"{idx:04d}"
        item_dir = output_root / f"item_{item_id}"
        if item_dir.exists() and args.force:
            shutil.rmtree(item_dir)
        item_dir.mkdir(parents=True, exist_ok=True)

        context = str(sample.get("context", ""))
        dense_context = dense_plain_text(context)
        (item_dir / "context.txt").write_text(context, encoding="utf-8")
        (item_dir / "dense_context.txt").write_text(dense_context, encoding="utf-8")

        existing = image_paths(item_dir)
        if existing:
            pages = existing
            skipped = True
        elif dense_context:
            margin_px = (
                int(args.width * DEFAULT_MARGIN_RATIO)
                if args.margin < 0
                else args.margin
            )
            line_height = args.line_height or args.font_size
            images = text_to_image(
                dense_context,
                width=args.width,
                height=args.height,
                font_size=args.font_size,
                line_height=line_height / args.font_size,
                margin_px=margin_px,
                preserve_newlines=False,
                enable_syntax_highlight=False,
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
                "source_characters": len(context),
                "dense_characters": len(dense_context),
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
                "renderer": "vread_dense_plain_text",
                "whitespace_transform": "collapse every whitespace run to one space",
                "syntax_highlighting": False,
                "preserve_newlines": False,
                "width": args.width,
                "height": args.height,
                "font_size": args.font_size,
                "margin": (
                    int(args.width * DEFAULT_MARGIN_RATIO)
                    if args.margin < 0
                    else args.margin
                ),
                "line_height": args.line_height or args.font_size,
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
