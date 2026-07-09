from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path
from typing import Any

from .api import render_code_to_images


PROJECT_ROOT = Path(__file__).resolve().parents[2]


def load_records(path: Path) -> list[dict[str, Any]]:
    if path.suffix.lower() == ".jsonl":
        return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, list):
        raise ValueError(f"Expected a JSON list: {path}")
    return data


def image_paths(item_dir: Path) -> list[Path]:
    exts = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}
    return sorted(path for path in item_dir.iterdir() if path.is_file() and path.suffix.lower() in exts)


def main() -> None:
    parser = argparse.ArgumentParser(description="Render LongCodeQA context with scaled page/font settings.")
    parser.add_argument(
        "--data-path",
        default=str(PROJECT_ROOT / "data" / "LongCodeQA_processed.json"),
    )
    parser.add_argument("--output-root", required=True)
    parser.add_argument("--width", type=int, required=True)
    parser.add_argument("--height", type=int, required=True)
    parser.add_argument("--font-size", type=int, required=True)
    parser.add_argument("--language", default="python")
    parser.add_argument("--theme", default="modern", choices=["modern", "light"])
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
        (item_dir / "context.txt").write_text(context, encoding="utf-8")

        existing = image_paths(item_dir)
        if existing:
            pages = existing
            skipped = True
        elif context.strip():
            images = render_code_to_images(
                code=context,
                language=args.language,
                enable_syntax_highlight=True,
                theme=args.theme,
                width=args.width,
                height=args.height,
                font_size=args.font_size,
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
                "renderer": "vread_local_code_renderer",
                "width": args.width,
                "height": args.height,
                "font_size": args.font_size,
                "language": args.language,
                "theme": args.theme,
                "auto_optimize": False,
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
