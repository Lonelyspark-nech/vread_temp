#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT_DIR}"

python - <<'PY'
import json
from pathlib import Path

data = Path("data/lcb32k.jsonl")
image_root = Path("data/full_images")
rows = [json.loads(line) for line in data.read_text(encoding="utf-8").splitlines() if line.strip()]
counts = []
missing = []
for idx in range(1, len(rows) + 1):
    d = image_root / f"item_{idx:04d}"
    images = sorted(p for p in d.iterdir() if p.suffix.lower() in {".png", ".jpg", ".jpeg", ".webp", ".bmp"}) if d.is_dir() else []
    counts.append(len(images))
    if not images:
        missing.append(d.name)
print("samples:", len(rows))
print("item_dirs:", len([p for p in image_root.glob("item_*") if p.is_dir()]))
print("missing_image_items:", missing[:20], "count=", len(missing))
print("images_per_item_min:", min(counts) if counts else 0)
print("images_per_item_max:", max(counts) if counts else 0)
print("images_total:", sum(counts))
PY
