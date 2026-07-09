# Renderer

V-Read keeps its rendering implementation local and does not import an
external CodeOCR checkout.

Stable interfaces:

- `render_code_to_images`: fixed-layout code rendering used by the original
  LongCodeQA experiments.
- `render_incremental_highlights`: re-renders only pages containing retained
  grep evidence.
- `render_longbench_plain`: batch renderer for ordinary text and CJK content.
- `render_scaled_longcodeqa`: batch entry point for fixed-resolution
  LongCodeQA rendering.

Example:

```bash
scripts/render_longcodeqa.sh \
  data/LongCodeQA_processed.json \
  512 \
  768 \
  14 \
  generated_images/longcodeqa_512x768_fs14
```

Each sample directory contains `context.txt` and `page_*.png`. The batch
renderer also writes a root `manifest.json`.
