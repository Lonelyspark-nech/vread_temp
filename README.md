# V-Read LCB32K Full-Image Release

This is a portable copy of the V-Read runner for reproducing a CodeOCR-style `full_image` experiment on the current LCB32K Image4Index images.

The pipeline code is copied from V-Read and kept in `src/`. The only code-level adjustment is in `src/datasets.py`: a local `lcb32k` dataset entry was added, and old machine-specific default paths were replaced with relative paths.

## Contents

```text
src/                  Copied V-Read source code.
prompts/              Copied V-Read prompt templates.
data/lcb32k.jsonl     Bundled LCB32K data.
data/full_images/     Bundled images in V-Read item_XXXX format.
scripts/check_data.sh Data/image sanity check.
scripts/run_full_image.sh Run V-Read full_image.
requirements.txt      Minimal runtime dependencies for the external-API path.
```

Each `data/full_images/item_XXXX/` directory contains the current Image4Index images:

- `000_repo_index.png`
- per-file/function-level PNGs for that sample

So this runs V-Read `full_image` over Image4Index images, not over the old V-Read rendered full-code pages.

## Install

Use an environment that can reach an OpenAI-compatible local vLLM service. Install minimal Python dependencies:

```bash
bash scripts/install_requirements.sh
```

On the Beijing cluster, `scripts/install_requirements.sh` defaults to the internal PyPI proxy:

```bash
INSTALL_MODE=beijing bash scripts/install_requirements.sh
```

To install through the cluster proxy and Tsinghua mirror:

```bash
INSTALL_MODE=proxy bash scripts/install_requirements.sh
```

To use your default pip configuration:

```bash
INSTALL_MODE=default bash scripts/install_requirements.sh
```

You can also choose a Python executable:

```bash
PYTHON_BIN=/path/to/python INSTALL_MODE=beijing bash scripts/install_requirements.sh
```

## Start vLLM

The default run script calls an already-running OpenAI-compatible API service. To start one:

```bash
MODEL_PATH=/path/to/Qwen3.5-27B bash scripts/start_vllm.sh
```

Common overrides:

```bash
MODEL_PATH=/path/to/Qwen3.5-27B \
SERVED_MODEL_NAME=Qwen3.5-27B \
CUDA_VISIBLE_DEVICES=0,1 \
TENSOR_PARALLEL_SIZE=2 \
PORT=8018 \
MAX_MODEL_LEN=32768 \
bash scripts/start_vllm.sh
```

Logs are written to:

```text
logs/
```

## Check Data

```bash
bash scripts/check_data.sh
```

Expected:

```text
samples: 113
item_dirs: 113
missing_image_items: [] count= 0
```

## Run Full Image

Defaults:

```text
API_BASE=http://127.0.0.1:8018/v1
MODEL=Qwen3.5-27B
thinking disabled
dataset=lcb32k
setting=full_image
```

Run:

```bash
API_BASE=http://127.0.0.1:8018/v1 \
MODEL=Qwen3.5-27B \
bash scripts/run_full_image.sh
```

Useful overrides:

```bash
RUN_NAME=test_full_image \
START=0 \
LIMIT=20 \
MAX_IMAGES=-1 \
MAX_TOKENS=4096 \
API_BASE=http://127.0.0.1:8018/v1 \
MODEL=Qwen3.5-27B \
bash scripts/run_full_image.sh
```

Outputs:

```text
runs/<RUN_NAME>/predictions.jsonl
runs/<RUN_NAME>/metrics_by_setting.json
runs/<RUN_NAME>/items/lcb32k/item_0001/
```

## Notes

- This is a V-Read copy, not a CodeOCR `pipeline_v2` copy.
- It only runs the V-Read `full_image` setting.
- Thinking is explicitly disabled in `scripts/run_full_image.sh`.
- There are no machine-specific absolute paths in code or scripts.
