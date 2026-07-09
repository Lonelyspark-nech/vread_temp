from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List

from .io_utils import load_json_records


IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = PROJECT_ROOT / "data"
IMAGE_ROOT = PROJECT_ROOT / "generated_images"
LONGCODEBENCH_LQA_ROOT = DATA_ROOT / "longcodebench" / "LQA"
LONGCODEBENCH_IMAGE_ROOT = IMAGE_ROOT / "full_load_target_code_full"


@dataclass(frozen=True)
class DatasetConfig:
    name: str
    data_path: str
    image_root: str
    max_images: int
    limit_mm_per_prompt: int


DATASETS: Dict[str, DatasetConfig] = {
    "lcb32k": DatasetConfig(
        name="lcb32k",
        data_path=str(DATA_ROOT / "lcb32k.jsonl"),
        image_root=str(DATA_ROOT / "full_images"),
        max_images=-1,
        limit_mm_per_prompt=-1,
    ),
    "longcodeqa": DatasetConfig(
        name="longcodeqa",
        data_path=str(DATA_ROOT / "LongCodeQA_processed.json"),
        image_root=str(
            IMAGE_ROOT
            / "full_load_target_code_full"
            / "longcodeqa_target15_224x384_fs5_lh6_m4"
        ),
        max_images=20,
        limit_mm_per_prompt=20,
    ),
    "longbench_codeunderstanding": DatasetConfig(
        name="longbench_codeunderstanding",
        data_path=str(DATA_ROOT / "code_repository_understanding_processed.jsonl"),
        image_root=str(
            IMAGE_ROOT
            / "full_load_target_code_full"
            / "codeu_target15_224x384_fs5_lh6_m4"
        ),
        max_images=-1,
        limit_mm_per_prompt=-1,
    ),
    "sweqa": DatasetConfig(
        name="sweqa",
        data_path=str(DATA_ROOT / "swe-qa" / "swe-qa.jsonl"),
        image_root=str(
            IMAGE_ROOT
            / "full_load_target_code_full"
            / "sweqa_target15_224x384_fs5_lh6_m4"
        ),
        max_images=-1,
        limit_mm_per_prompt=-1,
    ),
    "longbench_single_document_qa": DatasetConfig(
        name="longbench_single_document_qa",
        data_path=str(DATA_ROOT / "single_document_qa_processed.jsonl"),
        image_root=str(IMAGE_ROOT / "longbench_single_document_qa"),
        max_images=50,
        limit_mm_per_prompt=50,
    ),
    "longbench_multi_document_qa": DatasetConfig(
        name="longbench_multi_document_qa",
        data_path=str(DATA_ROOT / "multi_document_qa_processed.jsonl"),
        image_root=str(IMAGE_ROOT / "longbench_multi_document_qa"),
        max_images=50,
        limit_mm_per_prompt=50,
    ),
    "longcodebench_lqa_32k": DatasetConfig(
        name="longcodebench_lqa_32k",
        data_path=str(LONGCODEBENCH_LQA_ROOT / "32K.json"),
        image_root=str(LONGCODEBENCH_IMAGE_ROOT / "lcb32k_target15_224x384_fs5_lh6_m4"),
        max_images=-1,
        limit_mm_per_prompt=-1,
    ),
    "longcodebench_lqa_64k": DatasetConfig(
        name="longcodebench_lqa_64k",
        data_path=str(LONGCODEBENCH_LQA_ROOT / "64K.json"),
        image_root=str(LONGCODEBENCH_IMAGE_ROOT / "lcb64k_target15_224x384_fs5_lh6_m4"),
        max_images=-1,
        limit_mm_per_prompt=-1,
    ),
    "longcodebench_lqa_128k": DatasetConfig(
        name="longcodebench_lqa_128k",
        data_path=str(LONGCODEBENCH_LQA_ROOT / "128K.json"),
        image_root=str(LONGCODEBENCH_IMAGE_ROOT / "lcb128k_target15_224x384_fs5_lh6_m4"),
        max_images=-1,
        limit_mm_per_prompt=-1,
    ),
}


def item_id(idx: int) -> str:
    return f"{idx + 1:04d}"


def item_dir(image_root: str | Path, idx: int) -> Path:
    return Path(image_root) / f"item_{item_id(idx)}"


def list_images(
    image_root: str | Path,
    idx: int,
    max_images: int,
    selection: str = "head",
) -> List[str]:
    directory = item_dir(image_root, idx)
    if not directory.is_dir():
        return []
    paths = sorted(
        str(path)
        for path in directory.iterdir()
        if path.is_file() and path.suffix.lower() in IMAGE_EXTS
    )
    if max_images < 0:
        return paths
    if len(paths) <= max_images:
        return paths
    if selection == "head":
        return paths[:max_images]
    if selection == "head_tail":
        head = (max_images + 1) // 2
        tail = max_images - head
        return paths[:head] + (paths[-tail:] if tail else [])
    raise ValueError(f"Unknown image selection: {selection}")


def context_text(sample: Dict[str, Any], image_root: str | Path, idx: int) -> tuple[str, str]:
    path = item_dir(image_root, idx) / "context.txt"
    if path.is_file():
        return path.read_text(encoding="utf-8"), str(path)
    return str(sample.get("context", "")), str(path)


def _normalize_longcodebench_lqa(records: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    normalized: List[Dict[str, Any]] = []
    option_pattern = re.compile(
        r"(?ms)^\s*([A-F])[\).]\s*(.*?)(?=^\s*[A-F][\).]\s*|\Z)"
    )
    for row in records:
        item = dict(row)
        raw_question = str(item.get("question", "")).strip()
        question_body = re.sub(r"(?i)^\s*Question\s*:\s*", "", raw_question).strip()
        matches = list(option_pattern.finditer(question_body))
        if matches:
            first_option_start = matches[0].start()
            item["question"] = question_body[:first_option_start].strip()
            item["options"] = {
                match.group(1).upper(): match.group(2).strip()
                for match in matches
            }
        else:
            item["question"] = question_body
        item["context"] = str(item.get("repo_text", item.get("context", "")))
        item["answer"] = item.get("correct_letter")
        normalized.append(item)
    return normalized


def _normalize_sweqa(records: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    normalized: List[Dict[str, Any]] = []
    for row in records:
        item = dict(row)
        item["context"] = str(item.get("code", item.get("context", "")))
        item["answer"] = item.get("correct_answer", item.get("answer"))
        normalized.append(item)
    return normalized


def load_dataset(name: str) -> tuple[DatasetConfig, List[Dict[str, Any]]]:
    if name not in DATASETS:
        raise ValueError(f"Unknown dataset {name!r}; choose from {', '.join(DATASETS)}")
    config = DATASETS[name]
    if not Path(config.data_path).is_file():
        raise FileNotFoundError(
            f"Dataset file not found: {config.data_path}. "
            "Place it there or update DATASETS in src/datasets.py."
        )
    records = load_json_records(config.data_path)
    if name == "sweqa":
        records = _normalize_sweqa(records)
    elif name.startswith("longcodebench_lqa_"):
        records = _normalize_longcodebench_lqa(records)
    return config, records
