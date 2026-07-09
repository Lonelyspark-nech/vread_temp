from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Iterable, List


def load_json_records(path: str | Path) -> List[Dict[str, Any]]:
    path = Path(path)
    if path.suffix == ".jsonl":
        rows: List[Dict[str, Any]] = []
        with path.open("r", encoding="utf-8") as f:
            for line_no, line in enumerate(f, start=1):
                line = line.strip()
                if not line:
                    continue
                value = json.loads(line)
                if not isinstance(value, dict):
                    raise ValueError(f"Expected object on line {line_no} in {path}")
                rows.append(value)
        return rows
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, list):
        raise ValueError(f"Expected top-level list in {path}")
    return value


def write_json(path: str | Path, obj: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)


def append_jsonl(path: str | Path, rows: Iterable[Dict[str, Any]]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def write_text(path: str | Path, text: str) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(str(text), encoding="utf-8")


def sample_options(sample: Dict[str, Any]) -> Dict[str, Any]:
    if isinstance(sample.get("options"), dict):
        return sample["options"]
    out: Dict[str, Any] = {}
    for label in ["A", "B", "C", "D", "E", "F"]:
        key = f"choice_{label}"
        if key in sample:
            out[label] = sample.get(key, "")
    return out


def format_options(options: Any) -> str:
    if isinstance(options, dict):
        labels = ["A", "B", "C", "D", "E", "F"]
        parts = [f"{label}. {options[label]}" for label in labels if label in options]
        if parts:
            return "\n".join(parts)
        return "\n".join(f"{key}. {value}" for key, value in options.items())
    if isinstance(options, list):
        labels = ["A", "B", "C", "D", "E", "F"]
        return "\n".join(
            f"{labels[i] if i < len(labels) else f'Option{i + 1}'}. {value}"
            for i, value in enumerate(options)
        )
    return str(options)
