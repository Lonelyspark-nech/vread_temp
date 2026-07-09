from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any, Dict


PROMPT_DIR = Path(__file__).resolve().parents[1] / "prompts"


def load_prompt(name: str) -> str:
    return (PROMPT_DIR / name).read_text(encoding="utf-8").strip()


def prompt_registry() -> Dict[str, Dict[str, Any]]:
    out: Dict[str, Dict[str, Any]] = {}
    for path in sorted(PROMPT_DIR.rglob("*.md")):
        text = path.read_text(encoding="utf-8")
        key = str(path.relative_to(PROMPT_DIR).with_suffix(""))
        out[key] = {
            "path": str(path),
            "sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
            "text": text,
        }
    return out
