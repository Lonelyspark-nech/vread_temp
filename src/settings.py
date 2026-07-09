from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List


@dataclass(frozen=True)
class Setting:
    name: str
    display_name: str
    evidence_method: str
    answer_inputs: tuple[str, ...]


SETTINGS: Dict[str, Setting] = {
    "full_text": Setting("full_text", "Full Text", "none", ("full_text",)),
    "full_image": Setting("full_image", "Full Image", "none", ("full_image",)),
    "full_text_full_image": Setting(
        "full_text_full_image",
        "Full Text + Full Image",
        "none",
        ("full_text", "full_image"),
    ),
    "direct_textual_evidence": Setting(
        "direct_textual_evidence",
        "Textual Evidence (直接抽取)",
        "direct",
        ("textual_evidence",),
    ),
    "direct_textual_evidence_full_text": Setting(
        "direct_textual_evidence_full_text",
        "Textual Evidence + Full Text",
        "direct",
        ("textual_evidence", "full_text"),
    ),
    "direct_textual_evidence_full_image": Setting(
        "direct_textual_evidence_full_image",
        "Textual Evidence + Full Image",
        "direct",
        ("textual_evidence", "full_image"),
    ),
    "grep_textual_evidence": Setting(
        "grep_textual_evidence",
        "Textual Evidence (图像引导的精确文本回读)",
        "grep",
        ("textual_evidence",),
    ),
    "grep_textual_evidence_full_text": Setting(
        "grep_textual_evidence_full_text",
        "Textual Evidence + Full Text",
        "grep",
        ("textual_evidence", "full_text"),
    ),
    "grep_textual_evidence_full_image": Setting(
        "grep_textual_evidence_full_image",
        "Textual Evidence + Full Image",
        "grep",
        ("textual_evidence", "full_image"),
    ),
    "grep_image_evidence_full_image": Setting(
        "grep_image_evidence_full_image",
        "Image Evidence + Full Image",
        "grep",
        ("image_evidence", "full_image"),
    ),
    "grep_highlighted_image": Setting(
        "grep_highlighted_image",
        "Grep-Highlighted Full Image",
        "grep_highlight",
        ("full_image",),
    ),
    "grep_query_only_textual_evidence": Setting(
        "grep_query_only_textual_evidence",
        "Query-Only Grep Evidence",
        "grep_query",
        ("textual_evidence",),
    ),
    "grep_query_only_textual_evidence_full_text": Setting(
        "grep_query_only_textual_evidence_full_text",
        "Query-Only Grep Evidence + Full Text",
        "grep_query",
        ("textual_evidence", "full_text"),
    ),
    "grep_query_only_textual_evidence_full_image": Setting(
        "grep_query_only_textual_evidence_full_image",
        "Query-Only Grep Evidence + Full Image",
        "grep_query",
        ("textual_evidence", "full_image"),
    ),
    "grep_text_guided_textual_evidence": Setting(
        "grep_text_guided_textual_evidence",
        "Text-Guided Grep Evidence",
        "grep_text",
        ("textual_evidence",),
    ),
    "grep_text_guided_textual_evidence_full_text": Setting(
        "grep_text_guided_textual_evidence_full_text",
        "Text-Guided Grep Evidence + Full Text",
        "grep_text",
        ("textual_evidence", "full_text"),
    ),
    "grep_text_guided_textual_evidence_full_image": Setting(
        "grep_text_guided_textual_evidence_full_image",
        "Text-Guided Grep Evidence + Full Image",
        "grep_text",
        ("textual_evidence", "full_image"),
    ),
    "rag_textual_evidence": Setting(
        "rag_textual_evidence",
        "Textual Evidence (RAG)",
        "rag",
        ("textual_evidence",),
    ),
}


def parse_setting_names(value: str) -> List[str]:
    if value.strip() == "all":
        return list(SETTINGS)
    names = [item.strip() for item in value.replace(",", " ").split() if item.strip()]
    unknown = [name for name in names if name not in SETTINGS]
    if unknown:
        raise ValueError(f"Unknown setting(s): {unknown}; choose from {list(SETTINGS)}")
    out: List[str] = []
    for name in names:
        if name not in out:
            out.append(name)
    return out
