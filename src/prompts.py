from __future__ import annotations

import json
from string import Template
from typing import Any, Dict, List

from .io_utils import format_options, sample_options
from .prompt_registry import load_prompt


def _render(name: str, **values: Any) -> str:
    normalized = {key: str(value) for key, value in values.items()}
    return Template(load_prompt(name)).substitute(normalized).strip()


def _question_values(sample: Dict[str, Any]) -> Dict[str, str]:
    return {
        "question": str(sample.get("question", "")),
        "options": format_options(sample_options(sample)),
    }


def _json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, indent=2)


def _answer_context(
    answer_inputs: tuple[str, ...],
    textual_evidence: str,
    full_text: str,
) -> Dict[str, str]:
    return {
        "key_evidence": (
            textual_evidence.strip()
            if "textual_evidence" in answer_inputs
            else ""
        ),
        "full_text_context": (
            full_text.strip()
            if "full_text" in answer_inputs
            else ""
        ),
    }


def build_unified_answer_prompt(
    sample: Dict[str, Any],
    answer_inputs: tuple[str, ...],
    textual_evidence: str,
    full_text: str,
    prompt_name: str = "final_answer.md",
) -> str:
    return _render(
        prompt_name,
        **_question_values(sample),
        **_answer_context(answer_inputs, textual_evidence, full_text),
    )


def build_evidence_extract_prompt(
    sample: Dict[str, Any],
    evidence_source: str,
    full_text: str,
) -> str:
    if evidence_source not in {"image", "text"}:
        raise ValueError(f"Unknown direct evidence source: {evidence_source}")
    return _render(
        "evidence_extract.md",
        **_question_values(sample),
        text_context=full_text if evidence_source == "text" else "",
    )


def build_initial_grep_prompt(
    sample: Dict[str, Any],
    guidance_source: str = "image",
    full_text: str = "",
) -> str:
    if guidance_source not in {"image", "text", "query"}:
        raise ValueError(f"Unknown grep guidance source: {guidance_source}")
    return _render(
        "grep_initial.md",
        **_question_values(sample),
        text_context=full_text if guidance_source == "text" else "",
    )


def build_retrieval_decision_prompt(
    sample: Dict[str, Any],
    fragments: List[Dict[str, Any]],
    search_history: List[Dict[str, Any]],
    last_results: List[Dict[str, Any]],
    stage: str = "",
    force_search_reason: str = "",
    guidance_source: str = "image",
    full_text: str = "",
) -> str:
    if guidance_source not in {"image", "text", "query"}:
        raise ValueError(f"Unknown grep guidance source: {guidance_source}")
    active = [item for item in fragments if not item.get("deprecated")]
    deprecated = [item for item in fragments if item.get("deprecated")]
    has_valid_active = any(
        str(item.get("stdout", "")).strip()
        for item in active
    )
    return _render(
        "grep_decision.md",
        **_question_values(sample),
        stage=stage,
        valid_active_retrieval="yes" if has_valid_active else "no",
        force_search_reason=force_search_reason,
        text_context=full_text if guidance_source == "text" else "",
        last_results=_json(last_results),
        active_fragments=_json(active),
        deprecated_fragments=_json(deprecated),
        search_history=_json(search_history),
    )
