from __future__ import annotations

import json
import re
from typing import Any, Dict, List, Optional, Tuple


def after_thinking(text: str) -> str:
    text = str(text or "").strip()
    if "</think>" in text:
        return text.rsplit("</think>", 1)[-1].strip()
    return text


def extract_choice(text: str) -> Optional[str]:
    text = after_thinking(text)
    patterns = [
        r"(?i)\banswer\s*[:：]\s*([A-F])\b",
        r"(?i)\bfinal\s+answer\s*[:：]?\s*([A-F])\b",
        r"(?i)\boption\s*([A-F])\b",
        r"(?i)^\s*([A-F])\s*$",
    ]
    for pattern in patterns:
        match = re.search(pattern, text)
        if match:
            return match.group(1).upper()
    matches = re.findall(r"\b([A-F])\b", text, flags=re.IGNORECASE)
    return matches[-1].upper() if matches else None


def gold_answer(sample: Dict[str, Any]) -> Optional[str]:
    for key in ("correct_answer", "answer", "label", "correct_letter"):
        value = sample.get(key)
        if value is None:
            continue
        match = re.search(r"\b([A-F])\b", str(value), flags=re.IGNORECASE)
        if match:
            return match.group(1).upper()
    return None


def extract_textual_evidence(text: str) -> str:
    body = after_thinking(text)
    match = re.search(r"<EXTRACTED>\s*(.*?)\s*</EXTRACTED>", body, flags=re.DOTALL | re.IGNORECASE)
    if match:
        return match.group(1).strip()
    match = re.search(r"(?is)Textual Evidence\s*:\s*(.*)", body)
    if match:
        return match.group(1).strip()
    return body.strip()


def extract_json_object_with_error(text: str) -> Tuple[Optional[Dict[str, Any]], str]:
    body = after_thinking(text)
    if not body:
        return None, "empty_output"
    try:
        value = json.loads(body)
        if isinstance(value, dict):
            return value, ""
        return None, f"top_level_not_object: {type(value).__name__}"
    except json.JSONDecodeError as exc:
        direct_error = f"json_decode_error: {exc.msg} at line {exc.lineno} column {exc.colno}"
    match = re.search(r"\{.*\}", body, flags=re.DOTALL)
    if not match:
        return None, f"{direct_error}; no_json_object_found"
    try:
        value = json.loads(match.group(0))
    except json.JSONDecodeError as exc:
        return None, f"json_object_decode_error: {exc.msg} at line {exc.lineno} column {exc.colno}"
    if isinstance(value, dict):
        return value, ""
    return None, f"json_object_not_dict: {type(value).__name__}"


def _parse_bool(value: str) -> Optional[bool]:
    normalized = value.strip().strip('"').strip("'").lower()
    if normalized in {"true", "yes", "y", "1"}:
        return True
    if normalized in {"false", "no", "n", "0"}:
        return False
    return None


def _parse_fragment_ids(value: str) -> List[str]:
    if not value.strip() or value.strip().lower() in {"none", "[]", "null", "n/a"}:
        return []
    return re.findall(r"\bf\d+\b", value, flags=re.IGNORECASE)


def _clean_command_line(line: str) -> str:
    command = re.sub(r"^\s*COMMAND\s*:\s*", "", line.strip(), flags=re.IGNORECASE)
    command = command.strip().rstrip(",").strip()
    if command.startswith('"'):
        command = command[1:]
    if command.endswith('"') and command.count('"') % 2 == 1:
        command = command[:-1]
    return command.strip()


def extract_grep_commands_with_error(text: str) -> Tuple[List[str], str]:
    body = after_thinking(text)
    if not body:
        return [], "empty_output"
    commands: List[str] = []
    for raw_line in body.splitlines():
        line = raw_line.strip()
        if not line or line in {"```", "```text", "```bash", "```sh"}:
            continue
        if re.match(r"(?i)^COMMAND\s*:", line):
            command = _clean_command_line(line)
            if command:
                commands.append(command)
    if not commands:
        return [], "no_command_lines_found"
    return commands[:5], ""


def extract_retrieval_decision_with_error(text: str) -> Tuple[Dict[str, Any], str]:
    json_value, json_error = extract_json_object_with_error(text)
    if json_value is not None:
        return json_value, ""

    body = after_thinking(text)
    sufficient: Optional[bool] = None
    deprecated_ids: List[str] = []
    commands: List[str] = []
    saw_line_format = False
    for raw_line in body.splitlines():
        line = raw_line.strip()
        if not line or line in {"```", "```text", "```json"}:
            continue
        if re.match(r"(?i)^SUFFICIENT\s*:", line):
            saw_line_format = True
            sufficient = _parse_bool(line.split(":", 1)[1])
            continue
        if sufficient is None and re.fullmatch(r"(?i)(true|false|yes|no)", line):
            saw_line_format = True
            sufficient = _parse_bool(line)
            continue
        if re.match(r"(?i)^DEPRECATED\s*:", line):
            saw_line_format = True
            deprecated_ids = _parse_fragment_ids(line.split(":", 1)[1])
            continue
        if re.match(r"(?i)^COMMAND\s*:", line):
            saw_line_format = True
            command = _clean_command_line(line)
            if command:
                commands.append(command)
            continue
        if "grep " in line:
            match = re.search(r"(grep\s+.*)", line)
            if match:
                saw_line_format = True
                command = _clean_command_line(match.group(1))
                if command:
                    commands.append(command)
    if sufficient is None and commands:
        sufficient = False
    if sufficient is None and not saw_line_format:
        return {}, json_error
    if sufficient is None:
        return {}, f"{json_error}; missing_sufficient_line"
    decision: Dict[str, Any] = {"sufficient": sufficient, "deprecated_fragment_ids": deprecated_ids}
    if commands:
        decision["commands"] = commands
    return decision, ""
