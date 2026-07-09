from __future__ import annotations

import shlex
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import List, Tuple


@dataclass
class GrepResult:
    ok: bool
    command: str
    stdout: str
    stderr: str
    returncode: int
    error: str = ""
    status: str = ""
    warning: str = ""


ALLOWED_FLAGS = {"-n", "-i", "-E", "-F", "-w", "-x"}
CONTEXT_FLAGS = {"-C", "-A", "-B"}
MAX_CONTEXT = 20
MAX_OUTPUT_CHARS = 12000


def _reject_shell_syntax(command: str) -> None:
    blocked = [";", "&&", "`", "$(", "\n", "\r"]
    if any(token in command for token in blocked):
        raise ValueError("Shell control syntax is not allowed")


def validate_grep_command_with_warnings(command: str, sample_dir: str | Path) -> Tuple[List[str], List[str]]:
    _reject_shell_syntax(command)
    try:
        parts = shlex.split(command)
    except ValueError as exc:
        raise ValueError(f"Cannot parse command: {exc}") from exc
    if not parts or parts[0] != "grep":
        raise ValueError("Only grep commands are allowed")
    if "|" in parts:
        raise ValueError("Shell pipe syntax is not allowed")
    if any(part in {">", "<", ">>", "<<", "2>", "2>>"} for part in parts):
        raise ValueError("Shell redirect syntax is not allowed")

    sample_dir = Path(sample_dir).resolve()
    allowed_file = (sample_dir / "context.txt").resolve()
    args = ["grep"]
    warnings: List[str] = []
    idx = 1
    saw_pattern = False
    saw_file = False
    pattern = ""
    while idx < len(parts):
        part = parts[idx]
        if part in ALLOWED_FLAGS:
            args.append(part)
            idx += 1
            continue
        if part in CONTEXT_FLAGS:
            if idx + 1 >= len(parts):
                raise ValueError(f"Missing numeric value after {part}")
            value = int(parts[idx + 1])
            if value < 0:
                warnings.append(f"{part} {value} was clamped to 0")
                value = 0
            if value > MAX_CONTEXT:
                warnings.append(f"{part} {value} was clamped to {MAX_CONTEXT}")
                value = MAX_CONTEXT
            args.extend([part, str(value)])
            idx += 2
            continue
        if part.startswith("-"):
            raise ValueError(f"Flag is not allowed: {part}")
        if not saw_pattern:
            pattern = part
            args.append(part)
            saw_pattern = True
            idx += 1
            continue
        candidate = (sample_dir / part).resolve() if not Path(part).is_absolute() else Path(part).resolve()
        if saw_file:
            warnings.append(f"ignored extra file argument {part!r}")
            idx += 1
            continue
        if candidate != allowed_file:
            warnings.append(f"replaced file argument {part!r} with context.txt")
            args.append("context.txt")
            saw_file = True
            idx += 1
            continue
        args.append("context.txt")
        saw_file = True
        idx += 1

    if not saw_pattern:
        raise ValueError("Missing grep pattern")
    if "|" in pattern and "-F" not in args:
        if "-E" in args:
            raise ValueError("Each grep command may search only one keyword/pattern; alternation with | is not allowed")
        args.insert(1, "-F")
        warnings.append("added -F for literal pattern containing |")
    elif "|" in pattern and "-E" in args:
        raise ValueError("Each grep command may search only one keyword/pattern; alternation with | is not allowed")
    if not saw_file:
        args.append("context.txt")
    return args, warnings


def run_safe_grep(command: str, sample_dir: str | Path, timeout_sec: int = 5) -> GrepResult:
    try:
        args, warnings = validate_grep_command_with_warnings(command, sample_dir)
    except Exception as exc:
        return GrepResult(False, command, "", "", 2, str(exc), "invalid_or_error", "")

    proc = subprocess.run(
        args,
        cwd=str(sample_dir),
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        timeout=timeout_sec,
        check=False,
    )
    stdout = proc.stdout
    truncated = False
    if len(stdout) > MAX_OUTPUT_CHARS:
        stdout = stdout[:MAX_OUTPUT_CHARS]
        truncated = True
    stderr = proc.stderr
    if truncated:
        stderr = (stderr + "\n[truncated stdout]\n").strip()
    if proc.returncode == 0:
        status = "matched"
    elif proc.returncode == 1:
        status = "no_match"
    else:
        status = "invalid_or_error"
    return GrepResult(
        ok=status == "matched",
        command=command,
        stdout=stdout,
        stderr=stderr,
        returncode=proc.returncode,
        error="",
        status=status,
        warning="\n".join(warnings),
    )
