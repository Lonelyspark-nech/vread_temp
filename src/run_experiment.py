from __future__ import annotations

import argparse
import json
import math
import random
import re
import time
import urllib.request
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Set
from urllib.error import HTTPError, URLError

from .backend import OpenAICompatibleBackend
from .datasets import DATASETS, context_text, item_dir, item_id, list_images, load_dataset
from .io_utils import append_jsonl, sample_options, write_json, write_text
from .parsers import (
    extract_choice,
    extract_grep_commands_with_error,
    extract_retrieval_decision_with_error,
    extract_textual_evidence,
    gold_answer,
)
from .prompt_registry import prompt_registry
from .prompts import (
    build_evidence_extract_prompt,
    format_options,
    build_initial_grep_prompt,
    build_retrieval_decision_prompt,
    build_unified_answer_prompt,
)
from .renderer.grep_highlight import render_incremental_highlights
from .renderer.evidence_image import render_textual_evidence_images
from .safe_grep import run_safe_grep
from .settings import SETTINGS, Setting, parse_setting_names


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run Qwen3.5 QA settings with shared evidence caches.")
    parser.add_argument("--datasets", default="longcodeqa", help="Comma/space list of datasets, or all.")
    parser.add_argument("--settings", default="all", help="Comma/space list of settings, or all.")
    parser.add_argument("--output-root", default=str(PROJECT_ROOT / "runs"))
    parser.add_argument("--run-name", default="")
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--max-images", type=int, default=0, help="0 means dataset default; negative means unlimited.")
    parser.add_argument(
        "--image-selection",
        choices=["head", "head_tail"],
        default="head",
        help="How to select pages when --max-images truncates a rendered sample.",
    )
    parser.add_argument(
        "--image-root-override",
        default="",
        help="Optional rendered image root override for all selected datasets.",
    )
    parser.add_argument("--max-steps", type=int, default=5)
    parser.add_argument("--direct-evidence-source", choices=["image", "text"], default="image")
    parser.add_argument(
        "--rag-embedding-model",
        default="",
        help=(
            "Embedding model path or Hugging Face ID. For --rag-backend openai, "
            "this is the served model name sent to the embedding API."
        ),
    )
    parser.add_argument(
        "--rag-tokenizer-model",
        default="",
        help=(
            "Tokenizer path/ID used for RAG chunking. Defaults to --rag-embedding-model. "
            "Useful when the embedding API model name is a served alias."
        ),
    )
    parser.add_argument("--rag-device", default="cpu")
    parser.add_argument("--rag-backend", choices=["local", "openai"], default="local")
    parser.add_argument("--rag-api-base", default="http://127.0.0.1:8005/v1")
    parser.add_argument("--rag-api-key", default="EMPTY")
    parser.add_argument("--rag-top-k", type=int, default=2)
    parser.add_argument("--rag-chunk-tokens", type=int, default=500)
    parser.add_argument("--rag-chunk-overlap", type=int, default=50)
    parser.add_argument("--rag-batch-size", type=int, default=16)
    parser.add_argument(
        "--reuse-rag-run",
        default="",
        help=(
            "Reuse RAG textual evidence from existing run directories or "
            "predictions.jsonl files. Accepts comma/space-separated paths. "
            "Only the final answer stage is rerun."
        ),
    )
    parser.add_argument(
        "--grep-highlight-font-size",
        type=int,
        default=0,
        help="Override the renderer font size used to map grep lines onto images; 0 infers it.",
    )
    parser.add_argument("--grep-highlight-language", default="")
    parser.add_argument("--grep-highlight-theme", default="")
    parser.add_argument("--evidence-image-width", type=int, default=224)
    parser.add_argument("--evidence-image-height", type=int, default=384)
    parser.add_argument("--evidence-image-font-size", type=int, default=5)
    parser.add_argument("--evidence-image-line-height", type=int, default=6)
    parser.add_argument("--evidence-image-margin", type=int, default=4)
    parser.add_argument("--evidence-image-font-path", default="")
    parser.add_argument("--evidence-image-lexer", default="python")
    parser.add_argument("--evidence-image-style", default="default")
    parser.add_argument(
        "--reuse-image-grep-run",
        default="",
        help=(
            "Reuse image-guided grep parsed evidence from an existing run directory. "
            "Only the final answer stage is rerun."
        ),
    )
    parser.add_argument(
        "--reuse-image-grep-fallback",
        action="store_true",
        help=(
            "When reused image-guided grep evidence is missing for a sample, "
            "run image-guided grep instead of failing."
        ),
    )
    parser.add_argument("--resume", action="store_true")

    parser.add_argument("--api-base", default="http://127.0.0.1:8007/v1")
    parser.add_argument("--api-key", default="EMPTY")
    parser.add_argument("--model", default="Qwen3.5-27B")
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-tokens", type=int, default=4096)
    parser.add_argument("--max-api-retries", type=int, default=3)
    parser.add_argument("--api-retry-sleep", type=float, default=10.0)
    parser.add_argument("--enable-thinking", action="store_true", default=False)
    parser.add_argument("--disable-thinking", dest="enable_thinking", action="store_false")
    return parser.parse_args()


def parse_dataset_names(value: str) -> List[str]:
    if value.strip() == "all":
        return list(DATASETS)
    names = [item.strip() for item in value.replace(",", " ").split() if item.strip()]
    unknown = [name for name in names if name not in DATASETS]
    if unknown:
        raise ValueError(f"Unknown dataset(s): {unknown}; choose from {list(DATASETS)}")
    out: List[str] = []
    for name in names:
        if name not in out:
            out.append(name)
    return out


def active_fragments(fragments: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    return [item for item in fragments if not item.get("deprecated")]


def has_valid_retrieval(fragments: List[Dict[str, Any]]) -> bool:
    return any(
        not item.get("deprecated")
        and item.get("status") == "matched"
        and bool(str(item.get("stdout", "")).strip())
        for item in fragments
    )


def apply_deprecations(fragments: List[Dict[str, Any]], decision: Dict[str, Any], step: int) -> None:
    ids = decision.get("deprecated_fragment_ids", decision.get("discard_fragment_ids", []))
    if not isinstance(ids, list):
        return
    discard = {str(item) for item in ids}
    for item in fragments:
        if str(item.get("fragment_id")) in discard:
            item["deprecated"] = True
            item["deprecated_by_step"] = step


def next_commands(obj: Dict[str, Any]) -> List[str]:
    value = obj.get("commands")
    if isinstance(value, list):
        return [str(item).strip() for item in value if str(item).strip()]
    for key in ("command", "next_command", "grep_command"):
        value = obj.get(key)
        if isinstance(value, str) and value.strip():
            return [value.strip()]
    return []


def merge_grep_outputs(results: List[Dict[str, Any]]) -> str:
    lines: Dict[int, str] = {}
    extras: List[str] = []
    for result in results:
        command = str(result.get("command", ""))
        for raw_line in str(result.get("stdout", "")).splitlines():
            if raw_line == "--":
                continue
            match = re.match(r"^(\d+)([:-])(.*)$", raw_line)
            if not match:
                if raw_line.strip():
                    extras.append(f"[{command}] {raw_line}")
                continue
            line_no = int(match.group(1))
            old = lines.get(line_no)
            if old is None or match.group(2) == ":":
                lines[line_no] = match.group(3)
    merged = [f"{line_no}:{lines[line_no]}" for line_no in sorted(lines)]
    merged.extend(extras)
    return "\n".join(merged)


def run_grep_commands(
    commands: List[str],
    sample_dir: Path,
    fragment_id: str,
    searched_commands: Set[str],
    search_start_idx: int,
) -> Dict[str, Any]:
    grep_results: List[Dict[str, Any]] = []
    for command in commands:
        normalized = command.strip()
        search_id = f"s{search_start_idx + len(grep_results)}"
        if normalized in searched_commands:
            grep_results.append(
                {
                    "search_id": search_id,
                    "fragment_id": "",
                    "command": command,
                    "ok": False,
                    "returncode": 2,
                    "status": "duplicate_command",
                    "stdout": "",
                    "stderr": "",
                    "error": "duplicate_command: exact command already searched",
                    "warning": "",
                }
            )
            continue
        searched_commands.add(normalized)
        result = run_safe_grep(command, sample_dir)
        grep_results.append(
            {
                "search_id": search_id,
                "fragment_id": fragment_id if result.status == "matched" else "",
                "command": command,
                "ok": result.ok,
                "returncode": result.returncode,
                "status": result.status,
                "stdout": result.stdout,
                "stderr": result.stderr,
                "error": result.error,
                "warning": result.warning,
            }
        )
    merged = merge_grep_outputs(grep_results)
    ok = any(item["status"] == "matched" for item in grep_results)
    if ok:
        returncode = 0
        status = "matched"
    elif any(item["status"] in {"invalid_or_error", "duplicate_command"} for item in grep_results):
        returncode = 2
        status = "invalid_or_error"
    else:
        returncode = 1
        status = "no_match"
    return {
        "fragment_id": fragment_id,
        "commands": commands,
        "command": "\n".join(commands),
        "ok": ok,
        "returncode": returncode,
        "status": status,
        "stdout": merged,
        "stderr": "\n".join(item["stderr"] for item in grep_results if item["stderr"]),
        "error": "\n".join(item["error"] for item in grep_results if item["error"]),
        "warning": "\n".join(item["warning"] for item in grep_results if item["warning"]),
        "grep_results": grep_results,
        "deprecated": False,
    }


def evidence_from_fragments(fragments: List[Dict[str, Any]]) -> str:
    parts = []
    for item in active_fragments(fragments):
        parts.append(
            f"[fragment_id={item.get('fragment_id')}]\n"
            f"command: {item.get('command')}\n"
            f"output:\n{item.get('stdout') or '[no matches]'}"
        )
    return "\n\n".join(parts).strip()


def rag_query_text(sample: Dict[str, Any]) -> str:
    return f"{sample.get('question', '')}\n\nOptions:\n{format_options(sample_options(sample))}"


def rag_task_instruction() -> str:
    return (
        "Given a multiple-choice question about code, retrieve code passages "
        "that contain the evidence needed to answer it."
    )


def chunk_text_by_tokens(
    text: str,
    tokenizer: Any,
    chunk_tokens: int,
    overlap: int,
) -> List[Dict[str, Any]]:
    text = str(text or "")
    if not text.strip():
        return []
    chunk_tokens = max(1, int(chunk_tokens))
    overlap = max(0, min(int(overlap), chunk_tokens - 1))
    token_ids = tokenizer.encode(text, add_special_tokens=False)
    if not token_ids:
        return []
    chunks: List[Dict[str, Any]] = []
    start = 0
    while start < len(token_ids):
        end = min(len(token_ids), start + chunk_tokens)
        chunk_ids = token_ids[start:end]
        chunk_text = tokenizer.decode(chunk_ids, skip_special_tokens=True)
        chunks.append(
            {
                "chunk_id": f"c{len(chunks) + 1}",
                "token_start": start,
                "token_end": end,
                "num_tokens": len(chunk_ids),
                "text": chunk_text,
            }
        )
        if end >= len(token_ids):
            break
        start = end - overlap
    return chunks


def format_rag_evidence(retrieved: List[Dict[str, Any]]) -> str:
    if not retrieved:
        return ""
    blocks = []
    for rank, item in enumerate(retrieved, start=1):
        blocks.append(
            f"[chunk_id={item['chunk_id']} rank={rank} score={item['score']:.6f} "
            f"tokens={item['num_tokens']}]\n{item['text']}"
        )
    return "\n\n".join(blocks).strip()


class RagRetriever:
    def __init__(self, model_path: str, device: str = "cpu", batch_size: int = 16) -> None:
        from sentence_transformers import SentenceTransformer

        self.model_path = model_path
        self.device = device
        self.backend = "local"
        self.batch_size = batch_size
        self.model = SentenceTransformer(model_path, device=device)
        self.tokenizer = self.model.tokenizer

    def encode_documents(self, texts: List[str]):
        return self.model.encode(
            texts,
            batch_size=self.batch_size,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )

    def encode_query(self, query: str):
        return self.model.encode(
            [query],
            prompt=(
                "Instruct: "
                f"{rag_task_instruction()}\n"
                f"Query: "
            ),
            batch_size=1,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )[0]


class OpenAIEmbeddingRetriever:
    def __init__(
        self,
        model_name: str,
        tokenizer_model: str,
        api_base: str,
        api_key: str = "EMPTY",
        batch_size: int = 16,
        max_retries: int = 3,
        retry_sleep: float = 10.0,
    ) -> None:
        from transformers import AutoTokenizer

        self.model_path = model_name
        self.device = "openai"
        self.backend = "openai"
        self.api_base = api_base.rstrip("/")
        self.api_key = api_key
        self.batch_size = batch_size
        self.max_retries = max_retries
        self.retry_sleep = retry_sleep
        self.tokenizer_model = tokenizer_model
        self.tokenizer = AutoTokenizer.from_pretrained(tokenizer_model, trust_remote_code=True)

    @staticmethod
    def _normalize(vector: List[float]) -> List[float]:
        norm = math.sqrt(sum(value * value for value in vector))
        if not norm:
            return vector
        return [value / norm for value in vector]

    def _embed_batch(self, texts: List[str]) -> List[List[float]]:
        payload = {"model": self.model_path, "input": texts}
        req = urllib.request.Request(
            f"{self.api_base}/embeddings",
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.api_key}",
            },
            method="POST",
        )
        last_error = ""
        for attempt in range(self.max_retries + 1):
            try:
                with urllib.request.urlopen(req, timeout=900) as resp:
                    raw = json.loads(resp.read().decode("utf-8"))
                data = sorted(raw["data"], key=lambda item: item["index"])
                return [self._normalize(item["embedding"]) for item in data]
            except HTTPError as exc:
                body = exc.read().decode("utf-8", errors="replace")
                last_error = f"HTTP {exc.code}: {body[:2000]}"
            except URLError as exc:
                last_error = f"URL error: {exc}"
            if attempt >= self.max_retries:
                raise RuntimeError(last_error)
            time.sleep(self.retry_sleep)
        raise RuntimeError(last_error or "unknown embedding API error")

    def _embed_texts(self, texts: List[str]) -> List[List[float]]:
        out: List[List[float]] = []
        for start in range(0, len(texts), self.batch_size):
            out.extend(self._embed_batch(texts[start : start + self.batch_size]))
        return out

    def encode_documents(self, texts: List[str]) -> List[List[float]]:
        return self._embed_texts(texts)

    def encode_query(self, query: str) -> List[float]:
        prompted = f"Instruct: {rag_task_instruction()}\nQuery: {query}"
        return self._embed_texts([prompted])[0]


def dot_score(left: Any, right: Any) -> List[float]:
    if hasattr(left, "__matmul__"):
        scores = left @ right
        return [float(value) for value in scores]
    return [float(sum(a * b for a, b in zip(row, right))) for row in left]


def run_rag_evidence(
    sample: Dict[str, Any],
    retriever: RagRetriever | OpenAIEmbeddingRetriever,
    full_text: str,
    top_k: int,
    chunk_tokens: int,
    chunk_overlap: int,
    trace_dir: Path,
) -> Dict[str, Any]:
    out_dir = trace_dir / "evidence" / "rag"
    chunks = chunk_text_by_tokens(full_text, retriever.tokenizer, chunk_tokens, chunk_overlap)
    query = rag_query_text(sample)
    retrieved: List[Dict[str, Any]] = []
    if chunks:
        doc_embeddings = retriever.encode_documents([item["text"] for item in chunks])
        query_embedding = retriever.encode_query(query)
        scores = dot_score(doc_embeddings, query_embedding)
        order = sorted(range(len(chunks)), key=lambda i: float(scores[i]), reverse=True)
        for rank_idx in order[: max(0, top_k)]:
            item = dict(chunks[rank_idx])
            item["score"] = float(scores[rank_idx])
            retrieved.append(item)
    evidence = format_rag_evidence(retrieved)
    parsed = {
        "textual_evidence": evidence,
        "query": query,
        "top_k": top_k,
        "chunk_tokens": chunk_tokens,
        "chunk_overlap": chunk_overlap,
        "num_chunks": len(chunks),
        "retrieves_all_context": bool(chunks) and len(chunks) <= top_k,
        "retrieved_chunks": retrieved,
        "retrieved_token_count": sum(item.get("num_tokens", 0) for item in retrieved),
        "source_token_count": sum(item.get("num_tokens", 0) for item in chunks),
        "embedding_model": retriever.model_path,
        "embedding_device": retriever.device,
        "embedding_backend": retriever.backend,
        "tokenizer_model": getattr(retriever, "tokenizer_model", retriever.model_path),
    }
    write_json(
        out_dir / "input.json",
        {
            "phase": "evidence_retrieval",
            "evidence_method": "rag",
            "query": query,
            "top_k": top_k,
            "chunk_tokens": chunk_tokens,
            "chunk_overlap": chunk_overlap,
            "embedding_model": retriever.model_path,
            "embedding_device": retriever.device,
            "embedding_backend": retriever.backend,
            "tokenizer_model": getattr(retriever, "tokenizer_model", retriever.model_path),
        },
    )
    write_json(out_dir / "chunks.json", chunks)
    write_json(out_dir / "parsed.json", parsed)
    write_text(out_dir / "retrieved_evidence.txt", evidence)
    return parsed


def run_direct_evidence(
    sample: Dict[str, Any],
    backend: OpenAICompatibleBackend,
    source: str,
    full_text: str,
    image_paths: List[str],
    trace_dir: Path,
) -> Dict[str, Any]:
    actual_source = source
    actual_images = image_paths if source == "image" else []
    fallback_reason = ""
    if source == "image" and not image_paths:
        actual_source = "text"
        actual_images = []
        fallback_reason = "missing_images_fallback_to_text"
    prompt = build_evidence_extract_prompt(sample, actual_source, full_text)
    out_dir = trace_dir / "evidence" / f"direct_{source}"
    write_text(out_dir / "input.txt", prompt)
    write_json(
        out_dir / "input.json",
        {
            "phase": "evidence_extraction",
            "evidence_method": "direct",
            "requested_source": source,
            "actual_source": actual_source,
            "fallback_reason": fallback_reason,
            "image_paths": actual_images,
            "prompt": prompt,
        },
    )
    raw = backend.generate(prompt, image_paths=actual_images).text
    evidence = extract_textual_evidence(raw)
    write_text(out_dir / "output.txt", raw)
    parsed = {
        "textual_evidence": evidence,
        "raw": raw,
        "requested_source": source,
        "actual_source": actual_source,
        "fallback_reason": fallback_reason,
    }
    write_json(out_dir / "parsed.json", parsed)
    return parsed


def run_grep_evidence(
    idx: int,
    sample: Dict[str, Any],
    backend: OpenAICompatibleBackend,
    image_root: str,
    full_text: str,
    image_paths: List[str],
    max_steps: int,
    trace_dir: Path,
    guidance_source: str = "image",
) -> Dict[str, Any]:
    if guidance_source == "image":
        out_dir = trace_dir / "evidence" / "grep"
        guidance_images = image_paths
    elif guidance_source == "text":
        out_dir = trace_dir / "evidence" / "grep_text_guided"
        guidance_images = []
    elif guidance_source == "query":
        out_dir = trace_dir / "evidence" / "grep_query_only"
        guidance_images = []
    else:
        raise ValueError(f"Unknown grep guidance source: {guidance_source}")
    sample_dir = item_dir(image_root, idx)
    fragments: List[Dict[str, Any]] = []
    search_history: List[Dict[str, Any]] = []
    searched_commands: Set[str] = set()
    steps: List[Dict[str, Any]] = []
    skipped_reason = ""
    initial_raw = ""
    initial_parse_error = ""
    initial_parsed: Dict[str, Any] | None = None

    if not full_text.strip():
        skipped_reason = "empty_context"
    else:
        prompt = build_initial_grep_prompt(
            sample,
            guidance_source=guidance_source,
            full_text=full_text,
        )
        write_text(out_dir / "00_initial_input.txt", prompt)
        write_json(
            out_dir / "00_initial_input.json",
            {
                "prompt": prompt,
                "guidance_source": guidance_source,
                "image_paths": guidance_images,
            },
        )
        initial_raw = backend.generate(prompt, image_paths=guidance_images).text
        write_text(out_dir / "00_initial_output.txt", initial_raw)
        commands, initial_parse_error = extract_grep_commands_with_error(initial_raw)
        initial_parsed = {"commands": commands}
        write_json(
            out_dir / "00_initial_parsed.json",
            {
                "parsed": initial_parsed,
                "parse_error": initial_parse_error,
            },
        )

        for step_idx in range(max_steps):
            if not commands:
                skipped_reason = "missing_grep_command"
                break
            fragment = run_grep_commands(
                commands,
                sample_dir,
                f"f{step_idx + 1}",
                searched_commands,
                len(search_history) + 1,
            )
            search_history.extend(fragment["grep_results"])
            if fragment["ok"]:
                fragments.append(fragment)
            write_json(out_dir / f"step_{step_idx + 1:02d}_grep_results.json", fragment)

            decision_prompt = build_retrieval_decision_prompt(
                sample,
                fragments,
                search_history,
                last_results=fragment["grep_results"],
                stage=f"after_step_{step_idx + 1}",
                guidance_source=guidance_source,
                full_text=full_text,
            )
            write_text(out_dir / f"step_{step_idx + 1:02d}_decision_input.txt", decision_prompt)
            write_json(
                out_dir / f"step_{step_idx + 1:02d}_decision_input.json",
                {
                    "prompt": decision_prompt,
                    "guidance_source": guidance_source,
                    "image_paths": guidance_images,
                    "last_results": fragment["grep_results"],
                    "search_history": search_history,
                    "fragments": fragments,
                },
            )
            raw = backend.generate(decision_prompt, image_paths=guidance_images).text
            write_text(out_dir / f"step_{step_idx + 1:02d}_decision_output.txt", raw)
            decision, parse_error = extract_retrieval_decision_with_error(raw)
            apply_deprecations(fragments, decision, step_idx + 1)
            raw_sufficient = bool(decision.get("sufficient"))
            sufficient = raw_sufficient
            forced_reason = ""
            if sufficient and not has_valid_retrieval(fragments):
                sufficient = False
                forced_reason = "no_active_valid_retrieval"
                decision["sufficient"] = False
                decision["forced_insufficient_reason"] = forced_reason
            next_cmds = [] if sufficient else next_commands(decision)
            forced_retry_raw = ""
            forced_retry_json: Dict[str, Any] | None = None
            forced_retry_parse_error = ""
            if forced_reason and not next_cmds:
                forced_prompt = build_retrieval_decision_prompt(
                    sample,
                    fragments,
                    search_history,
                    last_results=fragment["grep_results"],
                    stage=f"after_step_{step_idx + 1}_forced_search",
                    force_search_reason=(
                        "The previous decision claimed sufficient evidence, but there is no "
                        "active matched retrieval fragment. Output SUFFICIENT: false and COMMAND lines."
                    ),
                    guidance_source=guidance_source,
                    full_text=full_text,
                )
                write_text(out_dir / f"step_{step_idx + 1:02d}_forced_decision_input.txt", forced_prompt)
                write_json(
                    out_dir / f"step_{step_idx + 1:02d}_forced_decision_input.json",
                    {
                        "prompt": forced_prompt,
                        "guidance_source": guidance_source,
                        "image_paths": guidance_images,
                        "last_results": fragment["grep_results"],
                        "search_history": search_history,
                        "fragments": fragments,
                    },
                )
                forced_retry_raw = backend.generate(forced_prompt, image_paths=guidance_images).text
                write_text(out_dir / f"step_{step_idx + 1:02d}_forced_decision_output.txt", forced_retry_raw)
                forced_retry_json, forced_retry_parse_error = extract_retrieval_decision_with_error(
                    forced_retry_raw
                )
                if forced_retry_json:
                    decision = forced_retry_json
                    apply_deprecations(fragments, decision, step_idx + 1)
                    raw_sufficient = bool(decision.get("sufficient"))
                    sufficient = raw_sufficient and has_valid_retrieval(fragments)
                    if raw_sufficient and not sufficient:
                        decision["sufficient"] = False
                        decision["forced_insufficient_reason"] = forced_reason
                    next_cmds = [] if sufficient else next_commands(decision)
                write_json(
                    out_dir / f"step_{step_idx + 1:02d}_forced_decision_parsed.json",
                    {"parsed": forced_retry_json, "parse_error": forced_retry_parse_error},
                )
            write_json(
                out_dir / f"step_{step_idx + 1:02d}_decision_parsed.json",
                {
                    "parsed": decision,
                    "parse_error": parse_error,
                    "raw_sufficient": raw_sufficient,
                    "final_sufficient": sufficient,
                    "forced_insufficient_reason": forced_reason,
                    "next_commands": next_cmds,
                    "forced_retry_raw": forced_retry_raw,
                    "forced_retry_json": forced_retry_json,
                    "forced_retry_parse_error": forced_retry_parse_error,
                },
            )
            steps.append(
                {
                    "step": step_idx + 1,
                    "commands": commands,
                    "grep": fragment,
                    "decision_raw": raw,
                    "decision_json": decision,
                    "decision_parse_error": parse_error,
                    "raw_sufficient": raw_sufficient,
                    "final_sufficient": sufficient,
                    "forced_insufficient_reason": forced_reason,
                    "forced_retry_raw": forced_retry_raw,
                    "forced_retry_json": forced_retry_json,
                    "forced_retry_parse_error": forced_retry_parse_error,
                    "next_commands": next_cmds,
                    "retained_fragment_ids": [item["fragment_id"] for item in active_fragments(fragments)],
                }
            )
            if sufficient:
                break
            commands = next_cmds
            if not commands:
                skipped_reason = "missing_grep_command"
                break

    retained = active_fragments(fragments)
    parsed = {
        "textual_evidence": evidence_from_fragments(retained),
        "initial_raw": initial_raw,
        "initial_parsed": initial_parsed,
        "initial_parse_error": initial_parse_error,
        "steps": steps,
        "retained_fragments": retained,
        "all_fragments": fragments,
        "search_history": search_history,
        "skipped_reason": skipped_reason,
        "num_steps": len(steps),
        "num_retained_fragments": len(retained),
        "num_searches": len(search_history),
        "had_grep_error": any(bool(item.get("stderr") or item.get("error")) for item in search_history),
        "guidance_source": guidance_source,
    }
    write_json(out_dir / "parsed.json", parsed)
    return parsed


def load_reused_grep_evidence(
    source_run: str | Path,
    dataset_name: str,
    idx: int,
    trace_dir: Path,
) -> Dict[str, Any]:
    source_path = (
        Path(source_run)
        / "items"
        / dataset_name
        / f"item_{item_id(idx)}"
        / "evidence"
        / "grep"
        / "parsed.json"
    )
    if not source_path.is_file():
        raise FileNotFoundError(f"Reused grep evidence does not exist: {source_path}")
    parsed = json.loads(source_path.read_text(encoding="utf-8"))
    out_dir = trace_dir / "evidence" / "grep_reused"
    write_json(
        out_dir / "source.json",
        {
            "source_run": str(Path(source_run)),
            "source_parsed_path": str(source_path),
            "dataset": dataset_name,
            "idx": idx,
            "item_id": item_id(idx),
        },
    )
    write_json(out_dir / "parsed.json", parsed)
    return parsed


def load_reused_rag_evidence(
    source_run: str | Path,
    dataset_name: str,
    idx: int,
    trace_dir: Path,
) -> Dict[str, Any]:
    matched: Dict[str, Any] | None = None
    matched_source: Path | None = None
    matched_predictions_path: Path | None = None
    source_paths = [
        Path(item)
        for item in str(source_run).replace(",", " ").split()
        if item.strip()
    ]
    if not source_paths:
        raise ValueError("--reuse-rag-run did not contain any usable paths")

    searched_predictions_paths: List[str] = []
    for source in source_paths:
        predictions_path = source if source.is_file() else source / "predictions.jsonl"
        searched_predictions_paths.append(str(predictions_path))
        if not predictions_path.is_file():
            continue
        with predictions_path.open("r", encoding="utf-8") as handle:
            for line in handle:
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if (
                    row.get("dataset") == dataset_name
                    and row.get("idx") == idx
                    and row.get("evidence_method") == "rag"
                ):
                    matched = row
                    matched_source = source
                    matched_predictions_path = predictions_path
                    break
        if matched is not None:
            break

    if matched is None:
        raise KeyError(
            "No reusable RAG evidence found for "
            f"dataset={dataset_name!r}, idx={idx}. Searched: {searched_predictions_paths}"
        )
    assert matched_source is not None
    assert matched_predictions_path is not None

    parsed = dict(matched.get("evidence_info") or {})
    if not parsed.get("textual_evidence"):
        parsed["textual_evidence"] = str(matched.get("textual_evidence", ""))
    parsed["reused_from_run"] = str(matched_source)
    parsed["reused_from_predictions"] = str(matched_predictions_path)
    parsed["reused_from_dataset"] = dataset_name
    parsed["reused_from_idx"] = idx
    parsed["reused_from_item_id"] = matched.get("item_id", item_id(idx))

    out_dir = trace_dir / "evidence" / "rag_reused"
    write_json(
        out_dir / "source.json",
        {
            "source_run": str(matched_source),
            "source_predictions_path": str(matched_predictions_path),
            "searched_predictions_paths": searched_predictions_paths,
            "dataset": dataset_name,
            "idx": idx,
            "item_id": item_id(idx),
            "source_item_id": matched.get("item_id", item_id(idx)),
        },
    )
    write_json(out_dir / "parsed.json", parsed)
    write_text(out_dir / "retrieved_evidence.txt", str(parsed.get("textual_evidence", "")))
    return parsed


def answer_setting(
    sample: Dict[str, Any],
    setting: Setting,
    backend: OpenAICompatibleBackend,
    full_text: str,
    image_paths: List[str],
    textual_evidence: str,
    trace_dir: Path,
    evidence_image_paths: List[str] | None = None,
) -> Dict[str, Any]:
    evidence_images = list(evidence_image_paths or [])
    answer_images: List[str] = []
    if "image_evidence" in setting.answer_inputs:
        answer_images.extend(evidence_images)
    if "full_image" in setting.answer_inputs or "highlighted_image" in setting.answer_inputs:
        answer_images.extend(image_paths)
    if "image_evidence" in setting.answer_inputs:
        answer_prompt = "final_answer_image_evidence.md"
    elif setting.evidence_method == "grep_highlight":
        answer_prompt = "final_answer_highlight.md"
    else:
        answer_prompt = "final_answer.md"
    prompt = build_unified_answer_prompt(
        sample,
        setting.answer_inputs,
        textual_evidence=textual_evidence,
        full_text=full_text,
        prompt_name=answer_prompt,
    )
    out_dir = trace_dir / "answers" / setting.name
    write_text(out_dir / "input.txt", prompt)
    write_json(
        out_dir / "input.json",
        {
            "phase": "answer_question",
            "setting": setting.name,
            "display_name": setting.display_name,
            "evidence_method": setting.evidence_method,
            "answer_inputs": list(setting.answer_inputs),
            "image_paths": answer_images,
            "evidence_image_paths": evidence_images,
            "full_image_paths": image_paths if "full_image" in setting.answer_inputs else [],
            "answer_prompt": answer_prompt,
            "prompt": prompt,
        },
    )
    result = backend.generate(prompt, image_paths=answer_images)
    raw = result.text
    usage = result.raw.get("usage", {}) if isinstance(result.raw, dict) else {}
    final_input_tokens = usage.get("prompt_tokens")
    pred = extract_choice(raw)
    gold = gold_answer(sample)
    parsed = {
        "setting": setting.name,
        "display_name": setting.display_name,
        "pred": pred,
        "gold": gold,
        "correct": bool(gold and pred == gold),
        "answer_raw": raw,
        "usage": usage,
        "final_input_tokens": final_input_tokens,
        "image_paths": answer_images,
        "evidence_image_paths": evidence_images,
    }
    write_text(out_dir / "output.txt", raw)
    write_json(out_dir / "output_raw.json", result.raw)
    write_json(out_dir / "parsed.json", parsed)
    return parsed


def summarize(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    by_setting: Dict[str, Dict[str, Any]] = {}
    by_dataset_setting: Dict[str, Dict[str, Any]] = {}

    def update_stats(stats: Dict[str, Any], row: Dict[str, Any]) -> None:
        stats["num_samples"] += 1
        if row.get("gold"):
            stats["num_with_gold"] += 1
            stats["num_correct"] += int(bool(row.get("correct")))
        if not row.get("pred"):
            stats["num_unparsed"] += 1
        tokens = row.get("final_input_tokens")
        if isinstance(tokens, (int, float)):
            stats["final_input_tokens_count"] += 1
            stats["final_input_tokens_sum"] += int(tokens)

    def finalize_stats(stats: Dict[str, Any]) -> None:
        total = stats["num_samples"]
        valid = stats["num_with_gold"]
        token_count = stats["final_input_tokens_count"]
        stats["accuracy"] = stats["num_correct"] / valid if valid else 0.0
        stats["parse_rate"] = (total - stats["num_unparsed"]) / total if total else 0.0
        stats["final_input_tokens_mean"] = (
            stats["final_input_tokens_sum"] / token_count if token_count else None
        )

    def empty_stats(row: Dict[str, Any]) -> Dict[str, Any]:
        return {
            "display_name": row.get("display_name"),
            "num_samples": 0,
            "num_with_gold": 0,
            "num_correct": 0,
            "num_unparsed": 0,
            "final_input_tokens_count": 0,
            "final_input_tokens_sum": 0,
        }

    for row in rows:
        stats = by_setting.setdefault(row["setting"], empty_stats(row))
        update_stats(stats, row)
        dataset = str(row.get("dataset", ""))
        dataset_key = f"{dataset}::{row['setting']}"
        dataset_stats = by_dataset_setting.setdefault(
            dataset_key,
            {
                **empty_stats(row),
                "dataset": dataset,
                "setting": row["setting"],
            },
        )
        update_stats(dataset_stats, row)
    for stats in by_setting.values():
        finalize_stats(stats)
    for stats in by_dataset_setting.values():
        finalize_stats(stats)
    return {"by_setting": by_setting, "by_dataset_setting": by_dataset_setting}


def done_keys(path: Path) -> Set[tuple[str, int, str]]:
    keys: Set[tuple[str, int, str]] = set()
    if not path.is_file():
        return keys
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(row.get("idx"), int) and row.get("dataset") and row.get("setting"):
                keys.add((row["dataset"], row["idx"], row["setting"]))
    return keys


def main() -> None:
    args = parse_args()
    random.seed(args.seed)
    dataset_names = parse_dataset_names(args.datasets)
    setting_names = parse_setting_names(args.settings)
    if (
        any(SETTINGS[name].evidence_method == "rag" for name in setting_names)
        and not args.rag_embedding_model.strip()
        and not args.reuse_rag_run.strip()
    ):
        raise ValueError(
            "--rag-embedding-model is required when a RAG setting is selected "
            "unless --reuse-rag-run is provided."
        )

    run_name = args.run_name or datetime.now().strftime("qwen35_settings_%Y%m%d_%H%M%S")
    run_dir = Path(args.output_root) / run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    predictions_path = run_dir / "predictions.jsonl"
    write_json(run_dir / "run_meta.json", {**vars(args), "run_dir": str(run_dir)})
    write_json(
        run_dir / "settings_resolved.json",
        {
            name: {
                "display_name": SETTINGS[name].display_name,
                "evidence_method": SETTINGS[name].evidence_method,
                "answer_inputs": list(SETTINGS[name].answer_inputs),
                "grep_guidance_source": (
                    "image"
                    if SETTINGS[name].evidence_method in {"grep", "grep_highlight"}
                    else "query"
                    if SETTINGS[name].evidence_method == "grep_query"
                    else "text"
                    if SETTINGS[name].evidence_method == "grep_text"
                    else ""
                ),
            }
            for name in setting_names
        },
    )
    write_json(run_dir / "prompt_registry.json", prompt_registry())
    backend = OpenAICompatibleBackend(
        api_base=args.api_base,
        model=args.model,
        api_key=args.api_key,
        temperature=args.temperature,
        max_tokens=args.max_tokens,
        max_retries=args.max_api_retries,
        retry_sleep=args.api_retry_sleep,
        enable_thinking=args.enable_thinking,
        seed=args.seed,
    )
    rag_retriever: RagRetriever | OpenAIEmbeddingRetriever | None = None
    if (
        any(SETTINGS[name].evidence_method == "rag" for name in setting_names)
        and not args.reuse_rag_run.strip()
    ):
        if args.rag_backend == "openai":
            rag_retriever = OpenAIEmbeddingRetriever(
                args.rag_embedding_model,
                args.rag_tokenizer_model or args.rag_embedding_model,
                api_base=args.rag_api_base,
                api_key=args.rag_api_key,
                batch_size=args.rag_batch_size,
                max_retries=args.max_api_retries,
                retry_sleep=args.api_retry_sleep,
            )
        else:
            rag_retriever = RagRetriever(
                args.rag_embedding_model,
                device=args.rag_device,
                batch_size=args.rag_batch_size,
            )
    completed = done_keys(predictions_path) if args.resume else set()
    all_rows: List[Dict[str, Any]] = []
    if predictions_path.is_file():
        with predictions_path.open("r", encoding="utf-8") as f:
            for line in f:
                try:
                    all_rows.append(json.loads(line))
                except json.JSONDecodeError:
                    pass

    for dataset_name in dataset_names:
        dataset_config, data = load_dataset(dataset_name)
        image_root = args.image_root_override or dataset_config.image_root
        max_images = args.max_images or dataset_config.max_images
        end = len(data) if args.limit <= 0 else min(len(data), args.start + args.limit)
        for idx in range(args.start, end):
            sample = data[idx]
            sample_trace = run_dir / "items" / dataset_name / f"item_{item_id(idx)}"
            full_text, context_path = context_text(sample, image_root, idx)
            images = list_images(
                image_root,
                idx,
                max_images,
                selection=args.image_selection,
            )
            write_json(
                sample_trace / "sample_meta.json",
                {
                    "dataset": dataset_name,
                    "idx": idx,
                    "item_id": item_id(idx),
                    "question": sample.get("question", ""),
                    "options": sample_options(sample),
                    "gold": gold_answer(sample),
                    "context_path": context_path,
                    "image_paths": images,
                },
            )

            direct_cache: Dict[str, Any] | None = None
            grep_cache: Dict[str, Any] | None = None
            grep_query_cache: Dict[str, Any] | None = None
            grep_text_cache: Dict[str, Any] | None = None
            rag_cache: Dict[str, Any] | None = None
            need_direct = any(SETTINGS[name].evidence_method == "direct" for name in setting_names)
            need_grep = any(
                SETTINGS[name].evidence_method in {"grep", "grep_highlight"}
                for name in setting_names
            )
            need_grep_query = any(
                SETTINGS[name].evidence_method == "grep_query" for name in setting_names
            )
            need_grep_text = any(SETTINGS[name].evidence_method == "grep_text" for name in setting_names)
            need_rag = any(SETTINGS[name].evidence_method == "rag" for name in setting_names)
            if need_direct:
                direct_cache = run_direct_evidence(
                    sample,
                    backend,
                    args.direct_evidence_source,
                    full_text,
                    images,
                    sample_trace,
                )
            if need_grep:
                if args.reuse_image_grep_run:
                    try:
                        grep_cache = load_reused_grep_evidence(
                            args.reuse_image_grep_run,
                            dataset_name,
                            idx,
                            sample_trace,
                        )
                    except FileNotFoundError:
                        if not args.reuse_image_grep_fallback:
                            raise
                        grep_cache = run_grep_evidence(
                            idx,
                            sample,
                            backend,
                            image_root,
                            full_text,
                            images,
                            args.max_steps,
                            sample_trace,
                            guidance_source="image",
                        )
                else:
                    grep_cache = run_grep_evidence(
                        idx,
                        sample,
                        backend,
                        image_root,
                        full_text,
                        images,
                        args.max_steps,
                        sample_trace,
                        guidance_source="image",
                    )
            if need_grep_query:
                grep_query_cache = run_grep_evidence(
                    idx,
                    sample,
                    backend,
                    image_root,
                    full_text,
                    images,
                    args.max_steps,
                    sample_trace,
                    guidance_source="query",
                )
            if need_grep_text:
                grep_text_cache = run_grep_evidence(
                    idx,
                    sample,
                    backend,
                    image_root,
                    full_text,
                    images,
                    args.max_steps,
                    sample_trace,
                    guidance_source="text",
                )
            if need_rag:
                if args.reuse_rag_run:
                    rag_cache = load_reused_rag_evidence(
                        args.reuse_rag_run,
                        dataset_name,
                        idx,
                        sample_trace,
                    )
                else:
                    if rag_retriever is None:
                        raise RuntimeError("RAG retriever was not initialized")
                    rag_cache = run_rag_evidence(
                        sample,
                        rag_retriever,
                        full_text,
                        args.rag_top_k,
                        args.rag_chunk_tokens,
                        args.rag_chunk_overlap,
                        sample_trace,
                    )

            new_rows = []
            for setting_name in setting_names:
                key = (dataset_name, idx, setting_name)
                if key in completed:
                    print(f"[skip] {dataset_name} idx={idx} setting={setting_name}")
                    continue
                setting = SETTINGS[setting_name]
                textual_evidence = ""
                evidence_info: Dict[str, Any] = {}
                if setting.evidence_method == "direct":
                    evidence_info = direct_cache or {}
                    textual_evidence = str(evidence_info.get("textual_evidence", ""))
                elif setting.evidence_method == "grep":
                    evidence_info = grep_cache or {}
                    textual_evidence = str(evidence_info.get("textual_evidence", ""))
                elif setting.evidence_method == "grep_highlight":
                    evidence_info = grep_cache or {}
                    textual_evidence = str(evidence_info.get("textual_evidence", ""))
                elif setting.evidence_method == "grep_query":
                    evidence_info = grep_query_cache or {}
                    textual_evidence = str(evidence_info.get("textual_evidence", ""))
                elif setting.evidence_method == "grep_text":
                    evidence_info = grep_text_cache or {}
                    textual_evidence = str(evidence_info.get("textual_evidence", ""))
                elif setting.evidence_method == "rag":
                    evidence_info = rag_cache or {}
                    textual_evidence = str(evidence_info.get("textual_evidence", ""))
                try:
                    answer_images = images
                    highlight_info: Dict[str, Any] = {}
                    evidence_image_info: Dict[str, Any] = {}
                    evidence_image_paths: List[str] = []
                    if setting.evidence_method == "grep_highlight":
                        if images:
                            highlight_info = render_incremental_highlights(
                                full_text=full_text,
                                evidence_info=evidence_info,
                                image_root=image_root,
                                original_images=images,
                                output_dir=sample_trace / "evidence" / "grep_highlighted_pages",
                                font_size_override=args.grep_highlight_font_size,
                                language_override=args.grep_highlight_language,
                                theme_override=args.grep_highlight_theme,
                                highlight_context=True,
                            )
                            answer_images = list(highlight_info["final_image_paths"])
                        else:
                            highlight_info = {
                                "render_mode": "skipped_no_original_images",
                                "original_image_paths": [],
                                "final_image_paths": [],
                                "replacements": [],
                                "num_original_pages": 0,
                                "num_changed_pages": 0,
                            }
                            write_json(
                                sample_trace
                                / "evidence"
                                / "grep_highlighted_pages"
                                / "manifest.json",
                                highlight_info,
                            )
                    if "image_evidence" in setting.answer_inputs:
                        evidence_image_info = render_textual_evidence_images(
                            textual_evidence,
                            sample_trace / "evidence" / "rendered_textual_evidence",
                            width=args.evidence_image_width,
                            height=args.evidence_image_height,
                            font_size=args.evidence_image_font_size,
                            line_height=args.evidence_image_line_height,
                            margin=args.evidence_image_margin,
                            font_path=args.evidence_image_font_path,
                            lexer_name=args.evidence_image_lexer,
                            style_name=args.evidence_image_style,
                        )
                        evidence_image_paths = list(evidence_image_info["image_paths"])
                    answer = answer_setting(
                        sample,
                        setting,
                        backend,
                        full_text,
                        answer_images,
                        textual_evidence,
                        sample_trace,
                        evidence_image_paths=evidence_image_paths,
                    )
                    row = {
                        "dataset": dataset_name,
                        "idx": idx,
                        "item_id": item_id(idx),
                        "setting": setting.name,
                        "display_name": setting.display_name,
                        "evidence_method": setting.evidence_method,
                        "direct_evidence_source": args.direct_evidence_source
                        if setting.evidence_method == "direct"
                        else "",
                        "grep_guidance_source": (
                            "image"
                            if setting.evidence_method in {"grep", "grep_highlight"}
                            else "query"
                            if setting.evidence_method == "grep_query"
                            else "text"
                            if setting.evidence_method == "grep_text"
                            else ""
                        ),
                        "answer_inputs": list(setting.answer_inputs),
                        "answer_prompt": (
                            "final_answer_image_evidence.md"
                            if "image_evidence" in setting.answer_inputs
                            else "final_answer_highlight.md"
                            if setting.evidence_method == "grep_highlight"
                            else "final_answer.md"
                        ),
                        "question": sample.get("question", ""),
                        "options": sample_options(sample),
                        "gold": answer["gold"],
                        "pred": answer["pred"],
                        "correct": answer["correct"],
                        "answer_raw": answer["answer_raw"],
                        "final_input_tokens": answer.get("final_input_tokens"),
                        "usage": answer.get("usage", {}),
                        "context_path": context_path,
                        "image_paths": answer.get("image_paths", answer_images),
                        "evidence_image_info": evidence_image_info,
                        "highlight_info": highlight_info,
                        "trace_dir": str(sample_trace),
                        "textual_evidence": textual_evidence,
                        "evidence_info": evidence_info,
                    }
                except Exception as exc:
                    row = {
                        "dataset": dataset_name,
                        "idx": idx,
                        "item_id": item_id(idx),
                        "setting": setting.name,
                        "display_name": setting.display_name,
                        "evidence_method": setting.evidence_method,
                        "answer_inputs": list(setting.answer_inputs),
                        "question": sample.get("question", ""),
                        "options": sample_options(sample),
                        "gold": gold_answer(sample),
                        "pred": None,
                        "correct": False,
                        "answer_raw": "",
                        "context_path": context_path,
                        "image_paths": images,
                        "trace_dir": str(sample_trace),
                        "textual_evidence": textual_evidence,
                        "evidence_info": evidence_info,
                        "sample_error": repr(exc),
                    }
                    write_json(sample_trace / "answers" / setting.name / "exception.json", row)
                new_rows.append(row)
                all_rows.append(row)
                print(
                    f"[{dataset_name} {idx + 1}/{end}] {setting.name} "
                    f"pred={row['pred']} gold={row['gold']} correct={row['correct']}"
                )
            new_rows.sort(key=lambda x: (x["dataset"], x["idx"], list(SETTINGS).index(x["setting"])))
            append_jsonl(predictions_path, new_rows)
            write_json(run_dir / "metrics_by_setting.json", summarize(all_rows))

    all_rows.sort(key=lambda x: (dataset_names.index(x["dataset"]), x["idx"], list(SETTINGS).index(x["setting"])))
    predictions_path.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in all_rows),
        encoding="utf-8",
    )
    write_json(run_dir / "metrics_by_setting.json", summarize(all_rows))
    print(f"wrote {predictions_path}")
    print(f"wrote {run_dir / 'metrics_by_setting.json'}")


if __name__ == "__main__":
    main()
