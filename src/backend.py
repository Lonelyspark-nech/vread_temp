from __future__ import annotations

import base64
import json
import time
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional
from urllib.error import HTTPError, URLError


@dataclass
class GenerateResult:
    text: str
    raw: Any


class OpenAICompatibleBackend:
    def __init__(
        self,
        api_base: str,
        model: str,
        api_key: str = "EMPTY",
        temperature: float = 0.0,
        max_tokens: int = 4096,
        max_retries: int = 3,
        retry_sleep: float = 10.0,
        enable_thinking: bool = False,
        seed: int = 42,
    ) -> None:
        self.api_base = api_base.rstrip("/")
        self.model = model
        self.api_key = api_key
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.max_retries = max_retries
        self.retry_sleep = retry_sleep
        self.enable_thinking = enable_thinking
        self.seed = seed
        self._image_cache: Dict[str, str] = {}

    def _image_url(self, path: str) -> str:
        resolved = str(Path(path).resolve())
        if resolved in self._image_cache:
            return self._image_cache[resolved]
        data = Path(path).read_bytes()
        suffix = Path(path).suffix.lower().lstrip(".") or "png"
        mime = "jpeg" if suffix == "jpg" else suffix
        encoded = base64.b64encode(data).decode("ascii")
        url = f"data:image/{mime};base64,{encoded}"
        self._image_cache[resolved] = url
        return url

    def generate(self, prompt: str, image_paths: Optional[List[str]] = None) -> GenerateResult:
        content: List[Dict[str, Any]] = []
        images = image_paths or []
        for path in images:
            content.append({"type": "image_url", "image_url": {"url": self._image_url(path)}})
        content.append({"type": "text", "text": prompt})
        payload: Dict[str, Any] = {
            "model": self.model,
            "messages": [{"role": "user", "content": content}],
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
            "seed": self.seed,
            "chat_template_kwargs": {"enable_thinking": bool(self.enable_thinking)},
        }
        req = urllib.request.Request(
            f"{self.api_base}/chat/completions",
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
                text = raw["choices"][0]["message"]["content"]
                return GenerateResult(text=text, raw=raw)
            except HTTPError as exc:
                body = exc.read().decode("utf-8", errors="replace")
                last_error = f"HTTP {exc.code}: {body[:2000]}"
            except URLError as exc:
                last_error = f"URL error: {exc}"
            if attempt >= self.max_retries:
                raise RuntimeError(last_error)
            time.sleep(self.retry_sleep)
        raise RuntimeError(last_error or "unknown API error")
