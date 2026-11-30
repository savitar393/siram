"""Klien HTTP untuk Ollama yang dipakai harness B0-B6.

Fitur yang sengaja dicatat untuk kebutuhan laporan (spec §3 "per-run token/latency"):
- ``prompt_eval_count`` / ``eval_count`` per panggilan;
- durasi total, prompt-eval, dan eval (detik);
- digest model yang benar-benar dipakai (bukan hanya tag);
- ``think=False`` agar model Qwen3 tidak membuang token untuk reasoning dan
  tidak mengotori output JSON;
- mode JSON (``format="json"``) untuk output terstruktur.

``MockOllamaClient`` disediakan agar unit test dapat berjalan tanpa GPU/server.
"""

from __future__ import annotations

import json
import statistics
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Optional, Sequence, Union

from siram.config import DEFAULT_GENERATION_MODEL, DEFAULT_OLLAMA_HOST


class GenerationError(RuntimeError):
    """Kegagalan komunikasi atau respons tidak valid dari server model."""


@dataclass
class ChatResult:
    """Hasil satu panggilan chat beserta metrik yang wajib dilaporkan."""

    content: str
    thinking: str = ""
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_s: float = 0.0
    load_s: float = 0.0
    prompt_eval_s: float = 0.0
    eval_s: float = 0.0
    model: str = ""
    digest: str = ""
    raw: Dict[str, Any] = field(default_factory=dict)

    @property
    def tokens_per_second(self) -> float:
        return (self.completion_tokens / self.eval_s) if self.eval_s > 0 else 0.0

    def as_dict(self) -> Dict[str, Any]:
        return {
            "content": self.content,
            "thinking": self.thinking,
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "total_s": round(self.total_s, 4),
            "load_s": round(self.load_s, 4),
            "prompt_eval_s": round(self.prompt_eval_s, 4),
            "eval_s": round(self.eval_s, 4),
            "tokens_per_second": round(self.tokens_per_second, 3),
            "model": self.model,
            "digest": self.digest,
        }


def _post_json(url: str, payload: Dict[str, Any], timeout_s: float) -> Dict[str, Any]:
    data = json.dumps(payload).encode("utf-8")
    request = urllib.request.Request(
        url,
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout_s) as response:
            body = response.read().decode("utf-8")
    except urllib.error.HTTPError as exc:  # pragma: no cover - bergantung server
        detail = exc.read().decode("utf-8", errors="replace")[:500]
        raise GenerationError(f"Ollama mengembalikan HTTP {exc.code}: {detail}") from exc
    except urllib.error.URLError as exc:  # pragma: no cover - bergantung server
        raise GenerationError(f"Tidak dapat menghubungi Ollama: {exc.reason}") from exc
    try:
        return json.loads(body)
    except json.JSONDecodeError as exc:  # pragma: no cover - bergantung server
        raise GenerationError(f"Respons Ollama bukan JSON: {body[:300]}") from exc


def _get_json(url: str, timeout_s: float) -> Dict[str, Any]:
    try:
        with urllib.request.urlopen(url, timeout=timeout_s) as response:
            return json.loads(response.read().decode("utf-8"))
    except urllib.error.URLError as exc:  # pragma: no cover - bergantung server
        raise GenerationError(f"Tidak dapat menghubungi Ollama: {exc.reason}") from exc


class OllamaClient:
    """Klien Ollama minimal (chat + daftar model) tanpa dependensi eksternal."""

    def __init__(
        self,
        host: str = DEFAULT_OLLAMA_HOST,
        model: str = DEFAULT_GENERATION_MODEL,
        timeout_s: float = 180.0,
        retries: int = 2,
    ) -> None:
        self.host = host.rstrip("/")
        self.model = model
        self.timeout_s = float(timeout_s)
        self.retries = max(0, int(retries))
        self._digest_cache: Optional[str] = None

    # ------------------------------------------------------------------ model
    def list_models(self) -> List[Dict[str, Any]]:
        payload = _get_json(f"{self.host}/api/tags", self.timeout_s)
        return list(payload.get("models", []))

    def model_digest(self, model: Optional[str] = None) -> str:
        """Digest model (ID) yang dipakai; dicache agar tidak query berulang."""
        if self._digest_cache and (model is None or model == self.model):
            return self._digest_cache
        target = model or self.model
        digest = ""
        for entry in self.list_models():
            name = entry.get("name") or entry.get("model") or ""
            if name == target or name.split(":")[0] == target.split(":")[0]:
                digest = str(entry.get("digest") or entry.get("id") or "")
                break
        if not digest:
            raise GenerationError(
                f"Model '{target}' tidak ditemukan di Ollama ({self.host}). "
                f"Jalankan: ollama pull {target}"
            )
        if target == self.model:
            self._digest_cache = digest
        return digest

    # ------------------------------------------------------------------- chat
    def chat(
        self,
        messages: Sequence[Dict[str, str]],
        options: Optional[Dict[str, Any]] = None,
        json_mode: bool = True,
        think: bool = False,
        keep_alive: str = "30m",
        model: Optional[str] = None,
    ) -> ChatResult:
        """Kirim satu percakapan ke Ollama dan kembalikan isi + metrik."""
        target_model = model or self.model
        payload: Dict[str, Any] = {
            "model": target_model,
            "messages": [dict(m) for m in messages],
            "stream": False,
            "think": bool(think),
            "keep_alive": keep_alive,
            "options": dict(options or {}),
        }
        if json_mode:
            payload["format"] = "json"

        last_error: Optional[Exception] = None
        for attempt in range(self.retries + 1):
            started = time.perf_counter()
            try:
                response = _post_json(f"{self.host}/api/chat", payload, self.timeout_s)
            except GenerationError as exc:
                last_error = exc
                if attempt < self.retries:
                    time.sleep(min(2.0 * (attempt + 1), 5.0))
                    continue
                raise
            elapsed = time.perf_counter() - started

            message = response.get("message") or {}
            content = str(message.get("content") or "")
            thinking = str(message.get("thinking") or "")
            if not content:
                last_error = GenerationError("Respons Ollama tidak memuat 'message.content'.")
                if attempt < self.retries:
                    time.sleep(min(2.0 * (attempt + 1), 5.0))
                    continue
                raise last_error
            return ChatResult(
                content=content,
                thinking=thinking,
                prompt_tokens=int(response.get("prompt_eval_count") or 0),
                completion_tokens=int(response.get("eval_count") or 0),
                total_s=float(response.get("total_duration") or 0) / 1e9 or elapsed,
                load_s=float(response.get("load_duration") or 0) / 1e9,
                prompt_eval_s=float(response.get("prompt_eval_duration") or 0) / 1e9,
                eval_s=float(response.get("eval_duration") or 0) / 1e9,
                model=str(response.get("model") or target_model),
                digest=str(response.get("digest") or ""),
                raw=response,
            )
        raise last_error or GenerationError("Panggilan Ollama gagal tanpa detail.")

    def close(self) -> None:
        """Tidak ada koneksi persisten; disediakan agar seragam dengan klien lain."""


class MockOllamaClient:
    """Klien palsu untuk unit test: mengembalikan respons berurutan.

    ``responses`` boleh berupa string (isi mentah) atau callable(messages) -> str.
    Semua panggilan direkam di ``self.calls`` untuk diperiksa di test.
    """

    def __init__(
        self,
        responses: Iterable[Union[str, Any]],
        model: str = DEFAULT_GENERATION_MODEL,
        digest: str = "mock-digest",
    ) -> None:
        self._responses = list(responses)
        self.model = model
        self._digest = digest
        self.calls: List[Dict[str, Any]] = []

    def list_models(self) -> List[Dict[str, Any]]:
        return [{"name": self.model, "digest": self._digest}]

    def model_digest(self, model: Optional[str] = None) -> str:
        return self._digest

    def chat(self, messages: Sequence[Dict[str, str]], options: Optional[Dict[str, Any]] = None,
             json_mode: bool = True, think: bool = False, keep_alive: str = "30m",
             model: Optional[str] = None) -> ChatResult:
        self.calls.append(
            {
                "messages": [dict(m) for m in messages],
                "options": dict(options or {}),
                "json_mode": json_mode,
                "think": think,
                "keep_alive": keep_alive,
                "model": model or self.model,
            }
        )
        if not self._responses:
            raise GenerationError("MockOllamaClient kehabisan respons.")
        nxt = self._responses.pop(0)
        content = nxt(messages) if callable(nxt) else str(nxt)
        return ChatResult(
            content=content,
            prompt_tokens=len(json.dumps([dict(m) for m in messages])),
            completion_tokens=len(content.split()),
            total_s=0.01,
            eval_s=0.01,
            model=self.model,
            digest=self._digest,
            raw={"mock": True},
        )

    def close(self) -> None:
        return None


def summarize_latency(values: Sequence[float]) -> Dict[str, float]:
    """Statistik ringkas latency (detik) untuk manifest."""
    cleaned = [float(v) for v in values if v is not None]
    if not cleaned:
        return {"count": 0.0, "mean": 0.0, "p50": 0.0, "p95": 0.0, "max": 0.0}
    ordered = sorted(cleaned)

    def percentile(p: float) -> float:
        if len(ordered) == 1:
            return ordered[0]
        idx = max(0, min(len(ordered) - 1, int(round(p * (len(ordered) - 1)))))
        return ordered[idx]

    return {
        "count": float(len(cleaned)),
        "mean": round(statistics.mean(cleaned), 4),
        "p50": round(percentile(0.50), 4),
        "p95": round(percentile(0.95), 4),
        "max": round(max(cleaned), 4),
    }
