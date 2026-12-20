"""Klien HTTP untuk server model yang dipakai harness B0-B6.

Dua backend dengan antarmuka yang sama (``chat``, ``model_digest``, ``server_info``):

* :class:`OllamaClient` - API asli Ollama ``/api/chat`` dan server PEFT lokal
  (``scripts/b5/serve.py``) yang meniru API itu. Dipakai untuk eksperimen/serving lokal.
* :class:`OpenAICompatClient` - API ``/v1/chat/completions`` (vLLM di Colab, atau server
  kompatibel-OpenAI lain). Dipakai untuk eksperimen batch di Colab.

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

import hashlib
import json
import os
import re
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
    # "stop" = berhenti wajar, "length" = keluaran terpotong batas token (JSON bisa tidak lengkap).
    finish_reason: str = ""
    # True bila server memotong prompt karena melebihi konteks (kehilangan sebagian prompt).
    prompt_truncated: bool = False
    # True bila klien meminta keluaran JSON tetapi server menyatakan TIDAK menegakkannya (server PEFT lokal).
    json_unenforced: bool = False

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
            "finish_reason": self.finish_reason,
            "prompt_truncated": self.prompt_truncated,
            "json_unenforced": self.json_unenforced,
        }


def _post_json(
    url: str,
    payload: Dict[str, Any],
    timeout_s: float,
    headers: Optional[Dict[str, str]] = None,
    service: str = "Ollama",
) -> Dict[str, Any]:
    data = json.dumps(payload).encode("utf-8")
    request = urllib.request.Request(
        url,
        data=data,
        headers={"Content-Type": "application/json", **(headers or {})},
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout_s) as response:
            body = response.read().decode("utf-8")
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")[:500]
        raise GenerationError(f"{service} mengembalikan HTTP {exc.code}: {detail}") from exc
    except urllib.error.URLError as exc:
        raise GenerationError(f"Tidak dapat menghubungi {service}: {exc.reason}") from exc
    try:
        return json.loads(body)
    except json.JSONDecodeError as exc:
        raise GenerationError(f"Respons {service} bukan JSON: {body[:300]}") from exc


def _get_json(
    url: str,
    timeout_s: float,
    headers: Optional[Dict[str, str]] = None,
    service: str = "Ollama",
) -> Dict[str, Any]:
    request = urllib.request.Request(url, headers=headers or {}, method="GET")
    try:
        with urllib.request.urlopen(request, timeout=timeout_s) as response:
            return json.loads(response.read().decode("utf-8"))
    except urllib.error.URLError as exc:
        raise GenerationError(f"Tidak dapat menghubungi {service}: {exc.reason}") from exc
    except json.JSONDecodeError as exc:
        raise GenerationError(f"Respons {service} bukan JSON.") from exc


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
                finish_reason=str(response.get("done_reason") or ""),
                prompt_truncated=bool(response.get("prompt_truncated")),
                json_unenforced=bool(json_mode and response.get("format_enforced") is False),
            )
        raise last_error or GenerationError("Panggilan Ollama gagal tanpa detail.")

    def server_info(self) -> Dict[str, Any]:
        """Identitas server untuk manifest (tidak melempar bila server tidak menyediakan versi)."""
        info: Dict[str, Any] = {"backend": "ollama", "host": self.host}
        try:
            info["version"] = str(_get_json(f"{self.host}/api/version", min(self.timeout_s, 5.0)).get("version", ""))
        except GenerationError:
            info["version"] = ""  # server PEFT kustom tidak punya /api/version
        return info

    def close(self) -> None:
        """Tidak ada koneksi persisten; disediakan agar seragam dengan klien lain."""


_THINK_RE = re.compile(r"<think>(.*?)</think>", re.DOTALL | re.IGNORECASE)


def split_thinking(content: str) -> "tuple[str, str]":
    """Pisahkan blok ``<think>...</think>`` (Qwen3) dari jawaban; kembalikan (jawaban, pemikiran)."""
    thoughts = [m.strip() for m in _THINK_RE.findall(content or "")]
    return _THINK_RE.sub("", content or "").strip(), "\n".join(t for t in thoughts if t)


class OpenAICompatClient:
    """Klien ``/v1/chat/completions`` (vLLM atau server kompatibel-OpenAI) tanpa dependensi eksternal.

    Pemetaan opsi (nama Ollama -> OpenAI/vLLM): ``num_predict -> max_tokens``, ``seed``,
    ``temperature``, ``top_p``; ekstensi vLLM ``top_k`` dan ``repetition_penalty`` (bila
    ``send_extensions``); ``think`` -> ``chat_template_kwargs.enable_thinking`` (Qwen3).
    ``num_ctx`` dan ``keep_alive`` tidak dikirim: konteks ditetapkan saat server dijalankan
    (``--max-model-len``) dan dipakai klien hanya sebagai pengaman (lihat ``server_context_limit``).

    Waktu: server tidak melaporkan rincian durasi, jadi ``total_s`` dan ``eval_s`` adalah waktu
    dinding satu panggilan (``eval_s`` termasuk pembacaan prompt) dan ``tokens_per_second`` bersifat
    batas bawah. Dicatat pada ``raw["_timing"]``.
    """

    backend = "openai"

    def __init__(
        self,
        base_url: str = "http://localhost:8000/v1",
        model: str = DEFAULT_GENERATION_MODEL,
        timeout_s: float = 180.0,
        retries: int = 2,
        api_key: str = "",
        json_schema: Optional[Dict[str, Any]] = None,
        send_extensions: bool = True,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.timeout_s = float(timeout_s)
        self.retries = max(0, int(retries))
        self.json_schema = json_schema
        self.send_extensions = bool(send_extensions)
        self._api_key = api_key or os.environ.get("SIRAM_API_KEY", "")
        self._digest_cache: Dict[str, str] = {}

    @property
    def root_url(self) -> str:
        return self.base_url[:-3] if self.base_url.endswith("/v1") else self.base_url

    def _headers(self) -> Dict[str, str]:
        return {"Authorization": f"Bearer {self._api_key}"} if self._api_key else {}

    # ------------------------------------------------------------------ model
    def list_models(self) -> List[Dict[str, Any]]:
        payload = _get_json(f"{self.base_url}/models", self.timeout_s, self._headers(), "server OpenAI-compatible")
        return list(payload.get("data", []))

    def _find_model(self, target: str) -> Dict[str, Any]:
        models = self.list_models()
        for entry in models:
            if entry.get("id") == target:
                return entry
        available = ", ".join(str(e.get("id")) for e in models) or "(kosong)"
        raise GenerationError(f"Model '{target}' tidak dilayani di {self.base_url}. Tersedia: {available}")

    def model_digest(self, model: Optional[str] = None) -> str:
        """Pengenal model: hash dari id, root (path/repo), dan batas konteks yang dilaporkan server.

        vLLM tidak punya digest seperti Ollama; hash ini cukup untuk membedakan model dasar, tiap
        adapter LoRA (id berbeda), dan konfigurasi konteks yang berbeda.
        """
        target = model or self.model
        if target not in self._digest_cache:
            entry = self._find_model(target)
            blob = json.dumps(
                {"id": entry.get("id"), "root": entry.get("root"), "parent": entry.get("parent"),
                 "max_model_len": entry.get("max_model_len")},
                sort_keys=True,
            )
            self._digest_cache[target] = hashlib.sha256(blob.encode("utf-8")).hexdigest()[:32]
        return self._digest_cache[target]

    def server_context_limit(self, model: Optional[str] = None) -> Optional[int]:
        """``max_model_len`` yang dilaporkan server (None bila tidak tersedia)."""
        value = self._find_model(model or self.model).get("max_model_len")
        return int(value) if value else None

    def server_info(self) -> Dict[str, Any]:
        info: Dict[str, Any] = {"backend": "openai-compatible", "base_url": self.base_url}
        try:
            info["version"] = str(_get_json(f"{self.root_url}/version", min(self.timeout_s, 5.0),
                                            self._headers(), "server OpenAI-compatible").get("version", ""))
        except GenerationError:
            info["version"] = ""
        try:
            info["max_model_len"] = self.server_context_limit()
        except GenerationError:
            info["max_model_len"] = None
        info["guided_json_schema"] = bool(self.json_schema)
        return info

    # ------------------------------------------------------------------- chat
    def build_payload(
        self,
        messages: Sequence[Dict[str, str]],
        options: Optional[Dict[str, Any]],
        json_mode: bool,
        think: bool,
        model: str,
    ) -> Dict[str, Any]:
        opts = dict(options or {})
        payload: Dict[str, Any] = {
            "model": model,
            "messages": [dict(m) for m in messages],
            "stream": False,
        }
        if "temperature" in opts:
            payload["temperature"] = float(opts["temperature"])
        if "top_p" in opts:
            payload["top_p"] = float(opts["top_p"])
        if opts.get("num_predict"):
            payload["max_tokens"] = int(opts["num_predict"])
        if opts.get("seed") is not None:
            payload["seed"] = int(opts["seed"])
        if self.send_extensions:
            if opts.get("top_k"):
                payload["top_k"] = int(opts["top_k"])
            if opts.get("repeat_penalty") not in (None, 1, 1.0):
                payload["repetition_penalty"] = float(opts["repeat_penalty"])
            payload["chat_template_kwargs"] = {"enable_thinking": bool(think)}
        if json_mode:
            if self.json_schema:
                payload["response_format"] = {
                    "type": "json_schema",
                    "json_schema": {"name": "siram_output", "schema": self.json_schema, "strict": True},
                }
            else:
                payload["response_format"] = {"type": "json_object"}
        return payload

    def chat(
        self,
        messages: Sequence[Dict[str, str]],
        options: Optional[Dict[str, Any]] = None,
        json_mode: bool = True,
        think: bool = False,
        keep_alive: str = "30m",
        model: Optional[str] = None,
    ) -> ChatResult:
        target_model = model or self.model
        payload = self.build_payload(messages, options, json_mode, think, target_model)
        last_error: Optional[Exception] = None
        for attempt in range(self.retries + 1):
            started = time.perf_counter()
            try:
                response = _post_json(
                    f"{self.base_url}/chat/completions", payload, self.timeout_s,
                    self._headers(), "server OpenAI-compatible",
                )
            except GenerationError as exc:
                last_error = exc
                if attempt < self.retries:
                    time.sleep(min(2.0 * (attempt + 1), 5.0))
                    continue
                raise
            elapsed = time.perf_counter() - started

            choices = response.get("choices") or []
            choice = choices[0] if choices else {}
            message = choice.get("message") or {}
            raw_content = str(message.get("content") or "")
            content, thinking = split_thinking(raw_content)
            thinking = str(message.get("reasoning_content") or message.get("reasoning") or "") or thinking
            if not content:
                last_error = GenerationError("Respons server OpenAI-compatible tidak memuat 'message.content'.")
                if attempt < self.retries:
                    time.sleep(min(2.0 * (attempt + 1), 5.0))
                    continue
                raise last_error
            usage = response.get("usage") or {}
            raw = dict(response)
            raw["_timing"] = "wall_clock"
            return ChatResult(
                content=content,
                thinking=thinking,
                prompt_tokens=int(usage.get("prompt_tokens") or 0),
                completion_tokens=int(usage.get("completion_tokens") or 0),
                total_s=elapsed,
                eval_s=elapsed,
                model=str(response.get("model") or target_model),
                digest=self.model_digest(target_model) if self._digest_cache else "",
                raw=raw,
                finish_reason=str(choice.get("finish_reason") or ""),
                prompt_truncated=False,  # vLLM menolak prompt yang melebihi max_model_len (HTTP 400), tidak memotong
            )
        raise last_error or GenerationError("Panggilan server OpenAI-compatible gagal tanpa detail.")

    def close(self) -> None:
        """Tidak ada koneksi persisten."""


def make_client(
    backend: str,
    *,
    host: str,
    api_base: str,
    model: str,
    timeout_s: float = 180.0,
    json_schema: Optional[Dict[str, Any]] = None,
) -> Any:
    """Bangun klien menurut backend: ``ollama`` (Ollama/server PEFT) atau ``openai`` (vLLM)."""
    name = (backend or "ollama").strip().lower()
    if name == "ollama":
        return OllamaClient(host=host, model=model, timeout_s=timeout_s)
    if name in ("openai", "vllm"):
        return OpenAICompatClient(base_url=api_base, model=model, timeout_s=timeout_s, json_schema=json_schema)
    raise ValueError(f"Backend '{backend}' tidak dikenal; pilih 'ollama' atau 'openai'.")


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
        if isinstance(nxt, ChatResult):  # tes pengaman konteks: kontrol penuh atas finish_reason dll.
            return nxt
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

    def server_info(self) -> Dict[str, Any]:
        return {"backend": "mock"}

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
