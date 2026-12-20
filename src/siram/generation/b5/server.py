"""Server inference PEFT yang kompatibel dengan endpoint Ollama ``/api/chat``.

Dengan server ini, harness ``siram generate`` yang sudah ada bisa dipakai untuk
B4 (base-only) dan B5 (adapter) tanpa mengubah runner:

    # terminal 1: B4 base-only
    python scripts/b5/serve.py --config configs/b5/serve.yaml --base-only --port 11435

    # terminal 2: B5 adapter
    python scripts/b5/serve.py --config configs/b5/serve.yaml \
        --adapter adapters/b5/seed_42/best --port 11436

    # evaluasi
    python -m siram generate --config b4 --model b4-base --ollama-host http://127.0.0.1:11435 ...
    python -m siram generate --config b5 --model b5-qwen3-1.7b --ollama-host http://127.0.0.1:11436 ...

Catatan: server ini bukan Ollama; ia hanya meniru subset API yang dipakai client
SIRAM (``/api/tags`` dan ``/api/chat``).
"""

from __future__ import annotations

import hashlib
import json
import os
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, List, Sequence

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

from siram.generation.b5.config import B5ServeConfig


def _dtype(name: str) -> Any:
    import torch

    if name == "bf16" and torch.cuda.is_available() and torch.cuda.is_bf16_supported():
        return torch.bfloat16
    return torch.float16


def _apply_chat_template(tokenizer: Any, messages: Sequence[Dict[str, str]]) -> str:
    kwargs = {"tokenize": False, "add_generation_prompt": True}
    try:
        return tokenizer.apply_chat_template(messages, enable_thinking=False, **kwargs)
    except TypeError:
        return tokenizer.apply_chat_template(messages, **kwargs)


def finish_reason_for(
    completion_tokens: int,
    max_new_tokens: int,
    last_token_id: "int | None",
    eos_ids: Sequence[int],
) -> str:
    """``"length"`` bila generasi berhenti karena batas token (bukan karena token akhir)."""
    if completion_tokens >= max_new_tokens and (last_token_id is None or int(last_token_id) not in set(eos_ids)):
        return "length"
    return "stop"


def prompt_truncation(original_tokens: int, num_ctx: int) -> bool:
    """Prompt dipotong dari kiri oleh tokenizer bila melebihi ``num_ctx`` (system/few-shot hilang)."""
    return int(original_tokens) > int(num_ctx)


def format_report(requested: Any) -> Dict[str, Any]:
    """Laporan jujur soal ``format`` yang diminta klien.

    Server ini memakai ``model.generate`` biasa dan TIDAK menegakkan format JSON (Ollama dan vLLM
    menegakkannya lewat decoding terkendala). Klien membaca ``format_enforced`` agar run yang meminta
    JSON tetapi tidak mendapatkannya ditandai, bukan dianggap setara dengan Colab/vLLM.
    """
    return {"format_requested": requested, "format_enforced": False}


def _eos_ids(tokenizer: Any) -> List[int]:
    ids: List[int] = []
    if tokenizer.eos_token_id is not None:
        ids.append(int(tokenizer.eos_token_id))
    for token in ("<|im_end|>", "<|endoftext|>"):
        try:
            value = tokenizer.convert_tokens_to_ids(token)
        except Exception:
            value = None
        if isinstance(value, int) and value >= 0 and value not in ids:
            ids.append(value)
    return ids


class PeftChatModel:
    """Wrapper model + tokenizer dengan lock agar aman untuk ThreadingHTTPServer."""

    def __init__(self, cfg: B5ServeConfig, adapter_path: str = "") -> None:
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

        self.cfg = cfg
        self.adapter_path = adapter_path or cfg.adapter_path
        self.lock = threading.Lock()
        dtype = _dtype(cfg.compute_dtype)
        revision = cfg.model_revision or None

        self.tokenizer = AutoTokenizer.from_pretrained(
            cfg.base_model,
            revision=revision,
            use_fast=True,
            trust_remote_code=False,
        )
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.tokenizer.padding_side = "left"
        self.tokenizer.truncation_side = "left"

        kwargs: Dict[str, Any] = {
            "revision": revision,
            "device_map": {"": 0},
            "low_cpu_mem_usage": True,
            "trust_remote_code": False,
        }
        if cfg.load_in_4bit:
            kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
                bnb_4bit_compute_dtype=dtype,
            )
        import transformers

        dtype_keyword = "dtype" if int(transformers.__version__.split(".", 1)[0]) >= 5 else "torch_dtype"
        kwargs[dtype_keyword] = dtype
        model = AutoModelForCausalLM.from_pretrained(cfg.base_model, **kwargs)

        if self.adapter_path:
            from peft import PeftModel

            model = PeftModel.from_pretrained(model, self.adapter_path)
        model.eval()
        model.config.use_cache = True
        self.model = model
        self.dtype = dtype
        self.eos_token_ids = _eos_ids(self.tokenizer)
        self.digest = self._digest()

    def _digest(self) -> str:
        h = hashlib.sha256()
        h.update(self.cfg.base_model.encode("utf-8"))
        if self.adapter_path:
            adapter = Path(self.adapter_path)
            for name in ("adapter_config.json", "adapter_model.safetensors"):
                path = adapter / name
                if path.exists():
                    h.update(path.read_bytes())
        return h.hexdigest()[:32]

    def info(self) -> Dict[str, Any]:
        return {
            "name": self.cfg.model_name,
            "model": self.cfg.model_name,
            "digest": self.digest,
            "details": {
                "format": "peft",
                "family": "qwen3",
                "parameter_size": "1.7B",
                "quantization_level": "4bit" if self.cfg.load_in_4bit else "bf16/fp16",
            },
        }

    def chat(self, messages: Sequence[Dict[str, str]], options: Dict[str, Any]) -> Dict[str, Any]:
        import torch

        num_ctx = int(options.get("num_ctx") or self.cfg.num_ctx)
        max_new_tokens = int(options.get("num_predict") or self.cfg.max_new_tokens)
        temperature = float(options.get("temperature", self.cfg.temperature))
        top_p = float(options.get("top_p", self.cfg.top_p))
        top_k = int(options.get("top_k", self.cfg.top_k))
        repetition_penalty = float(
            options.get("repeat_penalty", options.get("repetition_penalty", self.cfg.repetition_penalty))
        )
        seed = int(options.get("seed", 42))

        text = _apply_chat_template(self.tokenizer, messages)
        original_tokens = len(self.tokenizer(text, add_special_tokens=False)["input_ids"])
        encoded = self.tokenizer(
            text,
            return_tensors="pt",
            add_special_tokens=False,
            truncation=True,
            max_length=num_ctx,
        )
        input_ids = encoded["input_ids"].to("cuda")
        attention_mask = encoded["attention_mask"].to("cuda")
        prompt_tokens = int(input_ids.shape[1])

        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        gen_kwargs: Dict[str, Any] = {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "max_new_tokens": max_new_tokens,
            "pad_token_id": self.tokenizer.pad_token_id,
            "eos_token_id": self.eos_token_ids or self.tokenizer.eos_token_id,
        }
        if temperature > 0:
            gen_kwargs.update(
                {
                    "do_sample": True,
                    "temperature": temperature,
                    "top_p": top_p,
                    "top_k": top_k,
                    "repetition_penalty": repetition_penalty,
                }
            )
        else:
            gen_kwargs.update({"do_sample": False, "repetition_penalty": repetition_penalty})

        with self.lock:
            torch.cuda.synchronize()
            started = time.perf_counter()
            with torch.inference_mode():
                output = self.model.generate(**gen_kwargs)
            torch.cuda.synchronize()
            elapsed = time.perf_counter() - started

        new_tokens = output[0, prompt_tokens:]
        completion_tokens = int(new_tokens.shape[0])
        last_token = int(new_tokens[-1]) if completion_tokens else None
        content = self.tokenizer.decode(new_tokens, skip_special_tokens=True).strip()
        now_ns = int(time.time_ns())
        return {
            "model": self.cfg.model_name,
            "created_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "message": {"role": "assistant", "content": content},
            "done": True,
            "done_reason": finish_reason_for(completion_tokens, max_new_tokens, last_token, self.eos_token_ids),
            # Bidang tambahan (bukan bagian API Ollama): dibaca OllamaClient untuk pengaman konteks.
            "prompt_truncated": prompt_truncation(original_tokens, num_ctx),
            "prompt_tokens_original": original_tokens,
            "total_duration": int(elapsed * 1e9),
            "load_duration": 0,
            "prompt_eval_count": prompt_tokens,
            "prompt_eval_duration": 0,
            "eval_count": completion_tokens,
            "eval_duration": int(elapsed * 1e9),
            "digest": self.digest,
            "_served_at_ns": now_ns,
        }


class _Handler(BaseHTTPRequestHandler):
    server_version = "SIRAM-PEFT/1.0"

    def _send(self, status: int, payload: Dict[str, Any]) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:  # noqa: N802
        if self.path in ("/health", "/"):
            self._send(200, {"status": "ok", "model": self.server.model.info()})
            return
        if self.path == "/api/tags":
            self._send(200, {"models": [self.server.model.info()]})
            return
        self._send(404, {"error": f"path tidak dikenal: {self.path}"})

    def do_POST(self) -> None:  # noqa: N802
        if self.path != "/api/chat":
            self._send(404, {"error": f"path tidak dikenal: {self.path}"})
            return
        try:
            length = int(self.headers.get("Content-Length") or 0)
            payload = json.loads(self.rfile.read(length).decode("utf-8") or "{}")
            messages = payload.get("messages") or []
            options = payload.get("options") or {}
            if not isinstance(messages, list) or not messages:
                raise ValueError("messages kosong")
            result = self.server.model.chat(messages, options)
            result.update(format_report(payload.get("format")))
            self._send(200, result)
        except Exception as exc:  # noqa: BLE001
            self._send(500, {"error": str(exc)})

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A003
        if self.server.verbose:
            super().log_message(format, *args)


class _ReusableThreadingHTTPServer(ThreadingHTTPServer):
    allow_reuse_address = True


def serve(cfg: B5ServeConfig, adapter_path: str = "", verbose: bool = False) -> None:
    model = PeftChatModel(cfg, adapter_path=adapter_path)
    server = _ReusableThreadingHTTPServer((cfg.host, cfg.port), _Handler)
    server.model = model  # type: ignore[attr-defined]
    server.verbose = verbose  # type: ignore[attr-defined]
    print(f"Model       : {cfg.model_name}")
    print(f"Base        : {cfg.base_model}")
    print(f"Adapter     : {adapter_path or cfg.adapter_path or '(base-only)'}")
    print(f"Digest      : {model.digest}")
    print(f"Endpoint    : http://{cfg.host}:{cfg.port}")
    print(f"Ollama API  : http://{cfg.host}:{cfg.port}/api/chat")
    print("Tekan Ctrl+C untuk berhenti.")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nServer dihentikan.")
    finally:
        server.server_close()
