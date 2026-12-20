"""Penghitung token untuk pra-pemeriksaan konteks dan pelaporan anggaran (Fase 3.3).

Prompt B2 sekitar 8.000 token, hampir sama dengan ``num_ctx`` bawaan (8.192). Server PEFT lokal memotong
prompt dari kiri tanpa tanda bila melebihi konteks, sehingga panjang prompt harus diketahui SEBELUM
panggilan, dengan tokenizer yang sama dengan model. ``TokenCounter`` membungkus tokenizer Hugging Face
dan menghitung pesan lewat chat template model (``enable_thinking=False`` untuk Qwen3).

``approximate_token_counter`` hanya cadangan (``exact=False``): teks RPS ±2,7 karakter/token, prosa ±3,3.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, Sequence

DEFAULT_TOKENIZER = "Qwen/Qwen3-1.7B"
APPROX_CHARS_PER_TOKEN = 2.7  # konservatif: lebih kecil = menghitung lebih banyak token


class TokenizerUnavailable(RuntimeError):
    """Tokenizer tidak dapat dimuat (tidak ada di cache lokal dan unduhan tidak diizinkan)."""


@dataclass
class TokenCounter:
    tokenizer: Any
    name: str
    exact: bool = True

    def count(self, text: str) -> int:
        if not text:
            return 0
        return len(self.tokenizer(text, add_special_tokens=False)["input_ids"])

    __call__ = count

    def count_messages(self, messages: Sequence[Dict[str, str]], enable_thinking: bool = False) -> int:
        """Token prompt lengkap (termasuk token template chat dan awal giliran asisten)."""
        rendered = [dict(m) for m in messages]
        try:
            text = self.tokenizer.apply_chat_template(
                rendered, tokenize=False, add_generation_prompt=True, enable_thinking=enable_thinking
            )
        except TypeError:
            text = self.tokenizer.apply_chat_template(rendered, tokenize=False, add_generation_prompt=True)
        return self.count(text)

    def describe(self) -> Dict[str, Any]:
        return {"name": self.name, "exact": self.exact}


class _ApproxTokenizer:
    """Tokenizer pura-Python untuk cadangan; jumlah token = ceil(karakter / 2,7)."""

    def __call__(self, text: str, add_special_tokens: bool = False) -> Dict[str, Any]:
        return {"input_ids": [0] * int(math.ceil(len(text) / APPROX_CHARS_PER_TOKEN))}

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True, **_: Any) -> str:
        parts = [f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n" for m in messages]
        if add_generation_prompt:
            parts.append("<|im_start|>assistant\n")
        return "".join(parts)


def approximate_token_counter() -> TokenCounter:
    return TokenCounter(_ApproxTokenizer(), name=f"approx({APPROX_CHARS_PER_TOKEN} kar/token)", exact=False)


def load_token_counter(
    name: str = DEFAULT_TOKENIZER,
    *,
    local_files_only: bool = True,
    revision: "str | None" = None,
) -> TokenCounter:
    """Muat tokenizer HF. Secara default hanya dari cache lokal (tanpa unduhan)."""
    if revision is None:
        from siram.config import GENERATOR_MODEL_PROFILES

        revision = (GENERATOR_MODEL_PROFILES.get(name) or {}).get("revision")  # tokenizer ikut revisi model yang di-pin
    try:
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(name, local_files_only=local_files_only, revision=revision)
    except Exception as exc:  # noqa: BLE001 - pesan jelas untuk pengguna
        raise TokenizerUnavailable(
            f"Tokenizer '{name}' tidak tersedia ({type(exc).__name__}). "
            "Unduh sekali (mis. di Colab, atau --tokenizer-download) atau pakai --tokenizer approx/none."
        ) from exc
    return TokenCounter(tokenizer, name=name, exact=True)


def resolve_token_counter(spec: str, *, allow_download: bool = False) -> "TokenCounter | None":
    """Terjemahkan nilai ``--tokenizer``: ``auto`` | ``none`` | ``approx`` | nama/path HF."""
    value = (spec or "auto").strip()
    if value.lower() == "none":
        return None
    if value.lower() == "approx":
        return approximate_token_counter()
    if value.lower() == "auto":
        try:
            return load_token_counter(DEFAULT_TOKENIZER, local_files_only=not allow_download)
        except TokenizerUnavailable:
            return None
    return load_token_counter(value, local_files_only=not allow_download)
