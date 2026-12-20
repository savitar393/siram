"""Konfigurasi B5: data, training QLoRA, dan server adapter.

Semua angka di sini adalah *starting point* yang bisa diubah lewat file YAML.
Training dan serving sengaja dipisah agar adapter yang sudah dilatih dapat
dievaluasi dengan backend yang sama untuk B4 (base-only) dan B5 (adapter).
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List

import yaml


def _load_yaml(path: Path) -> Dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as handle:
        payload = yaml.safe_load(handle) or {}
    if not isinstance(payload, dict):
        raise ValueError(f"Konfigurasi harus berupa mapping YAML: {path}")
    return payload


@dataclass(frozen=True)
class B5DataConfig:
    benchmark_dir: Path = Path("data/benchmark_v1_1")
    processed_dir: Path = Path("data/processed_v1_1")
    output_dir: Path = Path("data/b5_v4")
    retrieval: Dict[str, Any] = field(default_factory=dict)
    synthetic: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(self, "benchmark_dir", Path(self.benchmark_dir))
        object.__setattr__(self, "processed_dir", Path(self.processed_dir))
        object.__setattr__(self, "output_dir", Path(self.output_dir))

    @property
    def corpus_path(self) -> Path:
        return self.processed_dir / "corpus_structured.jsonl"

    def as_dict(self) -> Dict[str, Any]:
        return {
            "benchmark_dir": str(self.benchmark_dir),
            "processed_dir": str(self.processed_dir),
            "output_dir": str(self.output_dir),
            "retrieval": dict(self.retrieval),
            "synthetic": dict(self.synthetic),
        }


@dataclass(frozen=True)
class B5TrainConfig:
    base_model: str = "Qwen/Qwen3-1.7B"
    model_revision: str = ""
    data_dir: Path = Path("data/b5_v4")
    train_files: List[str] = field(
        default_factory=lambda: ["train_core_strict.jsonl", "train_synthetic.jsonl"]
    )
    dev_file: str = "dev_core.jsonl"
    output_dir: Path = Path("adapters/b5_v4")
    seeds: List[int] = field(default_factory=lambda: [42, 43, 44])
    max_seq_length: int = 9216
    per_device_batch_size: int = 1
    gradient_accumulation_steps: int = 8
    num_train_epochs: int = 2
    max_steps: int = 0
    # Potong cross-entropy per sejumlah token completion untuk menekan peak
    # logits float di GPU kecil. Tidak mengubah data atau max_seq_length.
    loss_chunk_size: int = 128
    learning_rate: float = 1e-4
    warmup_ratio: float = 0.03
    weight_decay: float = 0.0
    max_grad_norm: float = 0.3
    logging_steps: int = 5
    early_stopping_patience: int = 1
    gradient_checkpointing: bool = True
    optimizer: str = "paged_adamw_8bit"
    lora: Dict[str, Any] = field(
        default_factory=lambda: {
            "r": 8,
            "alpha": 16,
            "dropout": 0.05,
            "target_modules": ["q_proj", "k_proj", "v_proj", "o_proj"],
            "bias": "none",
        }
    )
    quantization: Dict[str, Any] = field(
        default_factory=lambda: {
            "load_in_4bit": True,
            "quant_type": "nf4",
            "double_quant": True,
            "compute_dtype": "bf16",
        }
    )

    def __post_init__(self) -> None:
        object.__setattr__(self, "data_dir", Path(self.data_dir))
        object.__setattr__(self, "output_dir", Path(self.output_dir))
        object.__setattr__(self, "seeds", [int(seed) for seed in self.seeds])

    def as_dict(self) -> Dict[str, Any]:
        return {
            "base_model": self.base_model,
            "model_revision": self.model_revision,
            "data_dir": str(self.data_dir),
            "train_files": list(self.train_files),
            "dev_file": self.dev_file,
            "output_dir": str(self.output_dir),
            "seeds": list(self.seeds),
            "max_seq_length": self.max_seq_length,
            "per_device_batch_size": self.per_device_batch_size,
            "gradient_accumulation_steps": self.gradient_accumulation_steps,
            "num_train_epochs": self.num_train_epochs,
            "max_steps": self.max_steps,
            "loss_chunk_size": self.loss_chunk_size,
            "learning_rate": self.learning_rate,
            "warmup_ratio": self.warmup_ratio,
            "weight_decay": self.weight_decay,
            "max_grad_norm": self.max_grad_norm,
            "logging_steps": self.logging_steps,
            "early_stopping_patience": self.early_stopping_patience,
            "gradient_checkpointing": self.gradient_checkpointing,
            "optimizer": self.optimizer,
            "lora": dict(self.lora),
            "quantization": dict(self.quantization),
        }

    def config_hash(self) -> str:
        """Hash deterministik konfigurasi training untuk pembekuan Gate G8."""
        blob = json.dumps(self.as_dict(), ensure_ascii=False, sort_keys=True).encode("utf-8")
        return hashlib.sha256(blob).hexdigest()


@dataclass(frozen=True)
class B5ServeConfig:
    base_model: str = "Qwen/Qwen3-1.7B"
    model_revision: str = ""
    adapter_path: str = ""
    host: str = "127.0.0.1"
    port: int = 11435
    model_name: str = "b5-qwen3-1.7b"
    max_new_tokens: int = 768
    temperature: float = 0.2
    top_p: float = 0.95
    top_k: int = 20
    repetition_penalty: float = 1.0
    num_ctx: int = 12288  # selaras DEFAULT_NUM_CTX (prompt B2 sampai ±10 rb token)
    load_in_4bit: bool = True
    compute_dtype: str = "bf16"

    def as_dict(self) -> Dict[str, Any]:
        return {
            "base_model": self.base_model,
            "model_revision": self.model_revision,
            "adapter_path": self.adapter_path,
            "host": self.host,
            "port": self.port,
            "model_name": self.model_name,
            "max_new_tokens": self.max_new_tokens,
            "temperature": self.temperature,
            "top_p": self.top_p,
            "top_k": self.top_k,
            "repetition_penalty": self.repetition_penalty,
            "num_ctx": self.num_ctx,
            "load_in_4bit": self.load_in_4bit,
            "compute_dtype": self.compute_dtype,
        }


def _known_fields(cls: Any, payload: Dict[str, Any], source: Path) -> Dict[str, Any]:
    allowed = set(getattr(cls, "__dataclass_fields__", {}))
    unknown = sorted(set(payload) - allowed)
    if unknown:
        raise ValueError(
            f"Field tidak dikenal di {source}: {', '.join(unknown)}. "
            f"Field yang valid: {', '.join(sorted(allowed))}."
        )
    return payload


def load_b5_data_config(path: Path) -> B5DataConfig:
    payload = _load_yaml(path)
    payload = _known_fields(B5DataConfig, payload, Path(path))
    return B5DataConfig(**payload)


def load_b5_train_config(path: Path) -> B5TrainConfig:
    payload = _load_yaml(path)
    payload = _known_fields(B5TrainConfig, payload, Path(path))
    return B5TrainConfig(**payload)


def load_b5_serve_config(path: Path) -> B5ServeConfig:
    payload = _load_yaml(path)
    payload = _known_fields(B5ServeConfig, payload, Path(path))
    return B5ServeConfig(**payload)
