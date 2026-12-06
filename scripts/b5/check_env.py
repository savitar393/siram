#!/usr/bin/env python3
"""Cek GPU, dependensi, dan konfigurasi sebelum B5 dijalankan."""

# ruff: noqa: E402

from __future__ import annotations

import importlib.metadata as metadata
import sys
from pathlib import Path
from typing import List, Optional

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from siram.generation.b5.config import load_b5_data_config, load_b5_train_config


def _version(name: str) -> str:
    try:
        return metadata.version(name)
    except metadata.PackageNotFoundError:
        return "NOT INSTALLED"


def main(argv: Optional[List[str]] = None) -> int:
    print("=== Environment B5 ===")
    print(f"Python       : {sys.version.split()[0]}")
    for name in ("torch", "transformers", "peft", "bitsandbytes", "accelerate", "safetensors", "PyYAML"):
        print(f"{name:<12}: {_version(name)}")

    try:
        import torch
    except Exception as exc:  # noqa: BLE001
        print(f"[ERROR] torch tidak bisa diimpor: {exc}")
        return 1

    print(f"CUDA         : {torch.version.cuda}")
    print(f"CUDA tersedia: {torch.cuda.is_available()}")
    if not torch.cuda.is_available():
        print("[ERROR] CUDA tidak tersedia. B5 QLoRA butuh GPU NVIDIA.")
        return 1

    name = torch.cuda.get_device_name(0)
    props = torch.cuda.get_device_properties(0)
    total_gb = props.total_memory / (1024**3)
    free_bytes, _ = torch.cuda.mem_get_info(0)
    free_gb = free_bytes / (1024**3)
    print(f"GPU          : {name}")
    print(f"VRAM total   : {total_gb:.2f} GiB")
    print(f"VRAM free    : {free_gb:.2f} GiB")
    print(f"bf16         : {torch.cuda.is_bf16_supported()}")

    data_cfg_path = ROOT / "configs/b5/data.yaml"
    train_cfg_path = ROOT / "configs/b5/train.yaml"
    if not data_cfg_path.exists() or not train_cfg_path.exists():
        print("[ERROR] Config B5 tidak ditemukan di configs/b5/.")
        return 1
    data_cfg = load_b5_data_config(data_cfg_path)
    train_cfg = load_b5_train_config(train_cfg_path)
    print(f"max_seq      : {train_cfg.max_seq_length}")
    print(f"base model   : {train_cfg.base_model}")
    print(f"data dir     : {data_cfg.output_dir}")

    warnings = []
    if free_gb < 5.0:
        warnings.append("VRAM free < 5 GiB; tutup aplikasi GPU lain atau turunkan max_seq_length.")
    if train_cfg.max_seq_length > 4096:
        warnings.append("max_seq_length > 4096; turunkan untuk GPU 6-8 GiB.")
    if train_cfg.max_seq_length >= 4096 and total_gb < 8:
        warnings.append(
            "max_seq_length 4096 di GPU < 8 GiB: script memakai logits_to_keep, "
            "tetapi tetap jalankan smoke test dan pantau VRAM."
        )
    if not torch.cuda.is_bf16_supported():
        warnings.append("GPU tidak mendukung bf16; gunakan compute_dtype: fp16.")
    for path in (
        data_cfg.output_dir / "train_core.jsonl",
        data_cfg.output_dir / "train_synthetic.jsonl",
        data_cfg.output_dir / "dev_core.jsonl",
    ):
        if not path.exists():
            warnings.append(f"Belum ada: {path} (jalankan prepare_data.py / make_synthetic.py).")

    if warnings:
        print("\n=== Peringatan ===")
        for warning in warnings:
            print(f"- {warning}")
    else:
        print("\nSemua cek dasar lolos.")
    print("\nLangkah berikutnya:")
    print("  1. bash scripts/b5/00_setup.sh")
    print("  2. python scripts/b5/prepare_data.py --config configs/b5/data.yaml")
    print("  3. python scripts/b5/make_synthetic.py --config configs/b5/data.yaml")
    print("  4. python scripts/b5/train.py --config configs/b5/train.yaml --smoke")
    print("  5. python scripts/b5/train.py --config configs/b5/train.yaml --seed 42")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
