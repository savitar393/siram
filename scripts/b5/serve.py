#!/usr/bin/env python3
"""Jalankan server PEFT kompatibel Ollama untuk evaluasi B4/B5.

B4 base-only (pembanding):
    .venv/bin/python scripts/b5/serve.py --config configs/b5/serve.yaml \
        --base-only --model-name b4-base --port 11435

B5 adapter:
    .venv/bin/python scripts/b5/serve.py --config configs/b5/serve.yaml \
        --adapter adapters/b5/seed_42/best --model-name b5-qwen3-1.7b --port 11436
"""

# ruff: noqa: E402

from __future__ import annotations

import argparse
import sys
from dataclasses import replace
from pathlib import Path
from typing import List, Optional

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from siram.generation.b5.config import load_b5_serve_config
from siram.generation.b5.server import serve


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/b5/serve.yaml"))
    parser.add_argument("--adapter", type=str, default="", help="Folder adapter PEFT (best/last)")
    parser.add_argument("--base-only", action="store_true", help="Jalankan base tanpa adapter (B4)")
    parser.add_argument("--model-name", type=str, default=None, help="Nama model di /api/tags")
    parser.add_argument("--port", type=int, default=None)
    parser.add_argument("--host", type=str, default=None)
    parser.add_argument("--no-4bit", action="store_true", help="Muat model 16-bit (BF16) tanpa kuantisasi NF4, mis. di Colab")
    parser.add_argument("--revision", type=str, default=None, help="Revisi Hugging Face model dasar (menimpa config)")
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args(argv)

    try:
        import torch  # noqa: F401
        import transformers  # noqa: F401
        import peft  # noqa: F401
        import bitsandbytes  # noqa: F401
    except Exception as exc:  # noqa: BLE001
        print("[ERROR] Dependensi B5 belum lengkap.")
        print(f"        {exc}")
        print("        Jalankan: bash scripts/b5/00_setup.sh")
        return 1

    cfg = load_b5_serve_config(args.config)
    updates = {}
    if args.model_name:
        updates["model_name"] = args.model_name
    if args.port is not None:
        updates["port"] = int(args.port)
    if args.host:
        updates["host"] = args.host
    if args.no_4bit:
        updates["load_in_4bit"] = False
    if args.revision:
        updates["model_revision"] = args.revision
    if updates:
        cfg = replace(cfg, **updates)

    adapter = "" if args.base_only else args.adapter
    if not args.base_only and not adapter:
        adapter = cfg.adapter_path
    if not args.base_only and not adapter:
        print("[ERROR] Untuk B5, isi --adapter atau adapter_path di config.")
        return 1

    serve(cfg, adapter_path=adapter, verbose=args.verbose)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
