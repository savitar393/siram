#!/usr/bin/env python3
"""Latih adapter B5 (QLoRA/PEFT) untuk satu atau semua seed.

Contoh:
    .venv/bin/python scripts/b5/train.py --config configs/b5/train.yaml
    .venv/bin/python scripts/b5/train.py --config configs/b5/train.yaml --seed 42
    .venv/bin/python scripts/b5/train.py --config configs/b5/train.yaml --all-seeds
    .venv/bin/python scripts/b5/train.py --config configs/b5/train.yaml --smoke

Script ini hanya melatih adapter; tidak menjalankan evaluasi test.
"""

# ruff: noqa: E402

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import List, Optional

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from siram.generation.b5.config import load_b5_train_config
from siram.generation.b5.train import train_one_seed


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/b5/train_v4_c3.yaml"))
    parser.add_argument("--seed", type=int, default=None, help="Latih satu seed tertentu")
    parser.add_argument("--all-seeds", action="store_true", help="Latih semua seed di config")
    parser.add_argument("--max-steps", type=int, default=0, help="Override max optimizer steps")
    parser.add_argument("--data-dir", type=Path, default=None, help="Override folder dataset B5")
    parser.add_argument("--output-dir", type=Path, default=None, help="Override folder adapter")
    parser.add_argument(
        "--strict-data",
        action="store_true",
        help="Pakai train_core_strict.jsonl (hasil prepare_data.py --strict-context)",
    )
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="Smoke test: 5 step, output ke adapters/b5_smoke",
    )
    args = parser.parse_args(argv)

    cfg = load_b5_train_config(args.config)
    use_4bit = bool((cfg.quantization or {}).get("load_in_4bit", False))

    try:
        import torch  # noqa: F401
        import transformers  # noqa: F401
        import peft  # noqa: F401
        if use_4bit:
            import bitsandbytes  # noqa: F401
    except Exception as exc:  # noqa: BLE001
        print("[ERROR] Dependensi B5 belum lengkap.")
        print(f"        {exc}")
        print("        Pasang peft/transformers/accelerate (dan bitsandbytes jika mode 4-bit).")
        return 1

    if args.data_dir is not None:
        from dataclasses import replace

        cfg = replace(cfg, data_dir=args.data_dir)
    if args.output_dir is not None:
        from dataclasses import replace

        cfg = replace(cfg, output_dir=args.output_dir)

    if args.strict_data:
        from dataclasses import replace

        synthetic_files = [name for name in cfg.train_files if "synthetic" in name]
        cfg = replace(
            cfg,
            train_files=["train_core_strict.jsonl", *synthetic_files],
        )
        if args.output_dir is None:
            cfg = replace(cfg, output_dir=Path("adapters/b5_strict"))

    if args.smoke:
        from dataclasses import replace

        cfg = replace(
            cfg,
            output_dir=Path("adapters/b5_smoke"),
            num_train_epochs=1,
            gradient_accumulation_steps=1,
        )
        max_steps = args.max_steps or 5
    else:
        max_steps = args.max_steps

    if args.all_seeds:
        seeds = list(cfg.seeds)
    elif args.seed is not None:
        seeds = [int(args.seed)]
    else:
        seeds = [int(cfg.seeds[0])]

    print("=== Konfigurasi B5 ===")
    print(f"  base model : {cfg.base_model} (revision={cfg.model_revision or 'main/resolved'})")
    print(f"  mode       : {'qlora-4bit' if use_4bit else 'lora-bf16'} | opt={cfg.optimizer} wd={cfg.weight_decay}")
    print(f"  config_sha : {cfg.config_hash()[:16]}")
    print(f"  data       : {cfg.data_dir} -> {', '.join(cfg.train_files)}")
    print(f"  dev        : {cfg.dev_file}")
    print(f"  adapter    : {cfg.output_dir}")
    print(f"  seeds      : {seeds}")
    print(f"  max_seq    : {cfg.max_seq_length}")
    print(f"  loss chunk : {cfg.loss_chunk_size}")
    print(
        f"  LoRA       : r/a={cfg.lora.get('r')}/{cfg.lora.get('alpha')} "
        f"dropout={cfg.lora.get('dropout')} targets={cfg.lora.get('target_modules')}"
    )
    print(f"  epochs     : {cfg.num_train_epochs} (max_steps={max_steps})")
    print(f"  LR         : {cfg.learning_rate}")
    print(f"  batch      : {cfg.per_device_batch_size} x accum {cfg.gradient_accumulation_steps}")

    manifests = []
    for seed in seeds:
        print(f"\n=== Training seed {seed} ===")
        manifest = train_one_seed(
            cfg,
            seed=seed,
            max_steps_override=max_steps,
            output_dir_override=None,
        )
        manifests.append(manifest)

    print("\n=== Selesai ===")
    for manifest in manifests:
        print(
            f"  seed {manifest['seed']}: best_dev_loss={manifest.get('best_dev_loss')} "
            f"peak_vram_mb={manifest.get('peak_vram_mb')} "
            f"adapter={manifest.get('adapter', {}).get('best')}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
