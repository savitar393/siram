#!/usr/bin/env python3
"""Siapkan folder `colab_inputs/` yang cukup diunggah ke Google Drive untuk notebook Colab 00.

Isi (tanpa PDF, tanpa chunk 2,3 GB; chunk dibangun ulang di Colab lalu dicocokkan hash-nya):
  siram_repo.zip              kode (src, scripts, configs, prompts, pyproject.toml) dari working tree, termasuk perubahan yang belum di-commit
  notebooks/                  salinan notebook Colab (00 setup/indeks, 01 runtime vLLM/uji asap)
  processed_v1_1/             corpus_structured.jsonl, source_register.json, ingestion_stats.json
  expected_chunk_stats/       chunk_stats per strategi dari laptop (hash acuan)
  benchmark_v1_1/             benchmark terkunci v1.1

Contoh:
    python scripts/pack_colab_inputs.py --output ../colab_inputs
Lalu unggah isinya ke  MyDrive/SIRAM_EXP_V2/inputs/
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
INCLUDE_DIRS = ("src", "scripts", "configs", "prompts")
INCLUDE_FILES = ("pyproject.toml",)
PROCESSED_FILES = ("corpus_structured.jsonl", "source_register.json", "ingestion_stats.json")


def tracked_and_new_files() -> list[Path]:
    out = subprocess.run(
        ["git", "ls-files", "-co", "--exclude-standard"], cwd=ROOT, capture_output=True, text=True, check=True
    ).stdout.splitlines()
    files = []
    for name in out:
        path = ROOT / name
        if not path.is_file():
            continue
        if name in INCLUDE_FILES or name.split("/")[0] in INCLUDE_DIRS:
            if "__pycache__" not in name and not name.endswith(".pyc"):
                files.append(path)
    return files


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output", type=Path, default=ROOT.parent / "colab_inputs")
    parser.add_argument("--processed-dir", type=Path, default=ROOT / "data/processed_v1_1")
    parser.add_argument("--benchmark-dir", type=Path, default=ROOT / "data/benchmark_v1_1")
    parser.add_argument("--force", action="store_true")
    parser.add_argument(
        "--zip-only",
        action="store_true",
        help="Hanya siram_repo.zip dan notebooks/ (untuk memperbarui kode di Drive tanpa mengunggah ulang korpus/benchmark)",
    )
    args = parser.parse_args()

    out = args.output.resolve()
    if out.exists():
        if not args.force:
            raise SystemExit(f"{out} sudah ada; gunakan --force")
        shutil.rmtree(out)
    out.mkdir(parents=True)

    files = tracked_and_new_files()
    with zipfile.ZipFile(out / "siram_repo.zip", "w", zipfile.ZIP_DEFLATED) as archive:
        for path in files:
            archive.write(path, path.relative_to(ROOT).as_posix())
    print(f"siram_repo.zip: {len(files)} berkas")

    if args.zip_only:
        notebooks = sorted((ROOT / "notebooks" / "colab").glob("*.ipynb"))
        (out / "notebooks").mkdir()
        for notebook in notebooks:
            shutil.copy2(notebook, out / "notebooks" / notebook.name)
        total = sum(p.stat().st_size for p in out.rglob("*") if p.is_file())
        print(f"Siap di {out} ({total / 1024:.0f} KB). Ganti MyDrive/SIRAM_EXP_V2/inputs/siram_repo.zip dan unggah notebooks/")
        return 0

    (out / "processed_v1_1").mkdir()
    for name in PROCESSED_FILES:
        shutil.copy2(args.processed_dir / name, out / "processed_v1_1" / name)
    shutil.copytree(args.processed_dir / "chunk_stats", out / "expected_chunk_stats")
    shutil.copytree(args.benchmark_dir, out / "benchmark_v1_1")
    notebooks = sorted((ROOT / "notebooks" / "colab").glob("*.ipynb"))
    if notebooks:
        (out / "notebooks").mkdir()
        for notebook in notebooks:
            shutil.copy2(notebook, out / "notebooks" / notebook.name)
    print(f"notebook: {[n.name for n in notebooks]}")

    total = sum(p.stat().st_size for p in out.rglob("*") if p.is_file())
    print(f"Siap di {out} ({total / 1024 / 1024:.0f} MB). Unggah ke MyDrive/SIRAM_EXP_V2/inputs/")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
