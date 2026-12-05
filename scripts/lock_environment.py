#!/usr/bin/env python3
"""Tulis environment.lock.json: versi paket, model, image, dan hash file kunci.

Script ini tidak mengubah environment; ia hanya merekam kondisi yang dipakai.
Jalankan setelah `uv sync --frozen` dan sebelum eksperimen final.
"""

from __future__ import annotations

import argparse
import json
import re
from datetime import datetime
from pathlib import Path

from siram.config import (
    DEFAULT_EMBEDDING_MODEL,
    DEFAULT_GENERATION_MODEL,
    DEFAULT_RERANKER_MODEL,
    EMBEDDING_MODEL_REVISIONS,
)
from siram.io_utils import compute_file_sha256
from siram.reproducibility import environment_snapshot, git_info


def _image_lines(compose_path: Path) -> list[str]:
    if not compose_path.exists():
        return []
    images = []
    for line in compose_path.read_text(encoding="utf-8").splitlines():
        match = re.match(r"\s*image:\s*(\S+)", line)
        if match:
            images.append(match.group(1).strip().strip('"'))
    return images


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()

    root = args.root.resolve()
    output = args.output or (root / "environment.lock.json")
    files = {
        "pyproject.toml": root / "pyproject.toml",
        "uv.lock": root / "uv.lock",
        "compose.yaml": root / "compose.yaml",
    }
    lock = {
        "schema_version": "1.0",
        "generated_at": datetime.now().isoformat(),
        "git": git_info(root),
        "environment": environment_snapshot(),
        "models": {
            "embedding": {
                "name": DEFAULT_EMBEDDING_MODEL,
                "revision": EMBEDDING_MODEL_REVISIONS.get(DEFAULT_EMBEDDING_MODEL, ""),
            },
            "reranker": {"name": DEFAULT_RERANKER_MODEL},
            "generation": {"name": DEFAULT_GENERATION_MODEL},
        },
        "docker_images": _image_lines(root / "compose.yaml"),
        "files": {
            name: {
                "path": str(path),
                "sha256": compute_file_sha256(path) if path.exists() else "",
            }
            for name, path in files.items()
        },
        "notes": (
            "File ini hanya merekam versi. Gunakan `uv sync --frozen`, "
            "dan jangan mengubah model/revisi setelah benchmark dikunci."
        ),
    }
    output.write_text(json.dumps(lock, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Environment lock ditulis: {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
