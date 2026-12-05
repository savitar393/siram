"""Snapshot lingkungan, hash artefak, dan manifest induk per run.

Modul ini sengaja tidak mengubah perilaku model. Ia hanya mencatat versi kode,
paket, model, benchmark, dan hasil run agar eksperimen bisa diaudit dan
direproduksi.
"""

from __future__ import annotations

import importlib.metadata
import platform
import subprocess
import sys
from datetime import datetime
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, Optional, Sequence

from siram.io_utils import compute_file_sha256

PACKAGE_NAMES: Sequence[str] = (
    "siram",
    "sentence-transformers",
    "transformers",
    "huggingface-hub",
    "torch",
    "qdrant-client",
    "pymupdf",
    "numpy",
    "pandas",
    "rank-bm25",
)


def _package_version(name: str) -> Optional[str]:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


@lru_cache(maxsize=1)
def environment_snapshot() -> Dict[str, Any]:
    """Versi Python, paket, dan informasi GPU (opsional)."""
    packages = {name: _package_version(name) for name in PACKAGE_NAMES}
    snapshot: Dict[str, Any] = {
        "python": sys.version.split()[0],
        "python_implementation": platform.python_implementation(),
        "platform": platform.platform(),
        "packages": packages,
    }
    try:
        import torch

        cuda_available = bool(torch.cuda.is_available())
        snapshot["torch_runtime"] = {
            "version": str(torch.__version__),
            "cuda_available": cuda_available,
            "cuda_version": str(torch.version.cuda or ""),
            "gpu": torch.cuda.get_device_name(0) if cuda_available else "",
        }
    except Exception:  # pragma: no cover - torch/GPU opsional
        snapshot["torch_runtime"] = None
    return snapshot


def _git_root(start: Optional[Path] = None) -> Optional[Path]:
    current = Path(start or Path.cwd()).resolve()
    for candidate in (current, *current.parents):
        if (candidate / ".git").exists():
            return candidate
    return None


def git_info(start: Optional[Path] = None) -> Dict[str, Any]:
    """Commit dan status dirty repo; kosong bila bukan repo Git."""
    root = _git_root(start)
    if root is None:
        return {"root": "", "commit": "", "dirty": None}
    try:
        commit = subprocess.run(
            ["git", "-C", str(root), "rev-parse", "HEAD"],
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
        status = subprocess.run(
            ["git", "-C", str(root), "status", "--porcelain", "--untracked-files=no"],
            check=True,
            capture_output=True,
            text=True,
        ).stdout
        return {"root": str(root), "commit": commit, "dirty": bool(status.strip())}
    except Exception:  # pragma: no cover - git tidak tersedia
        return {"root": str(root), "commit": "", "dirty": None}


def sha256_or_empty(path: Optional[Path]) -> str:
    if path is None:
        return ""
    p = Path(path)
    return compute_file_sha256(p) if p.exists() and p.is_file() else ""


def build_run_manifest(
    *,
    run_id: str,
    config_name: str,
    split: str,
    run_index: int,
    seed: int,
    model: str,
    model_digest: str,
    prompt: Dict[str, Any],
    sampling: Dict[str, Any],
    retrieval: Optional[Dict[str, Any]],
    benchmark_file: Path,
    benchmark_sha256: str,
    qrels_path: Optional[Path] = None,
    split_manifest_path: Optional[Path] = None,
    result_manifest_path: Optional[Path] = None,
    extra: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Bangun satu manifest induk yang merangkum provenance sebuah run."""
    benchmark_file = Path(benchmark_file)
    qrels_path = Path(qrels_path) if qrels_path else None
    split_manifest_path = Path(split_manifest_path) if split_manifest_path else None
    result_manifest_path = Path(result_manifest_path) if result_manifest_path else None

    manifest: Dict[str, Any] = {
        "schema_version": "1.0",
        "run_id": run_id,
        "generated_at": datetime.now().isoformat(),
        "code": {
            "git": git_info(),
            "python": sys.version.split()[0],
        },
        "environment": environment_snapshot(),
        "run": {
            "config": config_name,
            "split": split,
            "run_index": int(run_index),
            "seed": int(seed),
        },
        "model": {
            "name": model,
            "digest": model_digest,
        },
        "prompt": prompt,
        "sampling": sampling,
        "retrieval": retrieval,
        "benchmark": {
            "split_file": str(benchmark_file),
            "split_sha256": benchmark_sha256,
            "qrels_file": str(qrels_path) if qrels_path else "",
            "qrels_sha256": sha256_or_empty(qrels_path),
            "split_manifest_file": str(split_manifest_path) if split_manifest_path else "",
            "split_manifest_sha256": sha256_or_empty(split_manifest_path),
        },
        "result_manifest": {
            "file": str(result_manifest_path) if result_manifest_path else "",
            "sha256": sha256_or_empty(result_manifest_path),
        },
    }
    if extra:
        manifest["extra"] = extra
    return manifest
