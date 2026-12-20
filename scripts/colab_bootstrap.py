#!/usr/bin/env python3
"""Bootstrap artefak v1.1 dan layanan Qdrant untuk notebook Google Colab SIRAM.

Memisahkan sumber kode/benchmark (GitHub ``main``), artefak data berat v1.1
(dataset Hugging Face ter-pin dengan verifikasi SHA-256 terhadap ``phase1_freeze.json``),
dan direktori output eksperimen (Google Drive milik akun pelaksana sendiri).
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import sys
import tarfile
import time
import urllib.request
from pathlib import Path
from typing import Any, Callable, Dict, Optional, Sequence

DEFAULT_GIT_REPO = "https://github.com/savitar393/siram.git"
DEFAULT_GIT_BRANCH = "main"
DEFAULT_HF_ARTIFACTS_REPO = "ratama/siram-v1-1-artifacts"
DEFAULT_HF_ARTIFACTS_REV = "af07362b971d31810c8f75bc1e198de7c78ad027"
DEFAULT_QDRANT_VERSION = "1.20.2"
DEFAULT_QDRANT_URL = "http://localhost:6333"
PROCESSED_FILES = ("corpus_structured.jsonl", "source_register.json", "ingestion_stats.json")
QDRANT_SNAPSHOT_NAME = "qdrant_snapshot_v1_1.tar.gz"


def sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    """Hitung SHA-256 berkas secara streaming (aman untuk berkas >300 MB)."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for block in iter(lambda: fh.read(chunk_size), b""):
            digest.update(block)
    return digest.hexdigest()


def run_streamed(cmd: str, *, cwd: Optional[Path] = None, check: bool = True) -> str:
    """Jalankan perintah shell sambil menampilkan output baris-per-baris di notebook."""
    print("$", cmd, flush=True)
    proc = subprocess.Popen(
        cmd,
        shell=True,
        cwd=str(cwd) if cwd else None,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
        executable="/bin/bash" if os.name != "nt" else None,
    )
    lines = []
    assert proc.stdout is not None
    for line in proc.stdout:
        print(line, end="", flush=True)
        lines.append(line)
    rc = proc.wait()
    output = "".join(lines)
    if check and rc != 0:
        raise RuntimeError(f"Perintah gagal (exit {rc}): {cmd}")
    return output


def resolve_workspace_paths(
    *,
    repo_dir: Path,
    work_dir: Path,
    output_drive_dir: Optional[Path] = None,
    qdrant_dir: Path = Path("/content/qdrant_local"),
) -> Dict[str, Path]:
    """Petakan seluruh direktori kerja dari repo Git + direktori output pribadi."""
    repo = Path(repo_dir)
    work = Path(work_dir)
    outputs = Path(output_drive_dir) if output_drive_dir is not None else (work / "outputs")
    paths = {
        "repo": repo,
        "work": work,
        "bench": repo / "data" / "benchmark_v1_1",
        "freeze": repo / "data" / "phase1" / "phase1_freeze.json",
        "proc": work / "processed_v1_1",
        "snapshot": work / QDRANT_SNAPSHOT_NAME,
        "qdrant_dir": Path(qdrant_dir),
        "outputs": outputs,
        "manifests": outputs / "manifests",
        "results": outputs / "results",
    }
    for key in ("work", "proc", "outputs", "manifests", "results"):
        paths[key].mkdir(parents=True, exist_ok=True)
    return paths


def git_provenance(repo_dir: Path) -> Dict[str, str]:
    """Ambil commit SHA dan nama branch aktual dari repo Git."""
    info: Dict[str, str] = {"git_commit": "", "git_branch": ""}
    if not (Path(repo_dir) / ".git").exists():
        return info
    for key, args in (
        ("git_commit", ["git", "-C", str(repo_dir), "rev-parse", "HEAD"]),
        ("git_branch", ["git", "-C", str(repo_dir), "branch", "--show-current"]),
    ):
        res = subprocess.run(args, capture_output=True, text=True)
        if res.returncode == 0:
            info[key] = res.stdout.strip()
    return info


def verify_corpus_against_freeze(corpus_path: Path, freeze_path: Path) -> str:
    """Pastikan SHA-256 ``corpus_structured.jsonl`` cocok 100% dengan ``phase1_freeze.json``."""
    freeze = json.loads(Path(freeze_path).read_text(encoding="utf-8"))
    expected = str(freeze["corpus_file_sha256"])
    actual = sha256_file(corpus_path)
    if actual != expected:
        raise ValueError(
            f"SHA-256 corpus_structured.jsonl tidak cocok dengan phase1_freeze.json: "
            f"got={actual} expected={expected}"
        )
    return actual


def _default_hf_download(repo_id: str, filename: str, revision: str) -> str:
    from huggingface_hub import hf_hub_download

    return hf_hub_download(
        repo_id=repo_id,
        repo_type="dataset",
        revision=revision,
        filename=filename,
    )


def download_hf_artifacts(
    *,
    proc_dir: Path,
    snapshot_path: Path,
    freeze_path: Path,
    repo_id: str = DEFAULT_HF_ARTIFACTS_REPO,
    revision: str = DEFAULT_HF_ARTIFACTS_REV,
    include_snapshot: bool = True,
    downloader: Optional[Callable[[str, str, str], str]] = None,
) -> Dict[str, Any]:
    """Unduh artefak v1.1 dari dataset Hugging Face ter-pin lalu verifikasi SHA-256 korpus."""
    fetch = downloader or _default_hf_download
    proc = Path(proc_dir)
    proc.mkdir(parents=True, exist_ok=True)
    snap = Path(snapshot_path)
    snap.parent.mkdir(parents=True, exist_ok=True)

    freeze = json.loads(Path(freeze_path).read_text(encoding="utf-8"))
    expected_corpus_sha = str(freeze["corpus_file_sha256"])
    corpus_dest = proc / "corpus_structured.jsonl"

    downloaded = []
    corpus_cached = corpus_dest.exists() and sha256_file(corpus_dest) == expected_corpus_sha
    for name in PROCESSED_FILES:
        dest = proc / name
        if name == "corpus_structured.jsonl" and corpus_cached:
            continue
        if name != "corpus_structured.jsonl" and dest.exists() and dest.stat().st_size > 0:
            continue
        src = Path(fetch(repo_id, f"processed_v1_1/{name}", revision))
        shutil.copy2(src, dest)
        downloaded.append(f"processed_v1_1/{name}")

    verified_sha = verify_corpus_against_freeze(corpus_dest, freeze_path)

    if include_snapshot and not (snap.exists() and snap.stat().st_size > 0):
        src = Path(fetch(repo_id, QDRANT_SNAPSHOT_NAME, revision))
        shutil.copy2(src, snap)
        downloaded.append(QDRANT_SNAPSHOT_NAME)

    return {
        "repo_id": repo_id,
        "revision": revision,
        "corpus_file_sha256": verified_sha,
        "downloaded": downloaded,
        "snapshot_ready": snap.exists(),
    }


def _safe_extract_tar(archive_path: Path, dest_dir: Path) -> None:
    """Ekstrak arsip tar.gz secara aman (tolak path traversal)."""
    root = Path(dest_dir).resolve()
    with tarfile.open(archive_path, "r:gz") as tf:
        for member in tf.getmembers():
            target = (root / member.name).resolve()
            if not target.is_relative_to(root):
                raise ValueError(f"Path tidak aman di dalam arsip tar: {member.name}")
        tf.extractall(root)


def ensure_qdrant_running(
    *,
    snapshot_path: Path,
    qdrant_dir: Path,
    freeze_path: Path,
    strategies: Sequence[str],
    qdrant_version: str = DEFAULT_QDRANT_VERSION,
    qdrant_url: str = DEFAULT_QDRANT_URL,
    qbin_dir: Path = Path("/content/qdrant_bin"),
    log_path: Path = Path("/content/qdrant.log"),
) -> tuple[Optional[subprocess.Popen[Any]], Dict[str, Dict[str, Any]]]:
    """Pasang biner Qdrant musl, pulihkan snapshot v1.1, nyalakan server, dan verifikasi jumlah titik."""
    freeze = json.loads(Path(freeze_path).read_text(encoding="utf-8"))

    # Jika Qdrant sudah hidup pada sesi yang sama, verifikasi saja koleksinya.
    already_up = False
    try:
        already_up = urllib.request.urlopen(qdrant_url + "/readyz", timeout=2).status == 200
    except Exception:
        already_up = False

    qproc: Optional[subprocess.Popen[Any]] = None
    if not already_up:
        qbin = Path(qbin_dir)
        qbin_ok = (
            (qbin / "qdrant").exists()
            and subprocess.run([str(qbin / "qdrant"), "--version"], capture_output=True).returncode == 0
        )
        if not qbin_ok:
            shutil.rmtree(qbin, ignore_errors=True)
            qbin.mkdir(parents=True, exist_ok=True)
            qurl = (
                f"https://github.com/qdrant/qdrant/releases/download/v{qdrant_version}/"
                "qdrant-x86_64-unknown-linux-musl.tar.gz"
            )
            run_streamed(f"curl -fsSL {qurl} | tar xz -C {qbin}")

        qdir = Path(qdrant_dir)
        if not (qdir / "collections").exists():
            shutil.rmtree(qdir, ignore_errors=True)
            _safe_extract_tar(Path(snapshot_path), qdir.parent)
        if not qdir.exists():
            raise RuntimeError(f"Gagal memulihkan {qdir} dari {snapshot_path}")

        qenv = dict(
            os.environ,
            QDRANT__STORAGE__STORAGE_PATH=str(qdir),
            QDRANT__STORAGE__SNAPSHOTS_PATH=str(qdir.parent / "qdrant_snapshots"),
        )
        qproc = subprocess.Popen(
            [str(qbin / "qdrant")],
            env=qenv,
            cwd=str(qbin),
            stdout=Path(log_path).open("w", encoding="utf-8"),
            stderr=subprocess.STDOUT,
        )
        for _ in range(60):
            try:
                if urllib.request.urlopen(qdrant_url + "/readyz", timeout=2).status == 200:
                    break
            except Exception:
                time.sleep(1)
        else:
            tail = Path(log_path).read_text(errors="replace")[-2000:] if Path(log_path).exists() else ""
            raise RuntimeError(f"Qdrant tidak siap di {qdrant_url}. Log:\n{tail}")
        print("Qdrant siap di", qdrant_url)
    else:
        print("Qdrant sudah berjalan di", qdrant_url)

    stats: Dict[str, Dict[str, Any]] = {}
    for strategy in strategies:
        col = freeze["strategies"][strategy]["collection"]
        info = json.loads(urllib.request.urlopen(f"{qdrant_url}/collections/{col}", timeout=5).read().decode())[
            "result"
        ]
        pts = int(info["points_count"])
        exp_pts = int(freeze["strategies"][strategy]["chunks"])
        if pts != exp_pts:
            raise AssertionError(f"{col}: points_count={pts} != freeze={exp_pts}")
        col_dir = Path(qdrant_dir) / "collections" / col
        qdrant_mb = (
            round(sum(f.stat().st_size for f in col_dir.rglob("*") if f.is_file()) / (1024 * 1024), 2)
            if col_dir.exists()
            else 0.0
        )
        stats[strategy] = {"collection": col, "points_count": pts, "qdrant_dir_mb": qdrant_mb}
        print(f"  {strategy:<14} {col}: {pts} titik ({qdrant_mb} MB)")
    return qproc, stats


def rebuild_and_verify_chunks(
    *,
    repo_dir: Path,
    proc_dir: Path,
    freeze_path: Path,
    strategies: Sequence[str],
    qdrant_stats: Optional[Dict[str, Dict[str, Any]]] = None,
) -> Dict[str, Dict[str, Any]]:
    """Bangun ulang berkas chunk (bila belum ada/tidak cocok) dan verifikasi SHA-256 terhadap freeze."""
    freeze = json.loads(Path(freeze_path).read_text(encoding="utf-8"))
    proc = Path(proc_dir)
    need = []
    for s in strategies:
        stats_file = proc / "chunk_stats" / f"{s}.json"
        chunk_file = proc / f"chunks_{s}.jsonl"
        if stats_file.exists() and chunk_file.exists():
            got = json.loads(stats_file.read_text(encoding="utf-8"))
            exp = freeze["strategies"][s]
            if got.get("total_chunks") == exp["chunks"] and got.get("chunk_texts_sha256") == exp["chunk_texts_sha256"]:
                continue
        need.append(s)

    if need:
        cmd = f"{sys.executable} -m siram chunk --processed-dir {proc} --strategies " + " ".join(need)
        run_streamed(cmd, cwd=Path(repo_dir))

    out: Dict[str, Dict[str, Any]] = {}
    for s in strategies:
        got = json.loads((proc / "chunk_stats" / f"{s}.json").read_text(encoding="utf-8"))
        exp = freeze["strategies"][s]
        if got["total_chunks"] != exp["chunks"]:
            raise AssertionError(f"{s}: jumlah chunk beda ({got['total_chunks']} vs {exp['chunks']})")
        if got["chunk_texts_sha256"] != exp["chunk_texts_sha256"]:
            raise AssertionError(f"{s}: chunk_texts_sha256 beda")
        jsonl_mb = round((proc / f"chunks_{s}.jsonl").stat().st_size / (1024 * 1024), 2)
        out[s] = {"chunks": got["total_chunks"], "chunk_texts_sha256": got["chunk_texts_sha256"], "chunks_jsonl_mb": jsonl_mb}
        if qdrant_stats is not None and s in qdrant_stats:
            qdrant_stats[s]["chunks_jsonl_mb"] = jsonl_mb
    print("Seluruh hash chunk cocok 100% dengan phase1_freeze.json.")
    return out
