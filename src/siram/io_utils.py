"""Utilitas baca/tulis JSON/JSONL, hashing SHA-256, dan pengukuran ukuran artefak."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Dict, Iterable, List, Union

PathLike = Union[str, Path]


def write_jsonl(records: Iterable[Dict[str, Any]], path: PathLike) -> Path:
    """Simpan iterable dictionary ke file JSONL (UTF-8)."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8", newline="\n") as f:
        for record in records:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
    return out_path


def read_jsonl(path: PathLike) -> List[Dict[str, Any]]:
    """Muat daftar dictionary dari file JSONL (UTF-8)."""
    in_path = Path(path)
    records: List[Dict[str, Any]] = []
    with in_path.open("r", encoding="utf-8") as f:
        for line in f:
            stripped = line.strip()
            if stripped:
                records.append(json.loads(stripped))
    return records


def write_json(data: Any, path: PathLike, indent: int = 2) -> Path:
    """Simpan objek Python ke file JSON terformat (UTF-8)."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8", newline="\n") as f:
        json.dump(data, f, indent=indent, ensure_ascii=False)
    return out_path


def read_json(path: PathLike) -> Any:
    """Muat objek Python dari file JSON (UTF-8)."""
    in_path = Path(path)
    with in_path.open("r", encoding="utf-8") as f:
        return json.load(f)


def compute_file_sha256(path: PathLike, chunk_size: int = 65536) -> str:
    """Hitung digest SHA-256 dari sebuah file untuk verifikasi integritas & locking."""
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(chunk_size), b""):
            h.update(block)
    return h.hexdigest()


def compute_text_sha256(text: str) -> str:
    """Hitung digest SHA-256 dari teks UTF-8."""
    return hashlib.sha256((text or "").encode("utf-8")).hexdigest()


def compute_records_sha256(
    records: Iterable[Dict[str, Any]],
    fields: Iterable[str],
    sort_key: str,
) -> str:
    """Hitung content hash yang stabil terhadap urutan record dan metadata lain.

    Hanya field yang dipilih yang ikut di-hash, lalu record diurutkan berdasarkan
    ``sort_key``. Gunanya memisahkan identitas isi (mis. ``doc_id`` + ``content_hash``
    atau ``chunk_id`` + ``text``) dari hash file mentah yang ikut berubah ketika
    path absolut/relatif atau metadata lain berubah.
    """
    selected = tuple(fields)
    h = hashlib.sha256()
    ordered = sorted(records, key=lambda record: str(record.get(sort_key, "")))
    for record in ordered:
        payload = {field: record.get(field) for field in selected}
        h.update(
            json.dumps(
                payload,
                ensure_ascii=False,
                sort_keys=True,
                separators=(",", ":"),
            ).encode("utf-8")
        )
        h.update(b"\n")
    return h.hexdigest()


def file_size_mb(path: PathLike) -> float:
    """Ukuran file dalam megabyte (MB)."""
    p = Path(path)
    if not p.exists() or not p.is_file():
        return 0.0
    return round(p.stat().st_size / (1024.0 * 1024.0), 4)


def directory_size_mb(path: PathLike) -> float:
    """Total ukuran seluruh file di dalam direktori dalam megabyte (MB)."""
    p = Path(path)
    if not p.exists() or not p.is_dir():
        return 0.0
    total_bytes = sum(f.stat().st_size for f in p.rglob("*") if f.is_file())
    return round(total_bytes / (1024.0 * 1024.0), 4)
