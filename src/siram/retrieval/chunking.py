"""Strategi chunking RPS (fixed_small, fixed_large, section_aware, hierarchical) dan deduplikasi chunk."""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd

from siram.config import DEFAULT_CHUNKING_STRATEGIES
from siram.io_utils import compute_records_sha256, read_jsonl, write_jsonl

CHUNKING_STRATEGIES: List[str] = list(DEFAULT_CHUNKING_STRATEGIES)

PREFERRED_SECTION_ORDER = [
    "identitas",
    "cpl_cpmk",
    "deskripsi_bahan_kajian",
    "penilaian_referensi",
    "rencana_pembelajaran",
]


def format_context_header(doc: Dict[str, Any], section_name: str = "umum") -> str:
    """Bangun contextual header identitas mata kuliah untuk setiap chunk."""
    return (
        f"[Fakultas: {doc['kode_fakultas']} - {doc['fakultas']} | Prodi: {doc['jenjang']} {doc['prodi']} | "
        f"Kode MK: {doc['kode_mk']} | Mata Kuliah: {doc['nama_mk']} | "
        f"Semester: {doc['semester']} | SKS: {doc['sks']} | "
        f"Versi: {doc['version']} | Efektif: {doc['effective_date']} | Seksi: {section_name}]"
    )


def build_chunk_metadata(
    doc: Dict[str, Any],
    chunk_id: str,
    chunk_idx: int,
    section_name: str,
    strategy: str,
    word_len: int,
    parent_id: str = "",
    parent_word_len: Optional[int] = None,
) -> Dict[str, Any]:
    """Metadata flat yang kompatibel dengan ChromaDB (str, int, float, bool)."""
    return {
        "chunk_id": chunk_id,
        "doc_id": doc["doc_id"],
        "parent_id": parent_id,
        "kode_fakultas": doc["kode_fakultas"],
        "fakultas": doc["fakultas"],
        "prodi": doc["prodi"],
        "jenjang": doc["jenjang"],
        "kode_mk": doc["kode_mk"],
        "nama_mk": doc["nama_mk"],
        "semester": int(doc["semester"]),
        "sks": int(doc["sks"]),
        "jenis_mk": doc["jenis_mk"],
        "tahun_rps": int(doc["tahun_rps"]) if str(doc["tahun_rps"]).isdigit() else 2026,
        "version": doc["version"],
        "revision_number": int(doc["revision_number"]),
        "published_date": doc["published_date"],
        "effective_date": doc["effective_date"],
        "effective_date_source": doc.get("effective_date_source", ""),
        "source_url": doc["source_url"],
        "source_local_path": doc["source_local_path"],
        "section": section_name,
        "chunk_strategy": strategy,
        "chunk_index": int(chunk_idx),
        "word_count": int(word_len),
        "parent_word_count": int(parent_word_len if parent_word_len is not None else word_len),
    }


def sliding_word_windows(text: str, chunk_size: int, overlap: int) -> List[str]:
    """Potong teks berdasarkan jendela kata tetap dengan overlap."""
    words = text.split()
    if not words:
        return []
    step = max(1, chunk_size - overlap)
    windows: List[str] = []
    for start in range(0, len(words), step):
        slice_words = words[start : start + chunk_size]
        if len(slice_words) < 15 and windows:
            windows[-1] = windows[-1] + " " + " ".join(slice_words)
            break
        windows.append(" ".join(slice_words))
        if start + chunk_size >= len(words):
            break
    return windows


def split_section_preserving_lines(
    section_text: str,
    max_words: int = 180,
    overlap_words: int = 30,
) -> List[str]:
    """Memecah seksi RPS pada batas baris dengan tetap menjaga ukuran maksimal kata."""
    lines = [ln.strip() for ln in section_text.splitlines() if ln.strip()]
    chunks: List[str] = []
    current_lines: List[str] = []
    current_count = 0

    for line in lines:
        line_words = line.split()
        if current_count + len(line_words) > max_words and current_lines:
            chunk_str = "\n".join(current_lines)
            chunks.append(chunk_str)
            tail_words = chunk_str.split()[-overlap_words:] if overlap_words > 0 else []
            current_lines = [" ".join(tail_words)] if tail_words else []
            current_count = len(tail_words)

        if len(line_words) > max_words:
            for sub in sliding_word_windows(line, max_words, overlap_words):
                chunks.append(sub)
            current_lines = []
            current_count = 0
        else:
            current_lines.append(line)
            current_count += len(line_words)

    if current_lines:
        chunks.append("\n".join(current_lines))
    return chunks


def _build_hierarchical_pieces(
    doc: Dict[str, Any],
    parent_max_words: int = 400,
    parent_overlap_words: int = 50,
    child_max_words: int = 100,
    child_overlap_words: int = 20,
) -> List[Tuple[str, str, str, str]]:
    """
    Bangun pasangan (section_name, child_body, parent_id, parent_full_text)
    untuk strategi parent-child hierarchical chunking.
    """
    parent_blocks: List[Tuple[str, str]] = []
    for sec_name in PREFERRED_SECTION_ORDER:
        sec_content = doc.get("sections", {}).get(sec_name, "").strip()
        if not sec_content:
            continue
        for p_body in split_section_preserving_lines(
            sec_content,
            max_words=parent_max_words,
            overlap_words=parent_overlap_words,
        ):
            parent_blocks.append((sec_name, p_body))

    if not parent_blocks:
        for p_body in sliding_word_windows(
            doc["core_text"],
            chunk_size=parent_max_words,
            overlap=parent_overlap_words,
        ):
            parent_blocks.append(("full_core", p_body))

    pieces: List[Tuple[str, str, str, str]] = []
    for p_idx, (sec_name, p_body) in enumerate(parent_blocks):
        parent_id = f"{doc['doc_id']}__parent__{p_idx:03d}"
        header = format_context_header(doc, sec_name)
        parent_full_text = f"{header}\n{p_body.strip()}"

        child_bodies = split_section_preserving_lines(
            p_body,
            max_words=child_max_words,
            overlap_words=child_overlap_words,
        )
        if not child_bodies:
            child_bodies = [p_body]

        for child_body in child_bodies:
            pieces.append((sec_name, child_body, parent_id, parent_full_text))

    return pieces


def generate_chunks_for_corpus(
    corpus: List[Dict[str, Any]],
    strategy: str,
) -> List[Dict[str, Any]]:
    """Bangun daftar chunk terdeduplikasi beserta contextual header dan metadata."""
    all_chunks: List[Dict[str, Any]] = []
    seen_chunk_hashes = set()

    for doc in corpus:
        c_idx = 0
        raw_pieces: List[Tuple[str, str, str, Optional[str]]] = []

        if strategy == "fixed_small":
            raw_pieces = [
                ("full_core", w, "", None)
                for w in sliding_word_windows(doc["core_text"], chunk_size=120, overlap=25)
            ]
        elif strategy == "fixed_large":
            raw_pieces = [
                ("full_core", w, "", None)
                for w in sliding_word_windows(doc["core_text"], chunk_size=250, overlap=50)
            ]
        elif strategy == "section_aware":
            for sec_name in PREFERRED_SECTION_ORDER:
                sec_content = doc.get("sections", {}).get(sec_name, "").strip()
                if not sec_content:
                    continue
                for piece in split_section_preserving_lines(
                    sec_content, max_words=180, overlap_words=30
                ):
                    raw_pieces.append((sec_name, piece, "", None))
            if not raw_pieces:
                raw_pieces = [
                    ("full_core", w, "", None)
                    for w in sliding_word_windows(doc["core_text"], chunk_size=180, overlap=30)
                ]
        elif strategy == "hierarchical":
            raw_pieces = [
                (sec_name, child_body, parent_id, parent_full_text)
                for sec_name, child_body, parent_id, parent_full_text in _build_hierarchical_pieces(doc)
            ]
        else:
            raise ValueError(f"Strategi chunking tidak dikenal: {strategy}")

        for sec_name, body_text, parent_id, parent_full_text in raw_pieces:
            norm_body = re.sub(r"\s+", " ", body_text).strip()
            if len(norm_body.split()) < 8:
                continue
            chunk_sig = hashlib.md5(
                f"{doc['doc_id']}::{parent_id}::{norm_body.lower()}".encode("utf-8")
            ).hexdigest()
            if chunk_sig in seen_chunk_hashes:
                continue
            seen_chunk_hashes.add(chunk_sig)

            header = format_context_header(doc, sec_name)
            full_chunk_text = f"{header}\n{body_text.strip()}"
            chunk_id = f"{doc['doc_id']}__{strategy}__{c_idx:03d}"
            word_len = len(body_text.split())
            parent_word_len = len(parent_full_text.split()) if parent_full_text else len(full_chunk_text.split())

            meta = build_chunk_metadata(
                doc=doc,
                chunk_id=chunk_id,
                chunk_idx=c_idx,
                section_name=sec_name,
                strategy=strategy,
                word_len=word_len,
                parent_id=parent_id,
                parent_word_len=parent_word_len,
            )
            chunk_rec: Dict[str, Any] = {
                "chunk_id": chunk_id,
                "doc_id": doc["doc_id"],
                "text": full_chunk_text,
                "raw_body": body_text.strip(),
                "metadata": meta,
            }
            if parent_id and parent_full_text:
                chunk_rec["parent_id"] = parent_id
                chunk_rec["parent_text"] = parent_full_text

            all_chunks.append(chunk_rec)
            c_idx += 1

    return all_chunks


def compute_chunk_texts_sha256(chunks: List[Dict[str, Any]]) -> str:
    """Content hash chunk yang tidak bergantung pada urutan atau metadata path."""
    return compute_records_sha256(
        chunks,
        fields=("chunk_id", "text"),
        sort_key="chunk_id",
    )


def estimate_chunks_store_mb(chunks: List[Dict[str, Any]]) -> float:
    """Estimasi ukuran penyimpanan JSONL chunk dalam MB."""
    if not chunks:
        return 0.0
    total_bytes = sum(len(json.dumps(c, ensure_ascii=False).encode("utf-8")) + 1 for c in chunks)
    return round(total_bytes / (1024.0 * 1024.0), 4)


def summarize_chunk_stats(
    chunks_by_strategy: Dict[str, List[Dict[str, Any]]],
    num_docs: int,
    strategies: Sequence[str] = DEFAULT_CHUNKING_STRATEGIES,
    embedding_dim: int = 384,
) -> Tuple[List[Dict[str, Any]], pd.DataFrame]:
    """Hitung ringkasan statistik jumlah, panjang chunk/parent, dan estimasi ukuran indeks per strategi."""
    rows: List[Dict[str, Any]] = []
    for strat in strategies:
        if strat not in chunks_by_strategy:
            continue
        ch_list = chunks_by_strategy[strat]
        lengths = [c["metadata"]["word_count"] for c in ch_list] if ch_list else [0]
        parent_lengths = [
            c["metadata"].get("parent_word_count", c["metadata"]["word_count"])
            for c in ch_list
        ] if ch_list else [0]
        chunk_store_mb = estimate_chunks_store_mb(ch_list)
        est_vector_mb = round((len(ch_list) * embedding_dim * 4) / (1024.0 * 1024.0), 4)

        rows.append(
            {
                "strategy": strat,
                "num_docs": num_docs,
                "total_chunks": len(ch_list),
                "avg_chunks_per_doc": round(len(ch_list) / max(1, num_docs), 2),
                "avg_words_per_chunk": round(float(np.mean(lengths)), 1),
                "avg_parent_words": round(float(np.mean(parent_lengths)), 1),
                "median_words": round(float(np.median(lengths)), 1),
                "min_words": int(np.min(lengths)),
                "max_words": int(np.max(lengths)),
                "chunk_store_mb": chunk_store_mb,
                "chunk_texts_sha256": compute_chunk_texts_sha256(ch_list),
                "est_vector_mb": est_vector_mb,
            }
        )
    return rows, pd.DataFrame(rows)


def save_chunks(chunks: List[Dict[str, Any]], output_path: Union[str, Path]) -> Path:
    """Simpan daftar chunk ke file JSONL."""
    return write_jsonl(chunks, output_path)


def load_chunks(input_path: Union[str, Path]) -> List[Dict[str, Any]]:
    """Muat daftar chunk dari file JSONL."""
    return read_jsonl(input_path)
