"""Pembangunan dan baca/tulis benchmark query evaluasi Information Retrieval."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Dict, List, Union

from siram.io_utils import read_jsonl, write_jsonl
from siram.retrieval.sparse import tokenize_rps_query_and_doc


def extract_distinctive_phrases(text: str, max_words: int = 14) -> str:
    """Mengekstrak frasa deskriptif dari isi seksi RPS tanpa membocorkan kode MK secara langsung."""
    cleaned = re.sub(r"Capaian\s+Pembelajaran.*?:", " ", text, flags=re.I)
    cleaned = re.sub(r"Deskripsi\s+Mata\s+Kuliah\s*:?", " ", cleaned, flags=re.I)
    cleaned = re.sub(r"Bahan\s+kajian.*?:?", " ", cleaned, flags=re.I)
    sentences = [s.strip() for s in re.split(r"[\.\n;]+", cleaned) if len(s.split()) >= 6]
    if not sentences:
        words = cleaned.split()[:max_words]
        return " ".join(words)
    sentences.sort(key=lambda s: len(set(tokenize_rps_query_and_doc(s))), reverse=True)
    chosen_words = sentences[0].split()[:max_words]
    return " ".join(chosen_words)


def build_ir_benchmark_queries(
    corpus: List[Dict[str, Any]],
    max_queries: int = 60,
) -> List[Dict[str, Any]]:
    """Membangun benchmark evaluasi IR multi-kategori beserta ground-truth doc_id dan metadata filter."""
    queries: List[Dict[str, Any]] = []
    q_idx = 1

    for doc in corpus:
        sec = doc.get("sections", {})

        desc_text = sec.get("deskripsi_bahan_kajian", "") or sec.get("cpl_cpmk", "")
        if desc_text:
            phrase = extract_distinctive_phrases(desc_text, max_words=12)
            if len(phrase.split()) >= 4:
                queries.append(
                    {
                        "query_id": f"Q{q_idx:03d}",
                        "query_type": "deskripsi_materi",
                        "query": f"Mata kuliah yang membahas {phrase}",
                        "relevant_doc_ids": [doc["doc_id"]],
                        "target_section": "deskripsi_bahan_kajian",
                        "filters": {
                            "kode_fakultas": doc["kode_fakultas"],
                            "prodi": doc["prodi"],
                        },
                    }
                )
                q_idx += 1

        plan_text = sec.get("rencana_pembelajaran", "") or sec.get("penilaian_referensi", "")
        if plan_text:
            phrase_plan = extract_distinctive_phrases(plan_text, max_words=12)
            if len(phrase_plan.split()) >= 4:
                first_word_mk = doc["nama_mk"].split()[0] if doc.get("nama_mk") else ""
                queries.append(
                    {
                        "query_id": f"Q{q_idx:03d}",
                        "query_type": "rencana_dan_referensi",
                        "query": f"Rencana pembelajaran dan referensi terkait {phrase_plan} pada {first_word_mk}",
                        "relevant_doc_ids": [doc["doc_id"]],
                        "target_section": "rencana_pembelajaran",
                        "filters": {
                            "kode_fakultas": doc["kode_fakultas"],
                            "prodi": doc["prodi"],
                        },
                    }
                )
                q_idx += 1

        if len(queries) >= max_queries:
            break

    return queries[:max_queries]


def save_benchmark_queries(
    queries: List[Dict[str, Any]],
    output_path: Union[str, Path],
) -> Path:
    """Simpan benchmark queries ke file JSONL."""
    return write_jsonl(queries, output_path)


def load_benchmark_queries(input_path: Union[str, Path]) -> List[Dict[str, Any]]:
    """Muat benchmark queries dari file JSONL."""
    return read_jsonl(input_path)
