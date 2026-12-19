"""Pembangunan korpus terstruktur, deduplikasi multi-level, dan source register."""

from __future__ import annotations

import hashlib
import re
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple, Union

import pandas as pd
from tqdm.auto import tqdm

from siram.ingestion.extractor import (
    extract_rps_metadata_and_sections,
    extract_text_from_pdf,
    normalize_rps_text,
)
from siram.ingestion.pii import redact_path, scrub_text
from siram.io_utils import (
    compute_file_sha256,
    compute_records_sha256,
    read_jsonl,
    write_json,
    write_jsonl,
)


def compute_word_shingles(text: str, k: int = 5) -> Set[str]:
    """Hitung himpunan word k-grams untuk deteksi near-duplicate."""
    tokens = re.findall(r"[a-z0-9]+", text.lower())
    if len(tokens) < k:
        return {" ".join(tokens)} if tokens else set()
    return {" ".join(tokens[i : i + k]) for i in range(len(tokens) - k + 1)}


def jaccard_similarity(set_a: Set[str], set_b: Set[str]) -> float:
    """Hitung kemiripan Jaccard antara dua himpunan."""
    if not set_a or not set_b:
        return 0.0
    inter = len(set_a.intersection(set_b))
    union = len(set_a.union(set_b))
    return inter / union if union > 0 else 0.0


def build_structured_corpus(
    df_input: pd.DataFrame,
    near_dup_threshold: float = 0.92,
    show_progress: bool = True,
    scrub_pii: bool = True,
    path_map: Optional[Dict[str, str]] = None,
) -> Tuple[List[Dict[str, Any]], Dict[str, int]]:
    """Ekstrak, normalisasi, dan deduplikasi 3 lapis (versi, exact hash, near-dup) dokumen RPS.

    Dengan `scrub_pii=True` (default), NIP, email, dan telepon berkata kunci pada teks
    disamarkan sebelum metadata, hash, dan shingle dihitung; NIP-Base64 pada path file
    diganti token `redacted-<sha8>`. `path_map` (opsional) diisi `{path_bersih: path_asli}`
    agar tim tetap dapat menelusuri file sumber tanpa menyimpannya di korpus.
    """
    raw_extracted: List[Dict[str, Any]] = []
    stats = {
        "total_input": len(df_input),
        "extraction_failed": 0,
        "version_duplicates_removed": 0,
        "exact_duplicates_removed": 0,
        "near_duplicates_removed": 0,
        "final_corpus_count": 0,
        "pii_docs_nip": 0,
        "pii_docs_email": 0,
        "pii_docs_phone": 0,
        "pii_paths_redacted": 0,
    }

    iterator = df_input.iterrows()
    if show_progress:
        iterator = tqdm(iterator, total=len(df_input), desc="Ekstraksi & Normalisasi PDF")

    for _, row in iterator:
        row_dict = row.to_dict()
        pdf_path = row_dict["resolved_pdf_path"]
        try:
            raw_text, num_pages = extract_text_from_pdf(pdf_path)
            norm_text = normalize_rps_text(raw_text)
            if len(norm_text.split()) < 20:
                stats["extraction_failed"] += 1
                continue
            if scrub_pii:
                norm_text, pii_counts = scrub_text(norm_text)
                stats["pii_docs_nip"] += int(pii_counts["nip"] > 0)
                stats["pii_docs_email"] += int(pii_counts["email"] > 0)
                stats["pii_docs_phone"] += int(pii_counts["phone"] > 0)
            parsed = extract_rps_metadata_and_sections(norm_text, row_dict)
        except Exception:
            stats["extraction_failed"] += 1
            continue

        kode_mk = parsed["kode_mk"]
        nama_mk = parsed["nama_mk"]
        fak_slug = re.sub(r"[^a-z0-9]+", "_", row_dict["kode_fakultas"].lower()).strip("_")
        prodi_slug = re.sub(r"[^a-z0-9]+", "_", row_dict["prodi"].lower()).strip("_")
        jenjang_slug = re.sub(r"[^a-z0-9]+", "_", row_dict["jenjang"].lower()).strip("_")
        mk_slug = re.sub(
            r"[^a-z0-9]+",
            "_",
            (kode_mk if kode_mk != "NOKODE" else nama_mk).lower(),
        ).strip("_")
        doc_id = f"{fak_slug}_{jenjang_slug}_{prodi_slug}_{mk_slug}"
        content_hash = hashlib.sha256(parsed["core_text"].encode("utf-8")).hexdigest()

        local_pdf_path = str(row_dict["local_pdf_path"])
        source_url = str(row_dict.get("url_detail_mk") or local_pdf_path)
        s3_key = str(row_dict.get("s3_key", "") or "")
        if scrub_pii:
            clean_local, map_local = redact_path(local_pdf_path)
            clean_url, _ = redact_path(source_url)
            clean_s3, _ = redact_path(s3_key)
            if map_local:
                stats["pii_paths_redacted"] += 1
                if path_map is not None:
                    path_map[clean_local] = local_pdf_path
            local_pdf_path, source_url, s3_key = clean_local, clean_url, clean_s3

        raw_extracted.append(
            {
                "doc_id": doc_id,
                "kode_fakultas": row_dict["kode_fakultas"],
                "fakultas": row_dict["fakultas"],
                "prodi": row_dict["prodi"],
                "jenjang": row_dict["jenjang"],
                "kode_mk": kode_mk,
                "nama_mk": nama_mk,
                "sks": parsed["sks"],
                "semester": parsed["semester"],
                "jenis_mk": parsed["jenis_mk"],
                "dosen_pengembang": parsed["dosen_pengembang"],
                "kaprodi": parsed["kaprodi"],
                "source_local_path": local_pdf_path,
                "source_url": source_url,
                "source_s3_key": s3_key,
                "tahun_rps": parsed["tahun_rps"],
                "version": parsed["version"],
                "revision_number": parsed["revision_number"],
                "created_date": parsed["created_date"],
                "published_date": parsed["published_date"],
                "effective_date": parsed["effective_date"],
                "effective_date_source": parsed["effective_date_source"],
                "num_pages": num_pages,
                "word_count": len(parsed["core_text"].split()),
                "content_hash": content_hash,
                "sections": parsed["sections"],
                "core_text": parsed["core_text"],
                "full_normalized_text": norm_text,
            }
        )

    # 1. Deduplikasi versi mata kuliah (ambil versi terbaru per doc_id)
    by_doc_id: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for doc in raw_extracted:
        by_doc_id[doc["doc_id"]].append(doc)

    version_deduped: List[Dict[str, Any]] = []
    for doc_id in sorted(by_doc_id.keys()):
        group = by_doc_id[doc_id]
        if len(group) > 1:
            group.sort(
                key=lambda x: (
                    x["tahun_rps"],
                    x["published_date"],
                    x["revision_number"],
                    x["word_count"],
                ),
                reverse=True,
            )
            stats["version_duplicates_removed"] += len(group) - 1
        version_deduped.append(group[0])

    # 2. Exact content hash deduplication
    seen_hashes: Set[str] = set()
    exact_deduped: List[Dict[str, Any]] = []
    for doc in version_deduped:
        if doc["content_hash"] in seen_hashes:
            stats["exact_duplicates_removed"] += 1
            continue
        seen_hashes.add(doc["content_hash"])
        exact_deduped.append(doc)

    # 3. Near-duplicate detection (5-gram Jaccard dalam prodi yang sama)
    final_corpus: List[Dict[str, Any]] = []
    shingles_by_prodi: Dict[str, List[Tuple[str, Set[str]]]] = defaultdict(list)

    for doc in exact_deduped:
        prodi_key = f"{doc['kode_fakultas']}|{doc['prodi']}"
        shingles = compute_word_shingles(doc["core_text"], k=5)
        is_near_dup = any(
            jaccard_similarity(shingles, existing_sh) >= near_dup_threshold
            for _, existing_sh in shingles_by_prodi[prodi_key]
        )
        if is_near_dup:
            stats["near_duplicates_removed"] += 1
            continue
        shingles_by_prodi[prodi_key].append((doc["doc_id"], shingles))
        final_corpus.append(doc)

    # Urutkan deterministik agar SHA-256 corpus_structured.jsonl reproducible lintas OS
    final_corpus.sort(key=lambda d: d["doc_id"])
    stats["final_corpus_count"] = len(final_corpus)
    return final_corpus, stats


CORPUS_CONTENT_HASH_FIELDS: Tuple[str, ...] = (
    "doc_id",
    "content_hash",
    "version",
    "effective_date",
    "kode_mk",
    "nama_mk",
    "prodi",
    "jenjang",
    "word_count",
)


def compute_corpus_content_sha256(corpus_docs: List[Dict[str, Any]]) -> str:
    """Content hash korpus yang tidak bergantung pada path absolut/relatif."""
    return compute_records_sha256(
        corpus_docs,
        fields=CORPUS_CONTENT_HASH_FIELDS,
        sort_key="doc_id",
    )


def build_source_register(
    corpus_docs: List[Dict[str, Any]],
    corpus_path: Union[str, Path],
    dataset_root: Union[str, Path],
    dedup_stats: Dict[str, int],
    use_sample: bool = False,
    sample_size: Optional[int] = None,
    random_seed: int = 42,
    source_origin: str = "OCW UNS (https://ocw.uns.ac.id)",
    license_note: str = "Dokumen RPS akademik publik Universitas Sebelas Maret untuk riset & pendidikan.",
) -> Dict[str, Any]:
    """Bangun source register terverifikasi (hash korpus, asal sumber, versi, dan daftar dokumen)."""
    corpus_file = Path(corpus_path)
    corpus_file_sha256 = compute_file_sha256(corpus_file) if corpus_file.exists() else ""
    corpus_content_sha256 = compute_corpus_content_sha256(corpus_docs)

    faculty_counts = dict(sorted(Counter(d["kode_fakultas"] for d in corpus_docs).items()))
    prodi_set = {(d["kode_fakultas"], d["jenjang"], d["prodi"]) for d in corpus_docs}
    version_counts = dict(sorted(Counter(d["version"] for d in corpus_docs).items()))

    doc_entries = [
        {
            "doc_id": d["doc_id"],
            "kode_fakultas": d["kode_fakultas"],
            "prodi": d["prodi"],
            "jenjang": d["jenjang"],
            "kode_mk": d["kode_mk"],
            "nama_mk": d["nama_mk"],
            "version": d["version"],
            "published_date": d["published_date"],
            "effective_date": d["effective_date"],
            "source_url": d["source_url"],
            "source_local_path": d["source_local_path"],
            "content_hash": d["content_hash"],
            "word_count": d["word_count"],
        }
        for d in sorted(corpus_docs, key=lambda x: x["doc_id"])
    ]

    return {
        "schema_version": "1.0",
        "generated_at": datetime.now().isoformat(),
        "source_origin": source_origin,
        "license_note": license_note,
        "dataset_root": str(dataset_root),
        "corpus_file": corpus_file.name,
        "corpus_sha256": corpus_file_sha256,
        "corpus_file_sha256": corpus_file_sha256,
        "corpus_content_sha256": corpus_content_sha256,
        "hash_algorithm": "sha256",
        "sampling_config": {
            "use_sample": use_sample,
            "sample_size": sample_size if use_sample else None,
            "random_seed": random_seed,
        },
        "deduplication_stats": dedup_stats,
        "summary": {
            "total_documents": len(corpus_docs),
            "total_faculties": len(faculty_counts),
            "total_prodi": len(prodi_set),
            "faculty_distribution": faculty_counts,
            "version_distribution": version_counts,
        },
        "documents": doc_entries,
    }


def save_source_register(
    register: Dict[str, Any],
    output_path: Union[str, Path],
) -> Path:
    """Simpan source register ke file JSON."""
    return write_json(register, output_path)


def save_corpus(corpus_docs: List[Dict[str, Any]], output_path: Union[str, Path]) -> Path:
    """Simpan korpus terstruktur ke file JSONL."""
    return write_jsonl(corpus_docs, output_path)


def load_corpus(input_path: Union[str, Path]) -> List[Dict[str, Any]]:
    """Muat korpus terstruktur dari file JSONL."""
    return read_jsonl(input_path)
