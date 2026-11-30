"""Tooling Fase 1: kurasi benchmark (>=100 query), pooling blind 2 annotator, adjudication, dan split lock."""

from __future__ import annotations

import csv
import json
import random
import re
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

from siram.ingestion.corpus import compute_word_shingles, jaccard_similarity
from siram.io_utils import compute_file_sha256, read_json, read_jsonl, write_json, write_jsonl
from siram.retrieval.sparse import BM25SparseRetriever

ANNOTATION_RULE_VERSION = "1.0"
VALID_SLICES = ("easy", "multi_hop", "temporal_conflict", "unanswerable")
VALID_ANSWERABILITY = ("answerable", "unanswerable")
VALID_RELEVANCE_LEVELS = (0, 1, 2)

ANNOTATION_GUIDELINE: Dict[str, Any] = {
    "annotation_rule_version": ANNOTATION_RULE_VERSION,
    "blind_protocol": "Dua annotator menilai lembar kerja secara terpisah tanpa melihat label satu sama lain.",
    "answerability_labels": {
        "answerable": "Pertanyaan dapat dijawab berdasarkan dokumen RPS UNS yang tersedia.",
        "unanswerable": "Pertanyaan di luar cakupan korpus RPS UNS atau tidak memiliki bukti pendukung.",
    },
    "relevance_scale": {
        "0": "Tidak relevan terhadap pertanyaan.",
        "1": "Relevan sebagian (konteks pendukung, parsial untuk multi-hop, atau versi lama).",
        "2": "Relevan penuh / bukti utama yang langsung menjawab pertanyaan.",
    },
    "instructions": [
        "Isi `answerability` secara konsisten untuk seluruh baris dengan `query_id` yang sama.",
        "Isi `relevance_level` dengan 0, 1, atau 2 untuk setiap kandidat passage.",
        "Jika `relevance_level` bernilai 1 atau 2, salin 1 kalimat bukti dari `passage_snippet` ke `evidence_span`.",
        "Isi `gold_answer` ringkas (1-2 kalimat) minimal pada baris utama per query (atau alasan abstain bila unanswerable).",
    ],
}

DEFAULT_UNANSWERABLE_TEMPLATES: List[str] = [
    "Berapa besaran tarif UKT golongan 5 untuk program studi Informatika UNS tahun 2026?",
    "Bagaimana prosedur pengajuan beasiswa KIP-Kuliah dan jadwal pencairannya di UNS?",
    "Apa syarat pendaftaran wisuda periode Mei 2026 dan biaya toga di UNS?",
    "Bagaimana cara mengurus cuti akademik dan surat aktif kuliah di sistem SIAKAD UNS?",
    "Apa aturan parkir kendaraan bermotor di area Gedung F FMIPA UNS?",
    "Berapa biaya sewa kamar asrama mahasiswa UNS per semester untuk mahasiswa baru?",
    "Kapan jadwal libur semester ganjil dan cuti bersama kalender akademik UNS 2026/2027?",
    "Siapa nama Rektor dan Wakil Rektor Bidang Akademik UNS periode 2024 sampai 2029?",
    "Apa syarat nilai minimal TOEFL atau EAP untuk mendaftar ujian skripsi di seluruh fakultas UNS?",
    "Bagaimana tata cara peminjaman buku dan denda keterlambatan di Perpustakaan Pusat UNS?",
    "Berapa kuota penerimaan jalur SNBP dan SNBT untuk prodi Kedokteran UNS tahun 2026?",
    "Bagaimana syarat pengajuan konversi nilai program Magang MSIB ke SKS di luar RPS?",
    "Apa saja dokumen yang dibutuhkan untuk mengajukan keringanan atau banding UKT di UNS?",
    "Dimana lokasi poliklinik layanan kesehatan gratis bagi mahasiswa aktif UNS?",
    "Bagaimana ketentuan sanksi plagiarisme skripsi dalam Peraturan Rektor UNS terbaru?",
    "Apakah mahasiswa S1 UNS diperbolehkan mengambil mata kuliah lintas universitas di ITB?",
    "Bagaimana prosedur pengajuan surat izin penelitian ke instansi eksternal dari fakultas?",
    "Berapa batas maksimal masa studi mahasiswa program Diploma 3 dan Sarjana di UNS?",
    "Apa persyaratan pendaftaran program KKN Tematik internasional UNS tahun 2026?",
    "Bagaimana cara mendaftar ulang akun SSO UNS yang terkunci atau lupa kata sandi?",
    "Apakah tersedia layanan bus kampus gratis antar kampus Kentingan dan Kleco UNS?",
    "Berapa minimal IPK untuk bisa mengambil beban 24 SKS pada semester berikutnya di UNS?",
    "Apa syarat kelulusan predikat Cum Laude (Dengan Pujian) bagi lulusan Sarjana UNS?",
    "Bagaimana mekanisme banding nilai akhir mata kuliah apabila terjadi kesalahan input di SIAKAD?",
    "Apa daftar peralatan laboratorium yang wajib dibeli secara mandiri oleh mahasiswa baru Kedokteran?",
    "Berapa besaran insentif publikasi jurnal Scopus bagi mahasiswa pascasarjana UNS?",
    "Bagaimana jadwal operasional kantin dan koperasi mahasiswa di lingkungan kampus Kentingan?",
    "Apakah mahasiswa semester 1 wajib mengikuti program asrama atau mentoring keagamaan di UNS?",
    "Bagaimana prosedur pindah program studi antar fakultas di lingkungan UNS?",
    "Apa ketentuan pakaian resmi saat mengikuti sidang pendadaran tugas akhir di UNS?",
]

DRAFT_FIELDNAMES = [
    "query_id",
    "slice",
    "query",
    "fakultas_hint",
    "prodi_hint",
    "seed_doc_ids",
    "draft_notes",
]

ANNOTATION_FIELDNAMES = [
    "item_id",
    "query_id",
    "slice",
    "query",
    "rank_pool",
    "doc_id",
    "version",
    "effective_date",
    "kode_fakultas",
    "prodi",
    "jenjang",
    "kode_mk",
    "nama_mk",
    "section",
    "passage_snippet",
    "answerability",
    "relevance_level",
    "evidence_span",
    "gold_answer",
    "annotator_note",
]

DISAGREEMENT_FIELDNAMES = [
    "item_id",
    "query_id",
    "slice",
    "query",
    "doc_id",
    "version",
    "effective_date",
    "kode_fakultas",
    "prodi",
    "kode_mk",
    "nama_mk",
    "section",
    "passage_full",
    "gold_answer",
    "conflict_fields",
    "answerability_A",
    "answerability_B",
    "relevance_A",
    "relevance_B",
    "evidence_span_A",
    "evidence_span_B",
    "gold_answer_A",
    "gold_answer_B",
    "note_A",
    "note_B",
    "final_answerability",
    "final_relevance_level",
    "final_evidence_span",
    "final_gold_answer",
    "resolution_note",
]


def _write_csv(rows: List[Dict[str, Any]], fieldnames: Sequence[str], path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: row.get(k, "") for k in fieldnames})
    return path


def _read_csv(path: Path) -> List[Dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def _round_robin_pick(
    docs: List[Dict[str, Any]],
    count: int,
    rng: random.Random,
    exclude_ids: Optional[set] = None,
) -> List[Dict[str, Any]]:
    """Pilih dokumen secara merata lintas fakultas."""
    excluded = exclude_ids or set()
    by_fak: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for d in docs:
        if d["doc_id"] not in excluded:
            by_fak[d["kode_fakultas"]].append(d)

    faks = sorted(by_fak.keys())
    for fk in faks:
        rng.shuffle(by_fak[fk])

    picked: List[Dict[str, Any]] = []
    while len(picked) < count and faks:
        next_faks = []
        for fk in faks:
            if by_fak[fk] and len(picked) < count:
                picked.append(by_fak[fk].pop())
            if by_fak[fk]:
                next_faks.append(fk)
        faks = next_faks
    return picked


def generate_query_draft(
    source_register_path: Union[str, Path],
    output_csv_path: Union[str, Path],
    n_easy: int = 40,
    n_multi_hop: int = 30,
    n_temporal: int = 25,
    n_unanswerable: int = 25,
    seed: int = 42,
) -> List[Dict[str, Any]]:
    """
    Bangun draf awal queries_draft.csv lintas 4 slice (easy, multi_hop, temporal_conflict, unanswerable)
    dari source_register.json untuk direview & diperbaiki manusia sebelum pooling blind.
    """
    register = read_json(source_register_path)
    docs: List[Dict[str, Any]] = register.get("documents", [])
    if not docs:
        raise ValueError(f"Tidak ada daftar dokumen pada '{source_register_path}'.")

    rng = random.Random(seed)
    rows: List[Dict[str, Any]] = []
    used_easy_ids: set = set()
    q_counter = 1

    # 1. Easy (single-hop lintas fakultas)
    easy_templates = [
        "Apa capaian pembelajaran (CPL/CPMK) utama dan materi pokok pada mata kuliah {nama_mk} di {jenjang} {prodi} ({kode_fakultas})?",
        "Jelaskan deskripsi mata kuliah, bahan kajian, dan referensi utama untuk {nama_mk} pada prodi {jenjang} {prodi}.",
        "Berapa bobot SKS, semester pelaksanaan, dan topik rencana pembelajaran mingguan untuk mata kuliah {nama_mk} ({kode_mk}) di {prodi}?",
        "Apa saja komponen penilaian dan buku referensi yang digunakan pada mata kuliah {nama_mk} di {kode_fakultas}?",
    ]
    easy_docs = _round_robin_pick(docs, n_easy, rng)
    for idx, d in enumerate(easy_docs):
        used_easy_ids.add(d["doc_id"])
        tpl = easy_templates[idx % len(easy_templates)]
        rows.append(
            {
                "query_id": f"Q{q_counter:03d}",
                "slice": "easy",
                "query": tpl.format(**d),
                "fakultas_hint": d["kode_fakultas"],
                "prodi_hint": d["prodi"],
                "seed_doc_ids": d["doc_id"],
                "draft_notes": f"Review/parafrase agar natural | versi={d['version']}, efektif={d['effective_date']}",
            }
        )
        q_counter += 1

    # 2. Multi-hop (pasangan 2 MK dalam prodi yang sama atau nama MK sama lintas prodi)
    by_prodi: Dict[Tuple[str, str], List[Dict[str, Any]]] = defaultdict(list)
    for d in docs:
        if d["doc_id"] not in used_easy_ids:
            by_prodi[(d["kode_fakultas"], d["prodi"])].append(d)

    multi_candidates: List[Tuple[Dict[str, Any], Dict[str, Any], str]] = []
    prodi_keys = sorted(by_prodi.keys())
    rng.shuffle(prodi_keys)
    for key in prodi_keys:
        grp = by_prodi[key]
        if len(grp) >= 2:
            rng.shuffle(grp)
            multi_candidates.append((grp[0], grp[1], "same_prodi_comparison"))

    by_course_name: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for d in docs:
        norm_name = re.sub(r"\s+", " ", d["nama_mk"]).strip().lower()
        if len(norm_name) >= 6:
            by_course_name[norm_name].append(d)
    for norm_name in sorted(by_course_name.keys()):
        grp = by_course_name[norm_name]
        distinct_prodi = {g["prodi"]: g for g in grp}
        if len(distinct_prodi) >= 2:
            pair = list(distinct_prodi.values())[:2]
            multi_candidates.append((pair[0], pair[1], "cross_prodi_same_course"))

    rng.shuffle(multi_candidates)
    for d1, d2, kind in multi_candidates[:n_multi_hop]:
        if kind == "cross_prodi_same_course":
            q_text = (
                f"Bandingkan fokus bahan kajian atau capaian pembelajaran mata kuliah {d1['nama_mk']} "
                f"antara prodi {d1['jenjang']} {d1['prodi']} ({d1['kode_fakultas']}) dan "
                f"{d2['jenjang']} {d2['prodi']} ({d2['kode_fakultas']})."
            )
            fak_hint = ""
            prodi_hint = ""
        else:
            q_text = (
                f"Bagaimana perbedaan fokus materi dan capaian pembelajaran antara mata kuliah "
                f"{d1['nama_mk']} dan {d2['nama_mk']} pada prodi {d1['jenjang']} {d1['prodi']} ({d1['kode_fakultas']})?"
            )
            fak_hint = d1["kode_fakultas"]
            prodi_hint = d1["prodi"]

        rows.append(
            {
                "query_id": f"Q{q_counter:03d}",
                "slice": "multi_hop",
                "query": q_text,
                "fakultas_hint": fak_hint,
                "prodi_hint": prodi_hint,
                "seed_doc_ids": f"{d1['doc_id']}|{d2['doc_id']}",
                "draft_notes": f"Multi-hop ({kind}); pastikan butuh bukti dari 2 dokumen.",
            }
        )
        q_counter += 1

    # 3. Temporal / Version Conflict (dokumen versi lama <2025, revisi tinggi, atau beda tanggal efektif)
    older_docs = [d for d in docs if str(d.get("effective_date", ""))[:4] in ("2021", "2022", "2023", "2024")]
    high_rev_docs = [
        d for d in docs if re.search(r"-v([2-9]|\d{2,})$", str(d.get("version", "")))
    ]
    temporal_pool = _round_robin_pick(older_docs, n_temporal // 2, rng) + _round_robin_pick(
        high_rev_docs,
        n_temporal - (n_temporal // 2),
        rng,
        exclude_ids={d["doc_id"] for d in older_docs[: n_temporal // 2]},
    )
    if len(temporal_pool) < n_temporal:
        extra = _round_robin_pick(
            docs,
            n_temporal - len(temporal_pool),
            rng,
            exclude_ids={d["doc_id"] for d in temporal_pool},
        )
        temporal_pool.extend(extra)

    for idx, d in enumerate(temporal_pool[:n_temporal]):
        if idx % 2 == 0:
            q_text = (
                f"Apa versi perbaikan RPS dan tanggal efektif yang tercatat untuk mata kuliah "
                f"{d['nama_mk']} di prodi {d['jenjang']} {d['prodi']} ({d['kode_fakultas']}), "
                f"serta apa ringkasan materinya pada versi tersebut?"
            )
        else:
            q_text = (
                f"Apakah mata kuliah {d['nama_mk']} di {d['jenjang']} {d['prodi']} sudah memiliki RPS "
                f"efektif tahun 2026, atau masih berlaku versi sebelumnya? Sebutkan tanggal efektif dan versinya."
            )
        rows.append(
            {
                "query_id": f"Q{q_counter:03d}",
                "slice": "temporal_conflict",
                "query": q_text,
                "fakultas_hint": d["kode_fakultas"],
                "prodi_hint": d["prodi"],
                "seed_doc_ids": d["doc_id"],
                "draft_notes": f"Temporal/versi | tercatat version={d['version']}, effective_date={d['effective_date']}",
            }
        )
        q_counter += 1

    # 4. Unanswerable (out-of-scope, tidak ada bukti di korpus RPS)
    unans_list = list(DEFAULT_UNANSWERABLE_TEMPLATES)
    for idx in range(n_unanswerable):
        q_text = (
            unans_list[idx]
            if idx < len(unans_list)
            else f"[ISI PERTANYAAN OUT-OF-SCOPE #{idx + 1} YANG TIDAK ADA DI KORPUS RPS UNS]"
        )
        rows.append(
            {
                "query_id": f"Q{q_counter:03d}",
                "slice": "unanswerable",
                "query": q_text,
                "fakultas_hint": "",
                "prodi_hint": "",
                "seed_doc_ids": "",
                "draft_notes": "Harus abstain (unanswerable); pastikan memang tidak ada bukti di RPS.",
            }
        )
        q_counter += 1

    _write_csv(rows, DRAFT_FIELDNAMES, Path(output_csv_path))
    return rows


def _build_section_chunks_from_corpus(corpus_docs: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Buat unit passage ringkas per seksi langsung dari corpus_structured.jsonl untuk pooling BM25."""
    chunks: List[Dict[str, Any]] = []
    for doc in corpus_docs:
        sections = doc.get("sections", {})
        sec_items = list(sections.items()) if sections else [("full_core", doc.get("core_text", ""))]
        for idx, (sec_name, sec_text) in enumerate(sec_items):
            if not sec_text or not sec_text.strip():
                continue
            header = (
                f"[{doc['kode_fakultas']} | {doc['jenjang']} {doc['prodi']} | "
                f"{doc['kode_mk']} - {doc['nama_mk']} | {doc['version']} | {sec_name}]"
            )
            chunks.append(
                {
                    "chunk_id": f"{doc['doc_id']}__pool__{idx:02d}",
                    "doc_id": doc["doc_id"],
                    "text": f"{header}\n{sec_text.strip()[:2500]}",
                    "raw_body": sec_text.strip()[:2500],
                    "metadata": {
                        "doc_id": doc["doc_id"],
                        "kode_fakultas": doc["kode_fakultas"],
                        "prodi": doc["prodi"],
                        "jenjang": doc["jenjang"],
                        "kode_mk": doc["kode_mk"],
                        "nama_mk": doc["nama_mk"],
                        "version": doc["version"],
                        "effective_date": doc["effective_date"],
                        "section": sec_name,
                    },
                }
            )
    return chunks


def _truncate_snippet(text: str, max_chars: int = 800) -> str:
    clean = re.sub(r"\s+", " ", text or "").strip()
    if len(clean) <= max_chars:
        return clean
    return clean[: max_chars - 3].rstrip() + "..."


def build_blind_annotation_worksheets(
    draft_csv_path: Union[str, Path],
    output_dir: Union[str, Path],
    corpus_path: Optional[Union[str, Path]] = None,
    chunks_path: Optional[Union[str, Path]] = None,
    top_k: int = 3,
    snippet_chars: int = 800,
) -> Dict[str, Any]:
    """
    Lakukan pooling top-k kandidat passage per query (menggunakan BM25) dan ekspor
    dua lembar kerja blind identik (`annotator_A.csv` dan `annotator_B.csv`) tanpa label/skor.
    """
    draft_rows = _read_csv(Path(draft_csv_path))
    if not draft_rows:
        raise ValueError(f"File draf query kosong: '{draft_csv_path}'.")

    if chunks_path and Path(chunks_path).exists():
        pool_chunks = read_jsonl(chunks_path)
    elif corpus_path and Path(corpus_path).exists():
        corpus_docs = read_jsonl(corpus_path)
        pool_chunks = _build_section_chunks_from_corpus(corpus_docs)
    else:
        raise FileNotFoundError(
            "Diperlukan `chunks_path` atau `corpus_path` yang valid untuk menjalankan pooling kandidat."
        )

    bm25 = BM25SparseRetriever(pool_chunks)
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    worksheet_rows: List[Dict[str, Any]] = []
    item_idx = 1

    for row in draft_rows:
        qid = row["query_id"].strip()
        q_text = row["query"].strip()
        q_slice = row.get("slice", "easy").strip() or "easy"

        # Pooling tanpa bocoran seed_doc_ids: gabung hasil tanpa filter & dengan filter (jika ada hint)
        raw_hits = bm25.retrieve(q_text, top_k=top_k * 4, filters=None)

        filters: Dict[str, Any] = {}
        if row.get("fakultas_hint", "").strip():
            filters["kode_fakultas"] = row["fakultas_hint"].strip().upper()
        if row.get("prodi_hint", "").strip():
            filters["prodi"] = row["prodi_hint"].strip()
        if filters:
            filtered_hits = bm25.retrieve(q_text, top_k=top_k * 2, filters=filters)
            combined_hits = filtered_hits + raw_hits
        else:
            combined_hits = raw_hits

        # Dedup per doc_id agar annotator mendapat kandidat dokumen yang beragam
        selected_hits: List[Dict[str, Any]] = []
        seen_docs = set()
        for hit in combined_hits:
            did = hit["doc_id"]
            if did in seen_docs:
                continue
            seen_docs.add(did)
            selected_hits.append(hit)
            if len(selected_hits) >= top_k:
                break

        if not selected_hits:
            worksheet_rows.append(
                {
                    "item_id": f"ITEM_{item_idx:04d}",
                    "query_id": qid,
                    "slice": q_slice,
                    "query": q_text,
                    "rank_pool": 0,
                    "doc_id": "",
                    "version": "",
                    "effective_date": "",
                    "kode_fakultas": "",
                    "prodi": "",
                    "jenjang": "",
                    "kode_mk": "",
                    "nama_mk": "",
                    "section": "",
                    "passage_snippet": "(Tidak ada kandidat ditemukan)",
                    "answerability": "",
                    "relevance_level": "",
                    "evidence_span": "",
                    "gold_answer": "",
                    "annotator_note": "",
                }
            )
            item_idx += 1
            continue

        for rank_i, hit in enumerate(selected_hits, start=1):
            m = hit["metadata"]
            worksheet_rows.append(
                {
                    "item_id": f"ITEM_{item_idx:04d}",
                    "query_id": qid,
                    "slice": q_slice,
                    "query": q_text,
                    "rank_pool": rank_i,
                    "doc_id": m.get("doc_id", hit["doc_id"]),
                    "version": m.get("version", ""),
                    "effective_date": m.get("effective_date", ""),
                    "kode_fakultas": m.get("kode_fakultas", ""),
                    "prodi": m.get("prodi", ""),
                    "jenjang": m.get("jenjang", ""),
                    "kode_mk": m.get("kode_mk", ""),
                    "nama_mk": m.get("nama_mk", ""),
                    "section": m.get("section", ""),
                    "passage_snippet": _truncate_snippet(hit["text"], max_chars=snippet_chars),
                    "answerability": "",
                    "relevance_level": "",
                    "evidence_span": "",
                    "gold_answer": "",
                    "annotator_note": "",
                }
            )
            item_idx += 1

    path_a = _write_csv(worksheet_rows, ANNOTATION_FIELDNAMES, out_dir / "annotator_A.csv")
    path_b = _write_csv(worksheet_rows, ANNOTATION_FIELDNAMES, out_dir / "annotator_B.csv")
    guideline_path = write_json(ANNOTATION_GUIDELINE, out_dir / "annotation_guideline.json")

    return {
        "num_queries": len(draft_rows),
        "num_rows": len(worksheet_rows),
        "annotator_A_path": str(path_a),
        "annotator_B_path": str(path_b),
        "guideline_path": str(guideline_path),
    }


FULL_PASSAGE_FIELDNAMES = [
    "item_id",
    "query_id",
    "doc_id",
    "version",
    "effective_date",
    "kode_mk",
    "nama_mk",
    "section",
    "char_count",
    "passage_full",
]


def load_full_passages(
    worksheet_csv_path: Union[str, Path],
    corpus_path: Union[str, Path],
    item_ids: Optional[Sequence[str]] = None,
) -> List[Dict[str, Any]]:
    """
    Ambil teks seksi LENGKAP (tanpa pemotongan snippet) untuk baris worksheet anotasi.
    Hanya membaca worksheet dan korpus; tidak mengubah file apa pun.
    """
    rows = _read_csv(Path(worksheet_csv_path))
    wanted = {i.strip() for i in item_ids} if item_ids else None
    if wanted is not None:
        rows = [r for r in rows if r["item_id"].strip() in wanted]
        missing = wanted - {r["item_id"].strip() for r in rows}
        if missing:
            raise ValueError(f"item_id tidak ditemukan di worksheet: {sorted(missing)}")

    rows = [r for r in rows if r.get("doc_id", "").strip()]
    needed_docs = {r["doc_id"].strip() for r in rows}
    docs: Dict[str, Dict[str, Any]] = {}
    with Path(corpus_path).open("r", encoding="utf-8") as f:
        for line in f:
            if not needed_docs - set(docs):
                break
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            if rec["doc_id"] in needed_docs:
                docs[rec["doc_id"]] = {
                    "sections": rec.get("sections", {}),
                    "core_text": rec.get("core_text", ""),
                }

    result: List[Dict[str, Any]] = []
    for r in rows:
        doc = docs.get(r["doc_id"].strip())
        if doc is None:
            text = "(dokumen tidak ditemukan di korpus)"
        else:
            sec = r.get("section", "").strip()
            text = doc["sections"].get(sec) or doc["core_text"]
        result.append(
            {
                "item_id": r["item_id"].strip(),
                "query_id": r["query_id"].strip(),
                "doc_id": r["doc_id"].strip(),
                "version": r.get("version", ""),
                "effective_date": r.get("effective_date", ""),
                "kode_mk": r.get("kode_mk", ""),
                "nama_mk": r.get("nama_mk", ""),
                "section": r.get("section", ""),
                "char_count": len(text),
                "passage_full": text,
            }
        )
    return result


def export_full_passages_csv(
    worksheet_csv_path: Union[str, Path],
    corpus_path: Union[str, Path],
    output_csv_path: Union[str, Path],
) -> Path:
    """Ekspor teks seksi lengkap semua baris worksheet ke satu CSV terpisah (worksheet tidak disentuh)."""
    passages = load_full_passages(worksheet_csv_path, corpus_path)
    return _write_csv(passages, FULL_PASSAGE_FIELDNAMES, Path(output_csv_path))


def compute_cohens_kappa(
    labels_a: Sequence[Any],
    labels_b: Sequence[Any],
    categories: Optional[Sequence[Any]] = None,
) -> float:
    """Hitung Cohen's Kappa unweighted untuk dua annotator."""
    if len(labels_a) != len(labels_b):
        raise ValueError("Panjang label annotator A dan B harus sama.")
    n = len(labels_a)
    if n == 0:
        return 0.0

    cats = list(categories) if categories is not None else sorted(set(labels_a) | set(labels_b))
    p_o = sum(1 for a, b in zip(labels_a, labels_b) if a == b) / n
    count_a = Counter(labels_a)
    count_b = Counter(labels_b)
    p_e = sum((count_a[c] / n) * (count_b[c] / n) for c in cats)

    if abs(1.0 - p_e) < 1e-12:
        return 1.0 if abs(p_o - 1.0) < 1e-12 else 0.0
    return round((p_o - p_e) / (1.0 - p_e), 4)


def compute_weighted_kappa(
    labels_a: Sequence[int],
    labels_b: Sequence[int],
    categories: Sequence[int] = VALID_RELEVANCE_LEVELS,
) -> float:
    """Hitung Quadratic Weighted Cohen's Kappa untuk skala relevansi ordinal (0, 1, 2)."""
    if len(labels_a) != len(labels_b):
        raise ValueError("Panjang label annotator A dan B harus sama.")
    n = len(labels_a)
    if n == 0:
        return 0.0

    cats = list(categories)
    k = len(cats)
    if k < 2:
        return 1.0
    idx_map = {c: i for i, c in enumerate(cats)}

    obs = [[0.0] * k for _ in range(k)]
    hist_a = [0.0] * k
    hist_b = [0.0] * k
    for a, b in zip(labels_a, labels_b):
        ia, ib = idx_map[a], idx_map[b]
        obs[ia][ib] += 1.0
        hist_a[ia] += 1.0
        hist_b[ib] += 1.0

    num = 0.0
    den = 0.0
    denom_scale = float((k - 1) ** 2)
    for i in range(k):
        for j in range(k):
            w = ((i - j) ** 2) / denom_scale
            exp_ij = (hist_a[i] * hist_b[j]) / n
            num += w * obs[i][j]
            den += w * exp_ij

    if den < 1e-12:
        return 1.0 if num < 1e-12 else 0.0
    return round(1.0 - (num / den), 4)


def _parse_answerability(val: str, item_id: str, who: str) -> str:
    norm = (val or "").strip().lower()
    if norm not in VALID_ANSWERABILITY:
        raise ValueError(
            f"Nilai `answerability` tidak valid pada {item_id} ({who}): '{val}'. "
            f"Harus salah satu dari {VALID_ANSWERABILITY}."
        )
    return norm


def _parse_relevance(val: str, item_id: str, who: str) -> int:
    raw = (val or "").strip()
    if raw not in ("0", "1", "2"):
        raise ValueError(
            f"Nilai `relevance_level` tidak valid pada {item_id} ({who}): '{val}'. Harus 0, 1, atau 2."
        )
    return int(raw)


def adjudicate_annotations(
    annotator_a_csv: Union[str, Path],
    annotator_b_csv: Union[str, Path],
    output_dir: Union[str, Path],
) -> Dict[str, Any]:
    """
    Bandingkan hasil anotasi blind A vs B, hitung Cohen's Kappa, simpan item sepakat
    ke `agreed_annotations.jsonl`, dan ekspor konflik ke `disagreement_log.csv`.
    """
    rows_a = _read_csv(Path(annotator_a_csv))
    rows_b = _read_csv(Path(annotator_b_csv))
    if not rows_a or not rows_b:
        raise ValueError("File annotator A atau B kosong.")

    def index_gold_answers(rows):
        # Gold answers belong to queries, not individual candidate passages.
        by_query = defaultdict(list)
        for row in rows:
            qid = row["query_id"].strip()
            gold = (row.get("gold_answer") or "").strip()
            if gold and gold not in by_query[qid]:
                by_query[qid].append(gold)
        return {qid: "\n".join(values) for qid, values in by_query.items()}

    gold_by_query_a = index_gold_answers(rows_a)
    gold_by_query_b = index_gold_answers(rows_b)

    map_a = {r["item_id"].strip(): r for r in rows_a}
    map_b = {r["item_id"].strip(): r for r in rows_b}
    if len(map_a) != len(rows_a) or len(map_b) != len(rows_b) or "" in map_a or "" in map_b:
        raise ValueError("item_id kosong atau duplikat pada file anotasi.")
    if set(map_a.keys()) != set(map_b.keys()):
        missing_in_b = sorted(set(map_a.keys()) - set(map_b.keys()))
        missing_in_a = sorted(set(map_b.keys()) - set(map_a.keys()))
        raise ValueError(
            f"Daftar item_id antara annotator A dan B tidak identik. "
            f"Hilang di B: {missing_in_b[:5]}, Hilang di A: {missing_in_a[:5]}"
        )

    ans_a_list: List[str] = []
    ans_b_list: List[str] = []
    rel_a_list: List[int] = []
    rel_b_list: List[int] = []

    query_ans_a: Dict[str, str] = {}
    query_ans_b: Dict[str, str] = {}

    agreed_items: List[Dict[str, Any]] = []
    disagreement_rows: List[Dict[str, Any]] = []

    for item_id in sorted(map_a.keys()):
        ra = map_a[item_id]
        rb = map_b[item_id]
        ans_a = _parse_answerability(ra.get("answerability", ""), item_id, "annotator_A")
        ans_b = _parse_answerability(rb.get("answerability", ""), item_id, "annotator_B")
        rel_a = _parse_relevance(ra.get("relevance_level", ""), item_id, "annotator_A")
        rel_b = _parse_relevance(rb.get("relevance_level", ""), item_id, "annotator_B")

        ans_a_list.append(ans_a)
        ans_b_list.append(ans_b)
        rel_a_list.append(rel_a)
        rel_b_list.append(rel_b)

        qid = ra["query_id"].strip()
        if not qid or any(
            (ra.get(key) or "").strip() != (rb.get(key) or "").strip()
            for key in ("query_id", "doc_id", "version", "section")
        ):
            raise ValueError(f"Metadata kandidat A/B tidak cocok pada {item_id}.")
        if qid not in query_ans_a:
            query_ans_a[qid] = ans_a
        if qid not in query_ans_b:
            query_ans_b[qid] = ans_b

        conflicts = []
        if ans_a != ans_b:
            conflicts.append("answerability")
        if rel_a != rel_b:
            conflicts.append("relevance_level")

        if not conflicts:
            evidence_span = ra.get("evidence_span", "").strip() or rb.get("evidence_span", "").strip()
            gold_answer = ra.get("gold_answer", "").strip() or rb.get("gold_answer", "").strip()
            agreed_items.append(
                {
                    "item_id": item_id,
                    "query_id": qid,
                    "slice": ra["slice"].strip(),
                    "query": ra["query"].strip(),
                    "doc_id": ra["doc_id"].strip(),
                    "version": ra["version"].strip(),
                    "effective_date": ra["effective_date"].strip(),
                    "kode_fakultas": ra["kode_fakultas"].strip(),
                    "prodi": ra["prodi"].strip(),
                    "jenjang": ra.get("jenjang", "").strip(),
                    "kode_mk": ra["kode_mk"].strip(),
                    "nama_mk": ra["nama_mk"].strip(),
                    "section": ra["section"].strip(),
                    "final_answerability": ans_a,
                    "final_relevance_level": rel_a,
                    "final_evidence_span": evidence_span,
                    "final_gold_answer": gold_answer,
                    "adjudicated": False,
                    "resolution_note": "",
                }
            )
        else:
            gold_a = (ra.get("gold_answer") or "").strip() or gold_by_query_a.get(qid, "")
            gold_b = (rb.get("gold_answer") or "").strip() or gold_by_query_b.get(qid, "")
            # Prefer full text from either annotator; support older worksheets.
            full_a = (ra.get("passage_full") or "").strip()
            full_b = (rb.get("passage_full") or "").strip()
            if full_a and full_b and full_a != full_b:
                raise ValueError(f"passage_full A/B tidak cocok pada {item_id}.")
            passage = (full_a or full_b
                       or (ra.get("passage_snippet") or "").strip()
                       or (rb.get("passage_snippet") or "").strip())
            gold = gold_a or gold_b
            if not passage or not gold:
                missing = ", ".join(key for key, value in
                                    (("passage", passage), ("gold_answer", gold)) if not value)
                raise ValueError(f"{item_id} ({qid}): {missing} kosong pada sumber anotasi.")
            disagreement_rows.append(
                {
                    "item_id": item_id,
                    "query_id": qid,
                    "slice": ra["slice"].strip(),
                    "query": ra["query"].strip(),
                    "doc_id": ra["doc_id"].strip(),
                    "version": ra["version"].strip(),
                    "effective_date": ra["effective_date"].strip(),
                    "kode_fakultas": ra["kode_fakultas"].strip(),
                    "prodi": ra["prodi"].strip(),
                    "kode_mk": ra["kode_mk"].strip(),
                    "nama_mk": ra["nama_mk"].strip(),
                    "section": ra["section"].strip(),
                    "passage_full": passage,
                    "gold_answer": gold,
                    "conflict_fields": "|".join(conflicts),
                    "answerability_A": ans_a,
                    "answerability_B": ans_b,
                    "relevance_A": rel_a,
                    "relevance_B": rel_b,
                    "evidence_span_A": ra.get("evidence_span", "").strip(),
                    "evidence_span_B": rb.get("evidence_span", "").strip(),
                    "gold_answer_A": gold_a,
                    "gold_answer_B": gold_b,
                    "note_A": ra.get("annotator_note", "").strip(),
                    "note_B": rb.get("annotator_note", "").strip(),
                    "final_answerability": ans_a if ans_a == ans_b else "",
                    "final_relevance_level": str(rel_a) if rel_a == rel_b else "",
                    "final_evidence_span": ra.get("evidence_span", "").strip() or rb.get("evidence_span", "").strip(),
                    "final_gold_answer": gold,
                    "resolution_note": "",
                }
            )

    qids_sorted = sorted(query_ans_a.keys())
    q_ans_a_vec = [query_ans_a[q] for q in qids_sorted]
    q_ans_b_vec = [query_ans_b[q] for q in qids_sorted]

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    agreed_path = write_jsonl(agreed_items, out_dir / "agreed_annotations.jsonl")
    disagreement_path = _write_csv(disagreement_rows, DISAGREEMENT_FIELDNAMES, out_dir / "disagreement_log.csv")

    report = {
        "generated_at": datetime.now().isoformat(),
        "annotation_rule_version": ANNOTATION_RULE_VERSION,
        "total_items": len(map_a),
        "total_queries": len(qids_sorted),
        "agreed_items": len(agreed_items),
        "disagreed_items": len(disagreement_rows),
        "item_exact_agreement_rate": round(len(agreed_items) / len(map_a), 4),
        "answerability_query_agreement_rate": round(
            sum(1 for a, b in zip(q_ans_a_vec, q_ans_b_vec) if a == b) / max(1, len(qids_sorted)),
            4,
        ),
        "answerability_cohens_kappa": compute_cohens_kappa(q_ans_a_vec, q_ans_b_vec, VALID_ANSWERABILITY),
        "relevance_exact_agreement_rate": round(
            sum(1 for a, b in zip(rel_a_list, rel_b_list) if a == b) / len(rel_a_list),
            4,
        ),
        "relevance_cohens_kappa": compute_cohens_kappa(rel_a_list, rel_b_list, VALID_RELEVANCE_LEVELS),
        "relevance_quadratic_weighted_kappa": compute_weighted_kappa(
            rel_a_list, rel_b_list, VALID_RELEVANCE_LEVELS
        ),
        "agreed_path": str(agreed_path),
        "disagreement_log_path": str(disagreement_path),
    }
    write_json(report, out_dir / "agreement_report.json")
    return report


def check_query_duplicates(
    queries: List[Dict[str, Any]],
    near_dup_threshold: float = 0.80,
    shingle_k: int = 3,
) -> Dict[str, Any]:
    """Cek duplikat persis dan near-duplicate antar query (dan potensi kebocoran antar split)."""
    exact_dups: List[Tuple[str, str]] = []
    near_dups: List[Dict[str, Any]] = []

    seen_norm: Dict[str, str] = {}
    shingles: List[Tuple[str, str, set]] = []

    for q in queries:
        qid = q["query_id"]
        norm_q = re.sub(r"\s+", " ", re.sub(r"[^\w\s]", " ", q["query"].lower())).strip()
        if norm_q in seen_norm:
            exact_dups.append((seen_norm[norm_q], qid))
        else:
            seen_norm[norm_q] = qid

        sh = compute_word_shingles(norm_q, k=shingle_k)
        for prev_id, prev_split, prev_sh in shingles:
            sim = jaccard_similarity(sh, prev_sh)
            if sim >= near_dup_threshold:
                near_dups.append(
                    {
                        "query_id_1": prev_id,
                        "query_id_2": qid,
                        "split_1": prev_split,
                        "split_2": q.get("split", ""),
                        "jaccard": round(sim, 4),
                    }
                )
        shingles.append((qid, q.get("split", ""), sh))

    cross_split_leaks = [
        nd for nd in near_dups if nd["split_1"] and nd["split_2"] and nd["split_1"] != nd["split_2"]
    ]
    return {
        "total_queries_checked": len(queries),
        "near_dup_threshold": near_dup_threshold,
        "exact_duplicate_pairs": exact_dups,
        "near_duplicate_pairs": near_dups,
        "cross_split_leakage_pairs": cross_split_leaks,
        "passed": len(exact_dups) == 0 and len(cross_split_leaks) == 0,
    }


def _stratified_split_queries(
    queries: List[Dict[str, Any]],
    train_ratio: float = 0.15,
    dev_ratio: float = 0.15,
    seed: int = 42,
) -> Dict[str, List[Dict[str, Any]]]:
    """Bagi query secara berstrata menurut (slice, answerability) ke train, dev, dan locked test."""
    if train_ratio < 0 or dev_ratio < 0 or (train_ratio + dev_ratio) >= 1.0:
        raise ValueError("train_ratio + dev_ratio harus berada di rentang [0, 1).")

    rng = random.Random(seed)
    by_strata: Dict[Tuple[str, str], List[Dict[str, Any]]] = defaultdict(list)
    for q in queries:
        by_strata[(q["slice"], q["answerability"])].append(q)

    splits: Dict[str, List[Dict[str, Any]]] = {"train": [], "dev": [], "test": []}
    for key in sorted(by_strata.keys()):
        grp = list(by_strata[key])
        rng.shuffle(grp)
        n = len(grp)
        if n <= 2:
            n_train, n_dev = 0, 0
        else:
            n_train = max(1, int(round(n * train_ratio))) if train_ratio > 0 else 0
            n_dev = max(1, int(round(n * dev_ratio))) if dev_ratio > 0 else 0
            while n_train + n_dev >= n:
                if n_train >= n_dev and n_train > 0:
                    n_train -= 1
                elif n_dev > 0:
                    n_dev -= 1
                else:
                    break

        for rec in grp[:n_train]:
            rec_copy = dict(rec, split="train")
            splits["train"].append(rec_copy)
        for rec in grp[n_train : n_train + n_dev]:
            rec_copy = dict(rec, split="dev")
            splits["dev"].append(rec_copy)
        for rec in grp[n_train + n_dev :]:
            rec_copy = dict(rec, split="test")
            splits["test"].append(rec_copy)

    for sp_name in splits:
        splits[sp_name].sort(key=lambda x: x["query_id"])
    return splits


def lock_benchmark_splits(
    agreed_jsonl_path: Union[str, Path],
    disagreement_csv_path: Union[str, Path],
    output_dir: Union[str, Path],
    train_ratio: float = 0.15,
    dev_ratio: float = 0.15,
    seed: int = 42,
    near_dup_threshold: float = 0.80,
    source_register_path: Optional[Union[str, Path]] = None,
    agreement_report_path: Optional[Union[str, Path]] = None,
    allow_under_100: bool = False,
) -> Dict[str, Any]:
    """
    Gabungkan hasil anotasi sepakat + adjudication, buat qrels.jsonl, cek dedup/leakage,
    split train/dev/test, dan kunci semua artefak dengan SHA-256 pada split_manifest.json.
    """
    agreed_items = read_jsonl(agreed_jsonl_path)
    disagreement_rows = _read_csv(Path(disagreement_csv_path)) if Path(disagreement_csv_path).exists() else []

    resolved_items: List[Dict[str, Any]] = list(agreed_items)
    adjudication_log: List[Dict[str, Any]] = []

    for row in disagreement_rows:
        item_id = row["item_id"].strip()
        final_ans = _parse_answerability(row.get("final_answerability", ""), item_id, "adjudication")
        final_rel = _parse_relevance(row.get("final_relevance_level", ""), item_id, "adjudication")
        note = row.get("resolution_note", "").strip()
        if not note:
            raise ValueError(
                f"Kolom `resolution_note` wajib diisi untuk baris konflik {item_id} sebelum penguncian."
            )

        resolved_items.append(
            {
                "item_id": item_id,
                "query_id": row["query_id"].strip(),
                "slice": row["slice"].strip(),
                "query": row["query"].strip(),
                "doc_id": row["doc_id"].strip(),
                "version": row["version"].strip(),
                "effective_date": row["effective_date"].strip(),
                "kode_fakultas": row["kode_fakultas"].strip(),
                "prodi": row["prodi"].strip(),
                "jenjang": "",
                "kode_mk": row["kode_mk"].strip(),
                "nama_mk": row["nama_mk"].strip(),
                "section": row["section"].strip(),
                "final_answerability": final_ans,
                "final_relevance_level": final_rel,
                "final_evidence_span": row.get("final_evidence_span", "").strip(),
                "final_gold_answer": row.get("final_gold_answer", "").strip(),
                "adjudicated": True,
                "resolution_note": note,
            }
        )
        adjudication_log.append(
            {
                "item_id": item_id,
                "query_id": row["query_id"].strip(),
                "conflict_fields": row.get("conflict_fields", ""),
                "final_answerability": final_ans,
                "final_relevance_level": final_rel,
                "resolution_note": note,
            }
        )

    # Kelompokkan item per query_id
    by_qid: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for item in resolved_items:
        by_qid[item["query_id"]].append(item)

    qrels: List[Dict[str, Any]] = []
    queries: List[Dict[str, Any]] = []
    qrel_idx = 1

    for qid in sorted(by_qid.keys()):
        items = by_qid[qid]
        unique_ans = {it["final_answerability"] for it in items}
        if len(unique_ans) > 1:
            raise ValueError(
                f"Query {qid} memiliki `final_answerability` tidak konsisten antar baris kandidat: {sorted(unique_ans)}."
            )
        answerability = next(iter(unique_ans))
        q_slice = items[0]["slice"]
        q_text = items[0]["query"]

        relevant_doc_ids: List[str] = []
        primary_doc_ids: List[str] = []
        evidence_spans: List[str] = []
        gold_answers: List[str] = []
        target_sections: List[str] = []
        filters_faks = set()
        filters_prodis = set()

        for it in items:
            if it["doc_id"]:
                qrels.append(
                    {
                        "qrel_id": f"QREL_{qrel_idx:04d}",
                        "query_id": qid,
                        "doc_id": it["doc_id"],
                        "version": it["version"],
                        "effective_date": it["effective_date"],
                        "section": it["section"],
                        "relevance_level": int(it["final_relevance_level"]),
                        "answerability": answerability,
                        "evidence_span": it["final_evidence_span"],
                        "annotation_rule_version": ANNOTATION_RULE_VERSION,
                        "adjudicated": bool(it["adjudicated"]),
                    }
                )
                qrel_idx += 1

            rel = int(it["final_relevance_level"])
            if answerability == "answerable" and rel >= 1 and it["doc_id"]:
                if it["doc_id"] not in relevant_doc_ids:
                    relevant_doc_ids.append(it["doc_id"])
                if rel == 2 and it["doc_id"] not in primary_doc_ids:
                    primary_doc_ids.append(it["doc_id"])
                if it["final_evidence_span"] and it["final_evidence_span"] not in evidence_spans:
                    evidence_spans.append(it["final_evidence_span"])
                if it["section"] and it["section"] not in target_sections:
                    target_sections.append(it["section"])
                if it["kode_fakultas"]:
                    filters_faks.add(it["kode_fakultas"])
                if it["prodi"]:
                    filters_prodis.add(it["prodi"])
            if it["final_gold_answer"] and it["final_gold_answer"] not in gold_answers:
                gold_answers.append(it["final_gold_answer"])

        if answerability == "answerable" and not relevant_doc_ids:
            raise ValueError(
                f"Query {qid} berlabel `answerable` tetapi belum memiliki dokumen relevan (relevance_level >= 1)."
            )

        filters: Dict[str, Any] = {}
        if len(filters_faks) == 1:
            filters["kode_fakultas"] = next(iter(filters_faks))
        if len(filters_prodis) == 1:
            filters["prodi"] = next(iter(filters_prodis))

        queries.append(
            {
                "query_id": qid,
                "slice": q_slice,
                "query_type": q_slice,
                "query": q_text,
                "answerability": answerability,
                "relevant_doc_ids": relevant_doc_ids,
                "primary_doc_ids": primary_doc_ids,
                "target_section": target_sections[0] if len(target_sections) == 1 else None,
                "evidence_spans": evidence_spans,
                "gold_answer": " ".join(gold_answers).strip(),
                "filters": filters or None,
            }
        )

    if len(queries) < 100 and not allow_under_100:
        raise ValueError(
            f"Jumlah benchmark query ({len(queries)}) kurang dari syarat minimum 100 instance. "
            f"Gunakan --allow-under-100 hanya untuk uji coba internal."
        )

    splits = _stratified_split_queries(queries, train_ratio=train_ratio, dev_ratio=dev_ratio, seed=seed)
    all_with_split = splits["train"] + splits["dev"] + splits["test"]
    all_with_split.sort(key=lambda x: x["query_id"])

    dedup_audit = check_query_duplicates(all_with_split, near_dup_threshold=near_dup_threshold)

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    train_path = write_jsonl(splits["train"], out_dir / "benchmark_train.jsonl")
    dev_path = write_jsonl(splits["dev"], out_dir / "benchmark_dev.jsonl")
    test_path = write_jsonl(splits["test"], out_dir / "benchmark_test.jsonl")
    all_path = write_jsonl(all_with_split, out_dir / "benchmark_all.jsonl")
    qrels_path = write_jsonl(qrels, out_dir / "qrels.jsonl")
    adj_log_path = write_jsonl(adjudication_log, out_dir / "adjudication_resolution_log.jsonl")

    corpus_sha256 = ""
    if source_register_path and Path(source_register_path).exists():
        corpus_sha256 = str(read_json(source_register_path).get("corpus_sha256", ""))

    agreement_summary = (
        read_json(agreement_report_path)
        if (agreement_report_path and Path(agreement_report_path).exists())
        else {}
    )

    def _split_summary(recs: List[Dict[str, Any]], file_path: Path) -> Dict[str, Any]:
        return {
            "file": file_path.name,
            "sha256": compute_file_sha256(file_path),
            "count": len(recs),
            "slice_distribution": dict(sorted(Counter(r["slice"] for r in recs).items())),
            "answerability_distribution": dict(sorted(Counter(r["answerability"] for r in recs).items())),
        }

    manifest = {
        "schema_version": "1.0",
        "generated_at": datetime.now().isoformat(),
        "annotation_rule_version": ANNOTATION_RULE_VERSION,
        "corpus_sha256": corpus_sha256,
        "random_seed": seed,
        "total_queries": len(all_with_split),
        "total_qrels": len(qrels),
        "adjudicated_conflicts": len(adjudication_log),
        "files": {
            "train": _split_summary(splits["train"], train_path),
            "dev": _split_summary(splits["dev"], dev_path),
            "test": _split_summary(splits["test"], test_path),
            "all": _split_summary(all_with_split, all_path),
            "qrels": {
                "file": qrels_path.name,
                "sha256": compute_file_sha256(qrels_path),
                "count": len(qrels),
            },
            "adjudication_log": {
                "file": adj_log_path.name,
                "sha256": compute_file_sha256(adj_log_path),
                "count": len(adjudication_log),
            },
        },
        "dedup_audit": dedup_audit,
        "agreement_summary": agreement_summary,
    }
    write_json(manifest, out_dir / "split_manifest.json")
    return manifest
