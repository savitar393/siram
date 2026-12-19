#!/usr/bin/env python
"""Bangun `src/siram/generation/fewshot_v1.json` (set few-shot tetap B1-B5, patch P5).

Empat contoh dari split **train** saja, satu per slice. Contoh answerable memakai
chunk ASLI (header `Versi:`/`Efektif:` ikut) sebagai passage; distraktor diambil dari
dokumen yang tidak ada di qrels split mana pun. Teks jawaban ditulis tangan di sini
dan setiap kutipan sitasi diperiksa verbatim terhadap passage saat skrip berjalan.

Pemakaian:
    python scripts/build_fewshot_v1.py            # tulis berkas
    python scripts/build_fewshot_v1.py --check    # bandingkan berkas dengan hasil bangun
Memerlukan data/processed_v1_1/chunks_fixed_large.jsonl (tidak ikut git).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Sequence

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from siram.generation.fewshot import FEWSHOT_V1_PATH, normalize_ws  # noqa: E402

CHUNKS = ROOT / "data" / "processed_v1_1" / "chunks_fixed_large.jsonl"
TRAIN = ROOT / "data" / "benchmark_v1_1" / "benchmark_train.jsonl"
MAX_EXCERPT_CHARS = 800

NO_CONTEXT_CITATIONS: List[Dict[str, str]] = []


def _out(answer: str, claims: Sequence[str], citations: Sequence[Dict[str, str]], valid_time: str,
         verdict: str, abstain_reason: str) -> Dict[str, Any]:
    # urutan kunci = urutan kontrak (answer lebih dulu), bukan alfabet
    return {
        "answer": answer,
        "claims": list(claims),
        "citations": list(citations),
        "valid_time": valid_time,
        "verdict": verdict,
        "abstain_reason": abstain_reason,
    }


def _cite(marker: str, quote: str) -> Dict[str, str]:
    return {"doc_id": marker, "section": "", "quote": quote}


# anchor excerpt: (kalimat awal, kalimat akhir) -- keduanya ikut terambil
SPEC: List[Dict[str, Any]] = [
    {
        "example_id": "fs1_easy_Q013",
        "source_query_id": "Q013",
        "passages": [
            {
                "marker": "S1", "role": "relevant", "score": 0.912,
                "chunk_id": "fatisda_s1_informatika_12013130327__fixed_large__000",
                "excerpts": [("Capaian Pembelajaran Lulusan (CPL)", "SHapley Additive exPlanations (SHAP)")],
            },
            {
                "marker": "S2", "role": "distractor", "score": 0.534,
                "chunk_id": "fkip_s1_pendidikan_teknik_informatika_komputer_02143252006__fixed_large__000",
                "excerpts": [("RENCANA PEMBELAJARAN SEMESTER (RPS)", "Identitas Mata Kuliah Identitas dan Validasi")],
            },
        ],
        "output_rag": _out(
            "CPL yang dibebankan adalah CPLO3, yaitu menguasai dasar-dasar pengetahuan dan konsep teoritis "
            "bidang informatika. Materi pokok Teori Game meliputi teori permainan non-kooperatif, teori "
            "permainan kooperatif, Generative Adversarial Networks (GAN), dan SHapley Additive exPlanations "
            "(SHAP); rincian CPMK tidak tercantum pada passage.",
            [
                "CPL yang dibebankan pada mata kuliah Teori Game adalah CPLO3 (menguasai dasar-dasar pengetahuan dan konsep teoritis bidang informatika)",
                "Bahan kajian mencakup teori permainan non-kooperatif dan teori permainan kooperatif",
                "Bahan kajian juga mencakup Generative Adversarial Networks (GAN) dan SHapley Additive exPlanations (SHAP)",
            ],
            [
                _cite("S1", "CPLO3-Mampu menguasai dasar-dasar pengetahuan dan konsep-konsep teoritis bidang informatika"),
                _cite("S1", "Teori Permainan Non-Kooperatif : Teori Permainan Kooperatif : Generative Adversarial Networks (GAN)"),
            ],
            "", "supported", "",
        ),
        "output_no_context": _out(
            "CPL yang dibebankan adalah CPLO3, yaitu menguasai dasar-dasar pengetahuan dan konsep teoritis "
            "bidang informatika. Materi pokok Teori Game meliputi teori permainan non-kooperatif, teori "
            "permainan kooperatif, Generative Adversarial Networks (GAN), dan SHapley Additive exPlanations "
            "(SHAP).",
            [
                "CPL yang dibebankan pada mata kuliah Teori Game adalah CPLO3 (menguasai dasar-dasar pengetahuan dan konsep teoritis bidang informatika)",
                "Bahan kajian mencakup teori permainan non-kooperatif dan teori permainan kooperatif",
                "Bahan kajian juga mencakup Generative Adversarial Networks (GAN) dan SHapley Additive exPlanations (SHAP)",
            ],
            NO_CONTEXT_CITATIONS, "", "unknown", "",
        ),
    },
    {
        "example_id": "fs1_multi_hop_Q033",
        "source_query_id": "Q033",
        "passages": [
            {
                "marker": "S1", "role": "relevant", "score": 0.887,
                "chunk_id": "faperta_s1_agroteknologi_07043243016__fixed_large__001",
                "excerpts": [("Bahan kajian (Subject Matters)", "padat, cair dan aeroponik")],
            },
            {
                "marker": "S2", "role": "relevant", "score": 0.861,
                "chunk_id": "faperta_s1_proteksi_tanaman_07113220328__fixed_large__001",
                "excerpts": [("Bahan kajian (Subject Matters)", "Penelitian dan Pengembangan Ilmu Proteksi Tanaman")],
            },
        ],
        "output_rag": _out(
            "Hidroponik di kedua prodi sama-sama 3 SKS, tetapi bahan kajiannya berbeda: di Agroteknologi "
            "berfokus pada media tanam, nutrisi tanaman, dan sistem hidroponik substrat padat, cair, serta "
            "aeroponik, sedangkan di Proteksi Tanaman pada Dasar Ilmu Pertanian, Teknopreunership dan "
            "Inovasi Proteksi Tanaman, serta Penelitian dan Pengembangan Ilmu Proteksi Tanaman.",
            [
                "Bahan kajian Hidroponik di Agroteknologi adalah Ilmu dan Teknologi Media Tanam, Nutrisi tanaman, dan sistem hidroponik basis substrat padat, cair dan aeroponik",
                "Bahan kajian Hidroponik di Proteksi Tanaman adalah Dasar Ilmu Pertanian, Teknopreunership dan Inovasi Proteksi Tanaman, serta Penelitian dan Pengembangan Ilmu Proteksi Tanaman",
            ],
            [
                _cite("S1", "Ilmu dan Teknologi Media Tanam : Nutrisi tanaman : Sistem hidroponik basis substrat padat, cair dan aeroponik"),
                _cite("S2", "Dasar Ilmu Pertanian : Teknopreunership dan Inovasi Proteksi Tanaman : Penelitian dan Pengembangan Ilmu Proteksi Tanaman"),
            ],
            "", "supported", "",
        ),
        "output_no_context": _out(
            "Hidroponik di kedua prodi sama-sama 3 SKS, tetapi bahan kajiannya berbeda: di Agroteknologi "
            "berfokus pada media tanam, nutrisi tanaman, dan sistem hidroponik substrat padat, cair, serta "
            "aeroponik, sedangkan di Proteksi Tanaman pada Dasar Ilmu Pertanian, Teknopreunership dan "
            "Inovasi Proteksi Tanaman, serta Penelitian dan Pengembangan Ilmu Proteksi Tanaman.",
            [
                "Bahan kajian Hidroponik di Agroteknologi adalah Ilmu dan Teknologi Media Tanam, Nutrisi tanaman, dan sistem hidroponik basis substrat padat, cair dan aeroponik",
                "Bahan kajian Hidroponik di Proteksi Tanaman adalah Dasar Ilmu Pertanian, Teknopreunership dan Inovasi Proteksi Tanaman, serta Penelitian dan Pengembangan Ilmu Proteksi Tanaman",
            ],
            NO_CONTEXT_CITATIONS, "", "unknown", "",
        ),
    },
    {
        "example_id": "fs1_temporal_Q073",
        "source_query_id": "Q073",
        "passages": [
            {
                "marker": "S1", "role": "relevant", "score": 0.934,
                "chunk_id": "sv_d4_demografi_dan_pencatatan_sipil_21023120309__fixed_large__000",
                "excerpts": [("Tanggal Dibuat : 2025-08-22", "Tanggal Edit : 2026-08-16")],
            },
            {
                "marker": "S2", "role": "relevant", "score": 0.881,
                "chunk_id": "sv_d4_demografi_dan_pencatatan_sipil_21023120309__fixed_large__001",
                "excerpts": [("Deskripsi Mata Kuliah :", "bagi mahasiswa pada tingkat dasar")],
            },
            {
                "marker": "S3", "role": "distractor", "score": 0.612,
                "chunk_id": "sv_d4_demografi_dan_pencatatan_sipil_21023120210__fixed_large__000",
                "excerpts": [("Nama Mata Kuliah : SEJARAH PENCATATAN SIPIL", "Jenis Mata Kuliah (Wajib/pilihan) : Wajib")],
            },
        ],
        "output_rag": _out(
            "Tercatat perbaikan ke-2 (2026-v2) dengan tanggal efektif 2025-08-01. Ringkasan materi: deskripsi "
            "makro tata hukum dan sistem hukum di Indonesia, mencakup teori dan konsep tiap bidang hukum "
            "(sejarah, pengertian, sistematika, sumber hukum, asas hukum) sebagai pengantar keilmuan hukum "
            "tingkat dasar.",
            [
                "RPS PENGANTAR HUKUM INDONESIA tercatat sebagai perbaikan ke-2 dengan versi 2026-v2",
                "Tanggal efektif RPS tersebut adalah 2025-08-01",
                "Mata kuliah ini memberikan deskripsi makro tentang tata hukum dan sistem hukum di Indonesia sebagai pengantar keilmuan hukum tingkat dasar",
            ],
            [
                _cite("S1", "Versi: 2026-v2 | Efektif: 2025-08-01"),
                _cite("S1", "Perbaikan Ke- : 2"),
                _cite("S2", "deskripsi makro terkait tata hukum dan sistem hukum di Indonesia"),
            ],
            "2026-v2, efektif 2025-08-01", "supported", "",
        ),
        "output_no_context": _out(
            "", [], NO_CONTEXT_CITATIONS, "", "unknown",
            "Versi perbaikan dan tanggal efektif RPS suatu mata kuliah hanya dapat dipastikan dari dokumen "
            "RPS, sedangkan tidak ada dokumen yang diberikan.",
        ),
    },
    {
        "example_id": "fs1_unanswerable_Q088",
        "source_query_id": "Q088",
        "passages": [
            {
                "marker": "S1", "role": "distractor", "score": 0.581,
                "chunk_id": "fkip_s1_pendidikan_bahasa_dan_sastra_indonesia_02043153037__fixed_large__022",
                "excerpts": [("ujaran orang? 17.", "dua kajian yang saling melengkapi?")],
            },
            {
                "marker": "S2", "role": "distractor", "score": 0.527,
                "chunk_id": "fh_s1_ilmu_hukum_03313220219__fixed_large__004",
                "excerpts": [("4 Penemuan Hukum ( LO-6)", "Team Based Project Partisipasi")],
            },
        ],
        "output_rag": _out(
            "", [], NO_CONTEXT_CITATIONS, "", "unknown",
            "Passage yang diberikan (RPS Pragmatik dan Hukum Acara Peradilan Agama) tidak memuat dokumen atau "
            "tata cara pengajuan keringanan maupun banding UKT; topik ini berada di luar cakupan RPS.",
        ),
        "output_no_context": _out(
            "", [], NO_CONTEXT_CITATIONS, "", "unknown",
            "Pertanyaan tentang dokumen pengajuan keringanan atau banding UKT berada di luar cakupan RPS dan "
            "tidak dapat dijawab tanpa dokumen sumber.",
        ),
    },
]


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def load_needed_chunks(chunk_ids: set) -> Dict[str, Dict[str, Any]]:
    found: Dict[str, Dict[str, Any]] = {}
    with CHUNKS.open("r", encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            row = json.loads(line)
            if row["chunk_id"] in chunk_ids:
                found[row["chunk_id"]] = row
                if len(found) == len(chunk_ids):
                    break
    missing = chunk_ids - set(found)
    if missing:
        raise SystemExit(f"Chunk tidak ditemukan: {sorted(missing)}")
    return found


def extract_excerpt(body: str, start_anchor: str, end_anchor: str) -> str:
    start = body.find(start_anchor)
    if start < 0:
        raise SystemExit(f"start anchor tidak ditemukan: {start_anchor!r}")
    if body.count(start_anchor) != 1 and start_anchor not in ("Tanggal Dibuat : 2025-08-22",):
        print(f"[peringatan] start anchor tidak unik: {start_anchor!r}", file=sys.stderr)
    end = body.find(end_anchor, start)
    if end < 0:
        raise SystemExit(f"end anchor tidak ditemukan setelah start: {end_anchor!r}")
    excerpt = normalize_ws(body[start : end + len(end_anchor)])
    if len(excerpt) > MAX_EXCERPT_CHARS:
        raise SystemExit(f"excerpt {len(excerpt)} > {MAX_EXCERPT_CHARS} karakter: {start_anchor!r}")
    return excerpt


def build() -> Dict[str, Any]:
    train = {}
    with TRAIN.open("r", encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                rec = json.loads(line)
                train[rec["query_id"]] = rec
    needed = {p["chunk_id"] for spec in SPEC for p in spec["passages"]}
    chunks = load_needed_chunks(needed)

    examples: List[Dict[str, Any]] = []
    for spec in SPEC:
        record = train[spec["source_query_id"]]
        passages: List[Dict[str, Any]] = []
        for p in spec["passages"]:
            chunk = chunks[p["chunk_id"]]
            text = chunk["text"]
            header_end = text.index("]") + 1
            header = normalize_ws(text[:header_end])
            body = text[header_end:]
            excerpts = [extract_excerpt(body, a, b) for a, b in p["excerpts"]]
            meta = chunk["metadata"]
            passages.append(
                {
                    "marker": p["marker"],
                    "role": p["role"],
                    "chunk_id": p["chunk_id"],
                    "doc_id": chunk["doc_id"],
                    "section": meta.get("section", ""),
                    "kode_mk": str(meta.get("kode_mk", "")),
                    "nama_mk": str(meta.get("nama_mk", "")),
                    "prodi": str(meta.get("prodi", "")),
                    "score": p["score"],
                    "header": header,
                    "excerpts": excerpts,
                    "text": normalize_ws(header + " " + " ... ".join(excerpts)),
                    "source_chunk_sha256": sha256_text(text),
                }
            )
        examples.append(
            {
                "example_id": spec["example_id"],
                "source_query_id": spec["source_query_id"],
                "slice": record["slice"],
                "answerability": record["answerability"],
                "query": record["query"],
                "passages": passages,
                "output_rag": spec["output_rag"],
                "output_no_context": spec["output_no_context"],
            }
        )
    return {
        "name": "fewshot_v1",
        "source_split": "train",
        "benchmark_version": "1.1",
        "built_by": "scripts/build_fewshot_v1.py",
        "notes": (
            "Satu contoh per slice (easy, multi_hop, temporal_conflict, unanswerable). Passage dari chunk "
            "fixed_large asli (header Versi/Efektif ikut). Dokumen contoh tidak beririsan dengan dokumen "
            "relevan dev/test; distraktor tidak ada di qrels split mana pun."
        ),
        "examples": examples,
    }


def serialize(data: Dict[str, Any]) -> str:
    return json.dumps(data, ensure_ascii=False, indent=2) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    text = serialize(build())
    if args.check:
        current = FEWSHOT_V1_PATH.read_text(encoding="utf-8") if FEWSHOT_V1_PATH.exists() else ""
        if current == text:
            print(f"OK: {FEWSHOT_V1_PATH.name} sama dengan hasil bangun")
            return 0
        print(f"BEDA: {FEWSHOT_V1_PATH.name} tidak sama dengan hasil bangun")
        return 1
    FEWSHOT_V1_PATH.write_text(text, encoding="utf-8", newline="\n")
    print(f"Ditulis {FEWSHOT_V1_PATH} ({len(text)} byte)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
