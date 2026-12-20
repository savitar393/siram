"""Generator data sintetis B5 v4 dari dokumen RPS (retrieval-matched + OOD-clean + NLI gate).

Tujuan utama: menambah variasi di luar split ``train`` tanpa menyentuh dokumen
``dev/test`` maupun fakultas OOD (``FEB``, ``FH``, ``FMIPA`` untuk A4).

Perbaikan v4 (desain §4.3 / P10):
- Eksklusi fakultas OOD (``FEB``, ``FH``, ``FMIPA``) secara ketat.
- Format header chunk selaras ``chunking.py`` (v1.1) dan ``CONTEXT_FORMAT_VERSION = 2``.
- Mode retrieval-matched (``retriever=...``): tiap contoh sintetis dipasangkan
  dengan ``top_k=5`` chunk nyata dari retriever ``section_aware`` (termasuk
  distraktor, disaring bebas dev/test dan bebas OOD).
- Variasi ``unanswerable`` diperluas (>= 36 pertanyaan realistis di luar RPS).
- Cakupan ``temporal_conflict`` mencakup multi-versi, single-versi, dan polaritas
  negatif ("belum ada RPS efektif tahun ..."), dengan ``valid_time`` berformat
  ``"YYYY-vN, efektif YYYY-MM-DD"``.
- Gerbang verifikasi kutipan verbatim (<= 300 karakter) dan opsional NLI
  entailment >= 0,7 per klaim sebelum contoh disimpan.
"""

from __future__ import annotations

import hashlib
import random
import re
from dataclasses import replace
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Set, Tuple

from siram.generation.b5.data import (
    DEFAULT_OOD_FACULTIES,
    MAX_CLAIMS,
    MAX_QUOTE_CHARS,
    _body_text,
    _contains_normalized,
    _terms,
    build_training_example,
    format_doc_chunk_header,
    format_valid_time,
    normalize_ws,
    order_target_keys,
    split_sentences,
    validate_target,
)
from siram.generation.config import DEFAULT_MAX_CHARS_PER_PASSAGE
from siram.generation.nli import (
    DEFAULT_TOP_WINDOWS,
    DEFAULT_WINDOW_SENTENCES,
    NLIScorer,
    build_windows,
    rank_windows,
)
from siram.generation.rag import RetrievedPassage

_SECTION_PRIORITY = ("deskripsi_bahan_kajian", "cpl_cpmk", "penilaian_referensi", "identitas")
_HEADER_VERSION_RE = re.compile(r"Versi:[^|\]]+\|\s*Efektif:[^|\]]+")
_YEAR_RE = re.compile(r"\b(19\d{2}|20\d{2})\b")

_UNANSWERABLE_QUERIES: Tuple[str, ...] = (
    "Bagaimana tata cara peminjaman buku dan denda keterlambatan di Perpustakaan Pusat UNS?",
    "Apa saja dokumen yang dibutuhkan untuk mengajukan keringanan atau banding UKT di UNS?",
    "Di mana lokasi poliklinik layanan kesehatan gratis bagi mahasiswa aktif UNS?",
    "Berapa biaya kuliah tunggal (UKT) program studi ini pada tahun akademik 2026/2027?",
    "Siapa nama pejabat yang menjabat sebagai Rektor UNS saat ini?",
    "Bagaimana prosedur cuti akademik dan batas maksimal semester cuti di UNS?",
    "Apa jadwal ujian akhir semester dan ruang ujian untuk mata kuliah ini?",
    "Bagaimana ketentuan konversi kegiatan MBKM/MSIB menjadi SKS di luar RPS?",
    "Bagaimana cara mengurus lupa kata sandi akun SIAKAD mahasiswa UNS?",
    "Kapan batas akhir pengisian Kartu Rencana Studi (KRS) semester genap tahun ini?",
    "Berapa syarat IPK minimal untuk mendaftar beasiswa KIP-Kuliah di UNS?",
    "Bagaimana prosedur pengajuan pindah program studi lintas fakultas di UNS?",
    "Apa syarat kelulusan skor TOEFL/EAP untuk mendaftar yudisium dan wisuda UNS?",
    "Di gedung dan ruang mana perkuliahan hari Senin untuk kelas A dilaksanakan?",
    "Siapa nama dosen koordinator pengampu serta nomor telepon dan NIP-nya untuk mata kuliah ini?",
    "Berapa tarif sewa kamar per semester di Asrama Mahasiswa UNS?",
    "Bagaimana prosedur pendaftaran Kuliah Kerja Nyata (KKN) reguler dan tematik UNS?",
    "Apakah mahasiswa semester 3 boleh mengambil mata kuliah tanpa lulus prasyarat jika disetujui PA?",
    "Bagaimana mekanisme banding nilai akhir mata kuliah di portal SIAKAD setelah nilai keluar?",
    "Apa saja persyaratan pengajuan surat keterangan aktif kuliah untuk tunjangan orang tua?",
    "Kapan jadwal pelaksanaan wisuda periode mendatang di Auditorium UNS?",
    "Berapa kuota penerimaan mahasiswa baru jalur SNBP dan SNBT UNS tahun 2026?",
    "Bagaimana tata cara pengajuan drop out sukarela atau pengunduran diri mahasiswa UNS?",
    "Apakah ada subsidi kuota internet atau bantuan laptop dari universitas bagi mahasiswa?",
    "Apa saja materi pokok dan CPL pada mata kuliah Rekayasa Fusi Nuklir Terapan di UNS?",
    "Berapa SKS mata kuliah Hukum Antariksa dan Kolonisasi Mars pada prodi S1 Informatika UNS?",
    "Jelaskan rincian penilaian pada mata kuliah Alkimia Kuantum Lanjut di Fakultas Teknik UNS.",
    "Apa bahan kajian utama mata kuliah Arkeologi Bawah Laut Antarktika di FIB UNS?",
    "Bagaimana syarat pendaftaran pertukaran pelajar IISMA ke universitas mitra Eropa?",
    "Berapa denda keterlambatan pembayaran UKT per hari di sistem keuangan UNS?",
    "Di mana lokasi loket legalisir ijazah dan transkrip nilai asli di kampus Kentingan?",
    "Bagaimana aturan jam operasional dan tarif parkir motor di lingkungan kampus UNS?",
    "Apa daftar nama mahasiswa penerima penghargaan mahasiswa berprestasi UNS tahun lalu?",
    "Bagaimana prosedur peminjaman ruang auditorium untuk kegiatan organisasi kemahasiswaan?",
    "Berapa nilai rata-rata kelas dan distribusi huruf mutu A/B/C pada semester sebelumnya?",
    "Kapan jadwal libur semester ganjil dan kalender akademik resmi tahun depan diumumkan?",
)


def _doc_passage(
    doc: Mapping[str, Any],
    section: str,
    marker: str,
    rank: int,
    *,
    score: float = 1.0,
) -> Optional[RetrievedPassage]:
    body = str((doc.get("sections") or {}).get(section) or "").strip()
    if not body:
        return None
    header = format_doc_chunk_header(doc, section)
    text = body if body.startswith("[Fakultas:") else f"{header} {body}"
    return RetrievedPassage(
        marker=marker,
        chunk_id=f"{doc.get('doc_id')}__{section}__synthetic",
        doc_id=str(doc.get("doc_id", "")),
        section=section,
        kode_mk=str(doc.get("kode_mk", "")),
        nama_mk=str(doc.get("nama_mk", "")),
        prodi=str(doc.get("prodi", "")),
        score=score,
        rank=rank,
        text=text,
    )


def _quote(text: str) -> str:
    body = _body_text(text) or text
    sentence = (split_sentences(body, max_sentences=1) or [normalize_ws(body)])[0]
    quote = normalize_ws(sentence)
    if len(quote) > MAX_QUOTE_CHARS:
        cut = quote[:MAX_QUOTE_CHARS]
        if " " in cut:
            cut = cut.rsplit(" ", 1)[0]
        quote = cut.rstrip(" ,.;:")
    return quote


def _quote_header_version(text: str) -> str:
    match = _HEADER_VERSION_RE.search(str(text or ""))
    if match:
        return normalize_ws(match.group(0))
    return _quote(text)


def _quote_around(text: str, tokens: Sequence[str]) -> str:
    header_match = _HEADER_VERSION_RE.search(str(text or ""))
    if header_match:
        snippet = normalize_ws(header_match.group(0))
        if any(str(tok).strip() and str(tok).strip() in snippet for tok in tokens):
            return snippet[:MAX_QUOTE_CHARS].rstrip(" ,.;:")
    body = normalize_ws(text)
    for token in tokens:
        token = str(token or "").strip()
        if not token:
            continue
        position = body.find(token)
        if position < 0:
            continue
        start = max(0, position - 100)
        end = min(len(body), position + len(token) + 100)
        quote = body[start:end].strip()
        if len(quote) > MAX_QUOTE_CHARS:
            quote = quote[:MAX_QUOTE_CHARS].rstrip(" ,.;:")
        return quote
    return _quote(text)


def _section_answer(text: str, max_sentences: int = 2) -> str:
    cleaned = normalize_ws(_body_text(text))
    if ":" in cleaned[:120]:
        head, tail = cleaned.split(":", 1)
        if len(head.split()) <= 14 and len(tail.strip()) >= 20:
            cleaned = tail.strip()
    sentences = split_sentences(cleaned, max_sentences=max_sentences)
    return " ".join(sentences).strip()


def _target(
    answer: str,
    claims: Sequence[str],
    citations: Sequence[Dict[str, str]],
    *,
    valid_time: str = "",
) -> Dict[str, Any]:
    cleaned_answer = normalize_ws(answer)
    cleaned_claims = [normalize_ws(c) for c in claims if normalize_ws(c)][:MAX_CLAIMS]
    if not cleaned_claims and cleaned_answer:
        cleaned_claims = [cleaned_answer]
    if cleaned_claims and citations:
        quote_terms = [_terms(str(c.get("quote", ""))) for c in citations]
        aligned = []
        for claim in cleaned_claims:
            claim_terms = _terms(claim)
            if not claim_terms:
                continue
            best = max(
                (
                    len(claim_terms & terms) / len(claim_terms)
                    for terms in quote_terms
                    if terms
                ),
                default=0.0,
            )
            if best >= 0.10:
                aligned.append(claim)
        if aligned:
            cleaned_claims = aligned
    return order_target_keys(
        {
            "answer": cleaned_answer,
            "claims": cleaned_claims,
            "citations": [dict(c) for c in citations],
            "valid_time": normalize_ws(valid_time),
            "verdict": "supported" if citations else "unknown",
            "abstain_reason": "",
        }
    )


def _identity_answer(doc: Mapping[str, Any], passage_text: str) -> str:
    jenis = str(doc.get("jenis_mk") or "").strip()
    include_jenis = bool(jenis and jenis.casefold() in passage_text.casefold())
    parts = [
        f"Mata kuliah {doc.get('nama_mk', '')} ({doc.get('kode_mk', '')}) berbobot "
        f"{doc.get('sks', '')} SKS, ditawarkan pada semester {doc.get('semester', '')}"
    ]
    if include_jenis:
        parts.append(f"jenis {jenis}")
    parts.append(f"pada prodi {doc.get('prodi', '')} ({doc.get('kode_fakultas', '')}).")
    return ", ".join(parts[:-1]) + " " + parts[-1]


def _example(
    query: str,
    passages: Sequence[RetrievedPassage],
    target: Dict[str, Any],
    *,
    slice_name: str,
    synthetic_kind: str,
    max_chars_per_passage: int = DEFAULT_MAX_CHARS_PER_PASSAGE,
    extra: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    stable_hash = hashlib.sha256(query.encode("utf-8")).hexdigest()[:12]
    record = {
        "query_id": f"SYN_{synthetic_kind}_{stable_hash}",
        "slice": slice_name,
        "answerability": "answerable" if target.get("answer") else "unanswerable",
        "query": query,
    }
    metadata: Dict[str, Any] = {
        "synthetic": True,
        "synthetic_kind": synthetic_kind,
        "review_status": "auto_verified",
        "generator": "siram.generation.b5.synthetic@v4",
        "doc_ids": [p.doc_id for p in passages],
    }
    if extra:
        metadata.update(extra)
    row = build_training_example(
        record,
        passages,
        target,
        source=f"synthetic_{synthetic_kind}",
        max_chars_per_passage=max_chars_per_passage,
        extra_metadata=metadata,
    )
    row["metadata"]["query"] = query
    return row


def _eligible_docs(
    corpus: Sequence[Dict[str, Any]],
    excluded_doc_ids: Set[str],
    excluded_kode_mk: Set[str],
    excluded_faculties: Set[str],
) -> List[Dict[str, Any]]:
    eligible = []
    for doc in corpus:
        doc_id = str(doc.get("doc_id", ""))
        kode = str(doc.get("kode_mk", ""))
        fak = str(doc.get("kode_fakultas", "")).strip().upper()
        if not doc_id or doc_id in excluded_doc_ids:
            continue
        if kode and kode in excluded_kode_mk:
            continue
        if fak and fak in excluded_faculties:
            continue
        if not (doc.get("sections") or {}):
            continue
        eligible.append(doc)
    return eligible


def _easy_candidates(
    docs: Sequence[Dict[str, Any]],
    limit: int,
    *,
    exclude_kinds: Optional[Set[str]] = None,
    max_answer_words: int = 100,
) -> List[Dict[str, Any]]:
    candidates: List[Dict[str, Any]] = []
    excluded = set(exclude_kinds or ())
    kinds = ("identitas", "deskripsi_bahan_kajian", "cpl_cpmk", "penilaian_referensi")
    for index, doc in enumerate(docs):
        if len(candidates) >= limit:
            break
        kind = kinds[index % len(kinds)]
        if kind in excluded:
            continue
        passage = _doc_passage(doc, kind, "S1", 1)
        if passage is None:
            continue
        if kind == "identitas":
            answer = _identity_answer(doc, passage.text)
            query = (
                f"Apa nama, kode, bobot SKS, dan semester mata kuliah "
                f"{doc.get('nama_mk', '')} di prodi {doc.get('prodi', '')}?"
            )
            header_prefix = normalize_ws(format_doc_chunk_header(doc, kind).split(" | Seksi:", 1)[0])
            quote = header_prefix if len(header_prefix) <= MAX_QUOTE_CHARS else _quote(passage.text)
        else:
            answer = _section_answer(passage.text, max_sentences=2)
            if not answer:
                continue
            if kind == "deskripsi_bahan_kajian":
                query = (
                    f"Jelaskan deskripsi mata kuliah dan bahan kajian untuk "
                    f"{doc.get('nama_mk', '')} pada prodi {doc.get('prodi', '')}."
                )
            elif kind == "cpl_cpmk":
                query = (
                    f"Apa capaian pembelajaran (CPL/CPMK) utama mata kuliah "
                    f"{doc.get('nama_mk', '')} pada prodi {doc.get('prodi', '')}?"
                )
            else:
                query = (
                    f"Apa saja komponen penilaian dan buku referensi yang digunakan pada "
                    f"mata kuliah {doc.get('nama_mk', '')} di prodi {doc.get('prodi', '')}?"
                )
            quote = _quote(passage.text)
        if max_answer_words > 0 and len(answer.split()) > max_answer_words:
            continue
        target = _target(
            answer,
            split_sentences(answer, max_sentences=MAX_CLAIMS),
            [{"doc_id": passage.marker, "section": "", "quote": quote}],
        )
        candidates.append(
            {
                "query": query,
                "passages": [passage],
                "target": target,
                "slice_name": "easy",
                "synthetic_kind": f"easy_{kind}",
                "extra": {"target_section": kind},
            }
        )
    return candidates


def _group_by(docs: Sequence[Dict[str, Any]], key: str) -> Dict[str, List[Dict[str, Any]]]:
    grouped: Dict[str, List[Dict[str, Any]]] = {}
    for doc in docs:
        value = str(doc.get(key, "")).strip()
        if value:
            grouped.setdefault(value, []).append(doc)
    return grouped


def _multi_hop_candidates(
    docs: Sequence[Dict[str, Any]],
    limit: int,
    rng: random.Random,
    *,
    max_answer_words: int = 100,
) -> List[Dict[str, Any]]:
    candidates: List[Dict[str, Any]] = []
    grouped = _group_by(docs, "prodi")
    groups = [items for items in grouped.values() if len(items) >= 2]
    rng.shuffle(groups)
    for group in groups:
        rng.shuffle(group)
        for index in range(0, len(group) - 1, 2):
            if len(candidates) >= limit:
                return candidates
            first, second = group[index], group[index + 1]
            p1 = _doc_passage(first, "deskripsi_bahan_kajian", "S1", 1)
            p2 = _doc_passage(second, "deskripsi_bahan_kajian", "S2", 2)
            if p1 is None or p2 is None:
                continue
            a1 = _section_answer(p1.text, 1)
            a2 = _section_answer(p2.text, 1)
            if not a1 or not a2:
                continue
            answer = (
                f"{first.get('nama_mk')} ({first.get('kode_mk')}, {first.get('sks')} SKS, "
                f"semester {first.get('semester')}) berfokus pada {a1} "
                f"{second.get('nama_mk')} ({second.get('kode_mk')}, {second.get('sks')} SKS, "
                f"semester {second.get('semester')}) berfokus pada {a2}"
            )
            query = (
                f"Bandingkan fokus materi dan bobot SKS mata kuliah {first.get('nama_mk')} dan "
                f"{second.get('nama_mk')} pada prodi {first.get('prodi')}."
            )
            if max_answer_words > 0 and len(answer.split()) > max_answer_words:
                continue
            target = _target(
                answer,
                split_sentences(answer, max_sentences=MAX_CLAIMS),
                [
                    {"doc_id": p1.marker, "section": "", "quote": _quote(p1.text)},
                    {"doc_id": p2.marker, "section": "", "quote": _quote(p2.text)},
                ],
            )
            candidates.append(
                {
                    "query": query,
                    "passages": [p1, p2],
                    "target": target,
                    "slice_name": "multi_hop",
                    "synthetic_kind": "multi_hop_pair",
                    "extra": {},
                }
            )
    return candidates


def _temporal_candidates(
    eligible: Sequence[Dict[str, Any]],
    docs: Sequence[Dict[str, Any]],
    limit: int,
    rng: random.Random,
) -> List[Dict[str, Any]]:
    candidates: List[Dict[str, Any]] = []
    # 1. Multi-versi untuk kode_mk yang memiliki >= 2 dokumen dengan tanggal efektif berbeda.
    grouped = _group_by(eligible, "kode_mk")
    groups = [items for items in grouped.values() if len(items) >= 2]
    rng.shuffle(groups)
    for group in groups:
        rng.shuffle(group)
        for index in range(0, len(group) - 1, 2):
            if len(candidates) >= limit:
                return candidates
            first, second = group[index], group[index + 1]
            if str(first.get("effective_date")) == str(second.get("effective_date")):
                continue
            p1 = _doc_passage(first, "identitas", "S1", 1)
            p2 = _doc_passage(second, "identitas", "S2", 2)
            if p1 is None or p2 is None:
                continue
            latest = (
                first
                if str(first.get("effective_date") or "") >= str(second.get("effective_date") or "")
                else second
            )
            answer = (
                f"RPS {first.get('nama_mk')} ({first.get('kode_mk')}) tercatat versi "
                f"{first.get('version')} dengan tanggal efektif {first.get('effective_date')}, "
                f"sedangkan versi {second.get('version')} memiliki tanggal efektif "
                f"{second.get('effective_date')}."
            )
            query = (
                f"Sebutkan versi perbaikan RPS dan tanggal efektif untuk mata kuliah "
                f"{first.get('nama_mk')} dengan kode {first.get('kode_mk')}."
            )
            valid_time = format_valid_time(latest.get("version"), latest.get("effective_date"))
            target = _target(
                answer,
                split_sentences(answer, max_sentences=MAX_CLAIMS),
                [
                    {
                        "doc_id": p1.marker,
                        "section": "",
                        "quote": _quote_around(
                            p1.text,
                            [str(first.get("version") or ""), str(first.get("effective_date") or "")],
                        ),
                    },
                    {
                        "doc_id": p2.marker,
                        "section": "",
                        "quote": _quote_around(
                            p2.text,
                            [str(second.get("version") or ""), str(second.get("effective_date") or "")],
                        ),
                    },
                ],
                valid_time=valid_time,
            )
            candidates.append(
                {
                    "query": query,
                    "passages": [p1, p2],
                    "target": target,
                    "slice_name": "temporal_conflict",
                    "synthetic_kind": "temporal_versions",
                    "extra": {},
                }
            )

    # 2. Campuran seimbang antara single-versi dan polaritas negatif ("belum ada RPS efektif tahun ...").
    used_docs: Set[str] = {
        p.doc_id for item in candidates for p in item["passages"]
    }
    pool = [d for d in docs if str(d.get("doc_id")) not in used_docs]
    for index, doc in enumerate(pool):
        if len(candidates) >= limit:
            break
        passage = _doc_passage(doc, "identitas", "S1", 1)
        version = str(doc.get("version") or "").strip()
        effective = str(doc.get("effective_date") or "").strip()
        if passage is None or not effective or not version:
            continue
        valid_time = format_valid_time(version, effective)
        quote = _quote_around(passage.text, [version, effective])
        year_match = _YEAR_RE.search(effective)
        eff_year = int(year_match.group(1)) if year_match else 2026

        if index % 2 == 1 and eff_year <= 2025:
            future_year = max(2026, eff_year + 2)
            query = (
                f"Apakah sudah ada RPS terbaru yang berlaku efektif pada tahun {future_year} "
                f"untuk mata kuliah {doc.get('nama_mk')} ({doc.get('kode_mk')}) di prodi {doc.get('prodi')}?"
            )
            answer = (
                f"Belum ada RPS yang berlaku efektif pada tahun {future_year} untuk mata kuliah "
                f"{doc.get('nama_mk')} ({doc.get('kode_mk')}); versi terakhir yang tercatat adalah "
                f"{version} dengan tanggal efektif {effective}."
            )
            kind = "temporal_not_yet_available"
        else:
            query = (
                f"Apa versi perbaikan RPS dan tanggal efektif yang tercatat untuk mata kuliah "
                f"{doc.get('nama_mk')} di prodi {doc.get('prodi')}?"
            )
            answer = (
                f"RPS {doc.get('nama_mk')} ({doc.get('kode_mk')}) tercatat versi "
                f"{version} dengan tanggal efektif {effective}."
            )
            kind = "temporal_single_version"

        target = _target(
            answer,
            split_sentences(answer, max_sentences=MAX_CLAIMS),
            [{"doc_id": passage.marker, "section": "", "quote": quote}],
            valid_time=valid_time,
        )
        candidates.append(
            {
                "query": query,
                "passages": [passage],
                "target": target,
                "slice_name": "temporal_conflict",
                "synthetic_kind": kind,
                "extra": {},
            }
        )
    return candidates


def _unanswerable_candidates(
    docs: Sequence[Dict[str, Any]],
    limit: int,
    rng: random.Random,
) -> List[Dict[str, Any]]:
    candidates: List[Dict[str, Any]] = []
    if not docs:
        return candidates
    queries = list(_UNANSWERABLE_QUERIES)
    rng.shuffle(queries)
    for index in range(limit):
        doc = docs[index % len(docs)]
        section = _SECTION_PRIORITY[index % len(_SECTION_PRIORITY)]
        passage = _doc_passage(doc, section, "S1", 1)
        if passage is None:
            continue
        base_query = queries[index % len(queries)]
        # Jika limit melebihi jumlah template dasar, buat variasi prodi/konteks yang natural.
        if index >= len(queries):
            prodi = str(doc.get("prodi") or "").strip()
            query = (
                f"{base_query[:-1]} untuk mahasiswa prodi {prodi}?"
                if prodi and base_query.endswith("?")
                else base_query
            )
        else:
            query = base_query
        target = order_target_keys(
            {
                "answer": "",
                "claims": [],
                "citations": [],
                "valid_time": "",
                "verdict": "unknown",
                "abstain_reason": (
                    "Tidak terjawab: korpus RPS yang tersedia tidak memuat informasi tersebut."
                ),
            }
        )
        candidates.append(
            {
                "query": query,
                "passages": [passage],
                "target": target,
                "slice_name": "unanswerable",
                "synthetic_kind": "unanswerable_out_of_scope",
                "extra": {},
            }
        )
    return candidates


def _is_passage_allowed(
    passage: RetrievedPassage,
    *,
    excluded_doc_ids: Set[str],
    excluded_kode_mk: Set[str],
    excluded_faculties: Set[str],
    corpus_map: Mapping[str, Mapping[str, Any]],
) -> bool:
    if not passage.doc_id or passage.doc_id in excluded_doc_ids:
        return False
    doc = corpus_map.get(passage.doc_id)
    kode = str(passage.kode_mk or (doc or {}).get("kode_mk") or "").strip()
    if kode and kode in excluded_kode_mk:
        return False
    fak = str((doc or {}).get("kode_fakultas") or "").strip().upper()
    if not fak and passage.text.startswith("[Fakultas:"):
        head = passage.text.split("|", 1)[0]
        parts = head.replace("[Fakultas:", "").strip().split("-", 1)
        fak = parts[0].strip().upper()
    if fak and fak in excluded_faculties:
        return False
    return True


def _materialize_with_retriever(
    candidate: Dict[str, Any],
    *,
    retriever: Any,
    eligible_docs: Sequence[Dict[str, Any]],
    corpus_map: Mapping[str, Mapping[str, Any]],
    excluded_doc_ids: Set[str],
    excluded_kode_mk: Set[str],
    excluded_faculties: Set[str],
    top_k: int,
    max_chars: int,
    rng: random.Random,
) -> Optional[Tuple[List[RetrievedPassage], Dict[str, Any], Dict[str, Any]]]:
    """Pasangkan kandidat sintetis dengan top-k chunk nyata dari retriever B3/B4."""
    query = str(candidate["query"])
    base_passages: List[RetrievedPassage] = list(candidate["passages"])
    base_target: Dict[str, Any] = dict(candidate["target"])
    is_unanswerable = not bool(normalize_ws(base_target.get("answer", "")))

    raw_retrieved = list(retriever.retrieve(query, top_k=max(top_k * 2, 10)))
    clean_retrieved: List[RetrievedPassage] = []
    seen_chunks: Set[str] = set()
    for p in raw_retrieved:
        if p.chunk_id in seen_chunks:
            continue
        if not _is_passage_allowed(
            p,
            excluded_doc_ids=excluded_doc_ids,
            excluded_kode_mk=excluded_kode_mk,
            excluded_faculties=excluded_faculties,
            corpus_map=corpus_map,
        ):
            continue
        seen_chunks.add(p.chunk_id)
        clean_retrieved.append(replace(p))

    if is_unanswerable:
        selected = clean_retrieved[:top_k]
        used_docs = {p.doc_id for p in selected}
        # Lengkapi hingga top_k bila hasil filter < top_k.
        if len(selected) < top_k and eligible_docs:
            for offset in range(len(eligible_docs)):
                if len(selected) >= top_k:
                    break
                doc = eligible_docs[(rng.randrange(len(eligible_docs)) + offset) % len(eligible_docs)]
                if str(doc.get("doc_id")) in used_docs:
                    continue
                pad = _doc_passage(doc, _SECTION_PRIORITY[len(selected) % len(_SECTION_PRIORITY)], "S1", 1, score=0.25)
                if pad is not None:
                    selected.append(pad)
                    used_docs.add(pad.doc_id)
        for idx, p in enumerate(selected, start=1):
            p.marker = f"S{idx}"
            p.rank = idx
        return selected, base_target, {"retrieval_matched": True, "n_retrieved_distractors": len(selected)}

    # Answerable: petakan setiap sitasi awal ke passage sumbernya.
    marker_to_base = {p.marker.upper(): p for p in base_passages}
    required_citations: List[Tuple[RetrievedPassage, Dict[str, str]]] = []
    for cit in base_target.get("citations") or []:
        src_p = marker_to_base.get(str(cit.get("doc_id", "")).upper())
        if src_p is None:
            return None
        required_citations.append((src_p, dict(cit)))

    selected = clean_retrieved[:top_k]
    protected_indices: Set[int] = set()
    remapped_citations: List[Dict[str, str]] = []
    injected_count = 0

    for src_p, cit in required_citations:
        quote = normalize_ws(cit.get("quote", ""))
        matched_idx: Optional[int] = None
        # 1. Cek apakah chunk dari dokumen yang sama sudah terambil di selected dan memuat quote.
        for idx, p in enumerate(selected):
            if p.doc_id == src_p.doc_id and _contains_normalized(p.text[:max_chars], quote):
                matched_idx = idx
                break
        # 2. Cek apakah ada di clean_retrieved di luar top_k awal.
        if matched_idx is None:
            for extra_p in clean_retrieved[top_k:]:
                if extra_p.doc_id == src_p.doc_id and _contains_normalized(extra_p.text[:max_chars], quote):
                    if len(selected) < top_k:
                        matched_idx = len(selected)
                        selected.append(extra_p)
                    else:
                        replace_idx = next(
                            (i for i in range(len(selected) - 1, -1, -1) if i not in protected_indices),
                            None,
                        )
                        if replace_idx is None:
                            return None
                        selected[replace_idx] = extra_p
                        matched_idx = replace_idx
                    break
        # 3. Fallback: sisipkan passage bukti (berheader v1.1 identik) di antara distraktor nyata.
        if matched_idx is None:
            if not _contains_normalized(src_p.text[:max_chars], quote):
                return None
            if len(selected) < top_k:
                matched_idx = len(selected)
                selected.append(replace(src_p))
            else:
                replace_idx = next(
                    (i for i in range(len(selected) - 1, -1, -1) if i not in protected_indices),
                    None,
                )
                if replace_idx is None:
                    return None
                selected[replace_idx] = replace(src_p)
                matched_idx = replace_idx
            injected_count += 1

        protected_indices.add(matched_idx)
        remapped_citations.append(
            {
                "doc_id": f"S{matched_idx + 1}",
                "section": "",
                "quote": quote,
            }
        )

    for idx, p in enumerate(selected, start=1):
        p.marker = f"S{idx}"
        p.rank = idx

    updated_target = order_target_keys({**base_target, "citations": remapped_citations})
    return (
        selected,
        updated_target,
        {
            "retrieval_matched": True,
            "evidence_injected_passages": injected_count,
            "n_passages": len(selected),
        },
    )


def _passes_nli_gate(
    target: Mapping[str, Any],
    passages: Sequence[RetrievedPassage],
    scorer: NLIScorer,
    *,
    threshold: float = 0.7,
    max_chars: int = DEFAULT_MAX_CHARS_PER_PASSAGE,
    top_windows: int = DEFAULT_TOP_WINDOWS,
    window_sentences: int = DEFAULT_WINDOW_SENTENCES,
) -> Tuple[bool, Optional[float]]:
    """Cek apakah seluruh klaim target lolos NLI entailment >= threshold."""
    if not normalize_ws(target.get("answer", "")):
        return True, None
    claims = [normalize_ws(c) for c in (target.get("claims") or []) if normalize_ws(c)]
    if not claims:
        return False, 0.0
    marker_to_passage = {p.marker.upper(): p for p in passages}
    cited_markers = [
        str(c.get("doc_id", "")).strip().upper()
        for c in (target.get("citations") or [])
        if str(c.get("doc_id", "")).strip()
    ]
    scoped_passages = [
        marker_to_passage[m] for m in dict.fromkeys(cited_markers) if m in marker_to_passage
    ] or list(passages)
    windows: List[str] = []
    for p in scoped_passages:
        windows.extend(build_windows(p.text[:max_chars], size=window_sentences))
    if not windows:
        return False, 0.0

    pairs: List[Tuple[str, str]] = []
    spans: List[Tuple[int, int]] = []
    for claim in claims:
        ranked = rank_windows(claim, windows, top_n=top_windows)
        start = len(pairs)
        for idx in ranked:
            pairs.append((windows[idx], claim))
        spans.append((start, len(pairs)))

    scores = scorer.score_pairs(pairs)
    min_entail = 1.0
    for start, end in spans:
        claim_scores = scores[start:end]
        if not claim_scores:
            return False, 0.0
        best = max(claim_scores, key=lambda s: s.entailment)
        min_entail = min(min_entail, float(best.entailment))
        if best.entailment < threshold or best.entailment < best.contradiction:
            return False, round(min_entail, 4)
    return True, round(min_entail, 4)


def generate_synthetic_examples(
    corpus: Sequence[Dict[str, Any]],
    excluded_doc_ids: Iterable[str],
    excluded_kode_mk: Iterable[str],
    config: Optional[Dict[str, Any]] = None,
    *,
    retriever: Optional[Any] = None,
    nli_scorer: Optional[NLIScorer] = None,
) -> List[Dict[str, Any]]:
    """Buat contoh sintetis seimbang dari dokumen ID (bebas dev/test dan bebas OOD)."""
    cfg = dict(config or {})
    seed = int(cfg.get("seed", 42))
    max_docs = int(cfg.get("max_docs", 480))
    max_chars = int(cfg.get("max_chars_per_passage", DEFAULT_MAX_CHARS_PER_PASSAGE))
    max_answer_words = int(cfg.get("max_answer_words", 100))
    top_k = int(cfg.get("top_k", 5))
    nli_threshold = float(cfg.get("nli_threshold", 0.7))
    exclude_kinds = {str(kind) for kind in (cfg.get("exclude_kinds") or [])}
    excluded_faculties = {
        str(f).strip().upper()
        for f in (
            cfg.get("excluded_faculties")
            if cfg.get("excluded_faculties") is not None
            else DEFAULT_OOD_FACULTIES
        )
        if str(f).strip()
    }
    counts = {
        "easy": int(cfg.get("easy", 60)),
        "multi_hop": int(cfg.get("multi_hop", 60)),
        "temporal_conflict": int(cfg.get("temporal_conflict", 60)),
        "unanswerable": int(cfg.get("unanswerable", 60)),
    }

    excl_docs = set(excluded_doc_ids)
    excl_kode = set(excluded_kode_mk)
    rng = random.Random(seed)
    corpus_map = {str(doc.get("doc_id")): doc for doc in corpus if doc.get("doc_id")}
    eligible = _eligible_docs(corpus, excl_docs, excl_kode, excluded_faculties)
    eligible.sort(key=lambda doc: str(doc.get("doc_id", "")))
    rng.shuffle(eligible)
    docs = eligible[:max_docs]

    # Oversample kandidat bila retriever atau NLI gate aktif agar kuota slice terpenuhi.
    oversample = 3 if (retriever is not None or nli_scorer is not None) else 1
    slice_pools: List[Tuple[str, int, List[Dict[str, Any]]]] = [
        (
            "easy",
            counts["easy"],
            _easy_candidates(
                docs,
                counts["easy"] * oversample,
                exclude_kinds=exclude_kinds,
                max_answer_words=max_answer_words,
            ),
        ),
        (
            "multi_hop",
            counts["multi_hop"],
            _multi_hop_candidates(
                eligible,
                counts["multi_hop"] * oversample,
                rng,
                max_answer_words=max_answer_words,
            ),
        ),
        (
            "temporal_conflict",
            counts["temporal_conflict"],
            _temporal_candidates(
                eligible,
                docs,
                counts["temporal_conflict"] * oversample,
                rng,
            ),
        ),
        (
            "unanswerable",
            counts["unanswerable"],
            _unanswerable_candidates(
                docs,
                counts["unanswerable"] * oversample,
                rng,
            ),
        ),
    ]

    rows: List[Dict[str, Any]] = []
    for _slice_name, quota, candidates in slice_pools:
        accepted = 0
        for cand in candidates:
            if accepted >= quota:
                break
            passages: List[RetrievedPassage] = list(cand["passages"])
            target: Dict[str, Any] = dict(cand["target"])
            extra: Dict[str, Any] = dict(cand.get("extra") or {})

            if retriever is not None:
                mat = _materialize_with_retriever(
                    cand,
                    retriever=retriever,
                    eligible_docs=eligible,
                    corpus_map=corpus_map,
                    excluded_doc_ids=excl_docs,
                    excluded_kode_mk=excl_kode,
                    excluded_faculties=excluded_faculties,
                    top_k=top_k,
                    max_chars=max_chars,
                    rng=rng,
                )
                if mat is None:
                    continue
                passages, target, mat_meta = mat
                extra.update(mat_meta)

            errors = validate_target(
                target,
                passages,
                max_quote_chars=MAX_QUOTE_CHARS,
                max_chars_per_passage=max_chars,
                max_answer_words=max_answer_words,
            )
            if errors:
                continue

            if nli_scorer is not None:
                ok_nli, min_entail = _passes_nli_gate(
                    target,
                    passages,
                    nli_scorer,
                    threshold=nli_threshold,
                    max_chars=max_chars,
                )
                if not ok_nli:
                    continue
                extra["nli_gate_threshold"] = nli_threshold
                extra["nli_min_entailment"] = min_entail

            rows.append(
                _example(
                    cand["query"],
                    passages,
                    target,
                    slice_name=cand["slice_name"],
                    synthetic_kind=cand["synthetic_kind"],
                    max_chars_per_passage=max_chars,
                    extra=extra,
                )
            )
            accepted += 1

    seen: Set[str] = set()
    for index, row in enumerate(rows, start=1):
        base_id = str(row.get("id", "synthetic"))
        candidate_id = base_id
        suffix = 1
        while candidate_id in seen:
            suffix += 1
            candidate_id = f"{base_id}_{suffix}"
        row["id"] = candidate_id
        seen.add(candidate_id)
        row["metadata"]["synthetic_index"] = index
    return rows


def summarize_synthetic(rows: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    by_slice: Dict[str, int] = {}
    by_kind: Dict[str, int] = {}
    n_retrieval_matched = 0
    n_nli_gated = 0
    for row in rows:
        metadata = row.get("metadata") or {}
        by_slice[str(metadata.get("slice", ""))] = by_slice.get(str(metadata.get("slice", "")), 0) + 1
        by_kind[str(metadata.get("synthetic_kind", ""))] = (
            by_kind.get(str(metadata.get("synthetic_kind", "")), 0) + 1
        )
        if metadata.get("retrieval_matched"):
            n_retrieval_matched += 1
        if "nli_gate_threshold" in metadata:
            n_nli_gated += 1
    return {
        "n": len(rows),
        "by_slice": by_slice,
        "by_kind": by_kind,
        "n_docs": len(
            {
                doc_id
                for row in rows
                for doc_id in ((row.get("metadata") or {}).get("doc_ids") or [])
            }
        ),
        "n_retrieval_matched": n_retrieval_matched,
        "n_nli_gated": n_nli_gated,
    }
