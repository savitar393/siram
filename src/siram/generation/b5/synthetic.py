"""Generator data sintetis B5 dari dokumen RPS (template, bukan gold test).

Tujuan utama: menambah variasi di luar 16 query train tanpa menyentuh dokumen
yang muncul di dev/test. Semua contoh bersifat *extractive*: jawaban dan kutipan
diambil dari section dokumen, sehingga bisa diverifikasi secara mekanis.

Status ``auto_verified`` berarti kutipan sudah dicek ada di passage, bukan berarti
kualitas pedagogisnya sempurna. Tetap lakukan spot-check manusia sebelum dipakai
untuk laporan final.
"""

from __future__ import annotations

import hashlib
import random
import re
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set

from siram.generation.b5.data import (
    MAX_CLAIMS,
    MAX_QUOTE_CHARS,
    _terms,
    build_training_example,
    normalize_ws,
    split_sentences,
)
from siram.generation.config import DEFAULT_MAX_CHARS_PER_PASSAGE
from siram.generation.rag import RetrievedPassage

_SECTION_PRIORITY = ("deskripsi_bahan_kajian", "cpl_cpmk", "penilaian_referensi", "identitas")

_UNANSWERABLE_QUERIES = [
    "Bagaimana tata cara peminjaman buku dan denda keterlambatan di Perpustakaan Pusat UNS?",
    "Apa saja dokumen yang dibutuhkan untuk mengajukan keringanan atau banding UKT di UNS?",
    "Di mana lokasi poliklinik layanan kesehatan gratis bagi mahasiswa aktif UNS?",
    "Berapa biaya kuliah tunggal (UKT) program studi ini pada tahun akademik 2026/2027?",
    "Siapa nama pejabat yang menjabat sebagai Rektor UNS saat ini?",
    "Bagaimana prosedur cuti akademik dan batas maksimal semester cuti di UNS?",
    "Apa jadwal ujian akhir semester dan ruang ujian untuk mata kuliah ini?",
    "Bagaimana ketentuan konversi kegiatan MBKM/MSIB menjadi SKS di luar RPS?",
]


def _doc_passage(doc: Dict[str, Any], section: str, marker: str, rank: int) -> Optional[RetrievedPassage]:
    text = str((doc.get("sections") or {}).get(section) or "").strip()
    if not text:
        return None
    version = str(doc.get("version") or "").strip()
    effective = str(doc.get("effective_date") or "").strip()
    if version or effective:
        text = f"[Versi: {version or '-'} | Efektif: {effective or '-'}]\n{text}"
    return RetrievedPassage(
        marker=marker,
        chunk_id=f"{doc.get('doc_id')}__{section}__synthetic",
        doc_id=str(doc.get("doc_id", "")),
        section=section,
        kode_mk=str(doc.get("kode_mk", "")),
        nama_mk=str(doc.get("nama_mk", "")),
        prodi=str(doc.get("prodi", "")),
        score=1.0,
        rank=rank,
        text=text,
    )


def _quote(text: str) -> str:
    sentence = (split_sentences(text, max_sentences=1) or [normalize_ws(text)])[0]
    quote = normalize_ws(sentence)
    if len(quote) > MAX_QUOTE_CHARS:
        cut = quote[:MAX_QUOTE_CHARS]
        if " " in cut:
            cut = cut.rsplit(" ", 1)[0]
        quote = cut.rstrip(" ,.;:")
    return quote


def _quote_around(text: str, tokens: Sequence[str]) -> str:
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
    cleaned = normalize_ws(text)
    # Buang label pembuka ("Bahan kajian ... :") agar jawaban lebih natural.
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
    return {
        "answer": cleaned_answer,
        "claims": cleaned_claims,
        "citations": [dict(c) for c in citations],
        "valid_time": normalize_ws(valid_time),
        "verdict": "supported" if citations else "unknown",
        "abstain_reason": "",
    }


def _identity_answer(doc: Dict[str, Any]) -> str:
    return (
        f"Mata kuliah {doc.get('nama_mk', '')} ({doc.get('kode_mk', '')}) berbobot "
        f"{doc.get('sks', '')} SKS, ditawarkan pada semester {doc.get('semester', '')}, "
        f"jenis {doc.get('jenis_mk', '')}, pada prodi {doc.get('prodi', '')} "
        f"({doc.get('kode_fakultas', '')})."
    )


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
    metadata = {
        "synthetic": True,
        "synthetic_kind": synthetic_kind,
        "review_status": "auto_verified",
        "generator": "siram.generation.b5.synthetic@v1",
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
) -> List[Dict[str, Any]]:
    eligible = []
    for doc in corpus:
        doc_id = str(doc.get("doc_id", ""))
        kode = str(doc.get("kode_mk", ""))
        if not doc_id or doc_id in excluded_doc_ids:
            continue
        if kode and kode in excluded_kode_mk:
            continue
        if not (doc.get("sections") or {}):
            continue
        eligible.append(doc)
    return eligible


def _easy_examples(
    docs: Sequence[Dict[str, Any]],
    count: int,
    max_chars: int,
    *,
    exclude_kinds: Optional[Set[str]] = None,
    max_answer_words: int = 0,
) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    excluded = set(exclude_kinds or ())
    kinds = ("identitas", "deskripsi_bahan_kajian", "cpl_cpmk", "penilaian_referensi")
    for index, doc in enumerate(docs):
        if len(rows) >= count:
            break
        kind = kinds[index % len(kinds)]
        if kind in excluded:
            continue
        passage = _doc_passage(doc, kind, "S1", 1)
        if passage is None:
            continue
        if kind == "identitas":
            answer = _identity_answer(doc)
            query = (
                f"Apa nama, kode, bobot SKS, semester, dan jenis mata kuliah "
                f"{doc.get('nama_mk', '')} di prodi {doc.get('prodi', '')}?"
            )
            quote = _quote(passage.text)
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
        rows.append(
            _example(
                query,
                [passage],
                target,
                slice_name="easy",
                synthetic_kind=f"easy_{kind}",
                max_chars_per_passage=max_chars,
                extra={"target_section": kind},
            )
        )
    return rows


def _group_by(docs: Sequence[Dict[str, Any]], key: str) -> Dict[str, List[Dict[str, Any]]]:
    grouped: Dict[str, List[Dict[str, Any]]] = {}
    for doc in docs:
        value = str(doc.get(key, "")).strip()
        if value:
            grouped.setdefault(value, []).append(doc)
    return grouped


def _multi_hop_examples(
    docs: Sequence[Dict[str, Any]],
    count: int,
    max_chars: int,
    rng: random.Random,
    max_answer_words: int = 0,
) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    grouped = _group_by(docs, "prodi")
    groups = [items for items in grouped.values() if len(items) >= 2]
    rng.shuffle(groups)
    for group in groups:
        rng.shuffle(group)
        for index in range(0, len(group) - 1, 2):
            if len(rows) >= count:
                return rows
            first, second = group[index], group[index + 1]
            p1 = _doc_passage(first, "deskripsi_bahan_kajian", "S1", 1)
            p2 = _doc_passage(second, "deskripsi_bahan_kajian", "S2", 2)
            if p1 is None or p2 is None:
                continue
            answer = (
                f"{first.get('nama_mk')} ({first.get('kode_mk')}, {first.get('sks')} SKS, "
                f"semester {first.get('semester')}) berfokus pada {_section_answer(p1.text, 1)}. "
                f"{second.get('nama_mk')} ({second.get('kode_mk')}, {second.get('sks')} SKS, "
                f"semester {second.get('semester')}) berfokus pada {_section_answer(p2.text, 1)}."
            )
            query = (
                f"Bandingkan fokus materi dan capaian mata kuliah {first.get('nama_mk')} dan "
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
            rows.append(
                _example(
                    query,
                    [p1, p2],
                    target,
                    slice_name="multi_hop",
                    synthetic_kind="multi_hop_pair",
                    max_chars_per_passage=max_chars,
                )
            )
    return rows


def _temporal_examples(
    docs: Sequence[Dict[str, Any]],
    count: int,
    max_chars: int,
    rng: random.Random,
) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    grouped = _group_by(docs, "kode_mk")
    groups = [items for items in grouped.values() if len(items) >= 2]
    rng.shuffle(groups)
    for group in groups:
        rng.shuffle(group)
        for index in range(0, len(group) - 1, 2):
            if len(rows) >= count:
                return rows
            first, second = group[index], group[index + 1]
            if str(first.get("effective_date")) == str(second.get("effective_date")):
                continue
            p1 = _doc_passage(first, "identitas", "S1", 1)
            p2 = _doc_passage(second, "identitas", "S2", 2)
            if p1 is None or p2 is None:
                continue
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
            dates = [str(first.get("effective_date") or ""), str(second.get("effective_date") or "")]
            iso_dates = [date for date in dates if re.fullmatch(r"\d{4}-\d{2}-\d{2}", date)]
            valid_time = max(iso_dates) if len(iso_dates) == 2 else ""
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
            rows.append(
                _example(
                    query,
                    [p1, p2],
                    target,
                    slice_name="temporal_conflict",
                    synthetic_kind="temporal_versions",
                    max_chars_per_passage=max_chars,
                )
            )
    return rows


def _temporal_single_examples(
    docs: Sequence[Dict[str, Any]],
    count: int,
    max_chars: int,
) -> List[Dict[str, Any]]:
    """Fallback temporal: satu dokumen, tanya versi + tanggal efektif."""
    rows: List[Dict[str, Any]] = []
    for doc in docs:
        if len(rows) >= count:
            break
        passage = _doc_passage(doc, "identitas", "S1", 1)
        if passage is None or not doc.get("effective_date"):
            continue
        answer = (
            f"RPS {doc.get('nama_mk')} ({doc.get('kode_mk')}) tercatat versi "
            f"{doc.get('version')} dengan tanggal efektif {doc.get('effective_date')}."
        )
        query = (
            f"Apa versi perbaikan RPS dan tanggal efektif yang tercatat untuk mata kuliah "
            f"{doc.get('nama_mk')} di prodi {doc.get('prodi')}?"
        )
        target = _target(
            answer,
            split_sentences(answer, max_sentences=MAX_CLAIMS),
            [
                {
                    "doc_id": passage.marker,
                    "section": "",
                    "quote": _quote_around(
                        passage.text,
                        [str(doc.get("version") or ""), str(doc.get("effective_date") or "")],
                    ),
                }
            ],
            valid_time=str(doc.get("effective_date") or ""),
        )
        rows.append(
            _example(
                query,
                [passage],
                target,
                slice_name="temporal_conflict",
                synthetic_kind="temporal_single_version",
                max_chars_per_passage=max_chars,
            )
        )
    return rows


def _unanswerable_examples(
    docs: Sequence[Dict[str, Any]],
    count: int,
    max_chars: int,
    rng: random.Random,
) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    if not docs:
        return rows
    for index in range(count):
        doc = docs[index % len(docs)]
        section = _SECTION_PRIORITY[index % len(_SECTION_PRIORITY)]
        passage = _doc_passage(doc, section, "S1", 1)
        if passage is None:
            continue
        query = _UNANSWERABLE_QUERIES[index % len(_UNANSWERABLE_QUERIES)]
        target = {
            "answer": "",
            "claims": [],
            "citations": [],
            "valid_time": "",
            "verdict": "unknown",
            "abstain_reason": (
                "Tidak terjawab: korpus RPS yang tersedia tidak memuat informasi tersebut."
            ),
        }
        rows.append(
            _example(
                query,
                [passage],
                target,
                slice_name="unanswerable",
                synthetic_kind="unanswerable_out_of_scope",
                max_chars_per_passage=max_chars,
            )
        )
    return rows


def generate_synthetic_examples(
    corpus: Sequence[Dict[str, Any]],
    excluded_doc_ids: Iterable[str],
    excluded_kode_mk: Iterable[str],
    config: Optional[Dict[str, Any]] = None,
) -> List[Dict[str, Any]]:
    """Buat contoh sintetis seimbang dari dokumen yang tidak dipakai dev/test."""
    cfg = dict(config or {})
    seed = int(cfg.get("seed", 42))
    max_docs = int(cfg.get("max_docs", 240))
    max_chars = int(cfg.get("max_chars_per_passage", DEFAULT_MAX_CHARS_PER_PASSAGE))
    max_answer_words = int(cfg.get("max_answer_words", 0))
    exclude_kinds = {str(kind) for kind in (cfg.get("exclude_kinds") or [])}
    counts = {
        "easy": int(cfg.get("easy", 80)),
        "multi_hop": int(cfg.get("multi_hop", 40)),
        "temporal_conflict": int(cfg.get("temporal_conflict", 40)),
        "unanswerable": int(cfg.get("unanswerable", 40)),
    }

    rng = random.Random(seed)
    eligible = _eligible_docs(corpus, set(excluded_doc_ids), set(excluded_kode_mk))
    eligible.sort(key=lambda doc: str(doc.get("doc_id", "")))
    rng.shuffle(eligible)
    docs = eligible[:max_docs]

    rows: List[Dict[str, Any]] = []
    rows.extend(
        _easy_examples(
            docs,
            counts["easy"],
            max_chars,
            exclude_kinds=exclude_kinds,
            max_answer_words=max_answer_words,
        )
    )
    # Pairing butuh kandidat dari seluruh dokumen eligible; jangan dipotong
    # max_docs agar grup versi/kode_mk yang langka tidak hilang.
    rows.extend(
        _multi_hop_examples(
            eligible,
            counts["multi_hop"],
            max_chars,
            rng,
            max_answer_words=max_answer_words,
        )
    )
    temporal = _temporal_examples(eligible, counts["temporal_conflict"], max_chars, rng)
    if len(temporal) < counts["temporal_conflict"]:
        temporal.extend(
            _temporal_single_examples(
                docs,
                counts["temporal_conflict"] - len(temporal),
                max_chars,
            )
        )
    rows.extend(temporal)
    rows.extend(_unanswerable_examples(docs, counts["unanswerable"], max_chars, rng))

    # ID harus stabil dan unik; hash query+kind sudah cukup, tetapi tambahkan
    # indeks untuk menghindari tabrakan hash yang sangat jarang.
    seen: Set[str] = set()
    for index, row in enumerate(rows, start=1):
        base_id = str(row.get("id", "synthetic"))
        candidate = base_id
        suffix = 1
        while candidate in seen:
            suffix += 1
            candidate = f"{base_id}_{suffix}"
        row["id"] = candidate
        seen.add(candidate)
        row["metadata"]["synthetic_index"] = index
    return rows


def summarize_synthetic(rows: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    by_slice: Dict[str, int] = {}
    by_kind: Dict[str, int] = {}
    for row in rows:
        metadata = row.get("metadata") or {}
        by_slice[str(metadata.get("slice", ""))] = by_slice.get(str(metadata.get("slice", "")), 0) + 1
        by_kind[str(metadata.get("synthetic_kind", ""))] = (
            by_kind.get(str(metadata.get("synthetic_kind", "")), 0) + 1
        )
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
    }
