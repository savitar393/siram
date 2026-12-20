"""Pembentukan data training B5 dari split train + konteks retrieval B4.

Prinsip yang dijaga:
- hanya split ``train`` yang dipakai untuk training;
- ``dev`` hanya untuk validasi/pemilihan;
- ``test`` tidak pernah disentuh;
- format prompt/output sama dengan B4 (penanda S1/S2, bukan doc_id final);
- sitasi target harus berupa kutipan verbatim dari passage yang diberikan.

Modul ini tidak mengimpor torch/transformers, sehingga bisa diuji di CPU.
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import replace
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Set, Tuple

from siram.generation.config import CONFIG_PROMPTS, DEFAULT_MAX_CHARS_PER_PASSAGE, split_path
from siram.generation.prompts import build_messages
from siram.generation.rag import RetrievedPassage, build_context
from siram.io_utils import read_jsonl

# A4: prompt training B5 harus persis prompt inferensi B4, termasuk awalan few-shot-nya.
B5_PROMPT_ID = CONFIG_PROMPTS["b4"]
MAX_QUOTE_CHARS = 300
MAX_CLAIMS = 8
DEFAULT_OOD_FACULTIES: Tuple[str, ...] = ("FEB", "FH", "FMIPA")
CONTRACT_KEY_ORDER: Tuple[str, ...] = (
    "answer",
    "claims",
    "citations",
    "valid_time",
    "verdict",
    "abstain_reason",
)

_WS = re.compile(r"\s+")
_SENTENCE_SPLIT = re.compile(r"(?<=[.!?;])\s+")
_WORD = re.compile(r"[^a-z0-9]+")
_CHUNK_HEADER = re.compile(r"^\[[^\]]*\]\s*")
_DATE_PATTERN = re.compile(r"\b\d{4}-\d{2}-\d{2}\b")
_VERSION_PATTERN = re.compile(r"\b\d{4}-v\d+\b", re.IGNORECASE)
_ABBREVIATIONS = frozenset(
    {
        "dr", "prof", "ir", "drs", "dra", "s", "m", "a", "b", "c", "d", "l",
        "ed", "eds", "no", "dkk", "hlm", "vol", "pp", "jl", "st", "dsb", "dll",
    }
)


def _ends_with_abbreviation(sentence: str) -> bool:
    match = re.search(r"([A-Za-z]{1,4})\.$", sentence.strip())
    if not match:
        return False
    token = match.group(1).casefold()
    return token in _ABBREVIATIONS or (len(token) == 1 and token.isalpha())


def normalize_ws(text: Any) -> str:
    """Rapikan whitespace tanpa mengubah urutan/isi kata."""
    return _WS.sub(" ", str(text or "")).strip()


def order_target_keys(target: Mapping[str, Any]) -> Dict[str, Any]:
    """Susun kunci target sesuai urutan kontrak B4/B5 (bukan urutan alfabet)."""
    ordered: Dict[str, Any] = {}
    for key in CONTRACT_KEY_ORDER:
        if key in target:
            ordered[key] = target[key]
    for key, value in target.items():
        if key not in ordered:
            ordered[key] = value
    return ordered


def format_valid_time(version: Any = "", effective_date: Any = "") -> str:
    """Format valid_time standar sesuai RAG_RULES_V3 & fewshot_v1.

    Jika versi dan tanggal efektif keduanya ada: ``"YYYY-vN, efektif YYYY-MM-DD"``.
    Jika hanya salah satu ada, kembalikan nilai yang tersedia.
    """
    ver_match = _VERSION_PATTERN.search(str(version or ""))
    date_match = _DATE_PATTERN.search(str(effective_date or ""))
    ver = ver_match.group(0) if ver_match else ""
    eff = date_match.group(0) if date_match else ""
    if ver and eff:
        return f"{ver}, efektif {eff}"
    return eff or ver


def format_doc_chunk_header(doc: Mapping[str, Any], section: str = "umum") -> str:
    """Bangun header kontekstual yang selaras dengan chunk v1.1 (chunking.py)."""
    kode_fak = str(doc.get("kode_fakultas") or "").strip()
    fakultas = str(doc.get("fakultas") or "").strip()
    fak_label = f"{kode_fak} - {fakultas}" if (kode_fak and fakultas) else (kode_fak or fakultas or "-")
    jenjang = str(doc.get("jenjang") or "").strip()
    prodi = str(doc.get("prodi") or "").strip()
    prodi_label = f"{jenjang} {prodi}".strip() or "-"
    return (
        f"[Fakultas: {fak_label} | Prodi: {prodi_label} | "
        f"Kode MK: {doc.get('kode_mk', '')} | Mata Kuliah: {doc.get('nama_mk', '')} | "
        f"Semester: {doc.get('semester', '')} | SKS: {doc.get('sks', '')} | "
        f"Versi: {doc.get('version', '')} | Efektif: {doc.get('effective_date', '')} | "
        f"Seksi: {section}]"
    )


def split_sentences(text: str, max_sentences: int = MAX_CLAIMS) -> List[str]:
    """Pecah teks menjadi kalimat; fallback ke satu potongan bila tanpa tanda baca."""
    cleaned = normalize_ws(text)
    if not cleaned:
        return []
    raw_parts = [part.strip() for part in _SENTENCE_SPLIT.split(cleaned) if part.strip()]
    if not raw_parts:
        raw_parts = [cleaned]
    parts: List[str] = []
    for part in raw_parts:
        if parts and _ends_with_abbreviation(parts[-1]):
            parts[-1] = f"{parts[-1]} {part}".strip()
        else:
            parts.append(part)
    return parts[: max(1, int(max_sentences))]


def _limit_quote(text: str, max_chars: int = MAX_QUOTE_CHARS) -> str:
    """Potong quote di batas kata; hasil tetap substring verbatim passage."""
    quote = normalize_ws(text)
    if len(quote) <= max_chars:
        return quote
    cut = quote[:max_chars]
    if " " in cut:
        cut = cut.rsplit(" ", 1)[0]
    return cut.rstrip(" ,.;:")


def _terms(text: str) -> Set[str]:
    return {token for token in _WORD.split(str(text).casefold()) if len(token) >= 4}


def _body_text(text: str) -> str:
    """Buang header metadata chunk (``[Fakultas: ...]``) saat memilih kutipan."""
    return _CHUNK_HEADER.sub("", str(text or "").strip()).strip()


def _contains_normalized(haystack: str, needle: str) -> bool:
    return bool(needle) and normalize_ws(needle).casefold() in normalize_ws(haystack).casefold()


def _best_sentence_quote(passage: RetrievedPassage, reference: str) -> str:
    """Pilih kalimat passage dengan overlap tertinggi terhadap referensi."""
    reference_terms = _terms(reference)
    full_text = str(passage.text or "")
    body = _body_text(full_text)
    # Untuk klaim temporal, ambil jendela teks di sekitar versi/tanggal (cek body
    # lebih dulu, lalu header chunk seperti ``Versi: 2026-v2 | Efektif: 2025-08-01``).
    for pattern in (_DATE_PATTERN, _VERSION_PATTERN):
        for match in pattern.finditer(reference):
            token = match.group(0)
            for source in (body, full_text):
                position = source.find(token)
                if position < 0:
                    continue
                if source is full_text and "Versi:" in full_text[: position + len(token) + 40]:
                    header_match = re.search(r"Versi:[^|\]]+\|\s*Efektif:[^|\]]+", full_text)
                    if header_match and token in header_match.group(0):
                        return _limit_quote(header_match.group(0))
                start = max(0, position - 120)
                end = min(len(source), position + len(token) + 120)
                return _limit_quote(source[start:end])
    best_sentence = ""
    best_score = -1
    for sentence in split_sentences(body, max_sentences=40):
        score = len(reference_terms & _terms(sentence))
        if score > best_score:
            best_score = score
            best_sentence = sentence
    return _limit_quote(best_sentence or body or full_text)


def _find_quote(
    passages: Sequence[RetrievedPassage],
    evidence_span: str,
    relevant_doc_ids: Set[str],
) -> Optional[Tuple[RetrievedPassage, str]]:
    """Cari passage + kalimat yang memuat evidence span; fallback overlap."""
    span = normalize_ws(evidence_span)
    candidates = [p for p in passages if not relevant_doc_ids or p.doc_id in relevant_doc_ids]
    if not candidates:
        candidates = list(passages)

    for passage in candidates:
        for sentence in split_sentences(_body_text(passage.text), max_sentences=60):
            if _contains_normalized(sentence, span):
                return passage, _limit_quote(sentence)
    # Evidence span kadang lebih panjang/terpotong; cari overlap kalimat terbaik.
    for passage in candidates:
        quote = _best_sentence_quote(passage, span)
        if quote and _terms(span) & _terms(quote):
            return passage, quote
    return None


def build_target_from_record(
    record: Dict[str, Any],
    passages: Sequence[RetrievedPassage],
) -> Optional[Dict[str, Any]]:
    """Bentuk target output B4 dari satu record benchmark train.

    Return ``None`` bila record answerable tidak punya sitasi yang bisa
    diverifikasi dari passage. Pemanggil dapat menambahkan oracle evidence lalu
    mencoba lagi.
    """
    answerability = str(record.get("answerability", "")).strip().lower()
    gold_answer = normalize_ws(record.get("gold_answer", ""))
    if answerability == "unanswerable":
        reason = gold_answer or "Tidak terjawab: korpus RPS tidak memuat bukti yang cukup."
        return {
            "answer": "",
            "claims": [],
            "citations": [],
            "valid_time": "",
            "verdict": "unknown",
            "abstain_reason": reason,
        }

    if not gold_answer:
        return None

    relevant = {
        str(doc_id)
        for doc_id in (record.get("relevant_doc_ids") or record.get("primary_doc_ids") or [])
        if str(doc_id).strip()
    }

    citations: List[Dict[str, str]] = []
    seen_quotes: Set[Tuple[str, str]] = set()
    claims_all = split_sentences(gold_answer, max_sentences=MAX_CLAIMS) or [gold_answer]
    claims_supported: List[str] = []

    # Align setiap claim dengan quote verbatim dari passage. Ini penting agar
    # target tidak memberi 3 claim tetapi hanya 1 quote yang mendukung sebagian.
    for claim in claims_all:
        claim_terms = _terms(claim)
        if not claim_terms:
            continue
        best: Optional[Tuple[float, RetrievedPassage, str]] = None
        for passage in passages:
            quote = _best_sentence_quote(passage, claim)
            if not quote:
                continue
            quote_terms = _terms(quote)
            overlap = len(claim_terms & quote_terms) / len(claim_terms)
            if passage.doc_id in relevant:
                overlap += 0.05
            if best is None or overlap > best[0]:
                best = (overlap, passage, quote)
        if best is None or best[0] < 0.15:
            continue
        _score, passage, quote = best
        claims_supported.append(claim)
        key = (passage.marker, quote)
        if key not in seen_quotes:
            seen_quotes.add(key)
            citations.append({"doc_id": passage.marker, "section": "", "quote": quote})

    if not citations:
        return None
    claims = claims_supported or claims_all[:1]
    valid_time = ""
    if str(record.get("slice", "")).strip().lower() == "temporal_conflict":
        ver_match = _VERSION_PATTERN.search(gold_answer)
        date_match = _DATE_PATTERN.search(gold_answer)
        ver_str = ver_match.group(0) if ver_match else ""
        date_str = date_match.group(0) if date_match else ""
        if not (ver_str and date_str):
            cited_markers = {str(c.get("doc_id", "")).upper() for c in citations}
            for p in passages:
                if cited_markers and p.marker.upper() not in cited_markers:
                    continue
                if not ver_str:
                    m = _VERSION_PATTERN.search(p.text)
                    if m:
                        ver_str = m.group(0)
                if not date_str:
                    m = _DATE_PATTERN.search(p.text)
                    if m:
                        date_str = m.group(0)
        valid_time = format_valid_time(ver_str, date_str)
    return order_target_keys(
        {
            "answer": gold_answer,
            "claims": claims,
            "citations": citations,
            "valid_time": valid_time,
            "verdict": "supported",
            "abstain_reason": "",
        }
    )


def load_corpus_docs(path: Path) -> List[Dict[str, Any]]:
    return read_jsonl(path)


def corpus_by_doc_id(docs: Iterable[Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
    return {str(doc.get("doc_id")): doc for doc in docs if doc.get("doc_id")}


def _passage_from_doc_section(
    doc: Dict[str, Any],
    section: str,
    marker: str,
    rank: int,
    score: float = 1.0,
) -> Optional[RetrievedPassage]:
    sections = doc.get("sections") or {}
    text = str(sections.get(section) or "").strip()
    if not text:
        return None
    if not text.startswith("[Fakultas:"):
        text = f"{format_doc_chunk_header(doc, section)} {text}"
    return RetrievedPassage(
        marker=marker,
        chunk_id=f"{doc.get('doc_id')}__{section}__oracle",
        doc_id=str(doc.get("doc_id", "")),
        section=section,
        kode_mk=str(doc.get("kode_mk", "")),
        nama_mk=str(doc.get("nama_mk", "")),
        prodi=str(doc.get("prodi", "")),
        score=score,
        rank=rank,
        text=text,
    )


def _oracle_passages_for_spans(
    record: Dict[str, Any],
    corpus: Dict[str, Dict[str, Any]],
) -> List[RetrievedPassage]:
    """Ambil section dokumen relevan yang memuat evidence span (oracle train)."""
    doc_ids = [
        str(doc_id)
        for doc_id in (record.get("relevant_doc_ids") or record.get("primary_doc_ids") or [])
        if str(doc_id).strip()
    ]
    spans = [str(span) for span in (record.get("evidence_spans") or []) if str(span).strip()]
    target_section = str(record.get("target_section") or "").strip()
    found: List[RetrievedPassage] = []
    seen: Set[Tuple[str, str]] = set()

    for doc_id in doc_ids:
        doc = corpus.get(doc_id)
        if not doc:
            continue
        sections = doc.get("sections") or {}
        ordered_sections = list(sections)
        if target_section in sections:
            ordered_sections = [target_section] + [s for s in ordered_sections if s != target_section]
        for section in ordered_sections:
            text = str(sections.get(section) or "")
            if not text:
                continue
            if spans and not any(_contains_normalized(text, span) for span in spans):
                continue
            key = (doc_id, section)
            if key in seen:
                continue
            passage = _passage_from_doc_section(doc, section, "S1", 1)
            if passage is not None:
                seen.add(key)
                found.append(passage)
            if spans and any(_contains_normalized(text, span) for span in spans):
                break
    return found


def attach_oracle_evidence(
    passages: Sequence[RetrievedPassage],
    record: Dict[str, Any],
    corpus: Dict[str, Dict[str, Any]],
    max_passages: int = 5,
) -> List[RetrievedPassage]:
    """Tambahkan oracle section hanya untuk evidence yang tidak terambil retrieval.

    Ini hanya dipakai saat *membangun data training* dari label train. Saat
    inference, retrieval tetap persis B4 dan tidak memakai fungsi ini.
    """
    selected: List[RetrievedPassage] = [replace(p) for p in passages[:max_passages]]
    oracle = _oracle_passages_for_spans(record, corpus)
    existing = {(p.doc_id, p.section) for p in selected}
    oracle_keys: Set[Tuple[str, str]] = set()

    for candidate in oracle:
        key = (candidate.doc_id, candidate.section)
        if key in existing:
            continue
        if len(selected) < max_passages:
            selected.append(candidate)
        else:
            # Jangan menimpa oracle sebelumnya. Ganti passage non-oracle paling
            # bawah; oracle dibutuhkan agar setiap evidence punya sitasi target.
            replacement = None
            for index in range(len(selected) - 1, -1, -1):
                selected_key = (selected[index].doc_id, selected[index].section)
                if selected_key not in oracle_keys:
                    replacement = index
                    break
            if replacement is None:
                replacement = len(selected) - 1
            selected[replacement] = candidate
        existing.add(key)
        oracle_keys.add(key)

    for index, passage in enumerate(selected, start=1):
        passage.marker = f"S{index}"
        passage.rank = index
    return selected


def build_training_example(
    record: Dict[str, Any],
    passages: Sequence[RetrievedPassage],
    target: Dict[str, Any],
    *,
    source: str,
    max_chars_per_passage: int = DEFAULT_MAX_CHARS_PER_PASSAGE,
    extra_metadata: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Susun satu baris training dengan format chat yang sama dengan B4 (sort_keys=False)."""
    query = str(record.get("query", "")).strip()
    ordered_target = order_target_keys(target)
    context = build_context(passages, max_chars_per_passage=max_chars_per_passage)
    messages = build_messages(B5_PROMPT_ID, query, context=context)
    messages.append(
        {
            "role": "assistant",
            "content": json.dumps(ordered_target, ensure_ascii=False, sort_keys=False),
        }
    )
    metadata: Dict[str, Any] = {
        "query_id": record.get("query_id"),
        "slice": record.get("slice"),
        "answerability": record.get("answerability"),
        "source": source,
        "doc_ids": [p.doc_id for p in passages],
        "passages": [p.as_dict() for p in passages],
        "context_sha256": hashlib.sha256(context.encode("utf-8")).hexdigest(),
    }
    if extra_metadata:
        metadata.update(extra_metadata)
    return {
        "id": f"{source}__{record.get('query_id', 'unknown')}",
        "messages": messages,
        "target": ordered_target,
        "metadata": metadata,
    }


def validate_target(
    target: Dict[str, Any],
    passages: Optional[Sequence[RetrievedPassage]] = None,
    *,
    max_quote_chars: int = MAX_QUOTE_CHARS,
    max_chars_per_passage: int = 0,
    max_answer_words: int = 0,
) -> List[str]:
    """Validasi kontrak target B5; sitasi memakai penanda S1/S2 dan kutipan verbatim."""
    errors: List[str] = []
    if not isinstance(target, dict):
        return ["target bukan objek"]
    answer = normalize_ws(target.get("answer", ""))
    abstain_reason = normalize_ws(target.get("abstain_reason", ""))
    verdict = str(target.get("verdict", "")).strip().lower()
    citations = target.get("citations") or []
    claims = target.get("claims") or []

    if verdict not in ("supported", "unknown"):
        errors.append(f"verdict tidak valid: {verdict!r}")
    if not answer and not abstain_reason:
        errors.append("answer dan abstain_reason kosong")
    if answer and abstain_reason:
        errors.append("answer dan abstain_reason tidak boleh sama-sama terisi")
    if max_answer_words > 0 and answer and len(answer.split()) > max_answer_words:
        errors.append(f"answer terlalu panjang ({len(answer.split())} > {max_answer_words} kata)")

    if not isinstance(citations, list):
        errors.append("citations bukan array")
        citations = []
    if not isinstance(claims, list):
        errors.append("claims bukan array")
        claims = []

    if answer and not citations:
        errors.append("answer terisi tetapi citations kosong")
    if not answer and citations:
        errors.append("abstain tetapi citations tidak kosong")
    if verdict == "supported" and not citations:
        errors.append("verdict supported tanpa sitasi")

    marker_to_passage = {p.marker.upper(): p for p in (passages or [])}
    for index, citation in enumerate(citations):
        if not isinstance(citation, dict):
            errors.append(f"citations[{index}] bukan objek")
            continue
        marker = str(citation.get("doc_id", "")).strip().upper()
        quote = normalize_ws(citation.get("quote", ""))
        if not re.fullmatch(r"S\d+", marker):
            errors.append(f"citations[{index}].doc_id bukan penanda S<n>: {marker!r}")
        if not quote:
            errors.append(f"citations[{index}] quote kosong")
        if max_quote_chars > 0 and len(quote) > max_quote_chars:
            errors.append(f"citations[{index}] quote melebihi {max_quote_chars} karakter ({len(quote)})")
        if passages and marker in marker_to_passage:
            passage_text = marker_to_passage[marker].text
            if max_chars_per_passage > 0:
                passage_text = passage_text[:max_chars_per_passage]
            if not _contains_normalized(passage_text, quote):
                errors.append(f"citations[{index}] quote tidak verbatim pada {marker}")
        elif passages and marker not in marker_to_passage:
            errors.append(f"citations[{index}] menunjuk penanda tak dikenal: {marker}")
    return errors


def validate_messages(
    messages: Sequence[Dict[str, str]],
    target: Optional[Dict[str, Any]] = None,
) -> List[str]:
    """Validasi struktur percakapan (3 turn polos atau multi-turn few-shot B2-B5)."""
    errors: List[str] = []
    roles = [str(message.get("role", "")) for message in messages]
    valid_roles = (
        len(roles) >= 3
        and len(roles) % 2 == 1
        and roles[0] == "system"
        and all(
            role == ("user" if idx % 2 == 1 else "assistant")
            for idx, role in enumerate(roles[1:], start=1)
        )
    )
    if not valid_roles:
        errors.append(
            f"roles harus [system, (user, assistant)+], ditemukan {roles}"
        )
    if len(messages) >= 3 and roles[-1] == "assistant":
        try:
            assistant_target = json.loads(str(messages[-1].get("content", "")))
        except json.JSONDecodeError as exc:
            errors.append(f"assistant content bukan JSON: {exc}")
            assistant_target = None
        if assistant_target is not None:
            errors.extend(validate_target(assistant_target))
            if set(CONTRACT_KEY_ORDER).issubset(assistant_target.keys()):
                actual_order = [k for k in assistant_target.keys() if k in CONTRACT_KEY_ORDER]
                if tuple(actual_order) != CONTRACT_KEY_ORDER:
                    errors.append(
                        f"urutan kunci JSON bukan kontrak standar: {actual_order}"
                    )
    if target is not None:
        errors.extend(validate_target(target))
    return errors


def load_train_and_dev_records(benchmark_dir: Path) -> Dict[str, List[Dict[str, Any]]]:
    return {
        "train": read_jsonl(split_path(benchmark_dir, "train")),
        "dev": read_jsonl(split_path(benchmark_dir, "dev")),
        "test": read_jsonl(split_path(benchmark_dir, "test")),
    }


def excluded_doc_and_course_ids(
    benchmark_dir: Path,
    corpus: Dict[str, Dict[str, Any]],
) -> Dict[str, Set[str]]:
    """Kumpulkan doc_id/kode_mk yang muncul di dev/test untuk audit leakage.

    Dokumen yang relevan (bahkan level 0 di qrels) pada split dev/test tidak boleh
    dipakai sebagai bahan data sintetis. Ini lebih ketat daripada hanya mengecek
    ``relevant_doc_ids`` benchmark.
    """
    splits = load_train_and_dev_records(benchmark_dir)
    query_ids = {
        str(row.get("query_id"))
        for split in ("dev", "test")
        for row in splits[split]
        if row.get("query_id")
    }
    doc_ids: Set[str] = set()
    for split in ("dev", "test"):
        for row in splits[split]:
            doc_ids.update(str(d) for d in (row.get("relevant_doc_ids") or []))
            doc_ids.update(str(d) for d in (row.get("primary_doc_ids") or []))

    qrels_path = Path(benchmark_dir) / "qrels.jsonl"
    if qrels_path.exists():
        for row in read_jsonl(qrels_path):
            if str(row.get("query_id")) in query_ids and row.get("doc_id"):
                doc_ids.add(str(row["doc_id"]))

    course_ids = {
        str(corpus[doc_id].get("kode_mk"))
        for doc_id in doc_ids
        if doc_id in corpus and corpus[doc_id].get("kode_mk")
    }
    return {"doc_ids": doc_ids, "kode_mk": course_ids}


def assert_no_leakage(
    train_rows: Sequence[Dict[str, Any]],
    excluded_doc_ids: Set[str],
    source: str = "train",
) -> None:
    """Pastikan row training tidak memakai dokumen dev/test."""
    offenders = []
    for row in train_rows:
        metadata = row.get("metadata") or {}
        seen_docs = {
            str(passage.get("doc_id"))
            for passage in (metadata.get("passages") or [])
            if passage.get("doc_id")
        }
        seen_docs.update(str(d) for d in (metadata.get("doc_ids") or []) if d)
        for doc_id in sorted(seen_docs & excluded_doc_ids):
            offenders.append((row.get("id"), doc_id))
    if offenders:
        sample = ", ".join(f"{rid}:{doc_id}" for rid, doc_id in offenders[:5])
        raise ValueError(
            f"Leakage {source}: {len(offenders)} row memakai dokumen dev/test ({sample})."
        )


def find_ood_faculty_hits(
    rows: Sequence[Dict[str, Any]],
    corpus: Mapping[str, Mapping[str, Any]],
    ood_faculties: Iterable[str] = DEFAULT_OOD_FACULTIES,
) -> List[Dict[str, Any]]:
    """Cari baris training yang memuat dokumen dari fakultas OOD (A4)."""
    ood_set = {str(f).strip().upper() for f in ood_faculties if str(f).strip()}
    hits: List[Dict[str, Any]] = []
    for row in rows:
        metadata = row.get("metadata") or {}
        doc_ids = {
            str(p.get("doc_id"))
            for p in (metadata.get("passages") or [])
            if p.get("doc_id")
        }
        doc_ids.update(str(d) for d in (metadata.get("doc_ids") or []) if d)
        offending: List[Tuple[str, str]] = []
        for doc_id in sorted(doc_ids):
            doc = corpus.get(doc_id)
            fak = str((doc or {}).get("kode_fakultas") or "").strip().upper()
            if fak in ood_set:
                offending.append((doc_id, fak))
        if offending:
            hits.append(
                {
                    "id": row.get("id"),
                    "docs": [{"doc_id": d, "kode_fakultas": f} for d, f in offending],
                }
            )
    return hits


def assert_no_ood_faculties(
    train_rows: Sequence[Dict[str, Any]],
    corpus: Mapping[str, Mapping[str, Any]],
    ood_faculties: Iterable[str] = DEFAULT_OOD_FACULTIES,
    source: str = "train",
) -> None:
    """Pastikan baris training tidak memuat dokumen dari fakultas OOD (FEB/FH/FMIPA)."""
    hits = find_ood_faculty_hits(train_rows, corpus, ood_faculties=ood_faculties)
    if hits:
        sample = ", ".join(
            f"{h['id']}:{h['docs'][0]['doc_id']}({h['docs'][0]['kode_fakultas']})"
            for h in hits[:5]
        )
        raise ValueError(
            f"OOD leakage {source}: {len(hits)} row memuat fakultas OOD ({sample})."
        )
