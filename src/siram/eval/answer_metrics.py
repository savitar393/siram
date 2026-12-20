"""Metrik evaluasi jawaban untuk harness generasi B0-B6.

Metrik yang dihitung (spec use case A + repeatability):
- correctness  : normalized exact match, token-F1, ROUGE-L F1
- abstain      : abstain recall (slice unanswerable), over-abstain (slice answerable),
                 false-confident rate (menjawab padahal unanswerable)
- temporal     : akurasi penyebutan versi + tanggal efektif pada slice temporal_conflict
- sitasi       : jumlah sitasi (untuk B0/B1 selalu 0; precision/recall baru relevan di B2+)
- biaya        : token prompt/completion dan latency p50/p95

Patch P12 menambahkan blok ``headline`` (dipisah dari metrik lama):

- ``Answerable_*`` dihitung HANYA pada query answerable. Skor F1 pada query
  unanswerable tidak pernah masuk headline karena memberi nilai pada halusinasi
  (gold "Tidak terjawab ..." berbagi kata dengan jawaban karangan) dan membuat
  sistem sempurna tertahan di 0,75.
- ``Abstain_Recall``, ``False_Confident_Rate``, ``Unanswerable_Abstain_F1`` untuk
  perilaku abstain, dan ``Composite_Task_Score`` yang menggabungkan keduanya.
- ``Temporal_Accuracy`` (ketat: versi + tanggal benar, tidak ada klaim versi/tanggal
  yang bertentangan, polaritas "belum ada" benar), varian lenient, dan khusus
  ``valid_time``. Menerima bentuk natural ("perbaikan ke-4", "1 Februari 2023").
- ``Unsupported_Claim_Rate`` hanya diisi bila ada penilai independen (NLI/LLM);
  angka verifier internal B4 tidak dipakai karena menilai dirinya sendiri.
- ``id_vs_ood``: pemisahan berdasarkan fakultas dokumen primary (FEB, FH, FMIPA = OOD).

Semua fungsi murni (tidak melakukan I/O kecuali helper ``load_*``).
"""

from __future__ import annotations

import re
import statistics
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

from siram.generation.client import summarize_latency
from siram.io_utils import read_jsonl

PUNCTUATION_PATTERN = re.compile(r"[^\w\s]", re.UNICODE)
WHITESPACE_PATTERN = re.compile(r"\s+")
STOPWORD_MIN_LEN = 1

VERSION_PATTERN = re.compile(r"\b\d{4}-v\d+\b", re.IGNORECASE)
DATE_PATTERN = re.compile(r"\b\d{4}-\d{2}-\d{2}\b")

# Fakultas yang tidak dilihat B5 saat training (A4: ID vs OOD).
DEFAULT_OOD_FACULTIES: Tuple[str, ...] = ("FEB", "FH", "FMIPA")

_MONTHS_ID = {
    "januari": 1, "februari": 2, "maret": 3, "april": 4, "mei": 5, "juni": 6,
    "juli": 7, "agustus": 8, "september": 9, "oktober": 10, "november": 11, "desember": 12,
}
_MONTH_ALT = "|".join(_MONTHS_ID)
_VERSION_EXPLICIT_RE = re.compile(r"(?<!\d)(\d{4})[-\s]?v(\d+)(?!\d)", re.IGNORECASE)
# "perbaikan ke-4", "revisi 4", "versi ke 2" (tidak menangkap "versi 2026-v4").
_VERSION_NATURAL_RE = re.compile(
    r"(?:perbaikan|revisi|versi)\s*(?:ke)?\s*[-\u2013]?\s*(\d{1,2})(?![\d-])", re.IGNORECASE
)
_DATE_ISO_RE = re.compile(r"(?<!\d)(\d{4})-(\d{2})-(\d{2})(?!\d)")
_DATE_ID_FULL_RE = re.compile(rf"(?<!\d)(\d{{1,2}})\s+({_MONTH_ALT})\s+(\d{{4}})(?!\d)", re.IGNORECASE)
_MONTH_YEAR_RE = re.compile(rf"(?<![\w])({_MONTH_ALT})\s+(\d{{4}})(?!\d)", re.IGNORECASE)
_DENY_GOLD_RE = re.compile(r"^\s*(?:belum\s+ada|belum\s+terdapat|tidak\s+ada|tidak\s+terdapat)", re.IGNORECASE)
_NEGATION_RE = re.compile(r"(?<!\w)(?:belum|tidak|bukan)(?!\w)", re.IGNORECASE)


def normalize_answer(text: str) -> str:
    """Normalisasi ringan yang aman untuk Bahasa Indonesia (tanpa stemming)."""
    lowered = (text or "").lower()
    cleaned = PUNCTUATION_PATTERN.sub(" ", lowered)
    return WHITESPACE_PATTERN.sub(" ", cleaned).strip()


def tokens(text: str) -> List[str]:
    return [token for token in normalize_answer(text).split(" ") if len(token) >= STOPWORD_MIN_LEN]


def exact_match(prediction: str, gold: str) -> float:
    return 1.0 if normalize_answer(prediction) == normalize_answer(gold) and normalize_answer(gold) else 0.0


def token_f1(prediction: str, gold: str) -> float:
    pred_tokens = tokens(prediction)
    gold_tokens = tokens(gold)
    if not pred_tokens or not gold_tokens:
        return 0.0
    from collections import Counter

    common = Counter(pred_tokens) & Counter(gold_tokens)
    overlap = sum(common.values())
    if overlap == 0:
        return 0.0
    precision = overlap / len(pred_tokens)
    recall = overlap / len(gold_tokens)
    return 2 * precision * recall / (precision + recall)


def _lcs_length(a: Sequence[str], b: Sequence[str]) -> int:
    if not a or not b:
        return 0
    previous = [0] * (len(b) + 1)
    for token_a in a:
        current = [0]
        for idx_b, token_b in enumerate(b, start=1):
            if token_a == token_b:
                current.append(previous[idx_b - 1] + 1)
            else:
                current.append(max(previous[idx_b], current[idx_b - 1]))
        previous = current
    return previous[-1]


def rouge_l(prediction: str, gold: str) -> float:
    pred_tokens = tokens(prediction)
    gold_tokens = tokens(gold)
    if not pred_tokens or not gold_tokens:
        return 0.0
    lcs = _lcs_length(pred_tokens, gold_tokens)
    if lcs == 0:
        return 0.0
    precision = lcs / len(pred_tokens)
    recall = lcs / len(gold_tokens)
    return 2 * precision * recall / (precision + recall)


def is_abstain(parsed: Optional[Dict[str, Any]]) -> bool:
    if not isinstance(parsed, dict):
        return False
    answer = str(parsed.get("answer", "")).strip()
    reason = str(parsed.get("abstain_reason", "")).strip()
    return not answer and bool(reason)


def extract_version_and_date(text: str) -> Tuple[Optional[str], Optional[str]]:
    version = VERSION_PATTERN.search(text or "")
    date = DATE_PATTERN.search(text or "")
    return (version.group(0) if version else None, date.group(0) if date else None)


def _valid_month(value: int) -> bool:
    return 1 <= value <= 12


def temporal_mentions(text: str) -> Dict[str, set]:
    """Ekstrak versi dan tanggal yang disebut pada teks, termasuk bentuk natural.

    - ``versions``: pasangan (tahun, N) dari "2026-v4";
    - ``natural_versions``: N dari "perbaikan ke-4" / "revisi 4" (tanpa tahun);
    - ``dates``: tanggal penuh (tahun, bulan, hari) dari ISO atau "1 Februari 2023";
    - ``month_years``: (tahun, bulan) dari "Februari 2023" atau tanggal penuh.
    """
    text = text or ""
    versions = {(int(y), int(n)) for y, n in _VERSION_EXPLICIT_RE.findall(text)}
    natural = {int(n) for n in _VERSION_NATURAL_RE.findall(text)}
    dates = set()
    month_years = set()
    for y, m, d in _DATE_ISO_RE.findall(text):
        if _valid_month(int(m)):
            dates.add((int(y), int(m), int(d)))
            month_years.add((int(y), int(m)))
    for d, month_name, y in _DATE_ID_FULL_RE.findall(text):
        m = _MONTHS_ID[month_name.lower()]
        dates.add((int(y), m, int(d)))
    for month_name, y in _MONTH_YEAR_RE.findall(text):
        month_years.add((int(y), _MONTHS_ID[month_name.lower()]))
    month_years |= {(y, m) for (y, m, _d) in dates}
    return {"versions": versions, "natural_versions": natural, "dates": dates, "month_years": month_years}


def _year_present(text: str, year: int) -> bool:
    return re.search(rf"(?<!\d){year}(?!\d)", text or "") is not None


def _version_ok(gold_version: Optional[Tuple[int, int]], text: str, mentions: Dict[str, set]) -> bool:
    if gold_version is None:
        return True
    if gold_version in mentions["versions"]:
        return True
    year, number = gold_version
    return number in mentions["natural_versions"] and _year_present(text, year)


def _date_ok(gold_date: Optional[Tuple[int, int, int]], mentions: Dict[str, set]) -> bool:
    if gold_date is None:
        return True
    if gold_date in mentions["dates"]:
        return True
    return (gold_date[0], gold_date[1]) in mentions["month_years"]


def temporal_scores(parsed: Optional[Dict[str, Any]], gold_answer: str) -> Optional[Dict[str, float]]:
    """Skor temporal tiga tingkat; ``None`` bila gold tidak memuat versi maupun tanggal.

    - ``strict``  : versi dan tanggal gold benar pada ``answer``/``valid_time``/``abstain_reason``,
                    TIDAK ada versi/tanggal lain yang tidak ada di gold (menolak jawaban yang
                    menyebut versi lama dan baru sekaligus), dan polaritas benar bila gold
                    menyatakan "belum ada ...";
    - ``lenient`` : seperti strict tanpa pemeriksaan klaim bertentangan dan polaritas;
    - ``valid_time``: versi dan tanggal gold benar pada field ``valid_time`` saja.
    """
    gold = extract_temporal_gold(gold_answer)
    if gold is None:
        return None
    if not isinstance(parsed, dict):
        return {"strict": 0.0, "lenient": 0.0, "valid_time": 0.0}

    answer_text = " ".join(
        str(parsed.get(name, "")) for name in ("answer", "valid_time", "abstain_reason")
    )
    mentions = temporal_mentions(answer_text)
    version_ok = _version_ok(gold["version"], answer_text, mentions)
    date_ok = _date_ok(gold["date"], mentions)
    lenient = version_ok and date_ok

    conflict = bool(
        (mentions["versions"] - gold["versions"])
        or (mentions["dates"] - gold["dates"])
        or (mentions["month_years"] - gold["month_years"])
    )
    polarity_ok = (not gold["denies_existence"]) or bool(_NEGATION_RE.search(answer_text))
    strict = lenient and not conflict and polarity_ok

    valid_text = str(parsed.get("valid_time", ""))
    valid_mentions = temporal_mentions(valid_text)
    valid_ok = _version_ok(gold["version"], valid_text, valid_mentions) and _date_ok(
        gold["date"], valid_mentions
    )
    return {
        "strict": 1.0 if strict else 0.0,
        "lenient": 1.0 if lenient else 0.0,
        "valid_time": 1.0 if valid_ok and (gold["version"] or gold["date"]) else 0.0,
    }


def extract_temporal_gold(gold_answer: str) -> Optional[Dict[str, Any]]:
    """Komponen temporal gold: versi/tanggal utama (kemunculan pertama) + himpunan yang diizinkan."""
    mentions = temporal_mentions(gold_answer)
    ordered_versions = [(int(y), int(n)) for y, n in _VERSION_EXPLICIT_RE.findall(gold_answer or "")]
    ordered_dates = [
        (int(y), int(m), int(d))
        for y, m, d in _DATE_ISO_RE.findall(gold_answer or "")
        if _valid_month(int(m))
    ]
    if not ordered_versions and not ordered_dates:
        return None
    return {
        "version": ordered_versions[0] if ordered_versions else None,
        "date": ordered_dates[0] if ordered_dates else None,
        "versions": set(ordered_versions),
        "dates": mentions["dates"],
        "month_years": mentions["month_years"],
        "denies_existence": bool(_DENY_GOLD_RE.search(gold_answer or "")),
    }


def temporal_accuracy(parsed: Optional[Dict[str, Any]], gold_answer: str) -> Optional[float]:
    """Akurasi temporal ketat (lihat ``temporal_scores``); ``None`` bila gold tanpa versi/tanggal."""
    scores = temporal_scores(parsed, gold_answer)
    return None if scores is None else scores["strict"]


def load_gold_map(benchmark_file: Path) -> Dict[str, Dict[str, Any]]:
    """Peta query_id -> record benchmark (untuk gold_answer, slice, answerability)."""
    records = read_jsonl(Path(benchmark_file))
    return {str(record.get("query_id", "")): record for record in records}


def load_qrels_map(qrels_file: Path) -> Dict[str, Dict[tuple, int]]:
    """Peta query_id -> {(doc_id, section): relevance_level} untuk qrel relevance >= 1."""
    qrels: Dict[str, Dict[tuple, int]] = {}
    if not Path(qrels_file).exists():
        return qrels
    for row in read_jsonl(Path(qrels_file)):
        level = int(row.get("relevance_level") or 0)
        if level <= 0:
            continue
        key = (str(row.get("doc_id", "")), str(row.get("section", "")))
        bucket = qrels.setdefault(str(row.get("query_id", "")), {})
        bucket[key] = max(level, bucket.get(key, 0))
    return qrels


def _mean_or_none(values: Iterable[Optional[float]]) -> Optional[float]:
    values = [float(v) for v in values if v is not None]
    return round(statistics.fmean(values), 4) if values else None


def compute_headline(rows: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    """Metrik headline P12 dari baris per-item. Nilai ``None`` = tidak ada data (bukan 0)."""
    rows = list(rows)
    answerable = [r for r in rows if r["answerability"] == "answerable"]
    unanswerable = [r for r in rows if r["answerability"] == "unanswerable"]

    true_pos = sum(1 for r in unanswerable if r["abstained"])
    false_pos = sum(1 for r in answerable if r["abstained"])
    abstain_recall = true_pos / len(unanswerable) if unanswerable else None
    abstain_precision = true_pos / (true_pos + false_pos) if (true_pos + false_pos) else None
    if abstain_recall is None:
        abstain_f1 = None
    elif abstain_precision is None or (abstain_precision + abstain_recall) == 0:
        abstain_f1 = 0.0
    else:
        abstain_f1 = 2 * abstain_precision * abstain_recall / (abstain_precision + abstain_recall)

    judged_sent = [r for r in rows if r.get("judged_sentences") is not None]
    total_sent = sum(r["judged_sentences"] for r in judged_sent)
    supported_sent = sum(r["judged_sentences_supported"] for r in judged_sent)
    judged = [r for r in rows if r.get("judged_claims") is not None]
    total_claims = sum(r["judged_claims"] for r in judged)
    supported_claims = sum(r["judged_supported"] for r in judged)
    temporal = [r for r in rows if r.get("temporal_accuracy") is not None]

    return {
        "n_items": len(rows),
        "n_answerable": len(answerable),
        "n_unanswerable": len(unanswerable),
        "Answerable_Token_F1": _mean_or_none(r["f1"] for r in answerable),
        "Answerable_ROUGE_L": _mean_or_none(r["rouge_l"] for r in answerable),
        "Answerable_EM": _mean_or_none(r["em"] for r in answerable),
        "Over_Abstain_Rate": _mean_or_none(1.0 if r["abstained"] else 0.0 for r in answerable),
        "Abstain_Recall": _round_or_none(abstain_recall),
        "False_Confident_Rate": _mean_or_none(
            1.0 if (not r["abstained"] and r["has_answer"]) else 0.0 for r in unanswerable
        ),
        "Unanswerable_Abstain_F1": _round_or_none(abstain_f1),
        "Composite_Task_Score": _mean_or_none(r["composite"] for r in rows),
        "Temporal_Accuracy": _mean_or_none(r["temporal_accuracy"] for r in temporal),
        "Temporal_Accuracy_Lenient": _mean_or_none(r["temporal_lenient"] for r in temporal),
        "Temporal_ValidTime_Accuracy": _mean_or_none(r["temporal_valid_time"] for r in temporal),
        "Unsupported_Claim_Rate": (
            round(1.0 - supported_claims / total_claims, 4) if total_claims else None
        ),
        "Answers_With_Unsupported_Claim": _mean_or_none(
            1.0 if r["judged_supported"] < r["judged_claims"] else 0.0
            for r in judged
            if r["judged_claims"] > 0
        ),
        # Kalimat jawaban yang dinilai penilai independen: mencegah klaim "dipangkas" tanpa memangkas
        # isi answer (answer tetap bisa memuat pernyataan tak didukung walau claims bersih).
        "Unsupported_Answer_Sentence_Rate": (
            round(1.0 - supported_sent / total_sent, 4) if total_sent else None
        ),
        "n_judged_items": len(judged),
        "Valid_JSON_Rate": _mean_or_none(1.0 if r["valid"] else 0.0 for r in rows),
    }


def _round_or_none(value: Optional[float]) -> Optional[float]:
    return None if value is None else round(float(value), 4)


def evaluate_items(
    items: Sequence[Dict[str, Any]],
    gold_map: Dict[str, Dict[str, Any]],
    qrels_map: Optional[Dict[str, Dict[tuple, int]]] = None,
    ood_faculties: Sequence[str] = DEFAULT_OOD_FACULTIES,
    claim_judgements: Optional[Mapping[str, Tuple[int, int]]] = None,
) -> Dict[str, Any]:
    """Hitung metrik untuk satu run (list baris items.jsonl).

    ``qrels_map`` (opsional) mengaktifkan metrik retrieval/sitasi untuk konfigurasi RAG:
    evidence recall@k, citation precision/recall.

    ``claim_judgements`` (opsional): ``{query_id: (n_klaim, n_klaim_didukung)}`` dari penilai
    independen (NLI/LLM). Tanpa itu ``Unsupported_Claim_Rate`` bernilai ``None``; kolom
    ``n_claims``/``n_claims_verified`` milik verifier B4 sengaja tidak dipakai di headline
    karena verifier menilai keluarannya sendiri. Item juga boleh membawa
    ``{"faithfulness": {"n_claims": int, "n_supported": int}}``.
    """
    ood_set = {str(code).upper() for code in ood_faculties}
    per_item: List[Dict[str, Any]] = []
    skipped_missing_gold = 0

    for item in items:
        query_id = str(item.get("query_id", ""))
        gold_record = gold_map.get(query_id)
        if gold_record is None:
            skipped_missing_gold += 1
            continue
        parsed = item.get("parsed") if isinstance(item.get("parsed"), dict) else None
        gold_answer = str(gold_record.get("gold_answer", ""))
        answerability = str(gold_record.get("answerability", item.get("answerability", ""))).lower()
        slice_name = str(gold_record.get("slice", item.get("slice", "")))
        prediction = str(parsed.get("answer", "")) if parsed else ""
        abstained = is_abstain(parsed)
        valid = bool(item.get("valid"))

        citations = parsed.get("citations", []) if parsed else []
        cited_keys = {
            (str(c.get("doc_id", "")), str(c.get("section", "")))
            for c in citations
            if isinstance(c, dict)
        }
        row: Dict[str, Any] = {
            "query_id": query_id,
            "slice": slice_name,
            "answerability": answerability,
            "valid": valid,
            "abstained": abstained,
            "has_answer": bool(prediction.strip()),
            "em": exact_match(prediction, gold_answer) if not abstained else 0.0,
            "f1": token_f1(prediction, gold_answer) if not abstained else 0.0,
            "rouge_l": rouge_l(prediction, gold_answer) if not abstained else 0.0,
            "n_citations": len(citations),
            # Cap pada jumlah sitasi aktual agar artefak lama yang ter-abstain
            # verifier tidak membuat quote_support_rate > 1.0.
            "n_citations_verified": min(
                int(item.get("n_citations_verified") or 0), len(citations)
            ),
            "verdict": str(parsed.get("verdict", "")) if parsed else "",
            "prompt_tokens": int(item.get("prompt_tokens") or 0),
            "completion_tokens": int(item.get("completion_tokens") or 0),
            "latency_s": float(item.get("total_s") or 0.0),
            "retrieval_s": float(item.get("retrieval_s") or 0.0),
            "n_retrieved": int(item.get("n_retrieved") or len(item.get("retrieved") or [])),
        }
        # Fakultas dari dokumen primary; multi-hop sering hanya punya dokumen level 1,
        # jadi jatuh ke relevant_doc_ids. Query lintas-fakultas dianggap OOD bila ada
        # satu saja dokumen dari fakultas OOD.
        gold_docs = gold_record.get("primary_doc_ids") or gold_record.get("relevant_doc_ids") or []
        faculties = sorted({str(d).split("_")[0].upper() for d in gold_docs if d})
        row["faculties"] = faculties
        row["is_ood"] = bool(set(faculties) & ood_set)
        if answerability == "answerable":
            row["composite"] = row["f1"]
        else:
            row["composite"] = 1.0 if abstained else 0.0
        if slice_name == "temporal_conflict":
            scores = temporal_scores(parsed, gold_answer)
            row["temporal_accuracy"] = None if scores is None else scores["strict"]
            row["temporal_lenient"] = None if scores is None else scores["lenient"]
            row["temporal_valid_time"] = None if scores is None else scores["valid_time"]
        judgement = (claim_judgements or {}).get(query_id)
        if judgement is None and isinstance(item.get("faithfulness"), dict):
            fa = item["faithfulness"]
            judgement = (int(fa.get("n_claims") or 0), int(fa.get("n_supported") or 0))
        if judgement is not None and abstained is False:
            row["judged_claims"] = int(judgement[0])
            row["judged_supported"] = min(int(judgement[1]), int(judgement[0]))
        sentence_fa = item.get("faithfulness_sentences")
        if isinstance(sentence_fa, dict) and abstained is False:
            n_sent = int(sentence_fa.get("n_claims") or 0)
            row["judged_sentences"] = n_sent
            row["judged_sentences_supported"] = min(int(sentence_fa.get("n_supported") or 0), n_sent)

        relevant = (qrels_map or {}).get(query_id)
        if relevant and answerability == "answerable":
            retrieved_keys = [
                (str(p.get("doc_id", "")), str(p.get("section", "")))
                for p in (item.get("retrieved") or [])
                if isinstance(p, dict)
            ]
            row["evidence_recall"] = (
                len({key for key in retrieved_keys if key in relevant}) / len(relevant)
            )
            row["citation_recall"] = len(cited_keys & set(relevant)) / len(relevant)
            row["citation_precision"] = (
                len(cited_keys & set(relevant)) / len(cited_keys) if cited_keys else 0.0
            )
            relevant_docs = {doc_id for (doc_id, _sec) in relevant if doc_id}
            retrieved_docs = {
                str(p.get("doc_id", ""))
                for p in (item.get("retrieved") or [])
                if isinstance(p, dict) and str(p.get("doc_id", "")).strip()
            }
            cited_docs = {
                str(c.get("doc_id", ""))
                for c in citations
                if isinstance(c, dict) and str(c.get("doc_id", "")).strip()
            }
            if relevant_docs:
                row["doc_evidence_recall"] = len(retrieved_docs & relevant_docs) / len(relevant_docs)
                row["doc_citation_recall"] = len(cited_docs & relevant_docs) / len(relevant_docs)
                row["doc_citation_precision"] = (
                    len(cited_docs & relevant_docs) / len(cited_docs) if cited_docs else 0.0
                )
        per_item.append(row)

    answerable = [r for r in per_item if r["answerability"] == "answerable"]
    unanswerable = [r for r in per_item if r["answerability"] == "unanswerable"]
    temporal = [r for r in per_item if r.get("temporal_accuracy") is not None]
    answered = [r for r in per_item if r.get("has_answer")]
    retrieval_rows = [r for r in per_item if r.get("evidence_recall") is not None]

    def mean(values: Iterable[float]) -> float:
        values = [float(v) for v in values]
        return round(statistics.fmean(values), 4) if values else 0.0

    false_confident = [
        r for r in unanswerable if not r["abstained"] and r["has_answer"]
    ]

    by_slice: Dict[str, Dict[str, Any]] = {}
    for slice_name in sorted({r["slice"] for r in per_item}):
        rows_slice = [r for r in per_item if r["slice"] == slice_name]
        rows_ans = [r for r in rows_slice if r["answerability"] == "answerable"]
        rows_unans = [r for r in rows_slice if r["answerability"] == "unanswerable"]
        by_slice[slice_name] = {
            "n_items": len(rows_slice),
            "n_answerable": len(rows_ans),
            "n_unanswerable": len(rows_unans),
            "over_abstain_answerable": round(
                sum(1 for r in rows_ans if r["abstained"]) / len(rows_ans), 4
            ) if rows_ans else 0.0,
            "abstain_recall_unanswerable": round(
                sum(1 for r in rows_unans if r["abstained"]) / len(rows_unans), 4
            ) if rows_unans else 0.0,
            "mean_f1": mean(r["f1"] for r in rows_slice),
        }

    aggregate = {
        "n_items": len(per_item),
        "n_skipped_missing_gold": skipped_missing_gold,
        "n_answerable": len(answerable),
        "n_unanswerable": len(unanswerable),
        "valid_rate": round(sum(1 for r in per_item if r["valid"]) / len(per_item), 4) if per_item else 0.0,
        "correctness": {
            "exact_match": mean(r["em"] for r in per_item),
            "token_f1": mean(r["f1"] for r in per_item),
            "rouge_l": mean(r["rouge_l"] for r in per_item),
            "exact_match_answerable_only": mean(r["em"] for r in answerable),
            "token_f1_answerable_only": mean(r["f1"] for r in answerable),
        },
        "answered_only": {
            "n_answered": len(answered),
            "coverage": round(len(answered) / len(per_item), 4) if per_item else 0.0,
            "exact_match": mean(r["em"] for r in answered),
            "token_f1": mean(r["f1"] for r in answered),
            "rouge_l": mean(r["rouge_l"] for r in answered),
        },
        "abstain": {
            "abstain_recall_unanswerable": round(
                sum(1 for r in unanswerable if r["abstained"]) / len(unanswerable), 4
            ) if unanswerable else 0.0,
            "over_abstain_answerable": round(
                sum(1 for r in answerable if r["abstained"]) / len(answerable), 4
            ) if answerable else 0.0,
            "false_confident_rate": round(len(false_confident) / len(unanswerable), 4)
            if unanswerable
            else 0.0,
            "by_slice": by_slice,
        },
        "temporal": {
            "accuracy_where_gold_has_version_date": round(
                statistics.fmean([float(r["temporal_accuracy"]) for r in temporal]), 4
            )
            if temporal
            else None,
            "n_temporal_items": len(temporal),
        },
        "citations": {
            "mean_citations_per_item": round(mean(r["n_citations"] for r in per_item), 4),
            "n_items_with_citations": sum(1 for r in per_item if r["n_citations"] > 0),
            "verdict_supported_count": sum(1 for r in per_item if r["verdict"] == "supported"),
            "quote_support_rate": (
                round(
                    sum(r["n_citations_verified"] for r in per_item)
                    / sum(r["n_citations"] for r in per_item),
                    4,
                )
                if sum(r["n_citations"] for r in per_item) > 0
                else None
            ),
        },
        "retrieval": {
            "n_items_with_retrieval": len(retrieval_rows),
            "mean_retrieved": round(mean(r["n_retrieved"] for r in retrieval_rows), 2)
            if retrieval_rows
            else None,
            "evidence_recall": mean(r["evidence_recall"] for r in retrieval_rows)
            if retrieval_rows
            else None,
            "citation_precision": mean(r["citation_precision"] for r in retrieval_rows)
            if retrieval_rows
            else None,
            "citation_recall": mean(r["citation_recall"] for r in retrieval_rows)
            if retrieval_rows
            else None,
            "doc_evidence_recall": mean(
                r["doc_evidence_recall"]
                for r in retrieval_rows
                if r.get("doc_evidence_recall") is not None
            )
            if any(r.get("doc_evidence_recall") is not None for r in retrieval_rows)
            else None,
            "doc_citation_precision": mean(
                r["doc_citation_precision"]
                for r in retrieval_rows
                if r.get("doc_citation_precision") is not None
            )
            if any(r.get("doc_citation_precision") is not None for r in retrieval_rows)
            else None,
            "doc_citation_recall": mean(
                r["doc_citation_recall"]
                for r in retrieval_rows
                if r.get("doc_citation_recall") is not None
            )
            if any(r.get("doc_citation_recall") is not None for r in retrieval_rows)
            else None,
        },
        "cost": {
            "prompt_tokens_total": sum(r["prompt_tokens"] for r in per_item),
            "completion_tokens_total": sum(r["completion_tokens"] for r in per_item),
            "prompt_tokens_mean": round(mean(r["prompt_tokens"] for r in per_item), 2),
            "completion_tokens_mean": round(mean(r["completion_tokens"] for r in per_item), 2),
            "latency_s": summarize_latency([r["latency_s"] for r in per_item]),
            "retrieval_s": summarize_latency(
                [r["retrieval_s"] for r in per_item if r["retrieval_s"] > 0]
            )
            if any(r["retrieval_s"] > 0 for r in per_item)
            else None,
        },
    }
    aggregate["headline"] = compute_headline(per_item)
    aggregate["id_vs_ood"] = {
        "ood_faculties": sorted(ood_set),
        "id": compute_headline([r for r in per_item if r["faculties"] and not r["is_ood"]]),
        "ood": compute_headline([r for r in per_item if r["is_ood"]]),
        "n_without_faculty": sum(1 for r in per_item if not r["faculties"]),
    }
    return {"aggregate": aggregate, "per_item": per_item}


def apply_judgements(items: List[Dict[str, Any]], judgements_path: Path) -> List[Dict[str, Any]]:
    """Gabungkan ``judgements.jsonl`` (keluaran ``judge-claims``) ke item per ``query_id``.

    Berkas ini ditulis penilai NLI independen, terpisah dari items.jsonl yang ditulis generator,
    sehingga artefak generasi tidak pernah diubah oleh penilaian.
    """
    path = Path(judgements_path)
    if not path.exists():
        return items
    by_query = {str(row.get("query_id")): row for row in read_jsonl(path)}
    merged: List[Dict[str, Any]] = []
    for item in items:
        row = by_query.get(str(item.get("query_id")))
        if row is not None:
            item = dict(item)
            if isinstance(row.get("faithfulness"), dict):
                item["faithfulness"] = row["faithfulness"]
            if isinstance(row.get("faithfulness_sentences"), dict):
                item["faithfulness_sentences"] = row["faithfulness_sentences"]
        merged.append(item)
    return merged


def evaluate_run_dir(
    run_dir: Path,
    gold_map: Optional[Dict[str, Dict[str, Any]]] = None,
    benchmark_file: Optional[Path] = None,
    qrels_map: Optional[Dict[str, Dict[tuple, int]]] = None,
    qrels_file: Optional[Path] = None,
) -> Dict[str, Any]:
    """Evaluasi satu direktori run (``items.jsonl`` + ``manifest.json``)."""
    import json

    run_dir = Path(run_dir)
    items_path = run_dir / "items.jsonl"
    manifest_path = run_dir / "manifest.json"
    if not items_path.exists():
        raise FileNotFoundError(f"items.jsonl tidak ditemukan di '{run_dir}'.")
    items = read_jsonl(items_path)
    items = apply_judgements(items, run_dir / "judgements.jsonl")

    if gold_map is None:
        if benchmark_file is None:
            if not manifest_path.exists():
                raise FileNotFoundError(
                    f"manifest.json tidak ditemukan di '{run_dir}'; tentukan `benchmark_file` eksplisit."
                )
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            benchmark_file = Path(manifest["benchmark"]["file"])
        gold_map = load_gold_map(benchmark_file)
        if qrels_file is None:
            qrels_file = Path(benchmark_file).parent / "qrels.jsonl"

    if qrels_map is None and qrels_file is not None and Path(qrels_file).exists():
        qrels_map = load_qrels_map(qrels_file)

    result = evaluate_items(items, gold_map, qrels_map=qrels_map)
    metrics = {"run_dir": str(run_dir), **result["aggregate"]}
    if manifest_path.exists():
        metrics["manifest"] = json.loads(manifest_path.read_text(encoding="utf-8"))
    return {"metrics": metrics, "per_item": result["per_item"]}


def aggregate_across_runs(run_metrics: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """Rata-rata dan simpangan baku antar-run (spec: laporkan variance, bukan run terbaik)."""
    if not run_metrics:
        return {}

    def collect(path: Tuple[str, ...]) -> List[float]:
        values: List[float] = []
        for metrics in run_metrics:
            cursor: Any = metrics
            for key in path:
                if not isinstance(cursor, dict):
                    cursor = None
                    break
                cursor = cursor.get(key)
            if isinstance(cursor, (int, float)):
                values.append(float(cursor))
        return values

    metric_paths = [
        *[
            ("headline", name)
            for name in (
                "Answerable_Token_F1",
                "Answerable_ROUGE_L",
                "Answerable_EM",
                "Over_Abstain_Rate",
                "Abstain_Recall",
                "False_Confident_Rate",
                "Unanswerable_Abstain_F1",
                "Composite_Task_Score",
                "Temporal_Accuracy",
                "Temporal_Accuracy_Lenient",
                "Temporal_ValidTime_Accuracy",
                "Unsupported_Claim_Rate",
                "Unsupported_Answer_Sentence_Rate",
                "Valid_JSON_Rate",
            )
        ],
        *[
            ("id_vs_ood", group, name)
            for group in ("id", "ood")
            for name in ("Answerable_Token_F1", "Answerable_ROUGE_L", "Temporal_Accuracy")
        ],
        ("correctness", "token_f1_answerable_only"),
        ("valid_rate",),
        ("correctness", "exact_match"),
        ("correctness", "token_f1"),
        ("correctness", "rouge_l"),
        ("correctness", "exact_match_answerable_only"),
        ("answered_only", "coverage"),
        ("answered_only", "token_f1"),
        ("answered_only", "rouge_l"),
        ("abstain", "abstain_recall_unanswerable"),
        ("abstain", "over_abstain_answerable"),
        ("abstain", "false_confident_rate"),
        ("temporal", "accuracy_where_gold_has_version_date"),
        ("citations", "mean_citations_per_item"),
        ("citations", "quote_support_rate"),
        ("retrieval", "evidence_recall"),
        ("retrieval", "citation_precision"),
        ("retrieval", "citation_recall"),
        ("retrieval", "doc_evidence_recall"),
        ("retrieval", "doc_citation_precision"),
        ("retrieval", "doc_citation_recall"),
        ("cost", "completion_tokens_mean"),
        ("cost", "latency_s", "p50"),
        ("cost", "latency_s", "p95"),
        ("cost", "retrieval_s", "p50"),
        ("cost", "retrieval_s", "p95"),
    ]

    summary: Dict[str, Any] = {"n_runs": len(run_metrics), "metrics": {}}
    for path in metric_paths:
        values = collect(path)
        key = ".".join(path)
        if not values:
            summary["metrics"][key] = {"mean": None, "sd": None, "n": 0}
            continue
        summary["metrics"][key] = {
            "mean": round(statistics.fmean(values), 4),
            "sd": round(statistics.stdev(values), 4) if len(values) > 1 else 0.0,
            "n": len(values),
        }
    return summary
