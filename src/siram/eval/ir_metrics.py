"""Metrik Information Retrieval tunggal (patch P13).

Sebelumnya ada dua implementasi dengan aturan berbeda:

* ``cli eval-retrieval`` memberi peringkat per ``(doc_id, section)`` tanpa dedup
  sehingga satu dokumen bisa menyumbang DCG berkali-kali (nDCG@10 > 1,0), dan
  semua chunk ``fixed_*`` bersection ``full_core`` tidak pernah cocok dengan
  section qrels (skor 0,000);
* ``eval.metrics`` memakai nDCG biner dan membuang gradasi qrels.

Modul ini menjadi satu-satunya sumber aturan:

* **Unit peringkat = dokumen.** Hasil retrieval (daftar chunk) dideduplikasi per
  ``doc_id`` menurut kemunculan pertama; cutoff @k berarti k dokumen unik. Dengan
  begitu strategi yang menghasilkan banyak chunk per dokumen tidak diuntungkan
  atau dirugikan, dan ``fixed_*`` dinilai sama adilnya dengan ``hierarchical``.
* **Gain bergradasi** ``2^rel - 1`` (rel 0/1/2 dari ``qrels.jsonl``), nDCG standar
  dengan IDCG dari semua dokumen relevan. Karena dokumen unik, nDCG <= 1,0.
* **Evidence-span recall** (disebut ``Passage_Recall`` agar kompatibel dengan
  laporan lama): berapa persen ``evidence_span`` qrels yang tercakup oleh teks chunk
  yang diambil dari dokumen yang sama, memakai tumpang tindih shingle kata. Tidak
  bergantung pada batas chunk atau section, jadi adil lintas strategi.
* **Query unanswerable tidak dinilai** oleh metrik retrieval. Tujuh baris qrels
  ``rel=1`` pada lima query unanswerable adalah konteks pengecoh yang sah menurut
  pedoman anotasi, bukan target retrieval.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

from siram.io_utils import read_jsonl

DEFAULT_KS: Tuple[int, ...] = (5, 10)
SHINGLE_WORDS = 5
SPAN_RECALL_THRESHOLD = 0.5
_TOKEN_RE = re.compile(r"\w+", re.UNICODE)

SUMMARY_KEYS: Tuple[str, ...] = (
    "Recall@5",
    "Recall@10",
    "MRR@10",
    "nDCG@10",
    "Passage_Recall@5",
    "Passage_Recall@10",
    "Evidence_Coverage@10",
)


@dataclass(frozen=True)
class QueryQrels:
    """Qrels satu query: gain per dokumen dan span bukti."""

    query_id: str
    answerable: bool
    gains: Mapping[str, int] = field(default_factory=dict)  # doc_id -> level maksimum (>=1)
    # (doc_id atau None bila span tidak terikat dokumen, teks span)
    spans: Tuple[Tuple[Optional[str], str], ...] = ()

    @property
    def scored(self) -> bool:
        """Query ikut metrik retrieval bila answerable dan punya dokumen relevan."""
        return self.answerable and bool(self.gains)


def load_qrels(path: Any) -> Dict[str, QueryQrels]:
    """Baca ``qrels.jsonl`` menjadi ``{query_id: QueryQrels}`` (hanya level >= 1 yang bergain)."""
    gains: Dict[str, Dict[str, int]] = {}
    spans: Dict[str, List[Tuple[Optional[str], str]]] = {}
    answerable: Dict[str, bool] = {}
    for row in read_jsonl(path):
        qid = str(row.get("query_id", ""))
        if not qid:
            continue
        answerable[qid] = str(row.get("answerability", "answerable")).lower() != "unanswerable"
        level = int(row.get("relevance_level") or 0)
        if level < 1:
            gains.setdefault(qid, {})
            continue
        doc_id = str(row.get("doc_id", ""))
        bucket = gains.setdefault(qid, {})
        bucket[doc_id] = max(level, bucket.get(doc_id, 0))
        span = str(row.get("evidence_span") or "").strip()
        if span:
            spans.setdefault(qid, []).append((doc_id, span))
    return {
        qid: QueryQrels(
            query_id=qid,
            answerable=answerable[qid],
            gains=gains.get(qid, {}),
            spans=tuple(spans.get(qid, ())),
        )
        for qid in answerable
    }


def qrels_from_record(record: Mapping[str, Any]) -> QueryQrels:
    """Turunkan qrels dari record benchmark bila qrels.jsonl tidak diberikan.

    ``primary_doc_ids`` = level 2, sisa ``relevant_doc_ids`` = level 1 (identik dengan
    ``qrels.jsonl`` pada benchmark v1.1). Span tidak terikat dokumen.
    """
    gains: Dict[str, int] = {}
    for doc_id in record.get("relevant_doc_ids") or []:
        gains[str(doc_id)] = 1
    for doc_id in record.get("primary_doc_ids") or []:
        gains[str(doc_id)] = 2
    spans = tuple(
        (None, str(s).strip()) for s in (record.get("evidence_spans") or []) if str(s).strip()
    )
    answerable = str(record.get("answerability", "answerable")).lower() != "unanswerable"
    return QueryQrels(str(record.get("query_id", "")), answerable, gains, spans)


# -- peringkat ----------------------------------------------------------------
def hit_doc_id(hit: Mapping[str, Any]) -> str:
    return str(hit.get("doc_id") or (hit.get("metadata") or {}).get("doc_id") or "")


def rank_documents(hits: Sequence[Mapping[str, Any]]) -> List[str]:
    """Daftar ``doc_id`` unik menurut kemunculan pertama (dedup per dokumen)."""
    seen = set()
    ranked: List[str] = []
    for hit in hits:
        doc_id = hit_doc_id(hit)
        if doc_id and doc_id not in seen:
            seen.add(doc_id)
            ranked.append(doc_id)
    return ranked


def gain(level: int) -> float:
    return float((2 ** int(level)) - 1)


# -- metrik level dokumen -----------------------------------------------------
def recall_at_k(ranked_docs: Sequence[str], gains: Mapping[str, int], k: int) -> float:
    if not gains:
        return 0.0
    return len(set(ranked_docs[:k]) & set(gains)) / len(gains)


def mrr_at_k(ranked_docs: Sequence[str], gains: Mapping[str, int], k: int = 10) -> float:
    for rank, doc_id in enumerate(ranked_docs[:k], start=1):
        if doc_id in gains:
            return 1.0 / rank
    return 0.0


def ndcg_at_k(ranked_docs: Sequence[str], gains: Mapping[str, int], k: int = 10) -> float:
    """nDCG dengan gain ``2^rel - 1``. ``ranked_docs`` harus unik (lihat ``rank_documents``)."""
    if not gains:
        return 0.0
    dcg = sum(
        gain(gains.get(doc_id, 0)) / math.log2(rank + 1)
        for rank, doc_id in enumerate(ranked_docs[:k], start=1)
    )
    ideal = sorted((gain(level) for level in gains.values()), reverse=True)[:k]
    idcg = sum(g / math.log2(rank + 1) for rank, g in enumerate(ideal, start=1))
    return dcg / idcg if idcg > 0 else 0.0


# -- metrik level span bukti --------------------------------------------------
def _tokens(text: str) -> List[str]:
    return _TOKEN_RE.findall(str(text).casefold())


def _shingles(tokens: Sequence[str], size: int) -> set:
    if not tokens:
        return set()
    size = max(1, min(size, len(tokens)))
    return {tuple(tokens[i : i + size]) for i in range(len(tokens) - size + 1)}


def span_coverage(span: str, text_shingles: set, shingle_words: int = SHINGLE_WORDS) -> float:
    """Porsi shingle span yang muncul pada kumpulan shingle teks yang diambil."""
    span_tokens = _tokens(span)
    span_shingles = _shingles(span_tokens, shingle_words)
    if not span_shingles:
        return 0.0
    if len(span_tokens) < shingle_words:  # span pendek: cocokkan sebagai satu urutan
        size = len(span_tokens)
        text_shingles = {s for s in text_shingles if len(s) == size}
    return len(span_shingles & text_shingles) / len(span_shingles)


def evidence_span_scores(
    hits: Sequence[Mapping[str, Any]],
    ranked_docs: Sequence[str],
    spans: Sequence[Tuple[Optional[str], str]],
    gains: Mapping[str, int],
    k: int,
    *,
    threshold: float = SPAN_RECALL_THRESHOLD,
    shingle_words: int = SHINGLE_WORDS,
    use_context_text: bool = False,
) -> Tuple[float, float]:
    """Kembalikan (recall span, rata-rata coverage) untuk chunk dari k dokumen teratas.

    Span dihitung "tercakup" bila coverage >= ``threshold``. Teks yang dinilai adalah
    chunk yang diambil (``text``), bukan teks parent hasil ekspansi, agar
    ``hierarchical`` tidak mendapat bonus konteks yang tidak didapat strategi lain.
    """
    if not spans:
        return 0.0, 0.0
    top_docs = set(ranked_docs[:k])
    per_doc: Dict[str, set] = {}
    for hit in hits:
        doc_id = hit_doc_id(hit)
        if doc_id not in top_docs:
            continue
        text = (hit.get("context_text") if use_context_text else None) or hit.get("text", "")
        per_doc.setdefault(doc_id, set()).update(_shingles(_tokens(text), shingle_words))
    relevant_union: set = set()
    for doc_id, shingles in per_doc.items():
        if doc_id in gains:
            relevant_union |= shingles

    recalled = 0
    coverage_sum = 0.0
    for doc_id, span in spans:
        pool = per_doc.get(doc_id, set()) if doc_id is not None else relevant_union
        cov = span_coverage(span, pool, shingle_words)
        coverage_sum += cov
        if cov >= threshold:
            recalled += 1
    return recalled / len(spans), coverage_sum / len(spans)


# -- evaluasi satu query dan agregasi ----------------------------------------
def evaluate_query(
    hits: Sequence[Mapping[str, Any]],
    qrels: QueryQrels,
    ks: Sequence[int] = DEFAULT_KS,
    *,
    threshold: float = SPAN_RECALL_THRESHOLD,
    use_context_text: bool = False,
) -> Optional[Dict[str, Any]]:
    """Skor satu query. ``None`` bila query tidak ikut metrik retrieval (unanswerable)."""
    if not qrels.scored:
        return None
    ranked = rank_documents(hits)
    row: Dict[str, Any] = {
        "query_id": qrels.query_id,
        "n_relevant": len(qrels.gains),
        "n_spans": len(qrels.spans),
        "n_docs_retrieved": len(ranked),
        "top1_retrieved": ranked[0] if ranked else None,
    }
    for k in ks:
        row[f"Recall@{k}"] = recall_at_k(ranked, qrels.gains, k)
        span_recall, coverage = evidence_span_scores(
            hits,
            ranked,
            qrels.spans,
            qrels.gains,
            k,
            threshold=threshold,
            use_context_text=use_context_text,
        )
        row[f"Passage_Recall@{k}"] = span_recall
        row[f"Evidence_Coverage@{k}"] = coverage
    row["MRR@10"] = mrr_at_k(ranked, qrels.gains, 10)
    row["nDCG@10"] = ndcg_at_k(ranked, qrels.gains, 10)
    return row


def summarize(rows: Iterable[Mapping[str, Any]], keys: Sequence[str] = SUMMARY_KEYS) -> Dict[str, float]:
    """Rata-rata makro per query; 0,0 bila tidak ada query yang dinilai."""
    rows = list(rows)
    if not rows:
        return {key: 0.0 for key in keys}
    return {
        key: round(sum(float(r.get(key, 0.0)) for r in rows) / len(rows), 4) for key in keys
    }
