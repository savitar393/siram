"""Metrik standar Information Retrieval (Recall@K, Passage Recall@K, MRR@K, nDCG@K, Context Length)."""

from __future__ import annotations

import re
import time
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import pandas as pd

from siram.eval import ir_metrics
from siram.retrieval.api import RPSRetrieverAPI
from siram.retrieval.query_filters import resolve_query_filters


def _binary_gains(relevant_doc_ids: Sequence[str]) -> Dict[str, int]:
    return {str(doc_id): 1 for doc_id in relevant_doc_ids}


def compute_recall_at_k(
    retrieved_doc_ids: List[str],
    relevant_doc_ids: List[str],
    k: int,
) -> float:
    """Pembungkus tipis ``ir_metrics.recall_at_k`` (gain biner, daftar didedup)."""
    return ir_metrics.recall_at_k(
        list(dict.fromkeys(retrieved_doc_ids)), _binary_gains(relevant_doc_ids), k
    )


def compute_mrr_at_k(
    retrieved_doc_ids: List[str],
    relevant_doc_ids: List[str],
    k: int = 10,
) -> float:
    """Pembungkus tipis ``ir_metrics.mrr_at_k``."""
    return ir_metrics.mrr_at_k(
        list(dict.fromkeys(retrieved_doc_ids)), _binary_gains(relevant_doc_ids), k
    )


def compute_ndcg_at_k(
    retrieved_doc_ids: List[str],
    relevant_doc_ids: List[str],
    k: int = 10,
) -> float:
    """Pembungkus tipis ``ir_metrics.ndcg_at_k`` (gain biner; daftar didedup agar nDCG <= 1)."""
    return ir_metrics.ndcg_at_k(
        list(dict.fromkeys(retrieved_doc_ids)), _binary_gains(relevant_doc_ids), k
    )


def _norm_ws(text: str) -> str:
    return re.sub(r"\s+", " ", text or "").strip().lower()


def compute_passage_recall_at_k(
    hits: List[Dict[str, Any]],
    relevant_doc_ids: Sequence[str],
    target_section: Optional[str] = None,
    relevant_passage_ids: Optional[Sequence[str]] = None,
    evidence_spans: Optional[Sequence[str]] = None,
    k: int = 10,
) -> float:
    """
    Hitung Passage Recall@K berdasarkan kecocokan passage/evidence pada top-k chunk:
    1. Jika `evidence_spans` tersedia, cek apakah span bukti tercakup dalam `context_text`/`text` dokumen relevan.
    2. Jika `relevant_passage_ids` tersedia, cek irisan dengan `chunk_id` atau `parent_id`.
    3. Jika hanya `target_section` tersedia, cek apakah dokumen relevan muncul pada seksi target (atau `full_core` bila fixed chunk).
    """
    rel_docs = set(relevant_doc_ids)
    if not rel_docs:
        return 0.0

    top_hits = hits[:k]
    if evidence_spans:
        norm_spans = [_norm_ws(s) for s in evidence_spans if _norm_ws(s)]
        if norm_spans:
            matched_spans = 0
            for sp in norm_spans:
                if any(
                    h.get("doc_id") in rel_docs
                    and sp in _norm_ws(h.get("context_text") or h.get("text", ""))
                    for h in top_hits
                ):
                    matched_spans += 1
            return matched_spans / len(norm_spans)

    if relevant_passage_ids:
        rel_pids = set(relevant_passage_ids)
        matched_pids = set()
        for h in top_hits:
            cid = h.get("chunk_id")
            pid = h.get("metadata", {}).get("parent_id")
            if cid in rel_pids:
                matched_pids.add(cid)
            if pid in rel_pids:
                matched_pids.add(pid)
        return len(matched_pids) / len(rel_pids)

    if target_section:
        for h in top_hits:
            if h.get("doc_id") not in rel_docs:
                continue
            sec = h.get("metadata", {}).get("section", "")
            if sec == target_section or sec == "full_core":
                return 1.0
        return 0.0

    return compute_recall_at_k([h.get("doc_id", "") for h in top_hits], list(rel_docs), k=k)


def _measure_context_words(hits: List[Dict[str, Any]], context_top_k: int = 5) -> int:
    """Hitung panjang konteks total (kata) dari top-k evidence unik yang dikirim ke generator."""
    seen_keys = set()
    total_words = 0
    for h in hits[:context_top_k]:
        pid = h.get("metadata", {}).get("parent_id")
        dedup_key = pid if (pid and h.get("context_expanded")) else h.get("chunk_id")
        if dedup_key in seen_keys:
            continue
        seen_keys.add(dedup_key)
        ctx = h.get("context_text") or h.get("text", "")
        total_words += len(ctx.split())
    return total_words


def evaluate_retrieval_pipeline(
    api: RPSRetrieverAPI,
    benchmark_queries: List[Dict[str, Any]],
    mode: str = "hybrid_rrf",
    use_filters: bool = False,
    candidate_k: int = 25,
    rrf_k: int = 60,
    context_top_k: int = 5,
    qrels: Optional[Mapping[str, ir_metrics.QueryQrels]] = None,
    depth: int = 50,
) -> Tuple[Dict[str, float], pd.DataFrame]:
    """Evaluasi pipeline retrieval dengan aturan tunggal ``eval.ir_metrics``.

    ``qrels``: hasil ``ir_metrics.load_qrels``; bila ``None`` diturunkan dari record
    benchmark (primary = level 2, relevant = level 1). Query unanswerable tidak dinilai.
    ``depth``: jumlah chunk yang diambil sebelum dedup per dokumen. Nilainya sama
    untuk semua strategi supaya cutoff @k (k dokumen unik) adil.
    """
    per_query_records: List[Dict[str, Any]] = []
    skipped = 0

    for q_item in benchmark_queries:
        query_id = str(q_item["query_id"])
        query_qrels = (qrels or {}).get(query_id) or ir_metrics.qrels_from_record(q_item)
        if not query_qrels.scored:
            skipped += 1
            continue
        q_text = q_item["query"]
        active_filters = resolve_query_filters(q_text, enabled=use_filters)

        t0 = time.perf_counter()
        chunk_hits = api.search(
            query=q_text,
            top_k=depth,
            mode=mode,
            filters=active_filters,
            candidate_k=max(candidate_k, depth),
            rrf_k=rrf_k,
            dedup_by_doc=False,
            expand_parent=True,
        )
        latency_ms = (time.perf_counter() - t0) * 1000.0

        scores = ir_metrics.evaluate_query(chunk_hits, query_qrels)
        assert scores is not None  # sudah disaring oleh .scored
        scores.update(
            {
                "query_type": q_item.get("query_type", q_item.get("slice", "")),
                "query": q_text,
                "relevant_doc_ids": sorted(query_qrels.gains),
                "filters_used": active_filters or {},
                "context_words_top5": _measure_context_words(chunk_hits, context_top_k=context_top_k),
                "latency_ms": latency_ms,
            }
        )
        per_query_records.append(scores)

    df_q = pd.DataFrame(per_query_records)
    summary: Dict[str, float] = ir_metrics.summarize(per_query_records)
    if df_q.empty:
        summary.update({"Avg_Context_Words": 0.0, "Est_Context_Tokens": 0.0, "Avg_Latency_ms": 0.0})
    else:
        avg_ctx_words = float(df_q["context_words_top5"].mean())
        summary.update(
            {
                "Avg_Context_Words": round(avg_ctx_words, 1),
                "Est_Context_Tokens": round(avg_ctx_words * 1.35, 1),
                "Avg_Latency_ms": round(float(df_q["latency_ms"].mean()), 2),
            }
        )
    summary["N_Queries_Scored"] = float(len(per_query_records))
    summary["N_Queries_Skipped"] = float(skipped)
    return summary, df_q
