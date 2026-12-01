"""Metrik standar Information Retrieval (Recall@K, Passage Recall@K, MRR@K, nDCG@K, Context Length)."""

from __future__ import annotations

import math
import re
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import pandas as pd

from siram.retrieval.api import RPSRetrieverAPI, restrict_filters_to_query


def compute_recall_at_k(
    retrieved_doc_ids: List[str],
    relevant_doc_ids: List[str],
    k: int,
) -> float:
    if not relevant_doc_ids:
        return 0.0
    top_k_set = set(retrieved_doc_ids[:k])
    rel_set = set(relevant_doc_ids)
    return len(top_k_set.intersection(rel_set)) / len(rel_set)


def compute_mrr_at_k(
    retrieved_doc_ids: List[str],
    relevant_doc_ids: List[str],
    k: int = 10,
) -> float:
    rel_set = set(relevant_doc_ids)
    for rank_idx, doc_id in enumerate(retrieved_doc_ids[:k], start=1):
        if doc_id in rel_set:
            return 1.0 / rank_idx
    return 0.0


def compute_ndcg_at_k(
    retrieved_doc_ids: List[str],
    relevant_doc_ids: List[str],
    k: int = 10,
) -> float:
    rel_set = set(relevant_doc_ids)
    dcg = 0.0
    for rank_idx, doc_id in enumerate(retrieved_doc_ids[:k], start=1):
        if doc_id in rel_set:
            dcg += 1.0 / math.log2(rank_idx + 1)
    ideal_hits = min(len(rel_set), k)
    if ideal_hits == 0:
        return 0.0
    idcg = sum(1.0 / math.log2(i + 1) for i in range(1, ideal_hits + 1))
    return dcg / idcg if idcg > 0 else 0.0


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
) -> Tuple[Dict[str, float], pd.DataFrame]:
    """Evaluasi pipeline retrieval pada daftar benchmark queries dan kembalikan ringkasan metrik."""
    per_query_records: List[Dict[str, Any]] = []

    for q_item in benchmark_queries:
        if q_item.get("answerability") == "unanswerable":
            continue
        q_text = q_item["query"]
        rel_ids = q_item.get("relevant_doc_ids", [])
        if not rel_ids:
            continue
        active_filters = (
            restrict_filters_to_query(q_item.get("filters"), q_text) if use_filters else None
        )

        t0 = time.perf_counter()
        chunk_hits = api.search(
            query=q_text,
            top_k=10,
            mode=mode,
            filters=active_filters,
            candidate_k=candidate_k,
            rrf_k=rrf_k,
            dedup_by_doc=False,
            expand_parent=True,
        )
        latency_ms = (time.perf_counter() - t0) * 1000.0

        seen_docs = set()
        retrieved_doc_ids: List[str] = []
        for h in chunk_hits:
            did = h["doc_id"]
            if did not in seen_docs:
                seen_docs.add(did)
                retrieved_doc_ids.append(did)

        r5 = compute_recall_at_k(retrieved_doc_ids, rel_ids, k=5)
        r10 = compute_recall_at_k(retrieved_doc_ids, rel_ids, k=10)
        ndcg10 = compute_ndcg_at_k(retrieved_doc_ids, rel_ids, k=10)
        mrr10 = compute_mrr_at_k(retrieved_doc_ids, rel_ids, k=10)
        passage_r10 = compute_passage_recall_at_k(
            hits=chunk_hits,
            relevant_doc_ids=rel_ids,
            target_section=q_item.get("target_section"),
            relevant_passage_ids=q_item.get("relevant_passage_ids"),
            evidence_spans=q_item.get("evidence_spans"),
            k=10,
        )
        ctx_words = _measure_context_words(chunk_hits, context_top_k=context_top_k)

        per_query_records.append(
            {
                "query_id": q_item["query_id"],
                "query_type": q_item.get("query_type", ""),
                "query": q_text,
                "relevant_doc_ids": rel_ids,
                "top1_retrieved": retrieved_doc_ids[0] if retrieved_doc_ids else None,
                "Recall@5": r5,
                "Recall@10": r10,
                "Passage_Recall@10": passage_r10,
                "nDCG@10": ndcg10,
                "MRR@10": mrr10,
                "context_words_top5": ctx_words,
                "latency_ms": latency_ms,
            }
        )

    df_q = pd.DataFrame(per_query_records)
    if df_q.empty:
        summary = {
            "Recall@5": 0.0,
            "Recall@10": 0.0,
            "Passage_Recall@10": 0.0,
            "nDCG@10": 0.0,
            "MRR@10": 0.0,
            "Avg_Context_Words": 0.0,
            "Est_Context_Tokens": 0.0,
            "Avg_Latency_ms": 0.0,
        }
    else:
        avg_ctx_words = float(df_q["context_words_top5"].mean())
        summary = {
            "Recall@5": round(float(df_q["Recall@5"].mean()), 4),
            "Recall@10": round(float(df_q["Recall@10"].mean()), 4),
            "Passage_Recall@10": round(float(df_q["Passage_Recall@10"].mean()), 4),
            "nDCG@10": round(float(df_q["nDCG@10"].mean()), 4),
            "MRR@10": round(float(df_q["MRR@10"].mean()), 4),
            "Avg_Context_Words": round(avg_ctx_words, 1),
            "Est_Context_Tokens": round(avg_ctx_words * 1.35, 1),
            "Avg_Latency_ms": round(float(df_q["latency_ms"].mean()), 2),
        }
    return summary, df_q
