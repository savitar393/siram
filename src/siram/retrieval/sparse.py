"""Sparse retrieval (BM25Okapi), filter metadata, dan Reciprocal Rank Fusion (RRF)."""

from __future__ import annotations

import re
from typing import Any, Dict, List, Optional

ID_STOPWORDS = {
    "yang",
    "dan",
    "di",
    "ke",
    "dari",
    "ini",
    "itu",
    "dengan",
    "untuk",
    "pada",
    "adalah",
    "sebagai",
    "dalam",
    "atau",
    "oleh",
    "juga",
    "dapat",
    "akan",
    "serta",
    "secara",
    "antara",
    "tersebut",
    "melalui",
    "setelah",
    "baik",
    "maupun",
}


def tokenize_rps_query_and_doc(text: str) -> List[str]:
    """Tokenizer Bahasa Indonesia dan kode akademik untuk BM25."""
    tokens = re.findall(r"[a-z0-9]+(?:[\.-][a-z0-9]+)*", text.lower())
    return [t for t in tokens if len(t) > 1 and t not in ID_STOPWORDS]


def match_metadata_filter(meta: Dict[str, Any], filters: Optional[Dict[str, Any]]) -> bool:
    """Evaluasi filter metadata untuk kandidat BM25."""
    if not filters:
        return True
    for key, cond in filters.items():
        if cond is None or cond == "":
            continue
        val = meta.get(key)
        if isinstance(cond, dict):
            if "$in" in cond and val not in cond["$in"]:
                return False
            if "$eq" in cond and val != cond["$eq"]:
                return False
            if "$gte" in cond and (val is None or val < cond["$gte"]):
                return False
            if "$lte" in cond and (val is None or val > cond["$lte"]):
                return False
        elif isinstance(cond, (list, tuple, set)):
            if val not in cond:
                return False
        else:
            if val != cond:
                return False
    return True


class BM25SparseRetriever:
    """Retriever leksikal BM25Okapi dengan pre-filtering metadata."""

    def __init__(self, chunks: List[Dict[str, Any]]) -> None:
        try:
            from rank_bm25 import BM25Okapi
        except ImportError as exc:
            raise ImportError(
                "Paket 'rank-bm25' belum terinstal. Jalankan `pip install rank-bm25` atau `pip install -e .`."
            ) from exc

        self.chunks = chunks
        self.tokenized_corpus = [tokenize_rps_query_and_doc(c["text"]) for c in chunks]
        self.bm25 = BM25Okapi(self.tokenized_corpus) if self.tokenized_corpus else None

    def retrieve(
        self,
        query: str,
        top_k: int = 10,
        filters: Optional[Dict[str, Any]] = None,
    ) -> List[Dict[str, Any]]:
        if self.bm25 is None or not self.chunks:
            return []
        q_tokens = tokenize_rps_query_and_doc(query)
        if not q_tokens:
            return []

        scores = self.bm25.get_scores(q_tokens)
        valid_indices = [
            idx
            for idx, ch in enumerate(self.chunks)
            if match_metadata_filter(ch["metadata"], filters)
        ]
        if not valid_indices:
            return []

        valid_indices.sort(key=lambda idx: scores[idx], reverse=True)
        top_indices = valid_indices[:top_k]

        results: List[Dict[str, Any]] = []
        for rank_idx, idx in enumerate(top_indices, start=1):
            ch = self.chunks[idx]
            sc = float(scores[idx])
            results.append(
                {
                    "chunk_id": ch["chunk_id"],
                    "doc_id": ch["doc_id"],
                    "text": ch["text"],
                    "metadata": ch["metadata"],
                    "bm25_score": sc,
                    "bm25_rank": rank_idx,
                    "score": sc,
                }
            )
        return results


def reciprocal_rank_fusion(
    dense_results: List[Dict[str, Any]],
    bm25_results: List[Dict[str, Any]],
    rrf_k: int = 60,
    w_dense: float = 1.0,
    w_bm25: float = 1.0,
    top_k: int = 20,
) -> List[Dict[str, Any]]:
    """Menggabungkan hasil Dense Retrieval dan BM25 menggunakan Reciprocal Rank Fusion (RRF)."""
    fused: Dict[str, Dict[str, Any]] = {}

    for rank_idx, item in enumerate(dense_results, start=1):
        cid = item["chunk_id"]
        rrf_contrib = w_dense / (rrf_k + rank_idx)
        fused[cid] = {
            "chunk_id": cid,
            "doc_id": item["doc_id"],
            "text": item["text"],
            "metadata": item["metadata"],
            "dense_rank": rank_idx,
            "dense_score": item.get("dense_score", item.get("score", 0.0)),
            "bm25_rank": None,
            "bm25_score": 0.0,
            "rrf_score": rrf_contrib,
            "score": rrf_contrib,
        }

    for rank_idx, item in enumerate(bm25_results, start=1):
        cid = item["chunk_id"]
        rrf_contrib = w_bm25 / (rrf_k + rank_idx)
        if cid not in fused:
            fused[cid] = {
                "chunk_id": cid,
                "doc_id": item["doc_id"],
                "text": item["text"],
                "metadata": item["metadata"],
                "dense_rank": None,
                "dense_score": 0.0,
                "bm25_rank": rank_idx,
                "bm25_score": item.get("bm25_score", item.get("score", 0.0)),
                "rrf_score": rrf_contrib,
                "score": rrf_contrib,
            }
        else:
            fused[cid]["bm25_rank"] = rank_idx
            fused[cid]["bm25_score"] = item.get("bm25_score", item.get("score", 0.0))
            fused[cid]["rrf_score"] += rrf_contrib
            fused[cid]["score"] = fused[cid]["rrf_score"]

    # Skor RRF maksimum yang mungkin: dokumen peringkat 1 di kedua daftar. Pembagian ini membuat
    # `rrf_norm` berada di (0, 1], tidak bergantung pada isi kandidat, dan konsisten antar query.
    max_rrf = (w_dense + w_bm25) / (rrf_k + 1)
    ranked = sorted(fused.values(), key=lambda x: x["rrf_score"], reverse=True)
    for idx, rec in enumerate(ranked, start=1):
        rec["rrf_rank"] = idx
        rec["rrf_norm"] = min(1.0, rec["rrf_score"] / max_rrf) if max_rrf > 0 else 0.0
    return ranked[:top_k]
