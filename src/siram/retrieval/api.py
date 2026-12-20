"""Antarmuka terpadu RPSRetrieverAPI untuk Dense, Sparse (BM25), Hybrid RRF, Reranker, dan Parent Expansion."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

from siram.config import DEFAULT_EMBEDDING_MODEL, DEFAULT_QDRANT_URL, DEFAULT_RERANKER_MODEL
from siram.retrieval.chunking import load_chunks
from siram.retrieval.dense import QdrantDenseRetriever
from siram.retrieval.reranker import CrossEncoderReranker
from siram.retrieval.sparse import BM25SparseRetriever, reciprocal_rank_fusion


def restrict_filters_to_query(
    filters: Optional[Dict[str, Any]],
    query: str,
) -> Optional[Dict[str, Any]]:
    """Buang filter yang nilainya tidak disebut eksplisit di query.

    Filter benchmark sebagian berasal dari metadata dokumen gold. Memakainya
    tanpa cek membocorkan petunjuk jawaban ke retrieval (mis. prodi yang tidak
    pernah disebut user), jadi hanya nilai yang muncul utuh di query yang dipakai.
    """
    if not filters:
        return None
    normalized_query = " ".join(str(query).casefold().split())
    kept = {
        key: value
        for key, value in filters.items()
        if value
        and re.search(
            rf"(?<!\w){re.escape(' '.join(str(value).casefold().split()))}(?!\w)",
            normalized_query,
        )
    }
    return kept or None


def load_parent_text_map(chunks_path: Union[str, Path]) -> Dict[str, str]:
    """Peta ``parent_id -> parent_text`` dari berkas chunk hierarchical tanpa memuat semua chunk.

    Dipakai retrieval dense-only yang tidak memegang BM25 (yang biasanya membawa seluruh chunk).
    Qdrant tidak menyimpan ``parent_text`` di payload, jadi teks parent selalu berasal dari berkas ini.
    """
    import json

    parent_map: Dict[str, str] = {}
    with Path(chunks_path).open("r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            pid = row.get("parent_id") or (row.get("metadata") or {}).get("parent_id")
            ptext = row.get("parent_text")
            if pid and ptext and pid not in parent_map:
                parent_map[str(pid)] = str(ptext)
    return parent_map


def _extract_parent_text_map(chunks: List[Dict[str, Any]]) -> Dict[str, str]:
    parent_map: Dict[str, str] = {}
    for ch in chunks:
        pid = ch.get("parent_id") or ch.get("metadata", {}).get("parent_id")
        ptext = ch.get("parent_text")
        if pid and ptext and pid not in parent_map:
            parent_map[str(pid)] = str(ptext)
    return parent_map


class RPSRetrieverAPI:
    """
    Deliverable Retriever API terpadu untuk pencarian evidence RPS UNS.
    Mendukung Dense (Qdrant), Sparse (BM25), Hybrid (RRF), Reranker,
    Metadata Filtering, dan Parent Context Expansion untuk strategi hierarchical.
    """

    def __init__(
        self,
        dense_retriever: Optional[QdrantDenseRetriever] = None,
        bm25_retriever: Optional[BM25SparseRetriever] = None,
        reranker: Optional[CrossEncoderReranker] = None,
        parent_text_map: Optional[Dict[str, str]] = None,
    ) -> None:
        self.dense = dense_retriever
        self.bm25 = bm25_retriever
        self.reranker = reranker
        if parent_text_map is not None:
            self.parent_text_map = dict(parent_text_map)
        elif bm25_retriever is not None and hasattr(bm25_retriever, "chunks"):
            self.parent_text_map = _extract_parent_text_map(bm25_retriever.chunks)
        else:
            self.parent_text_map = {}

    @classmethod
    def from_artifacts(
        cls,
        chunks_path: Union[str, Path],
        qdrant_url: Optional[str] = None,
        collection_name: Optional[str] = None,
        embedding_model: Any = None,
        embedding_model_name: str = DEFAULT_EMBEDDING_MODEL,
        reranker: Optional[CrossEncoderReranker] = None,
        use_dense: bool = True,
        use_reranker: bool = True,
        reranker_model_name: str = DEFAULT_RERANKER_MODEL,
    ) -> "RPSRetrieverAPI":
        """Muat RPSRetrieverAPI dari artefak chunk JSONL dan koleksi Qdrant persisten."""
        chunks = load_chunks(chunks_path)
        bm25_ret = BM25SparseRetriever(chunks)
        parent_map = _extract_parent_text_map(chunks)

        dense_ret: Optional[QdrantDenseRetriever] = None
        if use_dense:
            if not collection_name:
                raise ValueError("`collection_name` wajib diisi bila `use_dense=True`.")
            if embedding_model is None:
                from siram.retrieval.embedder import Embedder

                embedding_model = Embedder(embedding_model_name, show_progress=False)
            dense_ret = QdrantDenseRetriever(
                collection_name=collection_name,
                embedding_model=embedding_model,
                qdrant_url=qdrant_url or DEFAULT_QDRANT_URL,
            )

        active_reranker = reranker
        if use_reranker and active_reranker is None:
            active_reranker = CrossEncoderReranker(reranker_model_name)

        return cls(
            dense_retriever=dense_ret,
            bm25_retriever=bm25_ret,
            reranker=active_reranker,
            parent_text_map=parent_map,
        )

    def _attach_context_text(
        self,
        items: List[Dict[str, Any]],
        expand_parent: bool = True,
    ) -> List[Dict[str, Any]]:
        enriched: List[Dict[str, Any]] = []
        for item in items:
            rec = dict(item)
            meta = rec.get("metadata", {})
            pid = meta.get("parent_id", "")
            if expand_parent and pid and pid in self.parent_text_map:
                rec["context_text"] = self.parent_text_map[pid]
                rec["context_expanded"] = True
            else:
                rec["context_text"] = rec["text"]
                rec["context_expanded"] = False
            enriched.append(rec)
        return enriched

    def search(
        self,
        query: str,
        top_k: int = 10,
        mode: str = "hybrid_rerank",
        filters: Optional[Dict[str, Any]] = None,
        candidate_k: int = 30,
        rrf_k: int = 60,
        dedup_by_doc: bool = False,
        expand_parent: bool = True,
    ) -> List[Dict[str, Any]]:
        """Jalankan pencarian pada mode 'bm25', 'dense', 'hybrid_rrf', atau 'hybrid_rerank'."""
        fetch_k = max(top_k * 3, candidate_k) if dedup_by_doc else max(top_k, candidate_k)

        if mode == "bm25":
            if self.bm25 is None:
                raise ValueError("BM25 retriever belum diinisialisasi.")
            raw_results = self.bm25.retrieve(query, top_k=fetch_k, filters=filters)
        elif mode == "dense":
            if self.dense is None:
                raise ValueError("Dense retriever belum diinisialisasi.")
            raw_results = self.dense.retrieve(query, top_k=fetch_k, filters=filters)
        elif mode == "hybrid_rrf":
            if self.dense is None or self.bm25 is None:
                raise ValueError("Mode 'hybrid_rrf' memerlukan dense dan bm25 retriever.")
            d_res = self.dense.retrieve(query, top_k=fetch_k, filters=filters)
            b_res = self.bm25.retrieve(query, top_k=fetch_k, filters=filters)
            raw_results = reciprocal_rank_fusion(d_res, b_res, rrf_k=rrf_k, top_k=fetch_k)
        elif mode == "hybrid_rerank":
            if self.dense is None or self.bm25 is None:
                raise ValueError("Mode 'hybrid_rerank' memerlukan dense dan bm25 retriever.")
            d_res = self.dense.retrieve(query, top_k=fetch_k, filters=filters)
            b_res = self.bm25.retrieve(query, top_k=fetch_k, filters=filters)
            rrf_cands = reciprocal_rank_fusion(d_res, b_res, rrf_k=rrf_k, top_k=fetch_k)
            if self.reranker is not None:
                raw_results = self.reranker.rerank(query, rrf_cands, top_k=fetch_k)
            else:
                raw_results = rrf_cands
        else:
            raise ValueError(f"Mode retrieval tidak valid: {mode}")

        if not dedup_by_doc:
            return self._attach_context_text(raw_results[:top_k], expand_parent=expand_parent)

        seen_docs = set()
        doc_level_results: List[Dict[str, Any]] = []
        for item in raw_results:
            did = item["doc_id"]
            if did in seen_docs:
                continue
            seen_docs.add(did)
            doc_level_results.append(item)
            if len(doc_level_results) >= top_k:
                break
        return self._attach_context_text(doc_level_results, expand_parent=expand_parent)
