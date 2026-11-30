"""Dense retrieval persisten berbasis Qdrant dan model embedding (default e5-small).

Menggantikan implementasi ChromaDB sebelumnya. Permukaan API retriever sengaja
dipertahankan (``count``, ``index_chunks``, ``retrieve``, ``close``) agar
``RPSRetrieverAPI`` dan eksperimen A1/A2 tidak perlu diubah banyak.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Union

import numpy as np

from siram.retrieval.embedder import EmbeddingSpec
from siram.retrieval.qdrant_store import (
    CollectionSpec,
    QdrantConfig,
    QdrantStoreError,
    QdrantVectorStore,
    build_qdrant_filter,
)


def build_chroma_where_clause(filters: Optional[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    """Helper lama (ChromaDB) yang dipertahankan hanya untuk kompatibilitas pembaca kode.

    Jangan dipakai untuk jalur Qdrant; gunakan :func:`build_qdrant_filter`.
    """
    if not filters:
        return None
    clauses = []
    for key, val in filters.items():
        if val is None or val == "":
            continue
        if isinstance(val, dict):
            clauses.append({key: val})
        elif isinstance(val, (list, tuple, set)):
            clauses.append({key: {"$in": list(val)}})
        else:
            clauses.append({key: {"$eq": val}})
    if not clauses:
        return None
    if len(clauses) == 1:
        return clauses[0]
    return {"$and": clauses}


class QdrantDenseRetriever:
    """Retriever vektor persisten di Qdrant (cosine) dengan embedding sentence-transformers."""

    def __init__(
        self,
        collection_name: str,
        embedding_model: Any,
        qdrant_url: str = "http://localhost:6333",
        dim: Optional[int] = None,
        spec: Optional[EmbeddingSpec] = None,
        api_key: Optional[str] = None,
        timeout_s: float = 60.0,
        on_disk_payload: bool = True,
        hnsw_m: int = 16,
        hnsw_ef_construct: int = 100,
    ) -> None:
        self.model = embedding_model
        self.collection_name = collection_name
        self.spec = spec or getattr(embedding_model, "spec", None)
        if dim is None:
            dim = getattr(self.spec, "dim", None) or self._probe_dim()
        if not dim or int(dim) <= 0:
            raise QdrantStoreError("Dimensi embedding tidak diketahui; set parameter `dim` secara eksplisit.")
        self.dim = int(dim)
        self.store = QdrantVectorStore(QdrantConfig(url=qdrant_url, api_key=api_key, timeout_s=timeout_s))
        self.collection = CollectionSpec(
            name=collection_name,
            dim=self.dim,
            on_disk_payload=on_disk_payload,
            hnsw_m=hnsw_m,
            hnsw_ef_construct=hnsw_ef_construct,
        )
        self.store.ensure_collection(self.collection)

    # ------------------------------------------------------------------ helper
    def _probe_dim(self) -> int:
        """Tebak dimensi dari model (encode satu teks pendek) bila spec tidak tersedia."""
        try:
            if hasattr(self.model, "encode_query"):
                return int(np.asarray(self.model.encode_query("probe")).shape[0])
            vector = self.model.encode(["probe"], convert_to_numpy=True)[0]
            return int(np.asarray(vector).shape[0])
        except Exception as exc:  # pragma: no cover - bergantung model
            raise QdrantStoreError(f"Gagal menentukan dimensi embedding: {exc}") from exc

    def _encode_passages(self, texts: Sequence[str]) -> np.ndarray:
        if hasattr(self.model, "encode_passages"):
            return np.asarray(self.model.encode_passages(texts), dtype=np.float32)
        return np.asarray(
            self.model.encode(texts, convert_to_numpy=True, normalize_embeddings=True),
            dtype=np.float32,
        )

    def _encode_query(self, query: str) -> List[float]:
        if hasattr(self.model, "encode_query"):
            return [float(x) for x in np.asarray(self.model.encode_query(query), dtype=np.float32)]
        vector = self.model.encode([query], convert_to_numpy=True, normalize_embeddings=True)[0]
        return [float(x) for x in np.asarray(vector, dtype=np.float32)]

    # -------------------------------------------------------------------- API
    def count(self) -> int:
        return self.store.count(self.collection_name)

    def close(self) -> None:
        self.store.close()

    def index_chunks(
        self,
        chunks: List[Dict[str, Any]],
        batch_size: int = 64,
        force_reindex: bool = False,
        show_progress: bool = True,
    ) -> int:
        """Embed lalu upsert chunk ke koleksi Qdrant; idempoten berdasarkan chunk_id."""
        if not chunks:
            return 0

        if force_reindex:
            self.store.ensure_collection(self.collection, recreate=True)

        existing = self.store.count(self.collection_name)
        if existing == len(chunks) and not force_reindex:
            return existing

        texts = [str(chunk["text"]) for chunk in chunks]
        vectors = self._encode_passages(texts)
        if vectors.shape[0] != len(chunks):
            raise QdrantStoreError(
                f"Jumlah vektor ({vectors.shape[0]}) tidak sama dengan jumlah chunk ({len(chunks)})."
            )
        written = self.store.upsert_chunks(
            self.collection_name,
            chunks=chunks,
            vectors=vectors,
            batch_size=max(1, int(batch_size)),
            wait=True,
            show_progress=show_progress,
        )
        self.store.create_payload_indexes(self.collection_name)
        return written

    def upsert_precomputed(
        self,
        chunks: Sequence[Dict[str, Any]],
        vectors: np.ndarray,
        batch_size: int = 256,
        create_indexes: bool = True,
        show_progress: bool = True,
    ) -> int:
        """Upsert memakai vektor yang sudah dihitung (dari data/embeddings/*.npz)."""
        if len(chunks) != len(vectors):
            raise QdrantStoreError(
                f"Jumlah chunk ({len(chunks)}) tidak sama dengan jumlah vektor ({len(vectors)})."
            )
        written = self.store.upsert_chunks(
            self.collection_name,
            chunks=list(chunks),
            vectors=vectors,
            batch_size=max(1, int(batch_size)),
            wait=True,
            show_progress=show_progress,
        )
        if create_indexes:
            self.store.create_payload_indexes(self.collection_name)
        return written

    def retrieve(
        self,
        query: str,
        top_k: int = 10,
        filters: Optional[Dict[str, Any]] = None,
    ) -> List[Dict[str, Any]]:
        """Cari top-k chunk dengan cosine similarity; skor Qdrant = similarity (makin besar makin mirip)."""
        total_items = self.count()
        if total_items == 0:
            return []

        query_vector = self._encode_query(query)
        hits = self.store.search(
            self.collection_name,
            vector=query_vector,
            limit=min(int(top_k), total_items),
            filters=filters,
        )

        results: List[Dict[str, Any]] = []
        for rank_idx, hit in enumerate(hits, start=1):
            payload = dict(hit.payload or {})
            text = payload.pop("text", "")
            metadata = {k: v for k, v in payload.items() if k not in ("raw_body_chars",)}
            metadata.setdefault("doc_id", metadata.get("doc_id", ""))
            score = float(hit.score)
            results.append(
                {
                    "chunk_id": str(metadata.get("chunk_id", hit.id)),
                    "doc_id": str(metadata.get("doc_id", "")),
                    "text": text,
                    "metadata": metadata,
                    "dense_score": score,
                    "dense_rank": rank_idx,
                    "score": score,
                }
            )
        return results

    def sample(self, limit: int = 5) -> List[Dict[str, Any]]:
        """Ambil beberapa poin untuk verifikasi payload (dipakai `index-status`)."""
        return self.store.scroll(self.collection_name, limit=limit)


# Alias netral untuk kode baru yang tidak ingin terikat nama backend.
DenseRetriever = QdrantDenseRetriever
