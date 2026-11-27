"""Dense retrieval persisten berbasis ChromaDB dan SentenceTransformer."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Union


def build_chroma_where_clause(filters: Optional[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    """Konversi dictionary filter Python ke sintaks `where` ChromaDB."""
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


class ChromaDenseRetriever:
    """Retriever vektor persisten menggunakan ChromaDB (cosine space)."""

    def __init__(
        self,
        persist_dir: Union[str, Path],
        embedding_model: Any,
        collection_name: str,
    ) -> None:
        try:
            import chromadb
        except ImportError as exc:
            raise ImportError(
                "Paket 'chromadb' belum terinstal. Jalankan `pip install chromadb` atau `pip install -e .`."
            ) from exc

        self.persist_dir = Path(persist_dir)
        self.persist_dir.mkdir(parents=True, exist_ok=True)
        self.model = embedding_model
        self.collection_name = collection_name
        self.client = chromadb.PersistentClient(path=str(self.persist_dir))
        self.collection = self.client.get_or_create_collection(
            name=collection_name,
            metadata={"hnsw:space": "cosine"},
        )

    def count(self) -> int:
        return int(self.collection.count())

    def close(self) -> None:
        """Lepaskan resource klien ChromaDB (membantu cleanup file handle di Windows)."""
        system = getattr(self.client, "_system", None)
        if system is not None and hasattr(system, "stop"):
            try:
                system.stop()
            except Exception:
                pass
        try:
            from chromadb.api.client import SharedSystemClient

            SharedSystemClient.clear_system_cache()
        except Exception:
            pass

    def index_chunks(
        self,
        chunks: List[Dict[str, Any]],
        batch_size: int = 64,
        force_reindex: bool = False,
        show_progress: bool = True,
    ) -> None:
        """Indeks daftar chunk ke koleksi ChromaDB."""
        if not chunks:
            return

        current_count = self.collection.count()
        if force_reindex and current_count > 0:
            self.client.delete_collection(self.collection_name)
            self.collection = self.client.get_or_create_collection(
                name=self.collection_name,
                metadata={"hnsw:space": "cosine"},
            )
        elif current_count == len(chunks) and not force_reindex:
            return

        texts = [c["text"] for c in chunks]
        ids = [c["chunk_id"] for c in chunks]
        metadatas = [c["metadata"] for c in chunks]

        embeddings = self.model.encode(
            texts,
            batch_size=batch_size,
            show_progress_bar=show_progress,
            convert_to_numpy=True,
            normalize_embeddings=True,
        )

        for start in range(0, len(chunks), batch_size):
            end = start + batch_size
            self.collection.upsert(
                ids=ids[start:end],
                documents=texts[start:end],
                embeddings=embeddings[start:end].tolist(),
                metadatas=metadatas[start:end],
            )

    def retrieve(
        self,
        query: str,
        top_k: int = 10,
        filters: Optional[Dict[str, Any]] = None,
    ) -> List[Dict[str, Any]]:
        """Cari kandidat top-k menggunakan cosine similarity di ChromaDB."""
        total_items = self.collection.count()
        if total_items == 0:
            return []

        q_emb = self.model.encode(
            [query],
            convert_to_numpy=True,
            normalize_embeddings=True,
        ).tolist()
        where_clause = build_chroma_where_clause(filters)
        n_results = min(top_k, total_items)

        query_kwargs: Dict[str, Any] = {
            "query_embeddings": q_emb,
            "n_results": n_results,
            "include": ["documents", "metadatas", "distances"],
        }
        if where_clause:
            query_kwargs["where"] = where_clause

        try:
            res = self.collection.query(**query_kwargs)
        except Exception:
            return []

        if not res["ids"] or not res["ids"][0]:
            return []

        results: List[Dict[str, Any]] = []
        for rank_idx, (cid, doc_text, meta, dist) in enumerate(
            zip(res["ids"][0], res["documents"][0], res["metadatas"][0], res["distances"][0]),
            start=1,
        ):
            sim_score = float(1.0 - dist)
            results.append(
                {
                    "chunk_id": cid,
                    "doc_id": meta["doc_id"],
                    "text": doc_text,
                    "metadata": meta,
                    "dense_score": sim_score,
                    "dense_rank": rank_idx,
                    "score": sim_score,
                }
            )
        return results
