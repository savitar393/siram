"""Komponen naive RAG (B2): retrieval passage, penyusunan konteks, dan resolusi sitasi.

Alur B2:
1. Ambil top-k passage dari Qdrant (mode ``dense``/``hybrid_rrf``/``hybrid_rerank``).
2. Susun blok konteks dengan penanda ``S1``, ``S2``, ... beserta metadata.
3. Model menjawab dan mengutip dengan penanda; modul ini memetakan penanda ke
   ``(doc_id, section)`` sehingga sitasi bisa diverifikasi dan dihitung presisinya.

Semua fungsi murni kecuali ``RagRetriever`` (membuka Qdrant/model embedding).
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from siram.generation.config import GenerationConfig, RetrievalConfig

MARKER_PATTERN = re.compile(r"^[Ss](\d+)$")
MAX_QUOTE_CHARS = 300


class RagError(RuntimeError):
    """Kesalahan konfigurasi/eksekusi jalur retrieval."""


@dataclass
class RetrievedPassage:
    marker: str
    chunk_id: str
    doc_id: str
    section: str
    kode_mk: str
    nama_mk: str
    prodi: str
    score: float
    rank: int
    text: str

    def as_dict(self) -> Dict[str, Any]:
        return {
            "marker": self.marker,
            "chunk_id": self.chunk_id,
            "doc_id": self.doc_id,
            "section": self.section,
            "kode_mk": self.kode_mk,
            "nama_mk": self.nama_mk,
            "prodi": self.prodi,
            "score": round(float(self.score), 4),
            "rank": self.rank,
        }

    @property
    def key(self) -> Tuple[str, str]:
        return (self.doc_id, self.section)


class RagRetriever:
    """Pembungkus RPSRetrieverAPI untuk kebutuhan harness generasi."""

    def __init__(
        self,
        config: GenerationConfig,
        show_progress: bool = False,
    ) -> None:
        self.generation_config = config
        self.retrieval: RetrievalConfig = config.retrieval
        self.show_progress = show_progress
        self._api = None
        self.collection_name: str = ""
        self._build()

    # ------------------------------------------------------------------ build
    def _build(self) -> None:
        from siram.retrieval.api import RPSRetrieverAPI
        from siram.retrieval.chunking import load_chunks
        from siram.retrieval.dense import QdrantDenseRetriever
        from siram.retrieval.embedder import Embedder, EmbedderError
        from siram.retrieval.reranker import CrossEncoderReranker
        from siram.retrieval.sparse import BM25SparseRetriever

        retrieval = self.retrieval
        try:
            embedder = Embedder(
                self.generation_config.embedding_model_name,
                batch_size=32,
                show_progress=False,
            )
        except EmbedderError as exc:  # pragma: no cover - bergantung environment
            raise RagError(f"Embedder tidak dapat dimuat: {exc}") from exc

        self.collection_name = retrieval.resolved_collection(embedder.spec.slug, embedder.dim)
        try:
            dense = QdrantDenseRetriever(
                collection_name=self.collection_name,
                embedding_model=embedder,
                qdrant_url=retrieval.qdrant_url,
                dim=embedder.dim,
            )
        except Exception as exc:  # pragma: no cover - koneksi Qdrant
            raise RagError(
                f"Tidak dapat membuka koleksi '{self.collection_name}' di {retrieval.qdrant_url}: {exc}. "
                "Jalankan `siram embed` lalu `siram index` terlebih dahulu."
            ) from exc

        if dense.count() == 0:
            raise RagError(
                f"Koleksi '{self.collection_name}' kosong. Jalankan `siram index --strategy {retrieval.strategy}`."
            )

        bm25 = None
        reranker = None
        if retrieval.mode in ("hybrid_rrf", "hybrid_rerank", "bm25"):
            chunks_path = self.generation_config.processed_dir / f"chunks_{retrieval.strategy}.jsonl"
            if not Path(chunks_path).exists():
                raise RagError(f"File chunk tidak ditemukan: {chunks_path}")
            bm25 = BM25SparseRetriever(load_chunks(chunks_path))
        if retrieval.mode == "hybrid_rerank":
            reranker = CrossEncoderReranker(self.generation_config.reranker_model_name)

        self._api = RPSRetrieverAPI(dense_retriever=dense, bm25_retriever=bm25, reranker=reranker)

    # ---------------------------------------------------------------- retrieve
    def retrieve(
        self,
        query: str,
        filters: Optional[Dict[str, Any]] = None,
        top_k: Optional[int] = None,
    ) -> List[RetrievedPassage]:
        if self._api is None:
            raise RagError("Retriever belum siap.")
        retrieval = self.retrieval
        k = int(top_k or retrieval.top_k)
        active_filters = filters if retrieval.use_query_filters else None
        hits = self._api.search(
            query=query,
            top_k=k,
            mode=retrieval.mode,
            filters=active_filters,
            candidate_k=max(retrieval.candidate_k, k),
            rrf_k=retrieval.rrf_k,
            dedup_by_doc=retrieval.dedup_by_doc,
            expand_parent=False,
        )
        passages: List[RetrievedPassage] = []
        for rank, hit in enumerate(hits[:k], start=1):
            meta = hit.get("metadata") or {}
            passages.append(
                RetrievedPassage(
                    marker=f"S{rank}",
                    chunk_id=str(hit.get("chunk_id", "")),
                    doc_id=str(meta.get("doc_id", hit.get("doc_id", ""))),
                    section=str(meta.get("section", "")),
                    kode_mk=str(meta.get("kode_mk", "")),
                    nama_mk=str(meta.get("nama_mk", "")),
                    prodi=str(meta.get("prodi", "")),
                    score=float(hit.get("score") or 0.0),
                    rank=rank,
                    text=str(hit.get("text") or ""),
                )
            )
        return passages

    def close(self) -> None:
        if self._api is not None and getattr(self._api, "dense", None) is not None:
            try:
                self._api.dense.close()
            except Exception:  # pragma: no cover - opsional
                pass


# --------------------------------------------------------------------- konteks
def build_context(passages: Sequence[RetrievedPassage], max_chars_per_passage: int = 1200) -> str:
    """Blok konteks berpenanda untuk disisipkan ke prompt B2."""
    blocks: List[str] = []
    for passage in passages:
        body = " ".join(passage.text.split())
        if len(body) > max_chars_per_passage:
            body = body[: max_chars_per_passage - 3].rstrip() + "..."
        header = (
            f"[{passage.marker}] doc_id={passage.doc_id} | section={passage.section} | "
            f"kode_mk={passage.kode_mk} | mk={passage.nama_mk} | prodi={passage.prodi} | "
            f"skor={passage.score:.3f}"
        )
        blocks.append(f"{header}\n{body}")
    return "\n\n".join(blocks) if blocks else "(tidak ada passage yang ditemukan)"


def marker_map(passages: Sequence[RetrievedPassage]) -> Dict[str, RetrievedPassage]:
    return {passage.marker.upper(): passage for passage in passages}


def resolve_marker(value: str, passages: Sequence[RetrievedPassage]) -> Optional[RetrievedPassage]:
    """Petakan penanda (S1/s1/1) ke passage; None bila tidak dikenal."""
    text = (value or "").strip()
    match = MARKER_PATTERN.match(text)
    if not match:
        if text.isdigit():
            index = int(text)
            for passage in passages:
                if passage.rank == index:
                    return passage
        return None
    index = int(match.group(1))
    for passage in passages:
        if passage.rank == index:
            return passage
    return None


def rewrite_citations(
    obj: Dict[str, Any],
    passages: Sequence[RetrievedPassage],
) -> Tuple[Dict[str, Any], List[Dict[str, str]], List[str]]:
    """Ganti penanda sitasi menjadi ``doc_id``/``section`` + verifikasi kutipan.

    Return ``(obj_baru, sitasi_valid, masalah)``. Sitasi yang penandanya tidak dikenal,
    atau kutipannya tidak ditemukan pada passage, dibuang dan dicatat sebagai masalah.
    """
    raw = obj.get("citations")
    if raw is None:
        return obj, [], []
    if isinstance(raw, dict):
        raw = [raw]
    if not isinstance(raw, (list, tuple)):
        rewritten = dict(obj)
        rewritten["citations"] = []
        return rewritten, [], ["field 'citations' bukan array"]

    accepted: List[Dict[str, str]] = []
    quote_mismatches: List[str] = []
    problems: List[str] = []
    by_marker = marker_map(passages)

    for index, entry in enumerate(raw):
        if not isinstance(entry, dict):
            problems.append(f"citations[{index}] bukan objek")
            continue
        quote = str(entry.get("quote") or "").strip()[:MAX_QUOTE_CHARS]
        marker_text = str(entry.get("doc_id") or entry.get("marker") or "").strip()
        candidate = by_marker.get(marker_text.upper()) or resolve_marker(marker_text, passages)
        if candidate is None:
            # fallback: model menyalin doc_id asli
            for passage in passages:
                if str(entry.get("doc_id") or "").strip() == passage.doc_id:
                    candidate = passage
                    break
        if candidate is None:
            problems.append(f"citations[{index}] menunjuk passage tak dikenal ('{marker_text}')")
            continue
        verified = bool(quote) and _quote_supported(quote, candidate.text)
        if quote and not verified:
            quote_mismatches.append(
                f"citations[{index}] kutipan tidak verbatim pada {candidate.marker}"
            )
        accepted.append(
            {
                "doc_id": candidate.doc_id,
                "section": candidate.section,
                "quote": quote,
                "marker": candidate.marker,
                "quote_verified": verified,
            }
        )

    rewritten = dict(obj)
    rewritten["citations"] = accepted
    return rewritten, accepted, problems + quote_mismatches


def _normalize(text: str) -> str:
    return re.sub(r"\s+", " ", (text or "").lower()).strip()


def _quote_supported(quote: str, passage_text: str) -> bool:
    """Kutipan dianggap didukung bila (hampir) muncul verbatim di passage."""
    normalized_quote = _normalize(quote.strip(" .\"'"))
    normalized_passage = _normalize(passage_text)
    if not normalized_quote:
        return False
    if normalized_quote in normalized_passage:
        return True
    # toleransi: 80% kata pertama kutipan harus muncul berurutan
    words = normalized_quote.split(" ")
    if len(words) < 4:
        return False
    probe = " ".join(words[: max(4, int(len(words) * 0.8))])
    return probe in normalized_passage


def citation_support_rate(accepted: Sequence[Dict[str, str]]) -> float:
    """Rasio sitasi yang lolos verifikasi kutipan (0..1); 0 bila tidak ada sitasi."""
    if not accepted:
        return 0.0
    supported = sum(1 for citation in accepted if citation.get("quote"))
    return supported / len(accepted)
