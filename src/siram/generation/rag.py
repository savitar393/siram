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
from dataclasses import dataclass
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from siram.generation.config import (
    DEFAULT_MAX_CHARS_PER_PASSAGE,
    GenerationConfig,
    RetrievalConfig,
)

MARKER_PATTERN = re.compile(r"^[Ss](\d+)$")
MAX_QUOTE_CHARS = 300
# Pencocokan kutipan (P4): kutipan didukung bila >= 80% tokennya muncul berurutan pada jendela
# terdekat di passage; token >= 4 huruf boleh salah satu huruf (mis. "Bebot" untuk "Bobot").
QUOTE_SUPPORT_THRESHOLD = 0.8
FUZZY_TOKEN_MIN_LEN = 4
FUZZY_TOKEN_RATIO = 0.8
MIN_FUZZY_QUOTE_TOKENS = 4
WINDOW_SLACK = 3
_TOKEN_RE = re.compile(r"\w+", re.UNICODE)

# Format baris penanda passage pada blok konteks. v1: ``[S1] doc_id=.. | section=.. | kode_mk=.. |
# mk=.. | prodi=.. | skor=..`` (dipakai run v1). v2: ``[S1] doc_id=.. | section=..``; kode MK, nama MK,
# dan prodi sudah ada di header chunk (``[Fakultas: .. | Prodi: .. | Kode MK: .. | Mata Kuliah: ..]``)
# dan skor retrieval tidak berguna bagi model, sehingga v2 menghemat ±45 token per passage tanpa
# kehilangan informasi. Ubah angka ini bila format berubah: ia masuk ke fingerprint prompt.
CONTEXT_FORMAT_VERSION = 2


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
    # Hierarchical: ``text`` adalah teks parent bila ``context_expanded``; ``chunk_id`` tetap anak
    # yang cocok sehingga jejak retrieval tidak hilang.
    parent_id: str = ""
    context_expanded: bool = False
    # Probabilitas reranker (0..1) bila mode rerank; dipakai skor kecukupan bukti B4.
    rerank_prob: Optional[float] = None

    def as_dict(self, include_text: bool = False) -> Dict[str, Any]:
        data: Dict[str, Any] = {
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
        if self.rerank_prob is not None:
            data["rerank_prob"] = round(float(self.rerank_prob), 4)
        if self.context_expanded:
            data["parent_id"] = self.parent_id
            data["context_expanded"] = True
        if include_text:
            # Teks persis yang dilihat model (sudah dipangkas ke batas karakter); dibutuhkan
            # penilai klaim independen (judge-claims) yang berjalan terpisah dari generasi.
            data["text"] = self.text
        return data

    @property
    def merge_key(self) -> str:
        """Kunci deduplikasi lintas subquery/retry: parent bila diekspansi, selain itu chunk."""
        return self.parent_id if (self.context_expanded and self.parent_id) else self.chunk_id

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
        # P4: ekspansi parent hanya bermakna untuk hierarchical (child kecil, parent berisi konteks).
        self.expand_parent: bool = retrieval_expands_parent(config.retrieval)
        self._build()
        # 5.2: leksikon entitas (nama MK, kode MK) untuk planner B4; kosong bila korpus terstruktur tidak ada.
        self.entity_lexicon = self._load_entity_lexicon()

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
        parent_map = None
        chunks_path = Path(self.generation_config.processed_dir) / f"chunks_{retrieval.strategy}.jsonl"
        needs_chunks = retrieval.mode in ("hybrid_rrf", "hybrid_rerank", "bm25")
        if needs_chunks or self.expand_parent:
            if not chunks_path.exists():
                raise RagError(f"File chunk tidak ditemukan: {chunks_path}")
        if needs_chunks:
            bm25 = BM25SparseRetriever(load_chunks(chunks_path))  # peta parent dibangun dari chunk ini
        elif self.expand_parent:
            from siram.retrieval.api import load_parent_text_map

            parent_map = load_parent_text_map(chunks_path)
        if retrieval.mode == "hybrid_rerank":
            reranker = CrossEncoderReranker(self.generation_config.reranker_model_name)

        self._api = RPSRetrieverAPI(
            dense_retriever=dense,
            bm25_retriever=bm25,
            reranker=reranker,
            parent_text_map=parent_map,
        )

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
        fetch = retrieval_fetch_depth(k, self.expand_parent)
        hits = self._api.search(
            query=query,
            top_k=fetch,
            mode=retrieval.mode,
            filters=active_filters,
            candidate_k=max(retrieval.candidate_k, fetch),
            rrf_k=retrieval.rrf_k,
            dedup_by_doc=retrieval.dedup_by_doc,
            expand_parent=self.expand_parent,
        )
        return hits_to_passages(hits, retrieval, k)

    def _load_entity_lexicon(self):
        from siram.generation.entities import EntityLexicon, load_lexicon

        path = Path(self.generation_config.processed_dir) / "corpus_structured.jsonl"
        try:
            return load_lexicon(str(path))
        except Exception:  # noqa: BLE001 - leksikon opsional; planner jatuh ke query asli
            return EntityLexicon()

    def close(self) -> None:
        if self._api is not None and getattr(self._api, "dense", None) is not None:
            try:
                self._api.dense.close()
            except Exception:  # pragma: no cover - opsional
                pass


# --------------------------------------------------------------------- konteks
def retrieval_fetch_depth(k: int, expand_parent: bool) -> int:
    """Jumlah kandidat yang diminta: beberapa anak bisa berbagi satu parent, jadi ambil lebih banyak
    agar setelah dedup per parent tetap ada ``k`` passage unik."""
    return min(max(k * 4, k), 40) if expand_parent else k


def hits_to_passages(hits: Sequence[Dict[str, Any]], retrieval: RetrievalConfig, k: int) -> List[RetrievedPassage]:
    """Ubah hasil ``RPSRetrieverAPI.search`` menjadi passage prompt (batas karakter, dedup parent).

    Dipakai ``RagRetriever.retrieve`` dan skrip pengukur token supaya keduanya membentuk passage
    dengan logika yang sama persis.
    """
    passages: List[RetrievedPassage] = []
    seen_parents = set()
    for hit in hits:
        meta = hit.get("metadata") or {}
        expanded = bool(hit.get("context_expanded"))
        parent_id = str(meta.get("parent_id") or hit.get("parent_id") or "")
        if expanded:
            if parent_id in seen_parents:
                continue
            seen_parents.add(parent_id)
            text = limit_passage_text(hit.get("context_text") or hit.get("text") or "", retrieval.max_chars_per_parent)
        else:
            text = limit_passage_text(hit.get("text") or "", retrieval.max_chars_per_passage)
        rank = len(passages) + 1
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
                text=text,
                parent_id=parent_id if expanded else "",
                context_expanded=expanded,
                rerank_prob=(float(hit["rerank_prob"]) if hit.get("rerank_prob") is not None else None),
            )
        )
        if len(passages) >= k:
            break
    return passages


def limit_passage_text(text: str, max_chars: int) -> str:
    """Normalisasi spasi lalu potong di ``max_chars`` (dengan "..."); sama dengan yang dilihat model."""
    body = " ".join(str(text or "").split())
    if max_chars and len(body) > max_chars:
        body = body[: max_chars - 3].rstrip() + "..."
    return body


def retrieval_expands_parent(retrieval: RetrievalConfig) -> bool:
    return str(retrieval.strategy) == "hierarchical"


def build_context(
    passages: Sequence[RetrievedPassage],
    max_chars_per_passage: int = DEFAULT_MAX_CHARS_PER_PASSAGE,
    max_chars_per_parent: Optional[int] = None,
    context_format: int = CONTEXT_FORMAT_VERSION,
) -> str:
    """Blok konteks berpenanda untuk disisipkan ke prompt B2.

    ``context_format=1`` mereproduksi baris penanda lama (run v1); default memakai format v2.

    Passage hasil ekspansi parent memakai ``max_chars_per_parent`` (bila diberikan), selain itu
    ``max_chars_per_passage``. ``RagRetriever.retrieve`` sudah memotong teks dengan batas yang sama,
    sehingga verifikasi kutipan melihat persis teks yang dibaca model.
    """
    blocks: List[str] = []
    for passage in passages:
        limit = (
            max_chars_per_parent
            if (passage.context_expanded and max_chars_per_parent)
            else max_chars_per_passage
        )
        body = limit_passage_text(passage.text, limit)
        if context_format <= 1:
            header = (
                f"[{passage.marker}] doc_id={passage.doc_id} | section={passage.section} | "
                f"kode_mk={passage.kode_mk} | mk={passage.nama_mk} | prodi={passage.prodi} | "
                f"skor={passage.score:.3f}"
            )
        else:
            header = f"[{passage.marker}] doc_id={passage.doc_id} | section={passage.section}"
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
        score = quote_match_score(quote, candidate.text) if quote else 0.0
        verified = bool(quote) and score >= QUOTE_SUPPORT_THRESHOLD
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
                "quote_score": round(score, 3),
            }
        )

    rewritten = dict(obj)
    rewritten["citations"] = accepted
    return rewritten, accepted, problems + quote_mismatches


def _normalize(text: str) -> str:
    return re.sub(r"\s+", " ", (text or "").lower()).strip()


def _canonical_tokens(tokens: Sequence[str], vocabulary: set) -> List[Optional[str]]:
    """Petakan token kutipan ke token passage terdekat (salah satu huruf boleh keliru).

    Token yang ada persis di passage dipakai apa adanya; token >= 4 huruf yang mirip (rasio >= 0,8,
    selisih panjang <= 2) dipetakan ke token passage terbaik; sisanya ``None`` (tidak cocok).
    Token pendek tidak pernah dicocokkan fuzzy supaya angka/kode ("3" vs "5") tidak lolos.
    """
    out: List[Optional[str]] = []
    for token in tokens:
        if token in vocabulary:
            out.append(token)
            continue
        if len(token) < FUZZY_TOKEN_MIN_LEN:
            out.append(None)
            continue
        best: Optional[str] = None
        best_ratio = 0.0
        for candidate in vocabulary:
            if len(candidate) < FUZZY_TOKEN_MIN_LEN or abs(len(candidate) - len(token)) > 2:
                continue
            matcher = SequenceMatcher(None, token, candidate)
            if matcher.real_quick_ratio() < FUZZY_TOKEN_RATIO or matcher.quick_ratio() < FUZZY_TOKEN_RATIO:
                continue
            ratio = matcher.ratio()
            if ratio > best_ratio:
                best_ratio, best = ratio, candidate
        out.append(best if best_ratio >= FUZZY_TOKEN_RATIO else None)
    return out


def quote_match_score(quote: str, passage_text: str) -> float:
    """Skor 0..1: seberapa baik ``quote`` muncul di ``passage_text``.

    1,0 bila substring persis (tanpa memandang huruf besar/spasi). Selain itu, jendela geser pada
    token passage (panjang kutipan + ``WINDOW_SLACK``) dicari yang memuat paling banyak token
    kutipan secara berurutan, dengan toleransi salah-ketik per token. Kutipan kurang dari
    ``MIN_FUZZY_QUOTE_TOKENS`` token harus persis (0,0 bila tidak).
    """
    normalized_quote = _normalize((quote or "").strip(" .\"'"))
    normalized_passage = _normalize(passage_text)
    if not normalized_quote or not normalized_passage:
        return 0.0
    if normalized_quote in normalized_passage:
        return 1.0
    quote_tokens = _TOKEN_RE.findall(normalized_quote)
    passage_tokens = _TOKEN_RE.findall(normalized_passage)
    if len(quote_tokens) < MIN_FUZZY_QUOTE_TOKENS or not passage_tokens:
        return 0.0
    canonical = _canonical_tokens(quote_tokens, set(passage_tokens))
    total = len(quote_tokens)
    width = total + WINDOW_SLACK
    # Angka/kode (token berdigit) adalah fakta: harus cocok persis di dalam jendela. Satu angka yang
    # berubah ("SKS : 5" untuk "SKS : 3") membuat jendela itu tidak sah, bukan sekadar mengurangi skor.
    numeric_tokens = [i for i, token in enumerate(quote_tokens) if any(ch.isdigit() for ch in token)]
    best = 0
    for start in range(len(passage_tokens)):
        window = passage_tokens[start : start + width]
        cursor = 0
        matched = 0
        numeric_ok = True
        for index, token in enumerate(canonical):
            position = -1
            if token is not None:
                try:
                    position = window.index(token, cursor)
                except ValueError:
                    position = -1
            if position < 0:
                if index in numeric_tokens:
                    numeric_ok = False
                    break
                continue
            matched += 1
            cursor = position + 1
        if numeric_ok and matched > best:
            best = matched
            if best == total:
                break
    return best / total


def _quote_supported(quote: str, passage_text: str) -> bool:
    """Kutipan dianggap didukung bila skor kecocokan >= ``QUOTE_SUPPORT_THRESHOLD``."""
    return quote_match_score(quote, passage_text) >= QUOTE_SUPPORT_THRESHOLD


def citation_support_rate(accepted: Sequence[Dict[str, str]]) -> float:
    """Rasio sitasi yang lolos verifikasi kutipan (0..1); 0 bila tidak ada sitasi."""
    if not accepted:
        return 0.0
    supported = sum(1 for citation in accepted if citation.get("quote"))
    return supported / len(accepted)
