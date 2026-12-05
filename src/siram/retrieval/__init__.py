"""Submodul retrieval: chunking, embedding, Qdrant dense, BM25 sparse, RRF, reranker, dan RPSRetrieverAPI."""

from siram.retrieval.api import RPSRetrieverAPI
from siram.retrieval.chunking import (
    CHUNKING_STRATEGIES,
    build_chunk_metadata,
    compute_chunk_texts_sha256,
    estimate_chunks_store_mb,
    format_context_header,
    generate_chunks_for_corpus,
    load_chunks,
    save_chunks,
    sliding_word_windows,
    split_section_preserving_lines,
    summarize_chunk_stats,
)
from siram.retrieval.dense import (
    DenseRetriever,
    QdrantDenseRetriever,
    build_qdrant_filter,
)
from siram.retrieval.embedder import Embedder, EmbeddingSpec, load_embeddings, save_embeddings
from siram.retrieval.qdrant_store import CollectionSpec, QdrantConfig, QdrantVectorStore, point_id
from siram.retrieval.reranker import CrossEncoderReranker
from siram.retrieval.sparse import (
    ID_STOPWORDS,
    BM25SparseRetriever,
    match_metadata_filter,
    reciprocal_rank_fusion,
    tokenize_rps_query_and_doc,
)

__all__ = [
    "BM25SparseRetriever",
    "CHUNKING_STRATEGIES",
    "CollectionSpec",
    "CrossEncoderReranker",
    "DenseRetriever",
    "Embedder",
    "EmbeddingSpec",
    "ID_STOPWORDS",
    "QdrantConfig",
    "QdrantDenseRetriever",
    "QdrantVectorStore",
    "RPSRetrieverAPI",
    "build_chunk_metadata",
    "build_qdrant_filter",
    "compute_chunk_texts_sha256",
    "estimate_chunks_store_mb",
    "format_context_header",
    "generate_chunks_for_corpus",
    "load_chunks",
    "load_embeddings",
    "match_metadata_filter",
    "point_id",
    "reciprocal_rank_fusion",
    "save_chunks",
    "save_embeddings",
    "sliding_word_windows",
    "split_section_preserving_lines",
    "summarize_chunk_stats",
    "tokenize_rps_query_and_doc",
]
