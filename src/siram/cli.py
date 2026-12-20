"""Antarmuka CLI bertahap untuk pipeline SIRAM (ingest, chunk, index, eval-ir, search)."""

from __future__ import annotations

import argparse
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

from siram.config import (
    DEFAULT_CHUNKING_STRATEGIES,
    DEFAULT_EMBEDDING_MODEL,
    DEFAULT_GENERATION_MODEL,
    DEFAULT_NLI_JUDGE_MODEL,
    DEFAULT_NLI_VERIFIER_MODEL,
    DEFAULT_OLLAMA_HOST,
    DEFAULT_QDRANT_URL,
    DEFAULT_RERANKER_MODEL,
    PipelineConfig,
    resolve_dataset_dir,
)
from siram.eval.annotation import (
    adjudicate_annotations,
    build_blind_annotation_worksheets,
    export_full_passages_csv,
    generate_query_draft,
    load_full_passages,
    lock_benchmark_splits,
)
from siram.eval.benchmark import (
    build_ir_benchmark_queries,
    load_benchmark_queries,
    save_benchmark_queries,
)
from siram.eval.experiments import (
    export_evaluation_report,
    plot_ablation_results,
    run_experiment_a1,
    run_experiment_a2,
)
from siram.ingestion.corpus import (
    build_source_register,
    build_structured_corpus,
    load_corpus,
    save_corpus,
    save_source_register,
)
from siram.ingestion.scanner import scan_dataset_directory, select_stratified_sample
from siram.generation.config import (
    DEFAULT_MAX_CHARS_PER_PARENT,
    DEFAULT_MAX_CHARS_PER_PASSAGE,
    DEFAULT_NUM_CTX,
    uses_adaptive,
)
from siram.io_utils import compute_file_sha256, directory_size_mb, file_size_mb, read_json, write_json
from siram.retrieval.api import RPSRetrieverAPI
from siram.retrieval.chunking import (
    compute_chunk_texts_sha256,
    generate_chunks_for_corpus,
    load_chunks,
    save_chunks,
    summarize_chunk_stats,
)
from siram.retrieval.dense import QdrantDenseRetriever
from siram.retrieval.reranker import CrossEncoderReranker
from siram.retrieval.sparse import BM25SparseRetriever


def cmd_ingest(args: argparse.Namespace) -> int:
    dataset_dir = resolve_dataset_dir(args.dataset_dir)
    cfg = PipelineConfig(
        dataset_dir=dataset_dir,
        processed_dir=Path(args.processed_dir),
        use_sample=args.sample_size is not None,
        sample_size=args.sample_size or 50,
        random_seed=args.seed,
        near_dup_threshold=args.near_dup_threshold,
    )
    cfg.ensure_dirs()
    np.random.seed(cfg.random_seed)

    print(f"Dataset root terdeteksi : {cfg.dataset_dir.resolve()}")
    df_all = scan_dataset_directory(cfg.dataset_dir, verbose=True)
    if df_all.empty:
        print(f"[ERROR] Tidak ada file RPS ditemukan di '{cfg.dataset_dir.resolve()}'.")
        return 1

    print(f"Total file RPS valid ditemukan: {len(df_all):,} file")
    df_work = select_stratified_sample(
        df_all,
        use_sample=cfg.use_sample,
        sample_size=cfg.sample_size,
        seed=cfg.random_seed,
    )
    print(f"Jumlah dokumen diproses: {len(df_work):,} dokumen")

    pii_path_map: Dict[str, str] = {}
    corpus_docs, dedup_stats = build_structured_corpus(
        df_work,
        near_dup_threshold=cfg.near_dup_threshold,
        show_progress=not args.no_progress,
        path_map=pii_path_map,
    )
    save_corpus(corpus_docs, cfg.corpus_path)
    if pii_path_map:
        private_dir = Path(args.processed_dir).resolve().parent / "private"
        private_dir.mkdir(parents=True, exist_ok=True)
        write_json(pii_path_map, private_dir / "path_map.json")
        print(f"Peta path PII (jangan di-commit): {private_dir / 'path_map.json'}")

    source_register = build_source_register(
        corpus_docs=corpus_docs,
        corpus_path=cfg.corpus_path,
        dataset_root=cfg.dataset_dir,
        dedup_stats=dedup_stats,
        use_sample=cfg.use_sample,
        sample_size=cfg.sample_size if cfg.use_sample else None,
        random_seed=cfg.random_seed,
    )
    save_source_register(source_register, cfg.source_register_path)

    write_json(
        {
            "dataset_root": str(cfg.dataset_dir),
            "corpus_sha256": source_register["corpus_sha256"],
            "corpus_file_sha256": source_register["corpus_file_sha256"],
            "corpus_content_sha256": source_register["corpus_content_sha256"],
            "use_sample": cfg.use_sample,
            "sample_size": cfg.sample_size if cfg.use_sample else None,
            "random_seed": cfg.random_seed,
            "deduplication_stats": dedup_stats,
        },
        cfg.ingestion_stats_path,
    )

    print("\n=== Ringkasan Ingestion & Deduplikasi ===")
    for key, val in dedup_stats.items():
        print(f"  - {key:<30}: {val}")
    print(f"Corpus tersimpan di       : {cfg.corpus_path}")
    print(f"Source register tersimpan : {cfg.source_register_path}")
    print(f"Corpus file SHA-256       : {source_register['corpus_file_sha256']}")
    print(f"Corpus content SHA-256    : {source_register['corpus_content_sha256']}")
    return 0


def cmd_chunk(args: argparse.Namespace) -> int:
    cfg = PipelineConfig(
        processed_dir=Path(args.processed_dir),
        chunking_strategies=tuple(args.strategies),
    )
    cfg.ensure_dirs()

    if not cfg.corpus_path.exists():
        print(f"[ERROR] Corpus tidak ditemukan di '{cfg.corpus_path}'. Jalankan `siram ingest` terlebih dahulu.")
        return 1

    corpus_docs = load_corpus(cfg.corpus_path)
    chunks_by_strategy: Dict[str, List[Dict[str, Any]]] = {}

    for strat in cfg.chunking_strategies:
        chunks = generate_chunks_for_corpus(corpus_docs, strategy=strat)
        chunks_by_strategy[strat] = chunks
        out_path = save_chunks(chunks, cfg.chunks_path(strat))
        print(f"Strategi '{strat}': {len(chunks):,} chunks ({file_size_mb(out_path)} MB) -> {out_path}")

    stats_rows, df_stats = summarize_chunk_stats(
        chunks_by_strategy,
        num_docs=len(corpus_docs),
        strategies=cfg.chunking_strategies,
    )
    for row in stats_rows:
        strategy = str(row["strategy"])
        chunk_path = cfg.chunks_path(strategy)
        row["chunk_file"] = str(chunk_path)
        row["chunk_file_sha256"] = compute_file_sha256(chunk_path)
        row["chunk_file_mb"] = file_size_mb(chunk_path)
        row["chunk_texts_sha256"] = compute_chunk_texts_sha256(chunks_by_strategy[strategy])

    # Statistik per strategi: run parsial tidak menghapus statistik strategi lain.
    stats_dir = cfg.processed_dir / "chunk_stats"
    stats_dir.mkdir(parents=True, exist_ok=True)
    for row in stats_rows:
        write_json(row, stats_dir / f"{row['strategy']}.json")

    global_stats_path = cfg.processed_dir / "chunk_stats.json"
    existing_stats = read_json(global_stats_path) if global_stats_path.exists() else []
    by_strategy: Dict[str, Dict[str, Any]] = {}
    if isinstance(existing_stats, list):
        by_strategy.update(
            {
                str(row["strategy"]): row
                for row in existing_stats
                if isinstance(row, dict) and row.get("strategy")
            }
        )
    by_strategy.update({str(row["strategy"]): row for row in stats_rows})
    merged_stats = [by_strategy[name] for name in sorted(by_strategy)]
    write_json(merged_stats, global_stats_path)

    print("\n=== Statistik Strategi Chunking (Eksperimen A1) ===")
    print(df_stats.to_string(index=False))
    print(f"Statistik per strategi: {stats_dir}")
    return 0


def cmd_embed(args: argparse.Namespace) -> int:
    """Hitung embedding chunk per strategi dan simpan ke data/embeddings/*.npz."""
    from siram.retrieval.embedder import Embedder, assert_normalized, save_embeddings

    cfg = PipelineConfig(
        processed_dir=Path(args.processed_dir),
        embeddings_dir=Path(args.embeddings_dir),
        embedding_model_name=args.embedding_model,
        batch_size=args.batch_size,
    )
    cfg.ensure_dirs()

    chunks_path = cfg.chunks_path(args.strategy)
    if not chunks_path.exists():
        print(f"[ERROR] File chunk tidak ditemukan: {chunks_path}. Jalankan `siram chunk` terlebih dahulu.")
        return 1

    out_path = Path(args.output) if args.output else cfg.embeddings_path(args.strategy, args.embedding_model)
    if out_path.exists() and not args.force:
        print(f"[SKIP] Embedding sudah ada: {out_path} (pakai --force untuk menghitung ulang).")
        return 0

    chunks = load_chunks(chunks_path)
    if args.limit is not None and args.limit >= 0:
        chunks = chunks[: args.limit]
    if not chunks:
        print(f"[ERROR] Tidak ada chunk pada '{chunks_path}'.")
        return 1

    print(f"Memuat model embedding: {args.embedding_model} (device={args.device or 'auto'}) ...")
    from siram.retrieval.embedder import EmbedderError

    try:
        embedder = Embedder(
            model_name=args.embedding_model,
            device=args.device,
            batch_size=cfg.batch_size,
            show_progress=not args.no_progress,
            allow_legacy_model=args.allow_legacy_model,
            model_revision=args.model_revision,
        )
    except EmbedderError as exc:
        print(f"[ERROR] {exc}")
        return 1
    print(
        f"Model siap: dim={embedder.dim} | max_seq_length={embedder.spec.max_seq_length} | "
        f"passage_prefix={embedder.spec.passage_prefix!r} | query_prefix={embedder.spec.query_prefix!r}"
    )

    started = datetime.now()
    texts = [str(chunk["text"]) for chunk in chunks]
    vectors = embedder.encode_passages(texts)
    elapsed = (datetime.now() - started).total_seconds()
    assert_normalized(vectors)

    chunk_ids = [str(chunk["chunk_id"]) for chunk in chunks]
    chunk_texts_sha256 = compute_chunk_texts_sha256(chunks)
    path = save_embeddings(
        out_path,
        vectors=vectors,
        chunk_ids=chunk_ids,
        spec=embedder.spec,
        extra={
            "strategy": args.strategy,
            "chunk_file": chunks_path.name,
            "chunk_file_sha256": compute_file_sha256(chunks_path),
            "chunk_texts_sha256": chunk_texts_sha256,
            "texts_fingerprint": embedder.texts_fingerprint(texts),
            "created_at": datetime.now().isoformat(),
            "elapsed_s": round(elapsed, 2),
            "device": args.device or "auto",
        },
    )
    manifest = {
        "generated_at": datetime.now().isoformat(),
        "strategy": args.strategy,
        "chunks": len(chunks),
        "dim": embedder.dim,
        "embedding": embedder.spec.as_dict(),
        "npz_path": str(path),
        "npz_mb": round(path.stat().st_size / (1024.0 * 1024.0), 2),
        "npz_sha256": compute_file_sha256(path),
        "chunk_file": str(chunks_path),
        "chunk_file_sha256": compute_file_sha256(chunks_path),
        "chunk_texts_sha256": chunk_texts_sha256,
        "texts_fingerprint": embedder.texts_fingerprint(texts),
        "elapsed_s": round(elapsed, 2),
        "chunks_per_second": round(len(chunks) / elapsed, 2) if elapsed > 0 else None,
    }
    write_json(manifest, cfg.embeddings_dir / f"{args.strategy}_embedding_manifest.json")
    print(
        f"\nEmbedding selesai: {len(chunks):,} chunk -> {path} "
        f"({manifest['npz_mb']} MB, {elapsed:.1f} s, {manifest['chunks_per_second']} chunk/s)"
    )
    print(f"Manifest: {cfg.embeddings_dir / f'{args.strategy}_embedding_manifest.json'}")
    return 0


def cmd_index(args: argparse.Namespace) -> int:
    """Upsert embedding ke koleksi Qdrant (idempoten, payload + payload index)."""
    from siram.retrieval.embedder import load_embeddings
    from siram.retrieval.qdrant_store import (
        CollectionSpec,
        QdrantConfig,
        QdrantStoreError,
        QdrantVectorStore,
        collection_manifest_entry,
    )

    cfg = PipelineConfig(
        processed_dir=Path(args.processed_dir),
        embeddings_dir=Path(args.embeddings_dir),
        qdrant_url=args.qdrant_url,
        embedding_model_name=args.embedding_model,
    )
    cfg.ensure_dirs()

    chunks_path = cfg.chunks_path(args.strategy)
    if not chunks_path.exists():
        print(f"[ERROR] File chunk tidak ditemukan: {chunks_path}.")
        return 1
    embeddings_path = Path(args.embeddings) if args.embeddings else cfg.embeddings_path(
        args.strategy, args.embedding_model
    )
    if not embeddings_path.exists():
        print(f"[ERROR] Embedding tidak ditemukan: {embeddings_path}. Jalankan `siram embed` lebih dulu.")
        return 1

    payload = load_embeddings(embeddings_path)
    vectors = payload["vectors"]
    chunk_ids = payload["chunk_ids"]
    spec_meta = payload.get("meta", {}).get("spec", {})

    chunks = load_chunks(chunks_path)
    if args.limit is not None and args.limit >= 0:
        chunks = chunks[: args.limit]
        chunk_ids = chunk_ids[: args.limit]
        vectors = vectors[: args.limit]
    if len(chunks) != len(chunk_ids):
        print(
            f"[ERROR] Jumlah chunk ({len(chunks):,}) tidak sama dengan jumlah vektor ({len(chunk_ids):,}). "
            "Hitung ulang dengan `siram embed --force`."
        )
        return 1
    mismatched = [
        idx for idx, (chunk, cid) in enumerate(zip(chunks, chunk_ids)) if str(chunk["chunk_id"]) != cid
    ]
    if mismatched:
        print(
            f"[ERROR] Urutan chunk_id tidak cocok pada {len(mismatched)} baris pertama "
            f"(mis. indeks {mismatched[0]}). Hitung ulang embedding."
        )
        return 1

    collection_name = args.collection or cfg.collection_name(args.strategy, args.embedding_model)
    dim = int(spec_meta.get("dim") or vectors.shape[1])
    spec = CollectionSpec(
        name=collection_name,
        dim=dim,
        on_disk_payload=not args.payload_in_ram,
        hnsw_m=args.hnsw_m,
        hnsw_ef_construct=args.hnsw_ef_construct,
    )

    try:
        store = QdrantVectorStore(QdrantConfig(url=args.qdrant_url))
    except QdrantStoreError as exc:
        print(f"[ERROR] {exc}")
        return 1
    try:
        store.ping()
        if args.recreate:
            store.delete_collection(collection_name)
        store.ensure_collection(spec, recreate=False)
        print(
            f"Upsert {len(chunks):,} chunk ke koleksi '{collection_name}' "
            f"(dim={dim}, distance={spec.distance}) ..."
        )
        written = store.upsert_chunks(
            collection_name,
            chunks=chunks,
            vectors=vectors,
            batch_size=args.batch_size,
            wait=True,
            show_progress=not args.no_progress,
        )
        created_indexes = store.create_payload_indexes(collection_name)
        count = store.count(collection_name)
    except QdrantStoreError as exc:
        print(f"[ERROR] {exc}")
        return 1
    except Exception as exc:  # noqa: BLE001 - tampilkan kegagalan Qdrant dengan pesan jelas
        print(f"[ERROR] Operasi Qdrant gagal: {type(exc).__name__}: {exc}")
        return 1
    finally:
        store.close()

    manifest_path = Path(args.manifest) if args.manifest else cfg.qdrant_manifest_path
    previous_manifest = read_json(manifest_path) if manifest_path.exists() else {}
    collections_manifest = dict(previous_manifest.get("collections", {}))
    entry = collection_manifest_entry(
        spec,
        count=count,
        chunk_file_sha256=compute_file_sha256(chunks_path),
        chunk_file_mb=file_size_mb(chunks_path),
        embedding_spec=spec_meta,
    )
    entry["chunk_texts_sha256"] = compute_chunk_texts_sha256(chunks)
    entry["embedding_file"] = str(embeddings_path)
    entry["embedding_file_sha256"] = compute_file_sha256(embeddings_path)
    entry["payload_indexes"] = created_indexes
    entry["written_this_run"] = written
    collections_manifest[args.strategy] = entry

    source_register = read_json(cfg.source_register_path) if cfg.source_register_path.exists() else {}
    corpus_file_sha = (
        source_register.get("corpus_file_sha256")
        or (compute_file_sha256(cfg.corpus_path) if cfg.corpus_path.exists() else "")
    )
    corpus_content_sha = str(source_register.get("corpus_content_sha256", ""))
    index_manifest = {
        "generated_at": datetime.now().isoformat(),
        "corpus_sha256": corpus_file_sha,
        "corpus_file_sha256": corpus_file_sha,
        "corpus_content_sha256": corpus_content_sha,
        "qdrant_url": args.qdrant_url,
        "embedding_model": args.embedding_model,
        "embedding": spec_meta,
        "collections": collections_manifest,
    }
    write_json(index_manifest, manifest_path)

    # Manifest per strategi: tetap ada walau manifest global ditimpa run lain.
    strategy_manifest_dir = manifest_path.parent / "index_manifest"
    strategy_manifest_dir.mkdir(parents=True, exist_ok=True)
    strategy_manifest = {
        "schema_version": "1.0",
        "generated_at": datetime.now().isoformat(),
        "strategy": args.strategy,
        "corpus_file_sha256": corpus_file_sha,
        "corpus_content_sha256": corpus_content_sha,
        "qdrant_url": args.qdrant_url,
        "embedding_model": args.embedding_model,
        "embedding": spec_meta,
        "collections": {args.strategy: entry},
    }
    write_json(strategy_manifest, strategy_manifest_dir / f"{args.strategy}.json")

    print(f"  -> '{collection_name}' berisi {count:,} poin (payload index: {', '.join(created_indexes) or '-'}).")
    print(f"Manifest Qdrant: {manifest_path}")
    print(f"Manifest strategi: {strategy_manifest_dir / f'{args.strategy}.json'}")
    if count != len(chunks):
        print(f"[WARN] Jumlah poin ({count:,}) != jumlah chunk ({len(chunks):,}); cek log upsert.")
        return 1
    return 0


def cmd_index_status(args: argparse.Namespace) -> int:
    """Tampilkan status koleksi Qdrant + contoh payload (verifikasi cepat)."""
    from siram.retrieval.qdrant_store import QdrantConfig, QdrantStoreError, QdrantVectorStore

    try:
        store = QdrantVectorStore(QdrantConfig(url=args.qdrant_url))
        store.ping()
    except QdrantStoreError as exc:
        print(f"[ERROR] {exc}")
        return 1
    try:
        names = args.collection or []
        if not names:
            names = store.list_collections()
        if not names:
            print("Belum ada koleksi di Qdrant.")
            return 0
        for name in names:
            info = store.info(name)
            print(
                f"- {name}: {info['points_count']:,} poin | dim={info['dim']} | distance={info['distance']} | "
                f"on_disk_payload={info['on_disk_payload']} | payload index={len(info['payload_schema'])}"
            )
            for sample in store.scroll(name, limit=args.sample):
                payload_sample = sample.get("payload") or {}
                print(
                    f"    · {payload_sample.get('doc_id', '?')[:60]} | "
                    f"{payload_sample.get('section', '?')} | {str(payload_sample.get('kode_mk', ''))}"
                )
    finally:
        store.close()
    return 0


def cmd_eval_retrieval(args: argparse.Namespace) -> int:
    """Evaluasi retrieval (dense/BM25/hybrid/rerank) dengan metrik tunggal `eval.ir_metrics`."""
    from siram.generation.client import summarize_latency
    from siram.io_utils import read_jsonl
    from siram.retrieval.api import RPSRetrieverAPI
    from siram.eval import ir_metrics
    from siram.retrieval.query_filters import resolve_query_filters
    from siram.retrieval.dense import QdrantDenseRetriever
    from siram.retrieval.embedder import Embedder
    from siram.retrieval.reranker import CrossEncoderReranker
    from siram.retrieval.sparse import BM25SparseRetriever

    cfg = PipelineConfig(
        processed_dir=Path(args.processed_dir),
        qdrant_url=args.qdrant_url,
        embedding_model_name=args.embedding_model,
        reranker_model_name=args.reranker_model,
        benchmark_dir=Path(args.benchmark_dir),
    )
    chunks_path = cfg.chunks_path(args.strategy)
    if not chunks_path.exists():
        print(f"[ERROR] File chunk tidak ditemukan: {chunks_path}.")
        return 1
    qrels_path = cfg.benchmark_dir / "qrels.jsonl"
    split_file = cfg.benchmark_dir / f"benchmark_{args.split}.jsonl"
    if not qrels_path.exists() or not split_file.exists():
        print("[ERROR] qrels.jsonl atau split benchmark tidak ditemukan. Jalankan `siram benchmark lock`.")
        return 1

    queries = read_jsonl(split_file)
    qrels = ir_metrics.load_qrels(qrels_path)

    chunks = load_chunks(chunks_path)
    from siram.retrieval.embedder import EmbedderError

    try:
        embedder = Embedder(args.embedding_model, batch_size=args.batch_size, show_progress=False)
    except EmbedderError as exc:
        print(f"[ERROR] {exc}")
        return 1
    collection = args.collection or cfg.collection_name(args.strategy, args.embedding_model)
    try:
        dense = QdrantDenseRetriever(
            collection_name=collection,
            embedding_model=embedder,
            qdrant_url=cfg.qdrant_url,
            dim=embedder.dim,
        )
    except Exception as exc:  # noqa: BLE001 - koneksi Qdrant
        print(f"[ERROR] Tidak dapat membuka koleksi Qdrant '{collection}': {exc}")
        return 1
    bm25 = BM25SparseRetriever(chunks)
    reranker = CrossEncoderReranker(cfg.reranker_model_name) if args.mode == "hybrid_rerank" else None
    api = RPSRetrieverAPI(dense_retriever=dense, bm25_retriever=bm25, reranker=reranker)

    # Query unanswerable dan query tanpa dokumen relevan tidak dinilai (P13).
    usable = [
        q for q in queries if (qrels.get(str(q.get("query_id"))) or ir_metrics.QueryQrels("", False)).scored
    ]
    n_skipped = len(queries) - len(usable)
    if not usable:
        print("[ERROR] Tidak ada query answerable pada split ini yang memiliki qrel relevance>=1.")
        return 1

    per_query: List[Dict[str, Any]] = []
    for record in usable:
        query_id = str(record.get("query_id"))
        query_text = str(record.get("query", ""))
        filters = resolve_query_filters(query_text, enabled=not args.no_query_filters)
        t0 = time.perf_counter()
        hits = api.search(
            query=query_text,
            top_k=args.depth,
            mode=args.mode,
            filters=filters,
            candidate_k=max(args.candidate_k, args.depth),
            rrf_k=args.rrf_k,
            dedup_by_doc=False,
        )
        latency_ms = (time.perf_counter() - t0) * 1000.0
        scores = ir_metrics.evaluate_query(hits, qrels[query_id])
        assert scores is not None
        scores["slice"] = record.get("slice", "")
        scores["filters_used"] = filters or {}
        scores["latency_ms"] = round(latency_ms, 2)
        per_query.append(scores)

    latency_stats = summarize_latency([r["latency_ms"] for r in per_query])
    summary = {
        "mode": args.mode,
        "strategy": args.strategy,
        "collection": collection,
        "split": args.split,
        "n_queries": len(per_query),
        "n_skipped_unanswerable": n_skipped,
        "use_query_filters": not args.no_query_filters,
        "depth_chunks": args.depth,
        "metric_version": "ir_metrics_v1",
        **ir_metrics.summarize(per_query),
        "latency_ms": latency_stats,
        "Avg_Latency_ms": latency_stats["mean"],
        "p50_Latency_ms": latency_stats["p50"],
        "p95_Latency_ms": latency_stats["p95"],
    }
    by_slice = {}
    for slice_name in sorted({str(r["slice"]) for r in per_query if r["slice"]}):
        rows = [r for r in per_query if r["slice"] == slice_name]
        slice_latency = summarize_latency([r["latency_ms"] for r in rows])
        by_slice[slice_name] = {
            "n_queries": len(rows),
            **ir_metrics.summarize(rows),
            "latency_ms": slice_latency,
            "Avg_Latency_ms": slice_latency["mean"],
            "p95_Latency_ms": slice_latency["p95"],
        }
    out_path = Path(args.output) if args.output else Path("results") / f"retrieval_{args.strategy}_{args.mode}.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    write_json({"summary": summary, "by_slice": by_slice, "per_query": per_query}, out_path)

    print("=== Evaluasi Retrieval ===")
    print(f"  mode={summary['mode']} | strategi={summary['strategy']} | collection={collection} | split={args.split}")
    print(f"  query dinilai: {summary['n_queries']}")
    print(
        f"  Recall@5={summary['Recall@5']:.4f} | Recall@10={summary['Recall@10']:.4f} | "
        f"MRR@10={summary['MRR@10']:.4f} | nDCG@10={summary['nDCG@10']:.4f} | "
        f"Passage_Recall@10={summary['Passage_Recall@10']:.4f}"
    )
    print(
        f"  Latency_ms: avg={summary['Avg_Latency_ms']:.2f} | "
        f"p50={summary['p50_Latency_ms']:.2f} | p95={summary['p95_Latency_ms']:.2f}"
    )
    print(f"  dilewati (unanswerable/tanpa qrels): {n_skipped}")
    print(f"  Detail: {out_path}")
    return 0


def cmd_generate(args: argparse.Namespace) -> int:
    """Jalankan harness generasi B0/B1 pada split benchmark terkunci."""
    from siram.generation import (
        AdaptiveConfig,
        FewShotLeakageError,
        GenerationConfig,
        GenerationError,
        RagError,
        RetrievalConfig,
        SamplingParams,
        resolve_config_name,
        run_generation,
    )
    from siram.generation.config import resolve_retrieval_preset

    try:
        config_name = resolve_config_name(args.config)
    except ValueError as exc:
        print(f"[ERROR] {exc}")
        return 1
    if config_name == "b6" and (args.split not in ("dev", "test") or args.probe_retrieval):
        print("[ERROR] B6 hanya mendukung generasi pada --split dev atau test.")
        return 1
    requested_filters: Optional[bool] = None
    if args.no_query_filters:
        requested_filters = False
    elif args.query_filters is not None:
        requested_filters = args.query_filters == "on"
    try:
        preset = resolve_retrieval_preset(
            config_name,
            mode=args.retrieval_mode,
            strategy=args.strategy,
            use_query_filters=requested_filters,
            allow_override=args.allow_preset_override,
        )
    except ValueError as exc:
        print(f"[ERROR] {exc}")
        return 1
    if preset is not None:
        retrieval_mode = preset["mode"]
        retrieval_strategy = preset["strategy"]
        use_filters = preset["use_query_filters"]
    else:  # b0/b1: tanpa retrieval; nilai ini tidak dipakai
        retrieval_mode = args.retrieval_mode or "dense"
        retrieval_strategy = args.strategy or "fixed_large"
        use_filters = requested_filters if requested_filters is not None else False

    config = GenerationConfig(
        model=args.model,
        host=args.ollama_host,
        backend=args.backend,
        api_base=args.api_base,
        guided_json=args.guided_json,
        strict_context=args.strict_context,
        request_timeout_s=args.timeout,
        keep_alive=args.keep_alive,
        think=args.think,
        json_mode=not args.no_json_mode,
        max_repair_attempts=args.repair_attempts,
        sampling=SamplingParams(
            temperature=args.temperature,
            top_p=args.top_p,
            top_k=args.top_k,
            repeat_penalty=args.repeat_penalty,
            num_ctx=args.num_ctx,
            num_predict=args.num_predict,
            seed=args.seed,
        ),
        results_dir=Path(args.results_dir),
        benchmark_dir=Path(args.benchmark_dir),
        processed_dir=Path(args.processed_dir),
        embedding_model_name=args.embedding_model,
        reranker_model_name=args.reranker_model,
        retrieval=RetrievalConfig(
            mode=retrieval_mode,
            strategy=retrieval_strategy,
            collection=args.collection,
            qdrant_url=args.qdrant_url,
            top_k=args.context_top_k,
            candidate_k=args.candidate_k,
            max_chars_per_passage=args.max_chars_per_passage,
            max_chars_per_parent=args.max_chars_per_parent,
            use_query_filters=use_filters,
            rrf_k=args.rrf_k,
        ),
        adaptive=AdaptiveConfig(
            planner=args.planner,
            sufficiency=args.sufficiency,
            sufficiency_rerank_weight=args.sufficiency_rerank_weight,
            check_attribution=bool(args.attribution_check and not args.no_attribution_check),
            sufficiency_threshold=args.adaptive_sufficiency_threshold,
            max_retrieval_retries=args.adaptive_max_retries,
            claim_overlap_threshold=args.claim_overlap_threshold,
            max_verify_repairs=args.adaptive_max_verify_repairs,
            force_abstain_on_fail=not args.no_force_abstain,
            use_verifier=not args.no_verifier,
            verifier=args.verifier,
            nli_model=args.nli_model,
            nli_threshold=args.nli_threshold,
            nli_top_windows=args.nli_top_windows,
            prune_answer=not args.no_prune_answer,
            max_quote_chars=args.max_quote_chars,
        ),
    )
    if getattr(args, "probe_retrieval", False):
        from siram.generation.probe import run_retrieval_probe

        out = Path(args.probe_output) if args.probe_output else Path(args.results_dir) / f"probe_{args.split}.jsonl"
        try:
            rows = run_retrieval_probe(config, args.split, out, limit=args.limit)
        except (FileNotFoundError, RagError, ValueError) as exc:
            print(f"[ERROR] {exc}")
            return 1
        print(f"Probe selesai: {len(rows)} query -> {out}")
        return 0
    from siram.generation.tokens import TokenizerUnavailable, resolve_token_counter

    try:
        token_counter = resolve_token_counter(args.tokenizer, allow_download=args.tokenizer_download)
    except TokenizerUnavailable as exc:
        print(f"[ERROR] {exc}")
        return 1
    if token_counter is None:
        print("[PERINGATAN] Tokenizer tidak tersedia: context_tokens tidak dicatat dan pra-pemeriksaan konteks mati.")
        if args.strict_context:
            print("[ERROR] --strict-context membutuhkan tokenizer (--tokenizer <nama>|approx).")
            return 1
    elif not token_counter.exact:
        print("[PERINGATAN] Penghitung token hanya perkiraan; jangan dipakai untuk run resmi.")
    nli_scorer = None
    if (
        uses_adaptive(args.config)
        and config.adaptive.use_verifier
        and config.adaptive.verifier == "nli"
    ):
        from siram.generation.nli import HFNLIScorer

        nli_scorer = HFNLIScorer(config.adaptive.nli_model, device=args.nli_device)
        print(f"Verifier NLI: {config.adaptive.nli_model} (threshold={config.adaptive.nli_threshold})")
    try:
        summaries = run_generation(
            config_name=args.config,
            split=args.split,
            runs=args.runs,
            limit=args.limit,
            resume=args.resume,
            generation_config=config,
            fewshot_k=args.fewshot_k,
            fewshot_seed=args.fewshot_seed,
            base_seed=args.seed,
            show_progress=not args.no_progress,
            retrieval_preset=preset,
            b6_parent=args.b6_parent,
            b6_tools=args.b6_tools,
            b6_budget=args.b6_evidence_tokens,
            b6_version=args.b6_version,
            token_counter=token_counter,
            nli_scorer=nli_scorer,
        )
    except (FileNotFoundError, FewShotLeakageError, GenerationError, RagError, ValueError) as exc:
        print(f"[ERROR] {exc}")
        return 1
    print("\n=== Ringkasan Run ===")
    for summary in summaries:
        print(
            f"- {summary.config} run {summary.run_index} (seed={summary.seed}): "
            f"{summary.n_items} item | valid={summary.n_valid} | invalid={summary.n_invalid} | "
            f"abstain={summary.n_abstain} | mean_latency={summary.mean_latency_s:.2f}s"
        )
        print(f"    items   : {summary.items_path}")
        print(f"    manifest: {summary.manifest_path}")
        if summary.run_manifest_path:
            print(f"    run     : {summary.run_manifest_path}")
    return 0


def cmd_eval_answer(args: argparse.Namespace) -> int:
    """Hitung metrik jawaban B0/B1 + variance dan tulis laporan markdown."""
    from siram.eval.report_b0_b1 import build_report

    configs = args.configs or ["b0", "b1"]
    try:
        report = build_report(
            results_dir=Path(args.results_dir),
            benchmark_dir=Path(args.benchmark_dir),
            configs=configs,
            output_dir=Path(args.output_dir) if args.output_dir else None,
        )
    except FileNotFoundError as exc:
        print(f"[ERROR] {exc}")
        return 1
    print("=== Status Konfigurasi ===")
    for config, info in report.get("configs", {}).items():
        if info.get("status") != "ok":
            print(f"- {config.upper()}: {info.get('status')}")
            continue
        variance = info.get("variance", {}).get("metrics", {})
        def _mean(key: str) -> str:
            value = variance.get(key, {}).get("mean")
            return f"{value:.3f}" if isinstance(value, (int, float)) else "—"
        print(
            f"- {config.upper()} ({info['n_runs']} run, split={info['split']}): "
            f"Answerable_F1={_mean('headline.Answerable_Token_F1')} | "
            f"Composite={_mean('headline.Composite_Task_Score')} | "
            f"abstain_recall={_mean('headline.Abstain_Recall')} | "
            f"false_confident={_mean('headline.False_Confident_Rate')} | "
            f"temporal={_mean('headline.Temporal_Accuracy')}"
        )
    print(f"\nLaporan: {report.get('output_dir')}")
    return 0


def cmd_judge_claims(args: argparse.Namespace) -> int:
    """Penilai klaim independen (5.1): tulis judgements.jsonl per run; eval-answer menggabungkannya."""
    from siram.eval.claim_judge import JudgementError, dumps, judge_results
    from siram.generation.nli import HFNLIScorer

    scorer = HFNLIScorer(args.judge_model, device=args.device)
    try:
        summary = judge_results(
            Path(args.results_dir),
            args.configs,
            scorer,
            judge_meta={"model": args.judge_model, "revision": scorer.revision},
            threshold=args.threshold,
            top_windows=args.top_windows,
        )
    except (JudgementError, FileNotFoundError) as exc:
        print(f"[ERROR] {exc}")
        return 1
    summary["judge"] = scorer.describe()
    out = Path(args.output) if args.output else Path(args.results_dir) / "judge_summary.json"
    out.write_text(dumps(summary), encoding="utf-8")
    for config, runs in summary["configs"].items():
        for run in runs:
            print(
                f"- {config} {Path(run['run_dir']).name}: {run['n_judged_items']} item dinilai | "
                f"klaim={run['n_claims']} | Unsupported_Claim_Rate={run['unsupported_claim_rate']}"
            )
    print(f"Ringkasan: {out}")
    return 0


def cmd_eval_ir(args: argparse.Namespace) -> int:

    cfg = PipelineConfig(
        dataset_dir=resolve_dataset_dir(args.dataset_dir) if args.dataset_dir else None,
        processed_dir=Path(args.processed_dir),
        qdrant_url=args.qdrant_url,
        embedding_model_name=args.embedding_model,
        reranker_model_name=args.reranker_model,
        chunking_strategies=tuple(args.strategies),
        max_benchmark_queries=args.max_queries,
    )
    cfg.ensure_dirs()

    if not cfg.corpus_path.exists():
        print(f"[ERROR] Corpus tidak ditemukan di '{cfg.corpus_path}'.")
        return 1
    corpus_docs = load_corpus(cfg.corpus_path)

    if args.benchmark_file:
        benchmark_queries = load_benchmark_queries(args.benchmark_file)
        print(f"Memuat benchmark terkunci: {len(benchmark_queries)} queries ({args.benchmark_file})")
    elif cfg.benchmark_path.exists() and not args.rebuild_benchmark:
        benchmark_queries = load_benchmark_queries(cfg.benchmark_path)
        print(f"Memuat benchmark queries yang sudah ada: {len(benchmark_queries)} queries ({cfg.benchmark_path})")
    else:
        benchmark_queries = build_ir_benchmark_queries(corpus_docs, max_queries=cfg.max_benchmark_queries)
        save_benchmark_queries(benchmark_queries, cfg.benchmark_path)
        print(f"Benchmark queries baru disimpan: {len(benchmark_queries)} queries ({cfg.benchmark_path})")

    print(f"Memuat model embedding: {cfg.embedding_model_name} ...")
    from siram.retrieval.embedder import Embedder

    embedder = Embedder(cfg.embedding_model_name, batch_size=cfg.batch_size, show_progress=False)
    embedding_dim = int(embedder.dim)
    print(f"Memuat Cross-Encoder Reranker: {cfg.reranker_model_name} ...")
    reranker = CrossEncoderReranker(cfg.reranker_model_name)

    chunks_by_strategy: Dict[str, List[Dict[str, Any]]] = {}
    retriever_apis: Dict[str, RPSRetrieverAPI] = {}

    for strat in cfg.chunking_strategies:
        chunks = load_chunks(cfg.chunks_path(strat))
        chunks_by_strategy[strat] = chunks
        dense_ret = QdrantDenseRetriever(
            collection_name=cfg.collection_name(strat, cfg.embedding_model_name),
            embedding_model=embedder,
            qdrant_url=cfg.qdrant_url,
            dim=embedding_dim,
        )
        bm25_ret = BM25SparseRetriever(chunks)
        retriever_apis[strat] = RPSRetrieverAPI(
            dense_retriever=dense_ret,
            bm25_retriever=bm25_ret,
            reranker=reranker,
        )

    df_exp_a1, best_strategy, _ = run_experiment_a1(
        retriever_apis=retriever_apis,
        chunks_by_strategy=chunks_by_strategy,
        benchmark_queries=benchmark_queries,
        strategies=cfg.chunking_strategies,
        candidate_k=args.candidate_k,
        rrf_k=args.rrf_k,
        processed_dir=cfg.processed_dir,
        embedding_dim=embedding_dim,
    )
    print("\n=== HASIL EKSPERIMEN A1: STRATEGI CHUNKING ===")
    print(df_exp_a1.to_string(index=False))
    print(f"Strategi chunking terbaik: '{best_strategy}'")

    df_exp_a2, _ = run_experiment_a2(
        api=retriever_apis[best_strategy],
        chunk_strategy=best_strategy,
        benchmark_queries=benchmark_queries,
        candidate_k=args.candidate_k,
        rrf_k=args.rrf_k,
    )
    print("\n=== HASIL EKSPERIMEN A2: KONFIGURASI RETRIEVAL ===")
    print(df_exp_a2.to_string(index=False))

    ingestion_meta = (
        read_json(cfg.ingestion_stats_path) if cfg.ingestion_stats_path.exists() else {}
    )
    chunk_stats_rows, _ = summarize_chunk_stats(
        chunks_by_strategy,
        num_docs=len(corpus_docs),
        strategies=cfg.chunking_strategies,
        embedding_dim=embedding_dim,
    )
    corpus_sha = ingestion_meta.get("corpus_sha256") or compute_file_sha256(cfg.corpus_path)

    export_evaluation_report(
        processed_dir=cfg.processed_dir,
        dataset_root=ingestion_meta.get("dataset_root", str(cfg.dataset_dir)),
        use_sample=bool(ingestion_meta.get("use_sample", False)),
        num_documents_ingested=len(corpus_docs),
        num_benchmark_queries=len(benchmark_queries),
        dedup_stats=ingestion_meta.get("deduplication_stats", {}),
        chunk_stats_rows=chunk_stats_rows,
        df_exp_a1=df_exp_a1,
        best_chunk_strategy=best_strategy,
        df_exp_a2=df_exp_a2,
        corpus_sha256=corpus_sha,
    )
    print(f"\nLaporan evaluasi tersimpan di: {cfg.report_path}")

    if args.plot_path:
        plot_ablation_results(
            df_exp_a1=df_exp_a1,
            df_exp_a2=df_exp_a2,
            best_chunk_strategy=best_strategy,
            save_path=args.plot_path,
            show=False,
        )
        print(f"Grafik evaluasi tersimpan di: {args.plot_path}")
    return 0


def cmd_search(args: argparse.Namespace) -> int:
    cfg = PipelineConfig(
        processed_dir=Path(args.processed_dir),
        qdrant_url=args.qdrant_url,
        embedding_model_name=args.embedding_model,
        reranker_model_name=args.reranker_model,
    )
    chunks_path = cfg.chunks_path(args.strategy)
    if not chunks_path.exists():
        print(f"[ERROR] File chunk tidak ditemukan: {chunks_path}")
        return 1

    need_dense = args.mode in ("dense", "hybrid_rrf", "hybrid_rerank")
    need_reranker = args.mode == "hybrid_rerank"

    api = RPSRetrieverAPI.from_artifacts(
        chunks_path=chunks_path,
        qdrant_url=cfg.qdrant_url if need_dense else None,
        collection_name=cfg.collection_name(args.strategy, cfg.embedding_model_name) if need_dense else None,
        embedding_model_name=cfg.embedding_model_name,
        use_dense=need_dense,
        use_reranker=need_reranker,
        reranker_model_name=cfg.reranker_model_name,
    )

    filters: Dict[str, Any] = {}
    if args.fakultas:
        filters["kode_fakultas"] = args.fakultas.upper()
    if args.prodi:
        filters["prodi"] = args.prodi

    hits = api.search(
        query=args.query,
        top_k=args.top_k,
        mode=args.mode,
        filters=filters or None,
        dedup_by_doc=args.dedup_by_doc,
    )

    if not hits:
        print("Tidak ada dokumen yang cocok.")
        return 0

    for rank_i, hit in enumerate(hits, start=1):
        m = hit["metadata"]
        ctx_len = len((hit.get("context_text") or hit["text"]).split())
        print(
            f"[{rank_i}] {m['kode_fakultas']} | {m['jenjang']} {m['prodi']} | "
            f"{m['kode_mk']} - {m['nama_mk']} | seksi={m['section']} | "
            f"versi={m['version']} | ctx_words={ctx_len} | score={hit['score']:.4f}"
        )
    return 0


def cmd_benchmark_init_draft(args: argparse.Namespace) -> int:
    rows = generate_query_draft(
        source_register_path=args.source_register,
        output_csv_path=args.output_csv,
        n_easy=args.n_easy,
        n_multi_hop=args.n_multi_hop,
        n_temporal=args.n_temporal,
        n_unanswerable=args.n_unanswerable,
        seed=args.seed,
    )
    print(f"Draf benchmark selesai dibuat: {len(rows)} query -> {args.output_csv}")
    print("Langkah manual: review/parafrase pertanyaan di CSV tersebut, lalu jalankan `siram benchmark pool`.")
    return 0


def cmd_benchmark_pool(args: argparse.Namespace) -> int:
    summary = build_blind_annotation_worksheets(
        draft_csv_path=args.draft_csv,
        output_dir=args.benchmark_dir,
        corpus_path=args.corpus_path,
        chunks_path=args.chunks_path,
        top_k=args.top_k,
        snippet_chars=args.snippet_chars,
    )
    print(f"Pooling selesai: {summary['num_queries']} query -> {summary['num_rows']} baris kandidat.")
    print(f"  - Lembar Annotator A : {summary['annotator_A_path']}")
    print(f"  - Lembar Annotator B : {summary['annotator_B_path']}")
    print(f"  - Panduan Anotasi    : {summary['guideline_path']}")
    return 0


def cmd_benchmark_show_passage(args: argparse.Namespace) -> int:
    passages = load_full_passages(args.worksheet, args.corpus_path, item_ids=args.item_id)
    for p in passages:
        print("=" * 78)
        print(
            f"{p['item_id']} | {p['query_id']} | {p['kode_mk']} - {p['nama_mk']} | "
            f"versi={p['version']} | efektif={p['effective_date']} | seksi={p['section']} | "
            f"{p['char_count']} karakter"
        )
        print("-" * 78)
        print(p["passage_full"])
    return 0


def cmd_benchmark_export_passages(args: argparse.Namespace) -> int:
    out = export_full_passages_csv(args.worksheet, args.corpus_path, args.output_csv)
    print(f"Teks lengkap diekspor ke: {out} (worksheet tidak diubah)")
    return 0


def cmd_benchmark_adjudicate(args: argparse.Namespace) -> int:
    bdir = Path(args.benchmark_dir)
    preferred = (bdir / "annotation_A.csv", bdir / "annotation_B.csv")
    legacy = (bdir / "annotator_A.csv", bdir / "annotator_B.csv")
    defaults = preferred if any(path.exists() for path in preferred) else legacy
    report = adjudicate_annotations(
        annotator_a_csv=args.annotator_a or defaults[0],
        annotator_b_csv=args.annotator_b or defaults[1],
        output_dir=args.benchmark_dir,
    )
    print("=== Ringkasan Inter-Annotator Agreement ===")
    print(f"  - Total item dinilai           : {report['total_items']} ({report['total_queries']} query)")
    print(f"  - Item sepakat                 : {report['agreed_items']} ({report['item_exact_agreement_rate']:.2%})")
    print(f"  - Item konflik (perlu diskusi) : {report['disagreed_items']}")
    print(f"  - Answerability Cohen's Kappa  : {report['answerability_cohens_kappa']}")
    print(f"  - Relevance Cohen's Kappa      : {report['relevance_cohens_kappa']}")
    print(f"  - Relevance Weighted Kappa     : {report['relevance_quadratic_weighted_kappa']}")
    print(f"  - Disagreement log             : {report['disagreement_log_path']}")
    return 0


def cmd_benchmark_lock(args: argparse.Namespace) -> int:
    bdir = Path(args.benchmark_dir)
    manifest = lock_benchmark_splits(
        agreed_jsonl_path=args.agreed_jsonl or (bdir / "agreed_annotations.jsonl"),
        disagreement_csv_path=args.disagreement_csv or (bdir / "disagreement_log.csv"),
        output_dir=bdir,
        train_ratio=args.train_ratio,
        dev_ratio=args.dev_ratio,
        seed=args.seed,
        near_dup_threshold=args.near_dup_threshold,
        source_register_path=args.source_register,
        agreement_report_path=bdir / "agreement_report.json",
        allow_under_100=args.allow_under_100,
    )
    print("=== Benchmark Terkunci (split_manifest.json) ===")
    print(f"  - Total queries : {manifest['total_queries']} | Total qrels : {manifest['total_qrels']}")
    for split_name in ("train", "dev", "test"):
        info = manifest["files"][split_name]
        print(f"  - {split_name:<5}: {info['count']:>3} query | SHA-256={info['sha256'][:16]}...")
    print(f"  - Dedup/Leakage check passed : {manifest['dedup_audit']['passed']}")
    print(f"  - Manifest tersimpan di      : {bdir / 'split_manifest.json'}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="siram",
        description="CLI Pipeline Data Engineering, Retrieval, dan Evaluasi IR SIRAM",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_ingest = sub.add_parser("ingest", help="Ekstrak PDF RPS, normalisasi, deduplikasi, & source register")
    p_ingest.add_argument("--dataset-dir", type=str, default=None, help="Path folder dataset RPS")
    p_ingest.add_argument("--processed-dir", type=str, default="data/processed", help="Direktori output artefak")
    p_ingest.add_argument("--sample-size", type=int, default=None, help="Ukuran sampel berstrata (kosongkan untuk penuh)")
    p_ingest.add_argument("--seed", type=int, default=42, help="Random seed")
    p_ingest.add_argument("--near-dup-threshold", type=float, default=0.92, help="Ambang Jaccard near-duplicate")
    p_ingest.add_argument("--no-progress", action="store_true", help="Nonaktifkan progress bar tqdm")
    p_ingest.set_defaults(func=cmd_ingest)

    p_chunk = sub.add_parser("chunk", help="Bangun chunk untuk strategi A1 dari corpus_structured.jsonl")
    p_chunk.add_argument("--processed-dir", type=str, default="data/processed")
    p_chunk.add_argument(
        "--strategies",
        nargs="+",
        default=list(DEFAULT_CHUNKING_STRATEGIES),
        help="Daftar strategi chunking (fixed_small, fixed_large, section_aware, hierarchical)",
    )
    p_chunk.set_defaults(func=cmd_chunk)

    p_index = sub.add_parser("index", help="Upsert embedding chunk ke koleksi Qdrant + index_manifest_qdrant.json")
    p_index.add_argument("--processed-dir", type=str, default="data/processed")
    p_index.add_argument("--embeddings-dir", type=str, default="data/embeddings")
    p_index.add_argument("--strategy", type=str, default="section_aware")
    p_index.add_argument("--embeddings", type=str, default=None, help="Path .npz hasil `siram embed`")
    p_index.add_argument("--collection", type=str, default=None, help="Nama koleksi Qdrant (default dari strategi+model)")
    p_index.add_argument("--embedding-model", type=str, default=DEFAULT_EMBEDDING_MODEL)
    p_index.add_argument("--qdrant-url", type=str, default=DEFAULT_QDRANT_URL)
    p_index.add_argument("--batch-size", type=int, default=256)
    p_index.add_argument("--limit", type=int, default=None)
    p_index.add_argument("--hnsw-m", type=int, default=16)
    p_index.add_argument("--hnsw-ef-construct", type=int, default=100)
    p_index.add_argument("--payload-in-ram", action="store_true", help="Simpan payload di RAM (default: on-disk)")
    p_index.add_argument("--recreate", action="store_true", help="Hapus koleksi lebih dulu")
    p_index.add_argument("--manifest", type=str, default=None)
    p_index.add_argument("--no-progress", action="store_true")
    p_index.set_defaults(func=cmd_index)

    p_embed = sub.add_parser("embed", help="Hitung embedding chunk (e5-small) dan simpan ke data/embeddings/*.npz")
    p_embed.add_argument("--processed-dir", type=str, default="data/processed")
    p_embed.add_argument("--embeddings-dir", type=str, default="data/embeddings")
    p_embed.add_argument("--strategy", type=str, default="section_aware")
    p_embed.add_argument("--model", "--embedding-model", dest="embedding_model", type=str, default=DEFAULT_EMBEDDING_MODEL)
    p_embed.add_argument("--device", type=str, default=None, help="cpu, cuda, atau cuda:0 (default: auto)")
    p_embed.add_argument("--batch-size", type=int, default=64)
    p_embed.add_argument("--limit", type=int, default=None)
    p_embed.add_argument("--output", type=str, default=None)
    p_embed.add_argument("--force", action="store_true", help="Hitung ulang walau .npz sudah ada")
    p_embed.add_argument("--allow-legacy-model", action="store_true", help="Izinkan model <256 token (tidak disarankan)")
    p_embed.add_argument("--model-revision", type=str, default=None, help="Pin revisi Hugging Face (default dari profil model)")
    p_embed.add_argument("--no-progress", action="store_true")
    p_embed.set_defaults(func=cmd_embed)

    p_istat = sub.add_parser("index-status", help="Tampilkan status koleksi Qdrant + contoh payload")
    p_istat.add_argument("--collection", nargs="*", default=None)
    p_istat.add_argument("--qdrant-url", type=str, default=DEFAULT_QDRANT_URL)
    p_istat.add_argument("--sample", type=int, default=0)
    p_istat.set_defaults(func=cmd_index_status)

    p_eret = sub.add_parser("eval-retrieval", help="Evaluasi retrieval (dense/bm25/hybrid/rerank) pada qrels passage-level")
    p_eret.add_argument("--strategy", type=str, default="section_aware")
    p_eret.add_argument("--collection", type=str, default=None)
    p_eret.add_argument("--qdrant-url", type=str, default=DEFAULT_QDRANT_URL)
    p_eret.add_argument("--processed-dir", type=str, default="data/processed_v1_1")
    p_eret.add_argument("--benchmark-dir", type=str, default="data/benchmark_v1_1")
    p_eret.add_argument("--split", type=str, default="dev", choices=["train", "dev", "test", "all"])
    p_eret.add_argument("--mode", type=str, choices=["bm25", "dense", "hybrid_rrf", "hybrid_rerank"], default="dense")
    p_eret.add_argument("--top-k", type=int, default=10)
    p_eret.add_argument("--candidate-k", type=int, default=30)
    p_eret.add_argument("--rrf-k", type=int, default=60)
    p_eret.add_argument("--no-query-filters", action="store_true", help="Matikan metadata filter (untuk ablation A2)")
    p_eret.add_argument("--depth", type=int, default=50, help="Kedalaman chunk sebelum dedup per dokumen (sama untuk semua strategi)")
    p_eret.add_argument("--batch-size", type=int, default=32)
    p_eret.add_argument("--embedding-model", type=str, default=DEFAULT_EMBEDDING_MODEL)
    p_eret.add_argument("--reranker-model", type=str, default=DEFAULT_RERANKER_MODEL)
    p_eret.add_argument("--output", type=str, default=None)
    p_eret.set_defaults(func=cmd_eval_retrieval)

    p_gen = sub.add_parser("generate", help="Jalankan harness generasi B0-B6 (B6: dev/test)")
    p_gen.add_argument("--config", type=str, default="b0", help="b0, b1, b2, b3a, b3, b4, b5 atau b6")
    p_gen.add_argument("--b6-parent", choices=["b4","b5"], help="Parent yang dipilih di dev")
    p_gen.add_argument("--b6-tools", type=int, choices=[0,4,5,6], default=6, help="Kondisi A5")
    p_gen.add_argument("--b6-evidence-tokens", type=int, default=4000)
    p_gen.add_argument("--b6-version", choices=["v1", "v2"], default="v1")
    p_gen.add_argument("--split", type=str, default="test", choices=["train", "dev", "test", "all"])
    p_gen.add_argument("--runs", type=int, default=3)
    p_gen.add_argument("--limit", type=int, default=None)
    p_gen.add_argument("--resume", action="store_true")
    p_gen.add_argument("--benchmark-dir", type=str, default="data/benchmark_v1_1")
    p_gen.add_argument("--results-dir", type=str, default="results")
    p_gen.add_argument("--processed-dir", type=str, default="data/processed_v1_1")
    p_gen.add_argument("--model", type=str, default=DEFAULT_GENERATION_MODEL)
    p_gen.add_argument("--ollama-host", type=str, default=DEFAULT_OLLAMA_HOST, help="Host Ollama atau server PEFT lokal (backend ollama)")
    p_gen.add_argument("--backend", type=str, choices=["ollama", "openai"], default="ollama", help="ollama = Ollama/server PEFT lokal; openai = vLLM atau server kompatibel-OpenAI (Colab)")
    p_gen.add_argument("--api-base", type=str, default="http://localhost:8000/v1", help="URL dasar /v1 untuk backend openai (kunci API lewat env SIRAM_API_KEY)")
    p_gen.add_argument("--guided-json", action="store_true", help="Decoding terpandu skema JSON kontrak (backend openai). Jangan dipakai saat mengukur valid-JSON (ADR-01)")
    p_gen.add_argument("--tokenizer", type=str, default="auto", help="auto | none | approx | nama/path tokenizer HF (untuk context_tokens dan pra-pemeriksaan konteks)")
    p_gen.add_argument("--tokenizer-download", action="store_true", help="Izinkan mengunduh tokenizer dari Hugging Face bila belum ada di cache (mis. di Colab)")
    p_gen.add_argument("--strict-context", action="store_true", help="Hentikan run bila prompt + jatah keluaran melebihi konteks (disarankan untuk run resmi; butuh tokenizer)")
    p_gen.add_argument("--timeout", type=float, default=180.0)
    p_gen.add_argument("--keep-alive", type=str, default="30m")
    p_gen.add_argument("--think", action="store_true", help="Aktifkan mode thinking (default: nonaktif)")
    p_gen.add_argument("--no-json-mode", action="store_true")
    p_gen.add_argument("--repair-attempts", type=int, default=1)
    p_gen.add_argument("--temperature", type=float, default=0.2)
    p_gen.add_argument("--top-p", type=float, default=0.95)
    p_gen.add_argument("--top-k", type=int, default=20, help="top_k sampling (bukan jumlah passage)")
    p_gen.add_argument("--repeat-penalty", type=float, default=1.0)
    p_gen.add_argument("--num-ctx", type=int, default=DEFAULT_NUM_CTX, help="Batas konteks (prompt + keluaran); juga dipakai pengaman. vLLM: samakan dengan --max-model-len")
    p_gen.add_argument("--num-predict", type=int, default=768)
    p_gen.add_argument("--seed", type=int, default=42)
    p_gen.add_argument("--fewshot-k", type=int, default=6)
    p_gen.add_argument("--fewshot-seed", type=int, default=42)
    # Parameter retrieval (dipakai konfigurasi RAG seperti b2/b3)
    p_gen.add_argument("--retrieval-mode", type=str, choices=["dense", "bm25", "hybrid_rrf", "hybrid_rerank"], default=None, help="Default dari preset resmi: b2=dense, b3a/b3/b4/b5=hybrid_rerank")
    p_gen.add_argument("--strategy", type=str, default=None, help="Strategi chunking. Default preset: b2/b3a=fixed_large; b3/b4/b5 WAJIB diisi (pemenang A1)")
    p_gen.add_argument("--allow-preset-override", action="store_true", help="Izinkan menyimpang dari preset resmi (hanya ablasi/tuning di dev; dicatat di manifest)")
    p_gen.add_argument("--query-filters", type=str, choices=["on", "off"], default=None, help="Filter metadata query-side; default dari preset (b2=off, b3a/b3/b4/b5=on)")
    p_gen.add_argument("--collection", type=str, default=None, help="Nama koleksi Qdrant (default: siram_{strategi}_{model}_{dim})")
    p_gen.add_argument("--qdrant-url", type=str, default=DEFAULT_QDRANT_URL)
    p_gen.add_argument("--context-top-k", type=int, default=5, help="Jumlah passage yang dimasukkan ke prompt")
    p_gen.add_argument("--candidate-k", type=int, default=30)
    p_gen.add_argument("--rrf-k", type=int, default=60, help="Konstanta RRF untuk fusion BM25+dense")
    p_gen.add_argument("--no-query-filters", action="store_true", help="Sama dengan --query-filters off")
    p_gen.add_argument("--max-chars-per-passage", type=int, default=DEFAULT_MAX_CHARS_PER_PASSAGE, help="Batas karakter per passage (default menutup 99%% chunk)")
    p_gen.add_argument("--max-chars-per-parent", type=int, default=DEFAULT_MAX_CHARS_PER_PARENT, help="Batas karakter teks parent yang diekspansi (hierarchical)")
    # B4 adaptive RAG
    p_gen.add_argument(
        "--planner",
        type=str,
        choices=["entity", "deterministic", "llm", "none"],
        default="none",
        help="Cara query planner B4 (default dibekukan 5.2b: none karena entity menurunkan recall@5 dev multi_hop; entity/llm/deterministic tersedia untuk ablasi)",
    )
    p_gen.add_argument(
        "--sufficiency",
        type=str,
        choices=["calibrated", "legacy"],
        default="calibrated",
        help="Skor kecukupan bukti B4 (calibrated = rerank_prob + cakupan entitas)",
    )
    p_gen.add_argument(
        "--sufficiency-rerank-weight",
        type=float,
        default=0.6,
        help="Bobot rerank_prob pada skor kecukupan terkalibrasi (sisanya cakupan entitas)",
    )
    p_gen.add_argument(
        "--attribution-check",
        action="store_true",
        help="Aktifkan pemeriksaan atribusi MK/prodi pada verifier NLI (default dibekukan False dari Fase 5.3 karena false rejection pada multi_hop)",
    )
    p_gen.add_argument(
        "--no-attribution-check",
        action="store_true",
        help="Matikan pemeriksaan atribusi MK/prodi pada verifier NLI (kompatibilitas mundur; sudah False secara default)",
    )
    p_gen.add_argument(
        "--probe-retrieval",
        action="store_true",
        help="Hanya jalankan probe retrieval B4 (tanpa generasi) untuk kalibrasi ambang; split train/dev saja",
    )
    p_gen.add_argument(
        "--probe-output",
        type=str,
        default=None,
        help="Berkas JSONL keluaran probe (default: <results-dir>/probe_<split>.jsonl)",
    )
    p_gen.add_argument(
        "--adaptive-max-retries",
        type=int,
        default=1,
        help="Batas retry retrieval B4 saat bukti belum cukup (desain: maks 1x)",
    )
    p_gen.add_argument(
        "--adaptive-sufficiency-threshold",
        type=float,
        default=0.95,
        help="Ambang skor kecukupan bukti B4 (dibekukan dari kalibrasi train 5.2b: 0.95, konfirmasi dev easy retry 0.00)",
    )
    p_gen.add_argument(
        "--claim-overlap-threshold",
        type=float,
        default=0.5,
        help="Ambang overlap klaim-vs-kutipan untuk verifier B4/B5 (kalibrasi di dev)",
    )
    p_gen.add_argument(
        "--adaptive-max-verify-repairs",
        type=int,
        default=1,
        help="Batas repair verifier B4/B5 setelah verifikasi gagal",
    )
    p_gen.add_argument(
        "--no-force-abstain",
        action="store_true",
        help="Jangan paksa abstain bila verifier gagal (untuk kalibrasi A3)",
    )
    p_gen.add_argument(
        "--no-verifier",
        action="store_true",
        help="Matikan claim verifier B4 (untuk ablation A3)",
    )
    p_gen.add_argument(
        "--verifier",
        type=str,
        choices=["nli", "lexical"],
        default="nli",
        help="Verifier klaim B4: nli (independen, default) atau lexical (lama, hanya untuk reproduksi)",
    )
    p_gen.add_argument("--nli-model", type=str, default=DEFAULT_NLI_VERIFIER_MODEL, help="Model NLI verifier B4")
    p_gen.add_argument("--nli-threshold", type=float, default=0.5, help="Ambang entailment verifier (kalibrasi di dev)")
    p_gen.add_argument("--nli-top-windows", type=int, default=6, help="Jendela terbaik per klaim yang dinilai NLI")
    p_gen.add_argument("--nli-device", type=str, default=None, help="cuda/cpu (default: otomatis)")
    p_gen.add_argument("--no-prune-answer", action="store_true", help="Jangan pangkas kalimat jawaban tak didukung (hanya klaim)")
    p_gen.add_argument("--max-quote-chars", type=int, default=300, help="Pangkas kutipan lebih panjang dari ini (verifier)")
    p_gen.add_argument("--embedding-model", type=str, default=DEFAULT_EMBEDDING_MODEL)
    p_gen.add_argument("--reranker-model", type=str, default=DEFAULT_RERANKER_MODEL)
    p_gen.add_argument("--no-progress", action="store_true")
    p_gen.set_defaults(func=cmd_generate)

    p_judge = sub.add_parser(
        "judge-claims",
        help="Nilai klaim/kalimat jawaban dengan penilai NLI independen -> run_*/judgements.jsonl",
    )
    p_judge.add_argument("--results-dir", type=str, required=True)
    p_judge.add_argument("--configs", nargs="+", required=True)
    p_judge.add_argument("--judge-model", type=str, default=DEFAULT_NLI_JUDGE_MODEL)
    p_judge.add_argument("--threshold", type=float, default=0.5)
    p_judge.add_argument("--top-windows", type=int, default=6)
    p_judge.add_argument("--device", type=str, default=None)
    p_judge.add_argument("--output", type=str, default=None, help="Ringkasan JSON (default: <results-dir>/judge_summary.json)")
    p_judge.set_defaults(func=cmd_judge_claims)

    p_eans = sub.add_parser("eval-answer", help="Hitung metrik jawaban B0/B1 + variance dan tulis laporan")
    p_eans.add_argument("--results-dir", type=str, default="results")
    p_eans.add_argument("--benchmark-dir", type=str, default="data/benchmark_v1_1")
    p_eans.add_argument("--configs", nargs="+", default=["b0", "b1"])
    p_eans.add_argument("--output-dir", type=str, default=None)
    p_eans.set_defaults(func=cmd_eval_answer)

    p_eval = sub.add_parser("eval-ir", help="Jalankan evaluasi eksperimen A1 & A2 serta ekspor laporan")
    p_eval.add_argument("--dataset-dir", type=str, default=None)
    p_eval.add_argument("--processed-dir", type=str, default="data/processed")
    p_eval.add_argument("--qdrant-url", type=str, default=DEFAULT_QDRANT_URL)
    p_eval.add_argument("--strategies", nargs="+", default=list(DEFAULT_CHUNKING_STRATEGIES))
    p_eval.add_argument("--embedding-model", type=str, default=DEFAULT_EMBEDDING_MODEL)
    p_eval.add_argument("--reranker-model", type=str, default=DEFAULT_RERANKER_MODEL)
    p_eval.add_argument("--max-queries", type=int, default=60)
    p_eval.add_argument("--benchmark-file", type=str, default=None, help="Path benchmark JSONL terkunci (opsional)")
    p_eval.add_argument("--rebuild-benchmark", action="store_true")
    p_eval.add_argument("--candidate-k", type=int, default=25)
    p_eval.add_argument("--rrf-k", type=int, default=60)
    p_eval.add_argument("--plot-path", type=str, default=None, help="Path opsional penyimpanan grafik PNG")
    p_eval.set_defaults(func=cmd_eval_ir)

    p_search = sub.add_parser("search", help="Uji pencarian cepat menggunakan RPSRetrieverAPI")
    p_search.add_argument("--query", type=str, required=True)
    p_search.add_argument("--processed-dir", type=str, default="data/processed")
    p_search.add_argument("--qdrant-url", type=str, default=DEFAULT_QDRANT_URL)
    p_search.add_argument("--strategy", type=str, default="section_aware")
    p_search.add_argument(
        "--mode",
        type=str,
        choices=["bm25", "dense", "hybrid_rrf", "hybrid_rerank"],
        default="hybrid_rerank",
    )
    p_search.add_argument("--top-k", type=int, default=5)
    p_search.add_argument("--fakultas", type=str, default=None)
    p_search.add_argument("--prodi", type=str, default=None)
    p_search.add_argument("--embedding-model", type=str, default=DEFAULT_EMBEDDING_MODEL)
    p_search.add_argument("--reranker-model", type=str, default=DEFAULT_RERANKER_MODEL)
    p_search.add_argument("--dedup-by-doc", action="store_true")
    p_search.set_defaults(func=cmd_search)

    p_bench = sub.add_parser("benchmark", help="Workflow Fase 1: draf query, pooling blind, adjudication, & lock split")
    bench_sub = p_bench.add_subparsers(dest="bench_command", required=True)

    p_b_draft = bench_sub.add_parser("init-draft", help="Buat draf awal queries_draft.csv lintas 4 slice")
    p_b_draft.add_argument("--source-register", type=str, default="data/processed/source_register.json")
    p_b_draft.add_argument("--output-csv", type=str, default="data/benchmark/queries_draft.csv")
    p_b_draft.add_argument("--n-easy", type=int, default=40)
    p_b_draft.add_argument("--n-multi-hop", type=int, default=30)
    p_b_draft.add_argument("--n-temporal", type=int, default=25)
    p_b_draft.add_argument("--n-unanswerable", type=int, default=25)
    p_b_draft.add_argument("--seed", type=int, default=42)
    p_b_draft.set_defaults(func=cmd_benchmark_init_draft)

    p_b_pool = bench_sub.add_parser("pool", help="Pooling kandidat BM25 & ekspor lembar blind annotator_A/B.csv")
    p_b_pool.add_argument("--draft-csv", type=str, default="data/benchmark/queries_draft.csv")
    p_b_pool.add_argument("--benchmark-dir", type=str, default="data/benchmark")
    p_b_pool.add_argument("--corpus-path", type=str, default="data/processed/corpus_structured.jsonl")
    p_b_pool.add_argument("--chunks-path", type=str, default=None, help="Opsional: pakai chunks_*.jsonl bila sudah ada")
    p_b_pool.add_argument("--top-k", type=int, default=3, help="Jumlah kandidat dokumen per query (default: 3)")
    p_b_pool.add_argument("--snippet-chars", type=int, default=800)
    p_b_pool.set_defaults(func=cmd_benchmark_pool)

    p_b_show = bench_sub.add_parser("show-passage", help="Tampilkan teks seksi lengkap untuk item_id (read-only)")
    p_b_show.add_argument("--item-id", nargs="+", required=True, help="Satu atau lebih item_id, mis. ITEM_0001")
    p_b_show.add_argument("--worksheet", type=str, default="data/benchmark/annotator_A.csv")
    p_b_show.add_argument("--corpus-path", type=str, default="data/processed/corpus_structured.jsonl")
    p_b_show.set_defaults(func=cmd_benchmark_show_passage)

    p_b_exp = bench_sub.add_parser("export-passages", help="Ekspor teks seksi lengkap semua item ke CSV (read-only)")
    p_b_exp.add_argument("--worksheet", type=str, default="data/benchmark/annotator_A.csv")
    p_b_exp.add_argument("--corpus-path", type=str, default="data/processed/corpus_structured.jsonl")
    p_b_exp.add_argument("--output-csv", type=str, default="data/benchmark/passages_full.csv")
    p_b_exp.set_defaults(func=cmd_benchmark_export_passages)

    p_b_adj = bench_sub.add_parser("adjudicate", help="Hitung Cohen's Kappa & buat disagreement_log.csv dari A vs B")
    p_b_adj.add_argument("--annotator-a", type=str, default=None)
    p_b_adj.add_argument("--annotator-b", type=str, default=None)
    p_b_adj.add_argument("--benchmark-dir", type=str, default="data/benchmark")
    p_b_adj.set_defaults(func=cmd_benchmark_adjudicate)

    p_b_lock = bench_sub.add_parser("lock", help="Finalisasi qrels, cek dedup/leakage, split train/dev/test, & SHA-256")
    p_b_lock.add_argument("--benchmark-dir", type=str, default="data/benchmark")
    p_b_lock.add_argument("--agreed-jsonl", type=str, default=None)
    p_b_lock.add_argument("--disagreement-csv", type=str, default=None)
    p_b_lock.add_argument("--source-register", type=str, default="data/processed/source_register.json")
    p_b_lock.add_argument("--train-ratio", type=float, default=0.15)
    p_b_lock.add_argument("--dev-ratio", type=float, default=0.15)
    p_b_lock.add_argument("--seed", type=int, default=42)
    p_b_lock.add_argument("--near-dup-threshold", type=float, default=0.80)
    p_b_lock.add_argument("--allow-under-100", action="store_true", help="Izinkan <100 query khusus uji coba")
    p_b_lock.set_defaults(func=cmd_benchmark_lock)

    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
