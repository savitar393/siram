"""Antarmuka CLI bertahap untuk pipeline SIRAM (ingest, chunk, index, eval-ir, search)."""

from __future__ import annotations

import argparse
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

from siram.config import (
    DEFAULT_CHUNKING_STRATEGIES,
    DEFAULT_EMBEDDING_MODEL,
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
from siram.io_utils import compute_file_sha256, directory_size_mb, file_size_mb, read_json, write_json
from siram.retrieval.api import RPSRetrieverAPI
from siram.retrieval.chunking import (
    generate_chunks_for_corpus,
    load_chunks,
    save_chunks,
    summarize_chunk_stats,
)
from siram.retrieval.dense import ChromaDenseRetriever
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

    corpus_docs, dedup_stats = build_structured_corpus(
        df_work,
        near_dup_threshold=cfg.near_dup_threshold,
        show_progress=not args.no_progress,
    )
    save_corpus(corpus_docs, cfg.corpus_path)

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
    print(f"Corpus SHA-256            : {source_register['corpus_sha256']}")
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
    write_json(stats_rows, cfg.processed_dir / "chunk_stats.json")
    print("\n=== Statistik Strategi Chunking (Eksperimen A1) ===")
    print(df_stats.to_string(index=False))
    return 0


def cmd_index(args: argparse.Namespace) -> int:
    from sentence_transformers import SentenceTransformer

    cfg = PipelineConfig(
        processed_dir=Path(args.processed_dir),
        chroma_dir=Path(args.chroma_dir),
        embedding_model_name=args.embedding_model,
        chunking_strategies=tuple(args.strategies),
        batch_size=args.batch_size,
    )
    cfg.ensure_dirs()

    print(f"Memuat model embedding: {cfg.embedding_model_name} ...")
    embedding_model = SentenceTransformer(cfg.embedding_model_name)
    embedding_dim = int(embedding_model.get_sentence_embedding_dimension() or 384)

    collections_manifest: Dict[str, Any] = {}
    for strat in cfg.chunking_strategies:
        chunks_path = cfg.chunks_path(strat)
        if not chunks_path.exists():
            print(f"[ERROR] File chunk tidak ditemukan: {chunks_path}. Jalankan `siram chunk` terlebih dahulu.")
            return 1
        chunks = load_chunks(chunks_path)
        col_name = cfg.collection_name(strat)
        print(f"\nMengindeks koleksi ChromaDB: {col_name} ({len(chunks):,} chunks)...")
        retriever = ChromaDenseRetriever(
            persist_dir=cfg.chroma_dir,
            embedding_model=embedding_model,
            collection_name=col_name,
        )
        retriever.index_chunks(
            chunks,
            batch_size=cfg.batch_size,
            force_reindex=args.force_reindex,
            show_progress=not args.no_progress,
        )
        vec_count = retriever.count()
        collections_manifest[strat] = {
            "collection_name": col_name,
            "vector_count": vec_count,
            "chunk_file": chunks_path.name,
            "chunk_file_sha256": compute_file_sha256(chunks_path),
            "chunk_file_mb": file_size_mb(chunks_path),
            "est_vector_index_mb": round((vec_count * embedding_dim * 4) / (1024.0 * 1024.0), 4),
        }
        print(f"  -> Koleksi '{col_name}' siap ({vec_count:,} vektor tersimpan).")

    corpus_sha = compute_file_sha256(cfg.corpus_path) if cfg.corpus_path.exists() else ""
    index_manifest = {
        "generated_at": datetime.now().isoformat(),
        "corpus_sha256": corpus_sha,
        "embedding_model": cfg.embedding_model_name,
        "embedding_dim": embedding_dim,
        "chroma_dir": str(cfg.chroma_dir),
        "chroma_dir_mb": directory_size_mb(cfg.chroma_dir),
        "collections": collections_manifest,
    }
    write_json(index_manifest, cfg.index_manifest_path)
    print(f"\nIndex manifest tersimpan di: {cfg.index_manifest_path} (ChromaDB total: {index_manifest['chroma_dir_mb']} MB)")
    return 0


def cmd_eval_ir(args: argparse.Namespace) -> int:
    from sentence_transformers import SentenceTransformer

    cfg = PipelineConfig(
        dataset_dir=resolve_dataset_dir(args.dataset_dir) if args.dataset_dir else None,
        processed_dir=Path(args.processed_dir),
        chroma_dir=Path(args.chroma_dir),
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
    embedding_model = SentenceTransformer(cfg.embedding_model_name)
    embedding_dim = int(embedding_model.get_sentence_embedding_dimension() or 384)
    print(f"Memuat Cross-Encoder Reranker: {cfg.reranker_model_name} ...")
    reranker = CrossEncoderReranker(cfg.reranker_model_name)

    chunks_by_strategy: Dict[str, List[Dict[str, Any]]] = {}
    retriever_apis: Dict[str, RPSRetrieverAPI] = {}

    for strat in cfg.chunking_strategies:
        chunks = load_chunks(cfg.chunks_path(strat))
        chunks_by_strategy[strat] = chunks
        dense_ret = ChromaDenseRetriever(
            persist_dir=cfg.chroma_dir,
            embedding_model=embedding_model,
            collection_name=cfg.collection_name(strat),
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
        chroma_dir=Path(args.chroma_dir),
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
        chroma_dir=cfg.chroma_dir if need_dense else None,
        collection_name=cfg.collection_name(args.strategy) if need_dense else None,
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

    p_index = sub.add_parser("index", help="Indeks chunk JSONL ke ChromaDB persisten + index_manifest.json")
    p_index.add_argument("--processed-dir", type=str, default="data/processed")
    p_index.add_argument("--chroma-dir", type=str, default="data/chroma_db")
    p_index.add_argument("--strategies", nargs="+", default=list(DEFAULT_CHUNKING_STRATEGIES))
    p_index.add_argument("--embedding-model", type=str, default=DEFAULT_EMBEDDING_MODEL)
    p_index.add_argument("--batch-size", type=int, default=64)
    p_index.add_argument("--force-reindex", action="store_true", help="Hapus koleksi lama sebelum mengindeks ulang")
    p_index.add_argument("--no-progress", action="store_true")
    p_index.set_defaults(func=cmd_index)

    p_eval = sub.add_parser("eval-ir", help="Jalankan evaluasi eksperimen A1 & A2 serta ekspor laporan")
    p_eval.add_argument("--dataset-dir", type=str, default=None)
    p_eval.add_argument("--processed-dir", type=str, default="data/processed")
    p_eval.add_argument("--chroma-dir", type=str, default="data/chroma_db")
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
    p_search.add_argument("--chroma-dir", type=str, default="data/chroma_db")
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
