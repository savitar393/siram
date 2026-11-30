"""Smoke & unit tests untuk paket siram (Fase 0a + 0b: source register, hierarchical chunking, metrik A1)."""

from __future__ import annotations

import hashlib
import tempfile
import unittest
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

from siram.cli import main as cli_main
from siram.config import PipelineConfig, resolve_dataset_dir
from siram.eval.benchmark import build_ir_benchmark_queries
from siram.eval.experiments import (
    export_evaluation_report,
    plot_ablation_results,
    run_experiment_a1,
    run_experiment_a2,
)
from siram.eval.metrics import (
    compute_mrr_at_k,
    compute_ndcg_at_k,
    compute_passage_recall_at_k,
    compute_recall_at_k,
    evaluate_retrieval_pipeline,
)
from siram.ingestion.corpus import build_structured_corpus, load_corpus
from siram.ingestion.extractor import (
    PDF_BACKEND,
    derive_effective_date,
    extract_rps_metadata_and_sections,
    normalize_rps_text,
    parse_filename_fallback,
)
from siram.ingestion.scanner import (
    normalize_fakultas_folder,
    parse_prodi_folder,
    scan_dataset_directory,
    select_stratified_sample,
)
from siram.io_utils import compute_file_sha256, read_json
from siram.retrieval.api import RPSRetrieverAPI
from siram.retrieval.chunking import (
    CHUNKING_STRATEGIES,
    generate_chunks_for_corpus,
    load_chunks,
    summarize_chunk_stats,
)
from siram.retrieval.dense import QdrantDenseRetriever, build_chroma_where_clause, build_qdrant_filter
from siram.retrieval.sparse import (
    BM25SparseRetriever,
    match_metadata_filter,
    reciprocal_rank_fusion,
    tokenize_rps_query_and_doc,
)


SAMPLE_RPS_TEXT_1 = """
RENCANA PEMBELAJARAN SEMESTER (RPS)
Kode Mata Kuliah : INF101
Nama Mata Kuliah : Pengantar Pembelajaran Mesin
Jenis Mata Kuliah : Wajib
Semester : 5
Bobot Mata Kuliah (SKS) : 3
Dosen Pengembang RPS : Dr. Budi Santoso
Ketua Program Studi : Dr. Siti Rahmawati
Tanggal Dibuat : 2025-07-10
Perbaikan Ke- : 1
Tanggal Edit : 2025-08-01

Capaian Pembelajaran Lulusan (CPL)
CPL-1 Mampu merancang model pembelajaran mesin terawasi dan tak terawasi untuk analisis data akademik.
CPMK-1 Mahasiswa mampu mengevaluasi model klasifikasi dan regresi menggunakan metrik F1 dan RMSE.

Deskripsi Mata Kuliah
Mata kuliah ini membahas algoritma regresi linear, pohon keputusan, support vector machine, jaringan saraf tiruan, serta teknik validasi silang untuk menyelesaikan persoalan klasifikasi dan prediksi data nyata.

Daftar Referensi
Bishop, C. M. (2006). Pattern Recognition and Machine Learning. Springer.
Hastie, T., Tibshirani, R., & Friedman, J. (2009). Elements of Statistical Learning.

Tahap Kemampuan akhir/ Sub-CPMK
Minggu 1-4 Mahasiswa memahami prapemrosesan fitur, normalisasi dataset, dan evaluasi baseline model regresi.
Minggu 5-8 Mahasiswa menerapkan klasifikasi berbasis margin maksimum dan ensemble random forest.
Minggu 9-12 Mahasiswa membandingkan metode klasterisasi k-means, DBSCAN, dan reduksi dimensi PCA pada data akademik.
Minggu 13-16 Mahasiswa mengimplementasikan proyek akhir pembelajaran mesin dengan audit bias dan validasi silang berlapis.
"""

SAMPLE_RPS_TEXT_2 = """
RENCANA PEMBELAJARAN SEMESTER (RPS)
Kode Mata Kuliah : MAT202
Nama Mata Kuliah : Aljabar Linear Lanjut
Jenis Mata Kuliah : Wajib
Semester : 3
Bobot Mata Kuliah (SKS) : 3
Dosen Pengembang RPS : Prof. Ahmad Wijaya
Ketua Program Studi : Dr. Rina Kusuma
Tanggal Dibuat : 2025-01-15
Perbaikan Ke- : 2
Tanggal Edit : 2025-01-20

Capaian Pembelajaran Lulusan (CPL)
CPL-2 Mampu membuktikan teorema ruang vektor berdimensi hingga, transformasi linear, dan dekomposisi matriks.

Deskripsi Mata Kuliah
Mata kuliah ini mempelajari ruang hasil kali dalam, nilai eigen, vektor eigen, diagonalisasi ortogonal, dekomposisi nilai singular, serta penerapannya pada reduksi dimensi.

Daftar Referensi
Axler, S. (2015). Linear Algebra Done Right. Springer.
Strang, G. (2016). Introduction to Linear Algebra.

Tahap Kemampuan akhir/ Sub-CPMK
Minggu 1-4 Mahasiswa menganalisis basis ortonormal melalui proses Gram-Schmidt dan proyeksi ortogonal.
Minggu 5-8 Mahasiswa menghitung nilai eigen dan menerapkan dekomposisi nilai singular pada kompresi citra.
"""


class _FakeOverlapRetriever:
    """Retriever ringan berbasis irisan token untuk unit test cepat."""

    def __init__(self, chunks: List[Dict[str, Any]], score_field: str, rank_field: str) -> None:
        self.chunks = chunks
        self.score_field = score_field
        self.rank_field = rank_field

    def retrieve(
        self,
        query: str,
        top_k: int = 10,
        filters: Optional[Dict[str, Any]] = None,
    ) -> List[Dict[str, Any]]:
        q_tokens = set(tokenize_rps_query_and_doc(query))
        scored = []
        for ch in self.chunks:
            if not match_metadata_filter(ch["metadata"], filters):
                continue
            c_tokens = set(tokenize_rps_query_and_doc(ch["text"]))
            overlap = len(q_tokens.intersection(c_tokens))
            scored.append((overlap, ch))
        scored.sort(key=lambda pair: pair[0], reverse=True)
        out = []
        for rank_idx, (sc, ch) in enumerate(scored[:top_k], start=1):
            out.append(
                {
                    "chunk_id": ch["chunk_id"],
                    "doc_id": ch["doc_id"],
                    "text": ch["text"],
                    "metadata": ch["metadata"],
                    self.score_field: float(sc),
                    self.rank_field: rank_idx,
                    "score": float(sc),
                }
            )
        return out


class _FakeReranker:
    def rerank(
        self,
        query: str,
        candidates: List[Dict[str, Any]],
        top_k: int = 10,
    ) -> List[Dict[str, Any]]:
        reranked = []
        for idx, cand in enumerate(candidates[:top_k], start=1):
            item = dict(cand)
            item["rerank_score"] = float(cand.get("rrf_score", 0.0))
            item["final_score"] = item["rerank_score"]
            item["score"] = item["final_score"]
            item["rerank_rank"] = idx
            reranked.append(item)
        return reranked


class _DeterministicHashEmbedder:
    """Embedder deterministik berbasis hashing token (tanpa unduh model HF) untuk uji integrasi ChromaDB."""

    def __init__(self, dim: int = 32) -> None:
        self.dim = dim

    def encode(
        self,
        texts: List[str],
        batch_size: int = 64,
        show_progress_bar: bool = False,
        convert_to_numpy: bool = True,
        normalize_embeddings: bool = True,
    ) -> np.ndarray:
        mat = np.zeros((len(texts), self.dim), dtype=np.float32)
        for row_i, text in enumerate(texts):
            for tok in tokenize_rps_query_and_doc(text):
                bucket = int(hashlib.md5(tok.encode("utf-8")).hexdigest()[:8], 16) % self.dim
                mat[row_i, bucket] += 1.0
            norm = float(np.linalg.norm(mat[row_i]))
            if normalize_embeddings and norm > 0:
                mat[row_i] /= norm
            elif norm == 0:
                mat[row_i, 0] = 1.0
        return mat


class TestSiramRefactor(unittest.TestCase):
    def test_faculty_and_prodi_parsing(self) -> None:
        self.assertEqual(normalize_fakultas_folder("FP"), ("FAPERTA", "FAKULTAS PERTANIAN"))
        self.assertEqual(
            normalize_fakultas_folder("FAKULTAS_KEDOKTERAN"),
            ("FK", "FAKULTAS KEDOKTERAN"),
        )
        self.assertEqual(parse_prodi_folder("s1-agribisnis", "FAPERTA"), ("S1", "Agribisnis"))
        self.assertEqual(
            parse_prodi_folder("d3-teknik-informatika", "SV"),
            ("D3", "Teknik Informatika"),
        )
        self.assertEqual(parse_prodi_folder("Akuntansi_S2", "FEB"), ("S2", "Akuntansi"))
        self.assertEqual(parse_prodi_folder("Desain_Interior_S1", "FSRD"), ("S1", "Desain Interior"))
        self.assertEqual(parse_prodi_folder("Informatika (PSDKU)", "FATISDA"), ("S1", "Informatika (PSDKU)"))

    def test_metadata_extraction_and_dates(self) -> None:
        fn = parse_filename_fallback("09313120325_Aljabar_Linear_I_2026.pdf")
        self.assertEqual(fn["kode_mk"], "09313120325")
        self.assertEqual(fn["nama_mk"], "Aljabar Linear I")
        self.assertEqual(fn["tahun"], "2026")

        self.assertEqual(derive_effective_date("2025", "rps_2025A.pdf", "", ""), "2025-08-01")
        self.assertEqual(derive_effective_date("2025", "rps_2025B.pdf", "", ""), "2026-02-01")
        self.assertEqual(derive_effective_date("2025", "", "2025-02-15", ""), "2025-02-01")

        norm = normalize_rps_text(SAMPLE_RPS_TEXT_1)
        parsed = extract_rps_metadata_and_sections(
            norm,
            {"file_name": "INF101_ML_2025.txt", "file_mtime": "2025-08-01"},
        )
        self.assertEqual(parsed["kode_mk"], "INF101")
        self.assertEqual(parsed["nama_mk"], "Pengantar Pembelajaran Mesin")
        self.assertEqual(parsed["semester"], 5)
        self.assertEqual(parsed["sks"], 3)
        self.assertEqual(parsed["version"], "2025-v1")
        self.assertIn("cpl_cpmk", parsed["sections"])
        self.assertIn("deskripsi_bahan_kajian", parsed["sections"])
        self.assertIn("rencana_pembelajaran", parsed["sections"])

    def test_filters_and_rrf(self) -> None:
        where_single = build_chroma_where_clause({"kode_fakultas": "FATISDA"})
        self.assertEqual(where_single, {"kode_fakultas": {"$eq": "FATISDA"}})

        where_multi = build_chroma_where_clause({"kode_fakultas": "FATISDA", "semester": [3, 5]})
        self.assertIn("$and", where_multi)

        meta = {"kode_fakultas": "FATISDA", "semester": 5}
        self.assertTrue(match_metadata_filter(meta, {"kode_fakultas": "FATISDA", "semester": {"$gte": 3}}))
        self.assertFalse(match_metadata_filter(meta, {"kode_fakultas": "FMIPA"}))

        dense = [{"chunk_id": "c1", "doc_id": "d1", "text": "a", "metadata": {}, "dense_score": 0.9}]
        bm25 = [
            {"chunk_id": "c2", "doc_id": "d2", "text": "b", "metadata": {}, "bm25_score": 4.0},
            {"chunk_id": "c1", "doc_id": "d1", "text": "a", "metadata": {}, "bm25_score": 3.0},
        ]
        fused = reciprocal_rank_fusion(dense, bm25, rrf_k=60, top_k=5)
        self.assertEqual(fused[0]["chunk_id"], "c1")
        self.assertEqual(fused[0]["rrf_rank"], 1)

    def test_ir_metrics_and_passage_recall(self) -> None:
        self.assertAlmostEqual(compute_recall_at_k(["d2", "d1", "d3"], ["d1"], k=5), 1.0)
        self.assertAlmostEqual(compute_mrr_at_k(["d2", "d1", "d3"], ["d1"], k=10), 0.5)
        self.assertGreater(compute_ndcg_at_k(["d2", "d1", "d3"], ["d1"], k=10), 0.6)

        hits = [
            {
                "chunk_id": "d1__hier__000",
                "doc_id": "d1",
                "text": "ringkas",
                "context_text": "Mata kuliah ini membahas regresi linear dan validasi silang",
                "metadata": {"section": "deskripsi_bahan_kajian", "parent_id": "d1__parent__000"},
            }
        ]
        self.assertEqual(
            compute_passage_recall_at_k(hits, ["d1"], evidence_spans=["regresi linear"]),
            1.0,
        )
        self.assertEqual(
            compute_passage_recall_at_k(hits, ["d1"], relevant_passage_ids=["d1__parent__000"]),
            1.0,
        )
        self.assertEqual(
            compute_passage_recall_at_k(hits, ["d1"], target_section="deskripsi_bahan_kajian"),
            1.0,
        )
        self.assertEqual(
            compute_passage_recall_at_k(hits, ["d1"], target_section="rencana_pembelajaran"),
            0.0,
        )

    def test_end_to_end_synthetic_pipeline_source_register_and_hierarchical(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ds_dir = root / "dataset"
            processed_dir = root / "processed"

            (ds_dir / "FATISDA" / "Informatika").mkdir(parents=True)
            (ds_dir / "FATISDA" / "Sains Data").mkdir(parents=True)
            (ds_dir / "FMIPA" / "S1_Matematika").mkdir(parents=True)

            (ds_dir / "FATISDA" / "Informatika" / "INF101_ML_2025.txt").write_text(
                SAMPLE_RPS_TEXT_1, encoding="utf-8"
            )
            older_ml = SAMPLE_RPS_TEXT_1.replace("Perbaikan Ke- : 1", "Perbaikan Ke- : 0").replace(
                "Tanggal Edit : 2025-08-01", "Tanggal Edit : 2024-08-01"
            )
            (ds_dir / "FATISDA" / "Informatika" / "INF101_ML_2024.txt").write_text(
                older_ml, encoding="utf-8"
            )
            # Exact duplicate (prodi berbeda, core_text identik) -> lapis 2
            (ds_dir / "FATISDA" / "Sains Data" / "INF101_ML_2025.txt").write_text(
                SAMPLE_RPS_TEXT_1, encoding="utf-8"
            )
            # Near duplicate (dalam prodi sama, beda 1 kata) -> lapis 3
            near_dup = (
                SAMPLE_RPS_TEXT_2.replace("Kode Mata Kuliah : MAT202", "Kode Mata Kuliah : MAT202B")
                .replace("kompresi citra", "kompresi citra digital")
            )
            (ds_dir / "FMIPA" / "S1_Matematika" / "MAT202_Aljabar_2025.txt").write_text(
                SAMPLE_RPS_TEXT_2, encoding="utf-8"
            )
            (ds_dir / "FMIPA" / "S1_Matematika" / "MAT202B_Aljabar_2025.txt").write_text(
                near_dup, encoding="utf-8"
            )

            self.assertEqual(
                cli_main(["ingest", "--dataset-dir", str(ds_dir), "--processed-dir", str(processed_dir), "--no-progress"]),
                0,
            )
            self.assertEqual(
                cli_main(["chunk", "--processed-dir", str(processed_dir)]),
                0,
            )

            # Verifikasi source_register.json & SHA-256 korpus
            corpus_path = processed_dir / "corpus_structured.jsonl"
            register_path = processed_dir / "source_register.json"
            self.assertTrue(register_path.exists())
            register = read_json(register_path)
            self.assertEqual(register["corpus_sha256"], compute_file_sha256(corpus_path))
            self.assertEqual(register["summary"]["total_documents"], 2)
            self.assertEqual(len(register["documents"]), 2)
            self.assertEqual(
                [d["doc_id"] for d in register["documents"]],
                sorted(d["doc_id"] for d in register["documents"]),
            )

            stats = read_json(processed_dir / "ingestion_stats.json")["deduplication_stats"]
            self.assertEqual(stats["version_duplicates_removed"], 1)
            self.assertEqual(stats["exact_duplicates_removed"], 1)
            self.assertEqual(stats["near_duplicates_removed"], 1)
            self.assertEqual(stats["final_corpus_count"], 2)

            corpus = load_corpus(corpus_path)
            self.assertEqual(len(corpus), 2)
            versions = {d["kode_mk"]: d["version"] for d in corpus}
            self.assertEqual(versions["INF101"], "2025-v1")

            self.assertIn("hierarchical", CHUNKING_STRATEGIES)
            chunks_by_strategy = {
                strat: load_chunks(processed_dir / f"chunks_{strat}.jsonl")
                for strat in CHUNKING_STRATEGIES
            }
            hier_chunks = chunks_by_strategy["hierarchical"]
            self.assertTrue(len(hier_chunks) > 0)
            self.assertTrue(all(c.get("parent_id") and c.get("parent_text") for c in hier_chunks))
            self.assertTrue(all(c["metadata"]["parent_word_count"] >= c["metadata"]["word_count"] for c in hier_chunks))

            stats_rows, df_stats = summarize_chunk_stats(chunks_by_strategy, len(corpus))
            self.assertEqual(len(df_stats), 4)
            self.assertIn("chunk_store_mb", df_stats.columns)
            self.assertIn("avg_parent_words", df_stats.columns)

            queries = build_ir_benchmark_queries(corpus, max_queries=10)
            self.assertGreaterEqual(len(queries), 2)

            apis = {
                strat: RPSRetrieverAPI(
                    dense_retriever=_FakeOverlapRetriever(chs, "dense_score", "dense_rank"),
                    bm25_retriever=_FakeOverlapRetriever(chs, "bm25_score", "bm25_rank"),
                    reranker=_FakeReranker(),
                )
                for strat, chs in chunks_by_strategy.items()
            }

            # Cek parent context expansion pada strategi hierarchical
            hier_hits_exp = apis["hierarchical"].search(
                "regresi linear dan validasi silang", top_k=2, mode="hybrid_rerank", expand_parent=True
            )
            self.assertTrue(hier_hits_exp[0]["context_expanded"])
            self.assertGreaterEqual(
                len(hier_hits_exp[0]["context_text"].split()),
                len(hier_hits_exp[0]["text"].split()),
            )
            hier_hits_raw = apis["hierarchical"].search(
                "regresi linear dan validasi silang", top_k=2, mode="hybrid_rerank", expand_parent=False
            )
            self.assertFalse(hier_hits_raw[0]["context_expanded"])
            self.assertEqual(hier_hits_raw[0]["context_text"], hier_hits_raw[0]["text"])

            summary, df_q = evaluate_retrieval_pipeline(apis["hierarchical"], queries, mode="hybrid_rerank")
            self.assertEqual(len(df_q), len(queries))
            self.assertIn("Passage_Recall@10", summary)
            self.assertIn("Avg_Context_Words", summary)
            self.assertGreater(summary["Recall@10"], 0.0)

            df_a1, best_strat, _ = run_experiment_a1(
                apis,
                chunks_by_strategy,
                queries,
                processed_dir=processed_dir,
            )
            self.assertEqual(len(df_a1), 4)
            self.assertIn("Index_Size_MB", df_a1.columns)
            self.assertIn("Passage_Recall@10", df_a1.columns)
            self.assertIn("Avg_Context_Words", df_a1.columns)
            self.assertIn(best_strat, CHUNKING_STRATEGIES)

            df_a2, _ = run_experiment_a2(apis[best_strat], best_strat, queries)
            self.assertEqual(len(df_a2), 5)

            report = export_evaluation_report(
                processed_dir=processed_dir,
                dataset_root=ds_dir,
                use_sample=False,
                num_documents_ingested=len(corpus),
                num_benchmark_queries=len(queries),
                dedup_stats=stats,
                chunk_stats_rows=stats_rows,
                df_exp_a1=df_a1,
                best_chunk_strategy=best_strat,
                df_exp_a2=df_a2,
                corpus_sha256=register["corpus_sha256"],
            )
            self.assertEqual(report["best_chunking_strategy"], best_strat)
            self.assertEqual(report["corpus_sha256"], register["corpus_sha256"])
            self.assertTrue((processed_dir / "evaluation_report.json").exists())
            self.assertTrue((processed_dir / "exp_a1_chunking_metrics.csv").exists())
            self.assertTrue((processed_dir / "exp_a2_retrieval_metrics.csv").exists())

    def test_plot_ablation_results(self) -> None:
        try:
            import matplotlib.pyplot  # noqa: F401
        except Exception as exc:
            self.skipTest(f"matplotlib tidak tersedia/lengkap di environment: {exc}")

        import pandas as pd

        df_a1 = pd.DataFrame(
            [
                {
                    "Strategy": "section_aware",
                    "Recall@5": 0.6,
                    "Recall@10": 0.7,
                    "Passage_Recall@10": 0.65,
                    "nDCG@10": 0.5,
                    "MRR@10": 0.4,
                },
                {
                    "Strategy": "hierarchical",
                    "Recall@5": 0.65,
                    "Recall@10": 0.75,
                    "Passage_Recall@10": 0.72,
                    "nDCG@10": 0.58,
                    "MRR@10": 0.48,
                },
            ]
        )
        df_a2 = pd.DataFrame(
            [
                {
                    "Configuration": "A2.1 - BM25 Only",
                    "Recall@5": 0.6,
                    "Recall@10": 0.7,
                    "Passage_Recall@10": 0.65,
                    "nDCG@10": 0.5,
                    "MRR@10": 0.4,
                },
            ]
        )
        with tempfile.TemporaryDirectory() as tmp:
            plot_path = Path(tmp) / "ablation.png"
            plot_ablation_results(df_a1, df_a2, "hierarchical", save_path=plot_path, show=False)
            self.assertTrue(plot_path.exists())
            self.assertGreater(plot_path.stat().st_size, 1000)

    def test_real_pdf_bm25_and_qdrant_smoke(self) -> None:
        workspace_ds = Path("dataset")
        if not workspace_ds.exists():
            self.skipTest("Folder dataset lokal tidak tersedia.")
        if PDF_BACKEND is None:
            self.skipTest("PDF backend (pymupdf/pypdf) belum terinstal.")

        resolved = resolve_dataset_dir(workspace_ds)
        df_all = scan_dataset_directory(resolved, verbose=False)
        sample_df = select_stratified_sample(df_all, use_sample=True, sample_size=5, seed=42)
        corpus, stats = build_structured_corpus(sample_df, show_progress=False)
        self.assertGreaterEqual(len(corpus), 1)
        self.assertEqual(stats["final_corpus_count"], len(corpus))

        hier_chunks = generate_chunks_for_corpus(corpus, strategy="hierarchical")
        self.assertGreater(len(hier_chunks), 0)

        try:
            import qdrant_client  # noqa: F401
            import rank_bm25  # noqa: F401
        except ImportError as exc:
            self.skipTest(f"Dependensi retrieval belum lengkap: {exc}")

        from siram.retrieval.qdrant_store import QdrantConfig, QdrantVectorStore

        collection = f"siram_smoke_{uuid.uuid4().hex[:8]}"
        store = QdrantVectorStore(QdrantConfig())
        try:
            store.ping()
        except Exception as exc:  # pragma: no cover - bergantung server
            self.skipTest(f"Qdrant tidak berjalan: {exc}")

        embedder = _DeterministicHashEmbedder(dim=32)
        dense_ret = QdrantDenseRetriever(
            collection_name=collection,
            embedding_model=embedder,
            dim=32,
        )
        try:
            dense_ret.index_chunks(hier_chunks, batch_size=32, force_reindex=True, show_progress=False)
            self.assertEqual(dense_ret.count(), len(hier_chunks))

            bm25_ret = BM25SparseRetriever(hier_chunks)
            api = RPSRetrieverAPI(dense_retriever=dense_ret, bm25_retriever=bm25_ret)

            sample_doc = corpus[0]
            hits = api.search(
                query=f"Mata kuliah {sample_doc['nama_mk']} capaian pembelajaran",
                top_k=3,
                mode="hybrid_rrf",
                filters={"kode_fakultas": sample_doc["kode_fakultas"]},
                dedup_by_doc=True,
                expand_parent=True,
            )
            self.assertGreater(len(hits), 0)
            self.assertEqual(hits[0]["metadata"]["kode_fakultas"], sample_doc["kode_fakultas"])
            self.assertTrue(hits[0]["context_expanded"])
        finally:
            dense_ret.close()
            store.delete_collection(collection)
            store.close()

    def test_real_workspace_dataset_resolution_and_stratified_sample(self) -> None:
        workspace_ds = Path("dataset")
        if not workspace_ds.exists():
            self.skipTest("Folder dataset lokal tidak tersedia.")
        resolved = resolve_dataset_dir(workspace_ds)
        self.assertTrue((resolved / "FAPERTA").is_dir())

        df_all = scan_dataset_directory(resolved, verbose=False)
        self.assertGreater(len(df_all), 1000)
        self.assertNotIn("DATASET", set(df_all["kode_fakultas"].unique()))

        sample = select_stratified_sample(df_all, use_sample=True, sample_size=30, seed=42)
        self.assertEqual(len(sample), 30)
        self.assertEqual(sample["resolved_pdf_path"].nunique(), 30)

        cfg = PipelineConfig(dataset_dir=workspace_ds)
        self.assertEqual(cfg.dataset_dir, resolved)


if __name__ == "__main__":
    unittest.main()
