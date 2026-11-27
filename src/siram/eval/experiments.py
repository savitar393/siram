"""Runner eksperimen ablation A1 (chunking) dan A2 (retrieval), visualisasi, serta ekspor laporan."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd

from siram.config import DEFAULT_CHUNKING_STRATEGIES
from siram.eval.metrics import evaluate_retrieval_pipeline
from siram.io_utils import file_size_mb, write_json
from siram.retrieval.api import RPSRetrieverAPI
from siram.retrieval.chunking import estimate_chunks_store_mb

DEFAULT_A2_CONFIGS: Tuple[Tuple[str, str, bool], ...] = (
    ("A2.1 - BM25 Only (Sparse)", "bm25", False),
    ("A2.2 - Dense Only (ChromaDB)", "dense", False),
    ("A2.3 - Hybrid RRF (BM25 + Dense)", "hybrid_rrf", False),
    ("A2.4 - Hybrid RRF + Reranker", "hybrid_rerank", False),
    ("A2.5 - Hybrid RRF + Reranker + Metadata Filter", "hybrid_rerank", True),
)


def run_experiment_a1(
    retriever_apis: Dict[str, RPSRetrieverAPI],
    chunks_by_strategy: Dict[str, List[Dict[str, Any]]],
    benchmark_queries: List[Dict[str, Any]],
    strategies: Sequence[str] = DEFAULT_CHUNKING_STRATEGIES,
    mode: str = "hybrid_rrf",
    candidate_k: int = 25,
    rrf_k: int = 60,
    processed_dir: Optional[Union[str, Path]] = None,
    embedding_dim: int = 384,
) -> Tuple[pd.DataFrame, str, Dict[str, pd.DataFrame]]:
    """
    Jalankan Eksperimen A1 (fixed vs heading-aware vs hierarchical chunking)
    dengan logging passage recall, ukuran indeks, dan panjang konteks.
    """
    a1_results: List[Dict[str, Any]] = []
    a1_details: Dict[str, pd.DataFrame] = {}

    for strat in strategies:
        if strat not in retriever_apis:
            continue
        metrics, df_detail = evaluate_retrieval_pipeline(
            api=retriever_apis[strat],
            benchmark_queries=benchmark_queries,
            mode=mode,
            use_filters=False,
            candidate_k=candidate_k,
            rrf_k=rrf_k,
        )
        a1_details[strat] = df_detail

        chunks = chunks_by_strategy.get(strat, [])
        chunk_file = Path(processed_dir) / f"chunks_{strat}.jsonl" if processed_dir else None
        chunk_store_mb = (
            file_size_mb(chunk_file)
            if (chunk_file is not None and chunk_file.exists())
            else estimate_chunks_store_mb(chunks)
        )
        est_vector_mb = round((len(chunks) * embedding_dim * 4) / (1024.0 * 1024.0), 4)
        avg_chunk_words = round(
            float(np.mean([c["metadata"]["word_count"] for c in chunks])) if chunks else 0.0,
            1,
        )

        a1_results.append(
            {
                "Experiment": "A1 - Chunking Strategy",
                "Strategy": strat,
                "Total_Chunks": len(chunks),
                "Avg_Chunk_Words": avg_chunk_words,
                "Chunk_Store_MB": chunk_store_mb,
                "Est_Vector_Index_MB": est_vector_mb,
                "Index_Size_MB": round(chunk_store_mb + est_vector_mb, 4),
                **metrics,
            }
        )

    df_exp_a1 = (
        pd.DataFrame(a1_results)
        .sort_values(by=["nDCG@10", "MRR@10", "Recall@10"], ascending=False)
        .reset_index(drop=True)
    )
    best_strategy = str(df_exp_a1.loc[0, "Strategy"]) if not df_exp_a1.empty else ""
    return df_exp_a1, best_strategy, a1_details


def run_experiment_a2(
    api: RPSRetrieverAPI,
    chunk_strategy: str,
    benchmark_queries: List[Dict[str, Any]],
    configs: Sequence[Tuple[str, str, bool]] = DEFAULT_A2_CONFIGS,
    candidate_k: int = 25,
    rrf_k: int = 60,
) -> Tuple[pd.DataFrame, Dict[str, pd.DataFrame]]:
    """Jalankan Eksperimen A2 untuk membandingkan konfigurasi retrieval."""
    a2_results: List[Dict[str, Any]] = []
    a2_details: Dict[str, pd.DataFrame] = {}

    for config_label, mode_name, filter_flag in configs:
        metrics, df_detail = evaluate_retrieval_pipeline(
            api=api,
            benchmark_queries=benchmark_queries,
            mode=mode_name,
            use_filters=filter_flag,
            candidate_k=candidate_k,
            rrf_k=rrf_k,
        )
        a2_details[config_label] = df_detail
        a2_results.append(
            {
                "Experiment": "A2 - Retrieval Configuration",
                "Configuration": config_label,
                "Chunk_Strategy": chunk_strategy,
                "Mode": mode_name,
                "Metadata_Filter": filter_flag,
                **metrics,
            }
        )

    df_exp_a2 = pd.DataFrame(a2_results)
    return df_exp_a2, a2_details


def plot_ablation_results(
    df_exp_a1: pd.DataFrame,
    df_exp_a2: pd.DataFrame,
    best_chunk_strategy: str,
    save_path: Optional[Union[str, Path]] = None,
    show: bool = False,
):
    """Visualisasikan perbandingan metrik Recall@5, Recall@10, Passage_Recall@10, nDCG@10, dan MRR@10."""
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(16, 5.5))
    candidate_cols = ["Recall@5", "Recall@10", "Passage_Recall@10", "nDCG@10", "MRR@10"]
    metric_cols = [c for c in candidate_cols if c in df_exp_a1.columns and c in df_exp_a2.columns]
    width = 0.8 / max(1, len(metric_cols))

    x_a1 = np.arange(len(df_exp_a1))
    offset_center = (len(metric_cols) - 1) / 2.0
    for idx, m_col in enumerate(metric_cols):
        axes[0].bar(x_a1 + (idx - offset_center) * width, df_exp_a1[m_col], width=width, label=m_col)
    axes[0].set_xticks(x_a1)
    axes[0].set_xticklabels(df_exp_a1["Strategy"], rotation=15)
    axes[0].set_ylim(0, 1.08)
    axes[0].set_title("Eksperimen A1: Perbandingan Strategi Chunking")
    axes[0].set_ylabel("Skor Metrik")
    axes[0].grid(axis="y", linestyle="--", alpha=0.5)
    axes[0].legend(loc="lower right")

    x_a2 = np.arange(len(df_exp_a2))
    short_labels_a2 = [
        c.split(" - ")[0] + "\n" + c.split(" - ")[1][:18]
        if " - " in c
        else c[:20]
        for c in df_exp_a2["Configuration"]
    ]
    for idx, m_col in enumerate(metric_cols):
        axes[1].bar(x_a2 + (idx - offset_center) * width, df_exp_a2[m_col], width=width, label=m_col)
    axes[1].set_xticks(x_a2)
    axes[1].set_xticklabels(short_labels_a2, rotation=20, ha="right")
    axes[1].set_ylim(0, 1.08)
    axes[1].set_title(f"Eksperimen A2: Konfigurasi Retrieval ({best_chunk_strategy})")
    axes[1].set_ylabel("Skor Metrik")
    axes[1].grid(axis="y", linestyle="--", alpha=0.5)
    axes[1].legend(loc="lower right")

    plt.tight_layout()
    if save_path is not None:
        out = Path(save_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out, dpi=150, bbox_inches="tight")
    if show:
        plt.show()
    else:
        plt.close(fig)
    return fig


def export_evaluation_report(
    processed_dir: Union[str, Path],
    dataset_root: Union[str, Path],
    use_sample: bool,
    num_documents_ingested: int,
    num_benchmark_queries: int,
    dedup_stats: Dict[str, Any],
    chunk_stats_rows: List[Dict[str, Any]],
    df_exp_a1: pd.DataFrame,
    best_chunk_strategy: str,
    df_exp_a2: pd.DataFrame,
    corpus_sha256: str = "",
) -> Dict[str, Any]:
    """Ekspor laporan evaluasi lengkap ke JSON dan tabel CSV A1/A2."""
    out_dir = Path(processed_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    eval_report = {
        "generated_at": datetime.now().isoformat(),
        "dataset_root": str(dataset_root),
        "corpus_sha256": corpus_sha256,
        "sampling_config": {
            "use_sample": use_sample,
            "num_documents_ingested": num_documents_ingested,
            "num_benchmark_queries": num_benchmark_queries,
        },
        "deduplication_stats": dedup_stats,
        "chunking_statistics": chunk_stats_rows,
        "experiment_A1_chunking": df_exp_a1.to_dict(orient="records"),
        "best_chunking_strategy": best_chunk_strategy,
        "experiment_A2_retrieval": df_exp_a2.to_dict(orient="records"),
    }

    write_json(eval_report, out_dir / "evaluation_report.json")
    df_exp_a1.to_csv(out_dir / "exp_a1_chunking_metrics.csv", index=False)
    df_exp_a2.to_csv(out_dir / "exp_a2_retrieval_metrics.csv", index=False)
    return eval_report
