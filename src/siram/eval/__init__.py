"""Submodul evaluasi IR: pembangkitan benchmark query, metrik, eksperimen A1/A2, dan pelaporan."""

from siram.eval.annotation import (
    ANNOTATION_GUIDELINE,
    ANNOTATION_RULE_VERSION,
    adjudicate_annotations,
    build_blind_annotation_worksheets,
    check_query_duplicates,
    compute_cohens_kappa,
    compute_weighted_kappa,
    export_full_passages_csv,
    generate_query_draft,
    load_full_passages,
    lock_benchmark_splits,
)
from siram.eval.benchmark import (
    build_ir_benchmark_queries,
    extract_distinctive_phrases,
    load_benchmark_queries,
    save_benchmark_queries,
)
from siram.eval.experiments import (
    DEFAULT_A2_CONFIGS,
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

__all__ = [
    "ANNOTATION_GUIDELINE",
    "ANNOTATION_RULE_VERSION",
    "DEFAULT_A2_CONFIGS",
    "adjudicate_annotations",
    "build_blind_annotation_worksheets",
    "build_ir_benchmark_queries",
    "check_query_duplicates",
    "compute_cohens_kappa",
    "compute_mrr_at_k",
    "compute_ndcg_at_k",
    "compute_passage_recall_at_k",
    "compute_recall_at_k",
    "compute_weighted_kappa",
    "evaluate_retrieval_pipeline",
    "export_evaluation_report",
    "extract_distinctive_phrases",
    "generate_query_draft",
    "load_benchmark_queries",
    "lock_benchmark_splits",
    "plot_ablation_results",
    "run_experiment_a1",
    "run_experiment_a2",
    "save_benchmark_queries",
]
