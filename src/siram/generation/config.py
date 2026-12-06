"""Konfigurasi harness generasi B0-B6 (fokus awal: B0 dan B1).

Nilai default di sini adalah keputusan eksperimen yang harus dipertahankan agar
perbandingan B0 vs B1 (dan nanti B2+) adil: model, sampling, batas konteks, dan
kontrak output identik; hanya prompt yang berbeda.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Dict, Optional

from siram.config import (
    DEFAULT_EMBEDDING_MODEL,
    DEFAULT_GENERATION_MODEL,
    DEFAULT_OLLAMA_HOST,
    DEFAULT_QDRANT_URL,
    DEFAULT_RERANKER_MODEL,
)

# Pemetaan nama konfigurasi CLI -> prompt_id di registry.
CONFIG_PROMPTS: Dict[str, str] = {
    "b0": "b0_zero_shot@v1",
    "b1": "b1_structured@v1",
    "b2": "b2_naive_rag@v2",
    # B3 hanya mengubah retrieval (hybrid + rerank + filter), bukan prompt:
    # memakai prompt B2 agar delta B2->B3 murni berasal dari retrieval.
    "b3": "b2_naive_rag@v2",
    # B4 = RAG self-corrective/adaptive. Prompt generator tetap B2 (kontrak output
    # sama); yang berubah hanya kebijakan retrieval + verifikasi klaim.
    "b4": "b2_naive_rag@v2",
    # B5 = B4 + LoRA/QLoRA adapter pada generator. Prompt, retrieval, dan
    # context budget tidak berubah; hanya bobot generator yang diganti.
    "b5": "b2_naive_rag@v2",
}

# Konfigurasi yang memakai jalur adaptive retrieval + verifier B4. B5 sengaja
# memakai jalur yang sama agar delta B4->B5 murni berasal dari adapter, bukan
# dari perubahan retrieval/prompt.
CONFIG_USES_ADAPTIVE: Dict[str, bool] = {
    "b4": True,
    "b5": True,
}

# Konfigurasi yang belum memakai retrieval; sitasi tidak boleh dikarang.
CONFIG_ALLOWS_CITATIONS: Dict[str, bool] = {
    "b0": False,
    "b1": False,
    "b2": True,
    "b3": True,
    "b4": True,
    "b5": True,
}

# Konfigurasi yang membutuhkan retrieval (Qdrant) saat generasi.
CONFIG_REQUIRES_RETRIEVAL: Dict[str, bool] = {
    "b0": False,
    "b1": False,
    "b2": True,
    "b3": True,
    "b4": True,
    "b5": True,
}

VALID_RUN_CONFIGS = tuple(CONFIG_PROMPTS.keys())


@dataclass(frozen=True)
class RetrievalConfig:
    """Parameter retrieval untuk konfigurasi RAG (B2+).

    ``mode`` mengikuti RPSRetrieverAPI: ``dense``, ``hybrid_rrf``, ``hybrid_rerank``.
    """

    mode: str = "dense"
    strategy: str = "section_aware"
    collection: Optional[str] = None
    qdrant_url: str = DEFAULT_QDRANT_URL
    top_k: int = 5
    candidate_k: int = 30
    max_chars_per_passage: int = 1200
    dedup_by_doc: bool = False
    use_query_filters: bool = True
    rrf_k: int = 60

    def resolved_collection(self, embedding_slug: str, dim: int, prefix: str = "siram") -> str:
        if self.collection:
            return self.collection
        return f"{prefix}_{self.strategy}_{embedding_slug}_{dim}"

    def as_dict(self) -> Dict[str, Any]:
        return {
            "mode": self.mode,
            "strategy": self.strategy,
            "collection": self.collection,
            "qdrant_url": self.qdrant_url,
            "top_k": self.top_k,
            "candidate_k": self.candidate_k,
            "max_chars_per_passage": self.max_chars_per_passage,
            "dedup_by_doc": self.dedup_by_doc,
            "use_query_filters": self.use_query_filters,
            "rrf_k": self.rrf_k,
        }


@dataclass(frozen=True)
class AdaptiveConfig:
    """Kebijakan self-corrective/adaptive RAG (B4).

    ``planner`` menentukan cara query dipecah: ``deterministic`` (default, tanpa
    panggilan model) atau ``llm`` (satu panggilan tambahan; gagal -> fallback ke
    deterministik). ``sufficiency_threshold`` dan ``claim_overlap_threshold``
    adalah ambang heuristik yang WAJIB dikalibrasi di split dev, bukan test.
    """

    planner: str = "deterministic"
    max_subqueries: int = 2
    sufficiency_threshold: float = 0.5
    max_retrieval_retries: int = 2
    widen_factor: int = 2
    relax_filters_on_retry: bool = True
    use_verifier: bool = True
    claim_overlap_threshold: float = 0.5
    max_verify_repairs: int = 1
    force_abstain_on_fail: bool = True

    def as_dict(self) -> Dict[str, Any]:
        return {
            "planner": self.planner,
            "max_subqueries": self.max_subqueries,
            "sufficiency_threshold": self.sufficiency_threshold,
            "max_retrieval_retries": self.max_retrieval_retries,
            "widen_factor": self.widen_factor,
            "relax_filters_on_retry": self.relax_filters_on_retry,
            "use_verifier": self.use_verifier,
            "claim_overlap_threshold": self.claim_overlap_threshold,
            "max_verify_repairs": self.max_verify_repairs,
            "force_abstain_on_fail": self.force_abstain_on_fail,
        }


@dataclass(frozen=True)
class SamplingParams:
    """Parameter sampling yang dipin untuk semua konfigurasi B."""

    temperature: float = 0.2
    top_p: float = 0.95
    top_k: int = 20
    repeat_penalty: float = 1.0
    num_ctx: int = 8192
    num_predict: int = 768
    seed: int = 42

    def to_options(self) -> Dict[str, Any]:
        return {
            "temperature": self.temperature,
            "top_p": self.top_p,
            "top_k": self.top_k,
            "repeat_penalty": self.repeat_penalty,
            "num_ctx": self.num_ctx,
            "num_predict": self.num_predict,
            "seed": self.seed,
        }

    def as_dict(self) -> Dict[str, Any]:
        return {
            "temperature": self.temperature,
            "top_p": self.top_p,
            "top_k": self.top_k,
            "repeat_penalty": self.repeat_penalty,
            "num_ctx": self.num_ctx,
            "num_predict": self.num_predict,
            "seed": self.seed,
        }

    def with_seed(self, seed: int) -> "SamplingParams":
        return replace(self, seed=int(seed))


@dataclass(frozen=True)
class GenerationConfig:
    """Konfigurasi klien + lokasi artefak untuk satu rangkaian run."""

    model: str = DEFAULT_GENERATION_MODEL
    host: str = DEFAULT_OLLAMA_HOST
    request_timeout_s: float = 180.0
    keep_alive: str = "30m"
    think: bool = False
    json_mode: bool = True
    max_repair_attempts: int = 1
    sampling: SamplingParams = field(default_factory=SamplingParams)
    results_dir: Path = Path("results")
    benchmark_dir: Path = Path("data/benchmark")
    processed_dir: Path = Path("data/processed")
    embedding_model_name: str = DEFAULT_EMBEDDING_MODEL
    reranker_model_name: str = DEFAULT_RERANKER_MODEL
    retrieval: RetrievalConfig = field(default_factory=RetrievalConfig)
    adaptive: AdaptiveConfig = field(default_factory=AdaptiveConfig)

    def __post_init__(self) -> None:
        object.__setattr__(self, "results_dir", Path(self.results_dir))
        object.__setattr__(self, "benchmark_dir", Path(self.benchmark_dir))
        object.__setattr__(self, "processed_dir", Path(self.processed_dir))

    def with_seed(self, seed: int) -> "GenerationConfig":
        return replace(self, sampling=self.sampling.with_seed(seed))

    def fingerprint(self) -> Dict[str, Any]:
        """Bagian manifest yang membuktikan konfigurasi antar-konfigurasi B identik."""
        return {
            "model": self.model,
            "host": self.host,
            "think": self.think,
            "json_mode": self.json_mode,
            "keep_alive": self.keep_alive,
            "sampling": self.sampling.as_dict(),
            "max_repair_attempts": self.max_repair_attempts,
            "embedding_model": self.embedding_model_name,
        }

    def run_dir(self, config_name: str, run_index: int) -> Path:
        return self.results_dir / config_name / f"run_{run_index}"


def resolve_config_name(raw: str) -> str:
    """Normalisasi nama konfigurasi (menerima 'B0', 'b0', 'b0_zero_shot@v1')."""
    value = (raw or "").strip().lower()
    if value in CONFIG_PROMPTS:
        return value
    for name, prompt_id in CONFIG_PROMPTS.items():
        if value == prompt_id.lower():
            return name
    raise ValueError(
        f"Konfigurasi '{raw}' tidak dikenal. Pilihan: {', '.join(sorted(CONFIG_PROMPTS))}."
    )


def prompt_id_for(config_name: str) -> str:
    if config_name not in CONFIG_PROMPTS:
        raise ValueError(f"Konfigurasi '{config_name}' tidak memiliki prompt terdaftar.")
    return CONFIG_PROMPTS[config_name]


def allows_citations(config_name: str) -> bool:
    return bool(CONFIG_ALLOWS_CITATIONS.get(config_name, False))


def requires_retrieval(config_name: str) -> bool:
    return bool(CONFIG_REQUIRES_RETRIEVAL.get(config_name, False))


def uses_adaptive(config_name: str) -> bool:
    """Apakah konfigurasi memakai jalur adaptive retrieval + verifier B4."""
    return bool(CONFIG_USES_ADAPTIVE.get(config_name, False))


def split_path(benchmark_dir: Path, split: str) -> Path:
    return Path(benchmark_dir) / f"benchmark_{split}.jsonl"


def ensure_valid_split(split: str) -> str:
    value = (split or "").strip().lower()
    if value not in ("train", "dev", "test", "all"):
        raise ValueError(f"Split '{split}' tidak valid (pilihan: train, dev, test, all).")
    return value
