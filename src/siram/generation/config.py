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

# Batas karakter passage yang dimasukkan ke prompt (P4). Diukur pada chunk v1.1: median fixed_large
# 2.049 karakter, p99 2.603; p99 section_aware 1.933; p99 fixed_small 1.445; p99 hierarchical 1.211.
# 1.200 (nilai lama) memotong 96% chunk fixed_large dan 74% section_aware; 2.000 masih 59%
# fixed_large. 2.600 menutup 99% chunk semua strategi. Teks parent (hierarchical, diekspansi)
# bermedian 2.462 dan p99 3.826 karakter sehingga memakai batas sendiri.
DEFAULT_MAX_CHARS_PER_PASSAGE = 2600
DEFAULT_MAX_CHARS_PER_PARENT = 4000

# Konteks model yang dipakai pengaman dan dikirim ke Ollama/server PEFT. Diukur dengan tokenizer Qwen3
# (scripts/measure_prompt_tokens.py, train+dev): prompt B2 median 6,4-8,0 rb token dan maks 10,2 rb
# (hierarchical); dengan jatah keluaran 768 dan satu repair, kebutuhan terburuk ±12 rb. Nilai lama 8.192
# tidak cukup: median B2 fixed_large + keluaran sudah melampauinya.
DEFAULT_NUM_CTX = 12288

# Pemetaan nama konfigurasi CLI -> prompt_id di registry.
CONFIG_PROMPTS: Dict[str, str] = {
    # P6: kerangka tunggal (peran + kontrak v2 + [abstain] + aturan sumber + few-shot tetap).
    "b0": "b0_zero_shot@v2",
    "b1": "b1_structured@v2",
    "b2": "b2_rag@v3",
    # B3a/B3 hanya mengubah retrieval (hybrid + rerank + filter), bukan prompt:
    # memakai prompt B2 agar delta B2->B3a dan B3a->B3 murni berasal dari retrieval/chunking.
    "b3a": "b2_rag@v3",
    "b3": "b2_rag@v3",
    # B4 = RAG self-corrective/adaptive. Prompt generator tetap B2 (kontrak output
    # sama); yang berubah hanya kebijakan retrieval + verifikasi klaim.
    "b4": "b2_rag@v3",
    # B5 = B4 + LoRA/QLoRA adapter pada generator. Prompt, retrieval, dan
    # context budget tidak berubah; hanya bobot generator yang diganti.
    "b5": "b2_rag@v3",
    "b6": "b2_rag@v3",
}

# Konfigurasi yang memakai jalur adaptive retrieval + verifier B4. B5 sengaja
# memakai jalur yang sama agar delta B4->B5 murni berasal dari adapter, bukan
# dari perubahan retrieval/prompt.
CONFIG_USES_ADAPTIVE: Dict[str, bool] = {
    "b6": True,
    "b4": True,
    "b5": True,
}

# Konfigurasi yang belum memakai retrieval; sitasi tidak boleh dikarang.
CONFIG_ALLOWS_CITATIONS: Dict[str, bool] = {
    "b6": True,
    "b0": False,
    "b1": False,
    "b2": True,
    "b3a": True,
    "b3": True,
    "b4": True,
    "b5": True,
}

# Konfigurasi yang membutuhkan retrieval (Qdrant) saat generasi.
CONFIG_REQUIRES_RETRIEVAL: Dict[str, bool] = {
    "b6": True,
    "b0": False,
    "b1": False,
    "b2": True,
    "b3a": True,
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
    max_chars_per_passage: int = DEFAULT_MAX_CHARS_PER_PASSAGE
    max_chars_per_parent: int = DEFAULT_MAX_CHARS_PER_PARENT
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
            "max_chars_per_parent": self.max_chars_per_parent,
            "dedup_by_doc": self.dedup_by_doc,
            "use_query_filters": self.use_query_filters,
            "rrf_k": self.rrf_k,
        }


@dataclass(frozen=True)
class RetrievalPreset:
    """Preset retrieval resmi satu konfigurasi (P7).

    ``strategy=None`` berarti nilainya adalah keputusan eksperimen (pemenang A1 di dev) dan
    WAJIB diberikan eksplisit; tidak ada default diam-diam.
    """

    mode: str
    strategy: Optional[str]
    use_query_filters: bool


# B2: naive RAG = dense + fixed chunk + tanpa filter + tanpa rerank (spec §4).
# B3a: kontrol retrieval murni pada chunk B2. B3: chunking pemenang A1. B4/B5 mewarisi B3.
_B3_RETRIEVAL = RetrievalPreset(mode="hybrid_rerank", strategy=None, use_query_filters=True)
CONFIG_PRESETS: Dict[str, RetrievalPreset] = {
    "b2": RetrievalPreset(mode="dense", strategy="fixed_large", use_query_filters=False),
    "b3a": RetrievalPreset(mode="hybrid_rerank", strategy="fixed_large", use_query_filters=True),
    "b3": _B3_RETRIEVAL,
    "b4": _B3_RETRIEVAL,
    "b5": _B3_RETRIEVAL,
    "b6": _B3_RETRIEVAL,
}


def resolve_retrieval_preset(
    config_name: str,
    *,
    mode: Optional[str] = None,
    strategy: Optional[str] = None,
    use_query_filters: Optional[bool] = None,
    allow_override: bool = False,
) -> Optional[Dict[str, Any]]:
    """Gabungkan preset resmi dengan argumen eksplisit.

    Mengembalikan ``None`` untuk konfigurasi tanpa retrieval (b0, b1). Menyimpang dari preset
    hanya diizinkan dengan ``allow_override`` (untuk ablasi/tuning di dev) dan selalu dicatat
    pada ``overrides`` agar tampil di manifest.
    """
    preset = CONFIG_PRESETS.get(config_name)
    if preset is None:
        return None

    resolved: Dict[str, Any] = {}
    overrides = []
    if mode is not None and mode != preset.mode:
        overrides.append(f"mode: {preset.mode} -> {mode}")
    resolved["mode"] = mode if mode is not None else preset.mode

    if preset.strategy is None:
        if strategy is None:
            raise ValueError(
                f"Konfigurasi {config_name.upper()} membutuhkan --strategy eksplisit "
                "(chunking pemenang A1 di dev); tidak ada default."
            )
        resolved["strategy"] = strategy
    else:
        if strategy is not None and strategy != preset.strategy:
            overrides.append(f"strategy: {preset.strategy} -> {strategy}")
        resolved["strategy"] = strategy if strategy is not None else preset.strategy

    if use_query_filters is not None and use_query_filters != preset.use_query_filters:
        overrides.append(f"use_query_filters: {preset.use_query_filters} -> {use_query_filters}")
    resolved["use_query_filters"] = (
        use_query_filters if use_query_filters is not None else preset.use_query_filters
    )

    if overrides and not allow_override:
        raise ValueError(
            f"Preset resmi {config_name.upper()} dilanggar ({'; '.join(overrides)}). "
            "Tambahkan --allow-preset-override hanya untuk ablasi/tuning di dev; "
            "run resmi harus memakai preset."
        )
    resolved["preset"] = config_name
    resolved["overrides"] = overrides
    return resolved


@dataclass(frozen=True)
class AdaptiveConfig:
    """Kebijakan self-corrective/adaptive RAG (B4).

    ``planner`` menentukan cara query dipecah: ``deterministic`` (default, tanpa
    panggilan model) atau ``llm`` (satu panggilan tambahan; gagal -> fallback ke
    deterministik). ``sufficiency_threshold`` dan ``claim_overlap_threshold``
    adalah ambang heuristik yang WAJIB dikalibrasi di split dev, bukan test.
    """

    # 5.2b (phase5b_calibration.json, commit bbca891d):
    # - Aturan 5 (planner): entity menurunkan recall@5 gabungan train+dev (0,847 vs 0,882 fixed B3;
    #   dev multi_hop turun 0,875 -> 0,667) -> planner B4 dibekukan ke ``none`` (retry tetap aktif).
    # - Aturan 3-4 (ambang): dipilih di train (maks dengan easy retry <= 0,25) = 0,95; dikonfirmasi
    #   di dev (easy retry 0,00; temporal 0,00; multi_hop 0,25; unanswerable 1,00).
    planner: str = "none"
    max_subqueries: int = 3
    sufficiency_threshold: float = 0.95
    max_retrieval_retries: int = 1
    widen_factor: int = 2
    relax_filters_on_retry: bool = True
    use_verifier: bool = True
    claim_overlap_threshold: float = 0.5
    max_verify_repairs: int = 1
    force_abstain_on_fail: bool = True
    # 5.1: ``verifier`` memilih verifier klaim. ``nli`` = verifier NLI independen (P9, default);
    # ``lexical`` = overlap term lama (hanya untuk reproduksi). Ambang NLI WAJIB dikalibrasi di dev.
    verifier: str = "nli"
    nli_model: str = "MoritzLaurer/mDeBERTa-v3-base-xnli-multilingual-nli-2mil7"
    nli_threshold: float = 0.5
    nli_top_windows: int = 6
    nli_window_sentences: int = 3
    prune_answer: bool = True
    max_quote_chars: int = 300
    # 5.2: ``calibrated`` = bobot*mean_topN(rerank_prob) + (1-bobot)*cakupan_entitas; ``legacy`` = skor lama.
    sufficiency: str = "calibrated"
    sufficiency_rerank_weight: float = 0.6
    sufficiency_top_n: int = 2
    # 5.3 (phase5c_summary.json, commit f99797fa):
    # - A3 + I4: check_attribution=True menolak 26 unit (terutama kalimat komparatif multi_hop
    #   yang menyebut 2 prodi dalam satu kalimat), mendorong multi_hop AbstRate 0,167 -> 0,583
    #   dan menurunkan Composite -0,0626 (melewati batas noise band -0,04 Aturan 1).
    # - b4_no_attr (verifier NLI tau=0,5 ON, check_attribution=False) memenuhi Aturan 1
    #   (Composite 0,4767, delta -0,0322 dalam noise band; UnsupClaim 0,0185; FalseConf 0,000;
    #   AbstRecall 1,000; Temporal 0,9167; OverAbst 0,111) -> dibekukan False sebagai default B4.
    check_attribution: bool = False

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
            "verifier": self.verifier,
            "nli_model": self.nli_model,
            "nli_threshold": self.nli_threshold,
            "nli_top_windows": self.nli_top_windows,
            "nli_window_sentences": self.nli_window_sentences,
            "sufficiency": self.sufficiency,
            "sufficiency_rerank_weight": self.sufficiency_rerank_weight,
            "sufficiency_top_n": self.sufficiency_top_n,
            "check_attribution": self.check_attribution,
            "prune_answer": self.prune_answer,
            "max_quote_chars": self.max_quote_chars,
        }


@dataclass(frozen=True)
class SamplingParams:
    """Parameter sampling yang dipin untuk semua konfigurasi B."""

    temperature: float = 0.2
    top_p: float = 0.95
    top_k: int = 20
    repeat_penalty: float = 1.0
    num_ctx: int = DEFAULT_NUM_CTX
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
    # Backend LLM: "ollama" (Ollama asli atau server PEFT lokal yang meniru API-nya; lokal) atau
    # "openai" (vLLM atau server kompatibel-OpenAI; Colab). Kode, prompt, dan parser identik.
    backend: str = "ollama"
    api_base: str = "http://localhost:8000/v1"
    # Decoding terpandu skema JSON kontrak (hanya backend "openai"). Mati secara default karena
    # membuat "valid JSON" 100% secara paksa (lihat schema.contract_json_schema).
    guided_json: bool = False
    # True: item yang berisiko melewati konteks (pra-pemeriksaan token) menghentikan run, bukan hanya ditandai.
    strict_context: bool = False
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
            "backend": self.backend,
            "guided_json": self.guided_json,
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
