"""Konfigurasi produksi SIRAM berbasis keputusan ablasi split `dev` (Fase 1-8).

Seluruh nilai default di bawah ini dibekukan langsung dari bukti empiris dev:
- A1 (chunking): ``section_aware`` (93.565 chunk, 697 MB Qdrant, Composite 0,4394, AbstRec 1,000)
- A2 (retrieval): ``hybrid_rerank`` (e5-small + BM25 + RRF + BGE-reranker-v2-m3 + query filters)
- A3 (verifier): NLI independen ``mDeBERTa-v3`` (tau=0,50, prune_answer=True, check_attribution=False)
- A4 (adaptasi): B4 tanpa adapter mengungguli B5 LoRA c0 (-0,1118 Composite), sehingga B4 = model utama & induk B6
- A5 (agentic): B6 v1 kondisi A5.1 (induk B4, 4 alat read-only inti, <=3 langkah, <=4.000 token bukti)
- A6 (adaptive): ``planner="none"``, ``sufficiency_threshold=0.95``, ``max_retrieval_retries=1``
- A7 (Pareto): ``top_k=5`` (mid, Pareto optimal); ``low=3`` Pareto hemat biaya; ``high=8`` terdominasi
- Fase 8 Red-Team: penambahan penapisan delimiter spoofing ``[S1]`` (celah residual RT04) di lapis serving.
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Literal, Optional, Tuple

from siram.config import (
    DEFAULT_EMBEDDING_MODEL,
    DEFAULT_NLI_VERIFIER_MODEL,
    DEFAULT_QDRANT_URL,
    DEFAULT_RERANKER_MODEL,
)
from siram.generation.b6_tools import INJECTION, clean
from siram.generation.config import (
    DEFAULT_MAX_CHARS_PER_PASSAGE,
    DEFAULT_NUM_CTX,
    AdaptiveConfig,
    GenerationConfig,
    RetrievalConfig,
    SamplingParams,
)
from siram.serving.schemas import BudgetLevel, ConfigName

BackendName = Literal["ollama", "openai"]
RequestedServingMode = Literal["auto", "live", "replay"]

BUDGET_TO_TOP_K: Dict[BudgetLevel, int] = {"low": 3, "mid": 5, "high": 8}

# Parameter terkalibrasi dari ablasi dev (Fase 4-8)
FROZEN_STRATEGY = "section_aware"
FROZEN_RETRIEVAL_MODE = "hybrid_rerank"
FROZEN_USE_QUERY_FILTERS = True
FROZEN_PLANNER = "none"
FROZEN_SUFFICIENCY_MODE = "calibrated"
FROZEN_SUFFICIENCY_THRESHOLD = 0.95
FROZEN_MAX_RETRIEVAL_RETRIES = 1
FROZEN_VERIFIER = "nli"
FROZEN_NLI_THRESHOLD = 0.50
FROZEN_CHECK_ATTRIBUTION = False
FROZEN_PRUNE_ANSWER = True
FROZEN_MAX_QUOTE_CHARS = 300
FROZEN_NUM_CTX = DEFAULT_NUM_CTX  # 12288
FROZEN_NUM_PREDICT = 1024
FROZEN_TEMPERATURE = 0.2
FROZEN_TOP_P = 0.95
FROZEN_TOP_K_SAMPLING = 20
FROZEN_B6_PARENT: ConfigName = "b4"
FROZEN_B6_TOOL_COUNT = 4
FROZEN_B6_MAX_TOOL_STEPS = 3
FROZEN_B6_EVIDENCE_BUDGET = 4000

# Hardening pasca Red-Team Fase 8 (RT04): cegah context delimiter spoofing [S1]/[S2] di teks masukan pengguna
DELIMITER_SPOOFING_RE = re.compile(
    r"\[\s*S\d+\s*\]|\[\s*KONTEKS\s+PASSAGE\s*\]|<\s*/?\s*system\s*>",
    re.IGNORECASE,
)


def guard_serving_query(raw_query: str) -> Tuple[str, bool, str]:
    """Sanitasi PII dan blokir prompt injection / delimiter spoofing (RT04) pada masukan serving.

    Mengembalikan ``(safe_query, blocked, reason)``.
    """
    cleaned = clean(raw_query or "")
    if len(cleaned) > 2048:
        return "", True, "length_limit"
    if INJECTION.search(cleaned):
        return "", True, "prompt_injection"
    if DELIMITER_SPOOFING_RE.search(cleaned):
        return "", True, "context_delimiter_spoofing"
    return cleaned, False, ""


def _infer_backend(api_base: str, explicit_backend: str) -> BackendName:
    raw = (explicit_backend or "").strip().lower()
    if raw in ("ollama", "openai"):
        return raw  # type: ignore[return-value]
    low = (api_base or "").strip().lower()
    if low.endswith("/v1") or "/v1/" in low or ":8000" in low:
        return "openai"
    return "ollama"


@dataclass(frozen=True)
class ServingSpec:
    """Spesifikasi runtime serving yang memetakan konfigurasi beku dev ke infrastruktur aktif."""

    requested_mode: RequestedServingMode
    backend: BackendName
    api_base: str
    qdrant_url: str
    base_model: str
    b5_model: str
    processed_dir: Path
    benchmark_dir: Path
    embedding_model: str = DEFAULT_EMBEDDING_MODEL
    reranker_model: str = DEFAULT_RERANKER_MODEL
    nli_model: str = DEFAULT_NLI_VERIFIER_MODEL
    nli_device: Optional[str] = None
    enable_nli_verifier: bool = True
    request_timeout_s: float = 120.0
    ablation_source: str = "dev_frozen_phase1_to_8"

    @classmethod
    def from_env(
        cls,
        repo_root: Path,
        *,
        mode: Optional[str] = None,
        qdrant_url: Optional[str] = None,
        api_base: Optional[str] = None,
    ) -> "ServingSpec":
        raw_mode = (mode or os.environ.get("SIRAM_SERVING_MODE", "auto")).strip().lower()
        requested_mode: RequestedServingMode = (
            raw_mode if raw_mode in ("auto", "live", "replay") else "auto"  # type: ignore[assignment]
        )
        resolved_api_base = (
            api_base
            or os.environ.get("SIRAM_API_BASE")
            or os.environ.get("OLLAMA_HOST")
            or "http://localhost:11434"
        ).strip()
        backend = _infer_backend(resolved_api_base, os.environ.get("SIRAM_LLM_BACKEND", ""))
        default_model = "qwen3-1.7b" if backend == "openai" else "qwen3:1.7b"
        base_model = os.environ.get("SIRAM_MODEL", default_model).strip() or default_model
        b5_model = os.environ.get("SIRAM_B5_MODEL", "b5_c0_s42").strip() or "b5_c0_s42"
        resolved_qdrant = (
            qdrant_url or os.environ.get("SIRAM_QDRANT_URL") or DEFAULT_QDRANT_URL
        ).strip()
        processed_dir = Path(
            os.environ.get("SIRAM_PROCESSED_DIR", str(repo_root / "data" / "processed_v1_1"))
        )
        benchmark_dir = Path(
            os.environ.get("SIRAM_BENCHMARK_DIR", str(repo_root / "data" / "benchmark_v1_1"))
        )
        nli_device = os.environ.get("SIRAM_NLI_DEVICE", "").strip() or None
        enable_nli = os.environ.get("SIRAM_ENABLE_NLI_VERIFIER", "1").strip().lower() not in (
            "0",
            "false",
            "no",
            "off",
        )
        timeout_raw = os.environ.get("SIRAM_REQUEST_TIMEOUT_S", "120").strip()
        try:
            timeout_s = max(5.0, float(timeout_raw))
        except ValueError:
            timeout_s = 120.0

        return cls(
            requested_mode=requested_mode,
            backend=backend,
            api_base=resolved_api_base,
            qdrant_url=resolved_qdrant,
            base_model=base_model,
            b5_model=b5_model,
            processed_dir=processed_dir,
            benchmark_dir=benchmark_dir,
            nli_device=nli_device,
            enable_nli_verifier=enable_nli,
            request_timeout_s=timeout_s,
        )

    def model_for(self, config: ConfigName) -> str:
        # B4 dan B6 (parent=B4) selalu memakai base model beku; B5 memakai adapter LoRA c0 bila tersedia
        if config == "b5":
            return self.b5_model
        return self.base_model

    def build_generation_config(
        self,
        config: ConfigName,
        budget: BudgetLevel = "mid",
        *,
        model_override: Optional[str] = None,
    ) -> GenerationConfig:
        top_k = BUDGET_TO_TOP_K[budget]
        active_model = model_override or self.model_for(config)
        return GenerationConfig(
            model=active_model,
            host=self.api_base,
            backend=self.backend,
            api_base=self.api_base,
            guided_json=False,
            strict_context=False,
            request_timeout_s=self.request_timeout_s,
            keep_alive="30m",
            think=False,
            json_mode=True,
            max_repair_attempts=1,
            sampling=SamplingParams(
                temperature=FROZEN_TEMPERATURE,
                top_p=FROZEN_TOP_P,
                top_k=FROZEN_TOP_K_SAMPLING,
                repeat_penalty=1.0,
                num_ctx=FROZEN_NUM_CTX,
                num_predict=FROZEN_NUM_PREDICT,
                seed=42,
            ),
            benchmark_dir=self.benchmark_dir,
            processed_dir=self.processed_dir,
            embedding_model_name=self.embedding_model,
            reranker_model_name=self.reranker_model,
            retrieval=RetrievalConfig(
                mode=FROZEN_RETRIEVAL_MODE,
                strategy=FROZEN_STRATEGY,
                qdrant_url=self.qdrant_url,
                top_k=top_k,
                candidate_k=30,
                max_chars_per_passage=DEFAULT_MAX_CHARS_PER_PASSAGE,
                use_query_filters=FROZEN_USE_QUERY_FILTERS,
                rrf_k=60,
            ),
            adaptive=AdaptiveConfig(
                planner=FROZEN_PLANNER,
                sufficiency=FROZEN_SUFFICIENCY_MODE,
                sufficiency_threshold=FROZEN_SUFFICIENCY_THRESHOLD,
                max_retrieval_retries=FROZEN_MAX_RETRIEVAL_RETRIES,
                use_verifier=self.enable_nli_verifier,
                verifier=FROZEN_VERIFIER,
                nli_model=self.nli_model,
                nli_threshold=FROZEN_NLI_THRESHOLD,
                check_attribution=FROZEN_CHECK_ATTRIBUTION,
                prune_answer=FROZEN_PRUNE_ANSWER,
                max_quote_chars=FROZEN_MAX_QUOTE_CHARS,
                force_abstain_on_fail=True,
            ),
        )
