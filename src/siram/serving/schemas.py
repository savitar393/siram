"""Skema Pydantic v2 untuk kontrak REST API SIRAM (/v1/query, /v1/health, /v1/traces)."""

from __future__ import annotations

from typing import Any, Dict, List, Literal, Optional

from pydantic import BaseModel, Field

ConfigName = Literal["b4", "b5", "b6"]
BudgetLevel = Literal["low", "mid", "high"]
VerdictKind = Literal["supported", "unknown"]
ServingMode = Literal["replay", "live"]
SimulateFallback = Literal["none", "tool_budget", "verifier_abstain", "llm_timeout"]
FallbackKind = Literal[
    "none",
    "tool_budget_to_b4",
    "verifier_zero_supported_abstain",
    "llm_timeout_top3_passages",
]


class QueryRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=2000, description="Pertanyaan akademik mahasiswa mengenai RPS UNS.")
    config: ConfigName = Field(default="b4", description="Mode sistem: b4 (Adaptive+NLI), b5 (LoRA), b6 (Guarded Agent).")
    budget: BudgetLevel = Field(default="mid", description="Level anggaran konteks: low (top_k=3), mid (5), high (8).")
    simulate_fallback: Optional[SimulateFallback] = Field(
        default=None,
        description="Simulasi deterministik 3 jalur fallback untuk pengujian dan demo BAB VI.",
    )


class CitationItem(BaseModel):
    marker: str
    doc_id: str
    section: str
    quote: str
    quote_verified: bool = True
    kode_fakultas: str = ""
    prodi: str = ""
    jenjang: str = ""
    kode_mk: str = ""
    nama_mk: str = ""
    version: str = ""
    effective_date: str = ""
    source_url: str = ""


class RetrievedEvidence(BaseModel):
    marker: str
    chunk_id: str
    doc_id: str
    section: str
    kode_fakultas: str = ""
    prodi: str = ""
    jenjang: str = ""
    kode_mk: str = ""
    nama_mk: str = ""
    version: str = ""
    effective_date: str = ""
    score: float = 0.0
    rank: int = 1
    excerpt: str = ""


class VerifierClaimScore(BaseModel):
    claim: str
    entailment: float = Field(..., ge=0.0, le=1.0)
    contradiction: float = Field(..., ge=0.0, le=1.0)
    supported: bool
    attribution_status: Literal["ok", "rejected", "skipped"] = "ok"
    attribution_reason: str = ""
    source_marker: str = ""


class ToolTraceStep(BaseModel):
    step: int
    tool: str
    arguments: Dict[str, Any] = Field(default_factory=dict)
    status: Literal["ok", "blocked", "budget_exceeded", "skipped"] = "ok"
    summary: str = ""
    latency_ms: float = 0.0


class GuardEvent(BaseModel):
    guard: str
    status: Literal["pass", "triggered", "fallback", "blocked", "inactive"]
    detail: str


class FallbackInfo(BaseModel):
    triggered: bool = False
    kind: FallbackKind = "none"
    message: str = ""


class LatencyBreakdown(BaseModel):
    retrieval_ms: float = 0.0
    generation_ms: float = 0.0
    verifier_ms: float = 0.0
    total_ms: float = 0.0


class TokenUsage(BaseModel):
    prompt_tokens: int = 0
    completion_tokens: int = 0
    context_tokens: int = 0


class QueryResponse(BaseModel):
    trace_id: str
    created_at: str
    mode: ServingMode
    config: ConfigName
    budget: BudgetLevel
    top_k: int
    query: str
    slice_hint: str = "custom"
    answer: str
    claims: List[str] = Field(default_factory=list)
    citations: List[CitationItem] = Field(default_factory=list)
    valid_time: str = ""
    verdict: VerdictKind
    abstain_reason: str = ""
    fallback: FallbackInfo = Field(default_factory=FallbackInfo)
    filters_used: Optional[Dict[str, str]] = None
    retrieval_attempts: int = 1
    sufficiency_scores: List[float] = Field(default_factory=list)
    retrieved: List[RetrievedEvidence] = Field(default_factory=list)
    tool_trace: List[ToolTraceStep] = Field(default_factory=list)
    verifier_scores: List[VerifierClaimScore] = Field(default_factory=list)
    guards: List[GuardEvent] = Field(default_factory=list)
    latency_ms: LatencyBreakdown = Field(default_factory=LatencyBreakdown)
    tokens: TokenUsage = Field(default_factory=TokenUsage)


class TraceSummaryItem(BaseModel):
    trace_id: str
    created_at: str
    config: ConfigName
    budget: BudgetLevel
    query: str
    verdict: VerdictKind
    fallback_kind: FallbackKind
    total_ms: float


class ComponentHealth(BaseModel):
    status: Literal["ready", "replay", "unavailable", "planned"]
    detail: str


class HealthResponse(BaseModel):
    status: Literal["ok", "degraded"]
    serving_mode: ServingMode
    corpus_docs: int
    replay_examples_loaded: int
    components: Dict[str, ComponentHealth]
    available_configs: Dict[str, Dict[str, Any]]


class SampleQueryItem(BaseModel):
    query_id: str
    slice: str
    label: str
    query: str
    recommended_config: ConfigName = "b4"
