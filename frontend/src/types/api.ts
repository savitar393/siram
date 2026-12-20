export type ConfigName = "b4" | "b5" | "b6";
export type BudgetLevel = "low" | "mid" | "high";
export type VerdictKind = "supported" | "unknown";
export type ServingMode = "replay" | "live";
export type SimulateFallback = "none" | "tool_budget" | "verifier_abstain" | "llm_timeout";
export type FallbackKind =
  | "none"
  | "tool_budget_to_b4"
  | "verifier_zero_supported_abstain"
  | "llm_timeout_top3_passages";

export interface QueryRequest {
  query: string;
  config: ConfigName;
  budget: BudgetLevel;
  simulate_fallback?: SimulateFallback;
}

export interface CitationItem {
  marker: string;
  doc_id: string;
  section: string;
  quote: string;
  quote_verified: boolean;
  kode_fakultas: string;
  prodi: string;
  jenjang: string;
  kode_mk: string;
  nama_mk: string;
  version: string;
  effective_date: string;
  source_url: string;
}

export interface RetrievedEvidence {
  marker: string;
  chunk_id: string;
  doc_id: string;
  section: string;
  kode_fakultas: string;
  prodi: string;
  jenjang: string;
  kode_mk: string;
  nama_mk: string;
  version: string;
  effective_date: string;
  score: number;
  rank: number;
  excerpt: string;
}

export interface VerifierClaimScore {
  claim: string;
  entailment: number;
  contradiction: number;
  supported: boolean;
  attribution_status: "ok" | "rejected" | "skipped";
  attribution_reason: string;
  source_marker: string;
}

export interface ToolTraceStep {
  step: number;
  tool: string;
  arguments: Record<string, unknown>;
  status: "ok" | "blocked" | "budget_exceeded" | "skipped";
  summary: string;
  latency_ms: number;
}

export interface GuardEvent {
  guard: string;
  status: "pass" | "triggered" | "fallback" | "blocked" | "inactive";
  detail: string;
}

export interface FallbackInfo {
  triggered: boolean;
  kind: FallbackKind;
  message: string;
}

export interface LatencyBreakdown {
  retrieval_ms: number;
  generation_ms: number;
  verifier_ms: number;
  total_ms: number;
}

export interface TokenUsage {
  prompt_tokens: number;
  completion_tokens: number;
  context_tokens: number;
}

export interface QueryResponse {
  trace_id: string;
  created_at: string;
  mode: ServingMode;
  config: ConfigName;
  budget: BudgetLevel;
  top_k: number;
  query: string;
  slice_hint: string;
  answer: string;
  claims: string[];
  citations: CitationItem[];
  valid_time: string;
  verdict: VerdictKind;
  abstain_reason: string;
  fallback: FallbackInfo;
  filters_used: Record<string, string> | null;
  retrieval_attempts: number;
  sufficiency_scores: number[];
  retrieved: RetrievedEvidence[];
  tool_trace: ToolTraceStep[];
  verifier_scores: VerifierClaimScore[];
  guards: GuardEvent[];
  latency_ms: LatencyBreakdown;
  tokens: TokenUsage;
}

export interface TraceSummaryItem {
  trace_id: string;
  created_at: string;
  config: ConfigName;
  budget: BudgetLevel;
  query: string;
  verdict: VerdictKind;
  fallback_kind: FallbackKind;
  total_ms: number;
}

export interface ComponentHealth {
  status: "ready" | "replay" | "unavailable" | "planned";
  detail: string;
}

export interface HealthResponse {
  status: "ok" | "degraded";
  serving_mode: ServingMode;
  corpus_docs: number;
  replay_examples_loaded: number;
  components: Record<string, ComponentHealth>;
  available_configs: Record<string, { label: string; status: string; note: string }>;
}

export interface SampleQueryItem {
  query_id: string;
  slice: string;
  label: string;
  query: string;
  recommended_config: ConfigName;
}
