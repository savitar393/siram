"""Paket harness generasi B0-B6 untuk benchmark RPS UNS.

Fokus implementasi saat ini: B0 (direct LLM zero-shot) dan B1 (structured prompt
+ few-shot train/dev + policy abstain). Modul retrieval (B2+) memakai paket
``siram.retrieval`` yang sudah terhubung ke Qdrant.
"""

from siram.generation.client import (
    ChatResult,
    GenerationError,
    MockOllamaClient,
    OllamaClient,
    summarize_latency,
)
from siram.generation.config import (
    AdaptiveConfig,
    CONFIG_PROMPTS,
    GenerationConfig,
    RetrievalConfig,
    SamplingParams,
    allows_citations,
    prompt_id_for,
    requires_retrieval,
    resolve_config_name,
    split_path,
    uses_adaptive,
)
from siram.generation.fewshot import (
    FewShotLeakageError,
    assert_no_leakage,
    build_fewshot_examples,
    describe_examples,
    load_fewshot_pool,
    load_split_records,
    select_examples,
)
from siram.generation.prompts import (
    PROMPT_REGISTRY,
    PromptTemplate,
    build_messages,
    get_prompt,
    prompt_fingerprint,
    prompt_metadata,
)
from siram.generation.runner import RunSummary, run_generation
from siram.generation.adaptive import (
    evidence_sufficiency,
    run_adaptive_retrieval,
    summarize_adaptive,
    verify_claims,
)
from siram.generation.rag import (
    RagError,
    RagRetriever,
    RetrievedPassage,
    build_context,
    citation_support_rate,
    resolve_marker,
    rewrite_citations,
)
from siram.generation.schema import (
    GenerationOutput,
    OutputSchemaError,
    coerce_output,
    contract_text,
    extract_json_object,
    parse_model_output,
    repair_instruction,
)

__all__ = [
    "AdaptiveConfig",
    "CONFIG_PROMPTS",
    "ChatResult",
    "FewShotLeakageError",
    "GenerationConfig",
    "GenerationError",
    "GenerationOutput",
    "MockOllamaClient",
    "OllamaClient",
    "OutputSchemaError",
    "PROMPT_REGISTRY",
    "PromptTemplate",
    "RagError",
    "RagRetriever",
    "RetrievalConfig",
    "RetrievedPassage",
    "RunSummary",
    "SamplingParams",
    "allows_citations",
    "assert_no_leakage",
    "build_context",
    "build_fewshot_examples",
    "build_messages",
    "citation_support_rate",
    "coerce_output",
    "contract_text",
    "describe_examples",
    "evidence_sufficiency",
    "extract_json_object",
    "get_prompt",
    "load_fewshot_pool",
    "load_split_records",
    "parse_model_output",
    "prompt_fingerprint",
    "prompt_id_for",
    "prompt_metadata",
    "repair_instruction",
    "requires_retrieval",
    "resolve_config_name",
    "resolve_marker",
    "rewrite_citations",
    "run_adaptive_retrieval",
    "run_generation",
    "select_examples",
    "split_path",
    "uses_adaptive",
    "summarize_adaptive",
    "summarize_latency",
    "verify_claims",
]
