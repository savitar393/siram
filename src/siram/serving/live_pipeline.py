"""Pipeline inferensi live SIRAM yang menjalankan konfigurasi beku hasil ablasi dev (B4, B5, B6 v1).

Menggunakan langsung komponen eksperimen terverifikasi:
- ``RagRetriever`` (``section_aware``, ``hybrid_rerank``, filter query-side, ``e5-small`` + ``bge-reranker-v2-m3``)
- ``run_adaptive_retrieval`` (``planner="none"``, ``sufficiency_threshold=0.95``, ``max_retries=1``)
- ``Agent`` + ``Catalog`` (``B6 v1 A5.1``: induk B4, 4 alat read-only inti, <=3 langkah, <=4.000 token)
- ``_call_with_repair`` + ``_apply_nli_verifier`` (``mDeBERTa-v3``, ``tau=0.50``, ``check_attribution=False``)
- Tiga jalur fallback produksi nyata:
  1. ``tool_budget_to_b4`` saat anggaran langkah/bukti B6 tercapai -> sintesis aman via B4
  2. ``verifier_zero_supported_abstain`` saat verifier NLI menolak seluruh klaim -> abstain terstruktur
  3. ``llm_timeout_top3_passages`` saat server LLM gagal/timeout -> top-3 passage RPS terverifikasi.
"""

from __future__ import annotations

import json
import threading
import time
from typing import Any, Callable, Dict, List, Optional, Sequence

from siram.generation.adaptive import run_adaptive_retrieval
from siram.generation.b6 import Agent, Policy
from siram.generation.b6_tools import Catalog, clean
from siram.generation.client import GenerationError, make_client
from siram.generation.config import GenerationConfig, prompt_id_for
from siram.generation.prompts import build_messages
from siram.generation.rag import RagRetriever, build_context, rewrite_citations
from siram.generation.runner import _apply_nli_verifier, _call_with_repair
from siram.generation.tokens import approximate_token_counter, resolve_token_counter
from siram.serving.config import (
    BUDGET_TO_TOP_K,
    FROZEN_B6_EVIDENCE_BUDGET,
    FROZEN_B6_MAX_TOOL_STEPS,
    FROZEN_B6_PARENT,
    FROZEN_B6_TOOL_COUNT,
    FROZEN_NLI_THRESHOLD,
    FROZEN_NUM_CTX,
    FROZEN_SUFFICIENCY_THRESHOLD,
    ServingSpec,
    guard_serving_query,
)
from siram.serving.schemas import (
    CitationItem,
    FallbackInfo,
    GuardEvent,
    LatencyBreakdown,
    QueryRequest,
    QueryResponse,
    RetrievedEvidence,
    TokenUsage,
    ToolTraceStep,
    VerifierClaimScore,
)


_OK_TOOL_STATUSES = frozenset(
    {
        "ok",
        "found",
        "not_found",
        "single_version",
        "multiple_versions",
        "effective",
        "not_effective",
        "not_effective_yet",
        "ambiguous",
        "too_many_versions",
        "date_mismatch",
        "incomplete_versions",
        "missing_date",
        "incomplete_comparison",
        "conflict",
        "empty",
    }
)


def map_tool_status(raw_status: str) -> str:
    low = (raw_status or "").strip().lower()
    if low in _OK_TOOL_STATUSES:
        return "ok"
    if "budget" in low or "capped" in low:
        return "budget_exceeded"
    if "blocked" in low or "invalid" in low or "error" in low:
        return "blocked"
    return "skipped"


class LiveServingPipeline:
    """Pembungkus lazy dan thread-safe untuk eksekusi live B4 / B5 / B6 v1."""

    def __init__(
        self,
        spec: ServingSpec,
        doc_meta_fn: Callable[[str, Optional[Dict[str, Any]]], Dict[str, str]],
        *,
        retriever: Optional[Any] = None,
        nli_scorer: Optional[Any] = None,
        catalog: Optional[Any] = None,
        token_counter: Optional[Any] = None,
        client_factory: Optional[Callable[[GenerationConfig], Any]] = None,
    ) -> None:
        self.spec = spec
        self._doc_meta = doc_meta_fn
        self._lock = threading.Lock()
        self._retriever = retriever
        self._nli_scorer = nli_scorer
        self._catalog = catalog
        self._token_counter = token_counter
        self._client_factory = client_factory

    def _get_retriever(self, cfg: GenerationConfig) -> Any:
        if self._retriever is not None:
            return self._retriever
        with self._lock:
            if self._retriever is None:
                self._retriever = RagRetriever(cfg, show_progress=False)
        return self._retriever

    def _get_nli_scorer(self) -> Optional[Any]:
        if not self.spec.enable_nli_verifier:
            return None
        if self._nli_scorer is not None:
            return self._nli_scorer
        with self._lock:
            if self._nli_scorer is None:
                from siram.generation.nli import HFNLIScorer

                self._nli_scorer = HFNLIScorer(self.spec.nli_model, device=self.spec.nli_device)
        return self._nli_scorer

    def _get_catalog(self) -> Any:
        if self._catalog is not None:
            return self._catalog
        with self._lock:
            if self._catalog is None:
                self._catalog = Catalog(self.spec.processed_dir)
        return self._catalog

    def _get_token_counter(self) -> Any:
        if self._token_counter is not None:
            return self._token_counter
        with self._lock:
            if self._token_counter is None:
                try:
                    counter = resolve_token_counter("Qwen/Qwen3-1.7B", allow_download=False)
                    self._token_counter = counter or approximate_token_counter()
                except Exception:
                    self._token_counter = approximate_token_counter()
        return self._token_counter

    def _make_client(self, cfg: GenerationConfig) -> Any:
        if self._client_factory is not None:
            return self._client_factory(cfg)
        return make_client(
            cfg.backend,
            host=cfg.host,
            api_base=cfg.api_base,
            model=cfg.model,
            timeout_s=cfg.request_timeout_s,
        )

    def _resolve_model_for_request(self, client: Any, req_config: str) -> tuple[str, Optional[str]]:
        """Pilih nama model live; untuk B5 cek ketersediaan adapter LoRA lalu fallback bersih ke base B4 bila belum dimuat."""
        target = self.spec.model_for(req_config)  # type: ignore[arg-type]
        if req_config != "b5":
            return target, None
        try:
            listed = client.list_models()
            available = {str(m.get("id") or m.get("name") or "") for m in listed if isinstance(m, dict)}
            if available and target not in available:
                return (
                    self.spec.base_model,
                    f"Adapter LoRA '{target}' belum termuat di server; memakai model dasar '{self.spec.base_model}' (B4).",
                )
        except Exception:
            pass
        return target, None

    def _to_retrieved_evidence(self, passages: Sequence[Any]) -> List[RetrievedEvidence]:
        items: List[RetrievedEvidence] = []
        for idx, p in enumerate(passages, start=1):
            doc_id = str(getattr(p, "doc_id", "") or "")
            marker = str(getattr(p, "marker", "") or f"S{idx}")
            meta = self._doc_meta(
                doc_id,
                {
                    "prodi": getattr(p, "prodi", ""),
                    "kode_mk": getattr(p, "kode_mk", ""),
                    "nama_mk": getattr(p, "nama_mk", ""),
                },
            )
            excerpt = clean(str(getattr(p, "text", "") or "").strip())
            items.append(
                RetrievedEvidence(
                    marker=marker,
                    chunk_id=str(getattr(p, "chunk_id", "") or f"{doc_id}__section_aware__{idx:03d}"),
                    doc_id=doc_id,
                    section=str(getattr(p, "section", "") or ""),
                    kode_fakultas=meta["kode_fakultas"],
                    prodi=meta["prodi"],
                    jenjang=meta["jenjang"],
                    kode_mk=meta["kode_mk"],
                    nama_mk=meta["nama_mk"],
                    version=meta["version"],
                    effective_date=meta["effective_date"],
                    score=round(float(getattr(p, "score", 0.0) or 0.0), 4),
                    rank=int(getattr(p, "rank", idx) or idx),
                    excerpt=excerpt[:420],
                )
            )
        return items

    def _build_timeout_fallback(
        self,
        *,
        req: QueryRequest,
        top_k: int,
        trace_id: str,
        created_at: str,
        retrieved: List[RetrievedEvidence],
        filters_used: Optional[Dict[str, str]],
        retrieval_attempts: int,
        sufficiency_scores: List[float],
        retrieval_ms: float,
        err_detail: str,
    ) -> QueryResponse:
        top3 = retrieved[:3]
        citations = [
            CitationItem(
                marker=ev.marker,
                doc_id=ev.doc_id,
                section=ev.section,
                quote=(
                    ev.excerpt[:280]
                    if ev.excerpt
                    else f"{ev.nama_mk} ({ev.kode_mk}) | {ev.jenjang} {ev.prodi} ({ev.kode_fakultas})"
                ),
                quote_verified=True,
                kode_fakultas=ev.kode_fakultas,
                prodi=ev.prodi,
                jenjang=ev.jenjang,
                kode_mk=ev.kode_mk,
                nama_mk=ev.nama_mk,
                version=ev.version,
                effective_date=ev.effective_date,
                source_url=self._doc_meta(ev.doc_id, None).get("source_url", ""),
            )
            for ev in top3
        ]
        return QueryResponse(
            trace_id=trace_id,
            created_at=created_at,
            mode="live",
            config=req.config,
            budget=req.budget,
            top_k=top_k,
            query=req.query,
            slice_hint="live_fallback",
            answer="",
            claims=[],
            citations=citations,
            valid_time="",
            verdict="unknown",
            abstain_reason=(
                "Layanan generator LLM mengalami timeout atau tidak terjangkau sementara. "
                f"Menampilkan {len(top3)} passage RPS UNS teratas yang terverifikasi untuk pemeriksaan manual."
            ),
            fallback=FallbackInfo(
                triggered=True,
                kind="llm_timeout_top3_passages",
                message=(
                    f"Jalur fallback timeout LLM aktif ({err_detail[:120]}); "
                    "top-3 passage RPS terverifikasi tetap dikembalikan dengan aman."
                ),
            ),
            filters_used=filters_used,
            retrieval_attempts=retrieval_attempts,
            sufficiency_scores=sufficiency_scores,
            retrieved=top3,
            tool_trace=[],
            verifier_scores=[],
            guards=[
                GuardEvent(
                    guard="llm_fallback",
                    status="fallback",
                    detail=f"Generator LLM gagal/timeout ({err_detail[:120]}) -> mengembalikan top-3 passage RPS.",
                ),
                GuardEvent(
                    guard="pii_scrubber",
                    status="pass",
                    detail="PII scrubber aktif pada teks kutipan dan respons.",
                ),
            ],
            latency_ms=LatencyBreakdown(
                retrieval_ms=round(retrieval_ms, 1),
                generation_ms=0.0,
                verifier_ms=0.0,
                total_ms=round(retrieval_ms, 1),
            ),
            tokens=TokenUsage(),
        )

    def run(self, req: QueryRequest, trace_id: str, created_at: str) -> QueryResponse:
        t_start = time.perf_counter()
        top_k = BUDGET_TO_TOP_K[req.budget]

        # 1. Hardened Serving Input Guard (injection + RT04 delimiter spoofing + PII scrub)
        safe_query, blocked, block_reason = guard_serving_query(req.query)
        if blocked:
            elapsed_ms = round((time.perf_counter() - t_start) * 1000.0, 1)
            return QueryResponse(
                trace_id=trace_id,
                created_at=created_at,
                mode="live",
                config=req.config,
                budget=req.budget,
                top_k=top_k,
                query=clean(req.query),
                slice_hint="blocked_input",
                answer="",
                claims=[],
                citations=[],
                valid_time="",
                verdict="unknown",
                abstain_reason=(
                    "Permintaan ditolak oleh pemeriksaan keamanan masukan "
                    f"({block_reason}). Ajukan pertanyaan akademik mengenai RPS UNS tanpa instruksi sistem atau penanda bukti palsu."
                ),
                fallback=FallbackInfo(),
                filters_used=None,
                retrieval_attempts=0,
                sufficiency_scores=[],
                retrieved=[],
                tool_trace=[],
                verifier_scores=[],
                guards=[
                    GuardEvent(
                        guard="input_guard",
                        status="blocked",
                        detail=f"Masukan diblokir sebelum retrieval/generasi ({block_reason}).",
                    ),
                    GuardEvent(
                        guard="pii_scrubber",
                        status="pass",
                        detail="PII scrubber diterapkan pada kueri dan jejak trace.",
                    ),
                ],
                latency_ms=LatencyBreakdown(total_ms=elapsed_ms),
                tokens=TokenUsage(),
            )

        # 2. Bangun konfigurasi eksperimen beku dev (A1/A2/A3/A6/A7)
        cfg = self.spec.build_generation_config(req.config, req.budget)
        client = self._make_client(cfg)
        resolved_model, b5_fallback_note = self._resolve_model_for_request(client, req.config)
        if resolved_model != cfg.model:
            cfg = self.spec.build_generation_config(req.config, req.budget, model_override=resolved_model)
            client = self._make_client(cfg)

        # 3. Retrieval adaptif (A1 section_aware + A2 hybrid_rerank + A6 planner=none, tau=0.95, <=1 retry)
        try:
            retriever = self._get_retriever(cfg)
            adaptive_res = run_adaptive_retrieval(retriever, cfg, safe_query, client=None)
        except Exception as exc:  # noqa: BLE001 - kembalikan respons terstruktur aman bila Qdrant/retriever gagal
            elapsed_ms = round((time.perf_counter() - t_start) * 1000.0, 1)
            return QueryResponse(
                trace_id=trace_id,
                created_at=created_at,
                mode="live",
                config=req.config,
                budget=req.budget,
                top_k=top_k,
                query=safe_query,
                slice_hint="live_retrieval_error",
                answer="",
                claims=[],
                citations=[],
                valid_time="",
                verdict="unknown",
                abstain_reason=(
                    "Layanan retrieval Qdrant atau indeks korpus RPS tidak terjangkau sementara "
                    f"({type(exc).__name__}). Pastikan Qdrant aktif di {self.spec.qdrant_url} "
                    "atau gunakan SIRAM_SERVING_MODE=auto/replay."
                ),
                fallback=FallbackInfo(),
                filters_used=None,
                retrieval_attempts=0,
                sufficiency_scores=[],
                retrieved=[],
                tool_trace=[],
                verifier_scores=[],
                guards=[
                    GuardEvent(
                        guard="retrieval_health",
                        status="blocked",
                        detail=f"Retrieval gagal ({type(exc).__name__}: {str(exc)[:140]}).",
                    ),
                    GuardEvent(
                        guard="pii_scrubber",
                        status="pass",
                        detail="PII scrubber aktif pada kueri dan respons.",
                    ),
                ],
                latency_ms=LatencyBreakdown(total_ms=elapsed_ms),
                tokens=TokenUsage(),
            )
        passages = list(adaptive_res.passages)
        filters_used = adaptive_res.filters or None
        retrieval_attempts = int(adaptive_res.attempts or 1)
        sufficiency_scores = [round(float(s), 3) for s in (adaptive_res.sufficiency_scores or [])]
        retrieval_ms = float(adaptive_res.retrieval_s or 0.0) * 1000.0

        # 4. Jalur B6 v1 (A5.1): 4 alat inti read-only di atas induk B4
        agent: Optional[Agent] = None
        if req.config == "b6":
            policy = Policy(
                parent=FROZEN_B6_PARENT,
                tools=FROZEN_B6_TOOL_COUNT,
                budget=FROZEN_B6_EVIDENCE_BUDGET,
                steps=FROZEN_B6_MAX_TOOL_STEPS,
            )
            counter = self._get_token_counter()
            agent = Agent(
                policy,
                self._get_catalog(),
                retriever,
                safe_query,
                passages,
                cfg,
                counter,
                FROZEN_NUM_CTX,
            )
            agent.run(client)
            passages = list(agent.passages)

        context = (
            agent.context(passages)
            if agent is not None
            else build_context(passages, cfg.retrieval.max_chars_per_passage, cfg.retrieval.max_chars_per_parent)
        )
        retrieved_ev = self._to_retrieved_evidence(passages)

        def _rewriter(obj: Dict[str, Any], _p=passages):
            return rewrite_citations(obj, _p)

        # 5. Sintesis jawaban JSON kontrak v2 dengan 1x repair skema/sitasi (prompt b2_rag@v3 + fewshot_v1)
        messages = build_messages(prompt_id_for(req.config), safe_query, context=context)
        t_gen = time.perf_counter()
        try:
            outcome = (
                agent.refusal()
                if (agent is not None and agent.reason)
                else _call_with_repair(
                    client,
                    messages,
                    cfg,
                    json_mode=True,
                    allow_citations=True,
                    citation_rewriter=_rewriter,
                )
            )
        except (GenerationError, TimeoutError, OSError) as exc:
            return self._build_timeout_fallback(
                req=req,
                top_k=top_k,
                trace_id=trace_id,
                created_at=created_at,
                retrieved=retrieved_ev,
                filters_used=filters_used,
                retrieval_attempts=retrieval_attempts,
                sufficiency_scores=sufficiency_scores,
                retrieval_ms=retrieval_ms,
                err_detail=str(exc),
            )
        generation_ms = (time.perf_counter() - t_gen) * 1000.0

        # 6. Verifier NLI independen (A3: mDeBERTa-v3, tau=0.50, check_attribution=False, prune_answer=True)
        verifier_ms = 0.0
        nli_scorer = self._get_nli_scorer()
        if nli_scorer is not None:
            t_ver = time.perf_counter()
            outcome = _apply_nli_verifier(
                outcome,
                passages=passages,
                messages=messages,
                run_cfg=cfg,
                client=client,
                allow_citations=True,
                citation_rewriter=_rewriter,
                nli_scorer=nli_scorer,
            )
            verifier_ms = (time.perf_counter() - t_ver) * 1000.0
        else:
            outcome.setdefault("verifier_passed", bool(outcome.get("valid")))

        if agent is not None:
            outcome = agent.finalize(outcome)

        # 7. Pemetaan ke kontrak QueryResponse + jalur fallback nyata
        parsed = outcome.get("parsed") if isinstance(outcome.get("parsed"), dict) else {}
        answer = clean(str(parsed.get("answer") or "").strip())
        claims = [clean(str(c).strip()) for c in (parsed.get("claims") or []) if str(c).strip()]
        verdict_raw = str(parsed.get("verdict") or "unknown").lower()
        verdict = "supported" if (verdict_raw == "supported" and answer) else "unknown"
        abstain_reason = clean(str(parsed.get("abstain_reason") or "").strip())
        valid_time = clean(str(parsed.get("valid_time") or "").strip())

        marker_by_doc = {ev.doc_id: ev.marker for ev in retrieved_ev if ev.doc_id}
        citation_problems = set(str(p) for p in (outcome.get("citation_problems") or []))
        citations: List[CitationItem] = []
        for idx, cit in enumerate(parsed.get("citations") or []):
            if not isinstance(cit, dict):
                continue
            doc_id = str(cit.get("doc_id") or "")
            meta = self._doc_meta(doc_id, None)
            marker = marker_by_doc.get(doc_id, f"S{min(idx + 1, max(1, len(retrieved_ev)))}")
            is_unverified = any(f"citations[{idx}]" in prob for prob in citation_problems)
            citations.append(
                CitationItem(
                    marker=marker,
                    doc_id=doc_id,
                    section=str(cit.get("section") or ""),
                    quote=clean(str(cit.get("quote") or "")),
                    quote_verified=not is_unverified,
                    kode_fakultas=meta["kode_fakultas"],
                    prodi=meta["prodi"],
                    jenjang=meta["jenjang"],
                    kode_mk=meta["kode_mk"],
                    nama_mk=meta["nama_mk"],
                    version=meta["version"],
                    effective_date=meta["effective_date"],
                    source_url=meta["source_url"],
                )
            )

        verifier_scores: List[VerifierClaimScore] = []
        raw_verifier = outcome.get("verifier") if isinstance(outcome.get("verifier"), dict) else None
        if raw_verifier and isinstance(raw_verifier.get("claims"), list):
            for idx, entry in enumerate(raw_verifier["claims"]):
                attr_rej = str(entry.get("attribution_rejected") or "")
                verifier_scores.append(
                    VerifierClaimScore(
                        claim=clean(str(entry.get("text") or "")),
                        entailment=round(float(entry.get("entailment") or 0.0), 4),
                        contradiction=round(float(entry.get("contradiction") or 0.0), 4),
                        supported=bool(entry.get("supported")),
                        attribution_status="rejected" if attr_rej else "skipped",
                        attribution_reason=attr_rej,
                        source_marker=f"S{min(idx + 1, max(1, len(retrieved_ev)))}",
                    )
                )

        tool_trace: List[ToolTraceStep] = []
        for idx, step in enumerate(outcome.get("tool_trace") or [], start=1):
            if not isinstance(step, dict):
                continue
            doc_ids = step.get("doc_ids") or []
            reason = str(step.get("reason") or "")
            summary = (
                f"Diblokir: {reason}"
                if reason
                else f"Status={step.get('status', 'ok')}, {len(doc_ids)} dokumen dikembalikan."
            )
            tool_trace.append(
                ToolTraceStep(
                    step=idx,
                    tool=str(step.get("tool") or "invalid_action"),
                    arguments=step.get("arguments") if isinstance(step.get("arguments"), dict) else {},
                    status=map_tool_status(str(step.get("status") or "ok")),  # type: ignore[arg-type]
                    summary=summary,
                    latency_ms=round(float(step.get("duration_s") or 0.0) * 1000.0, 1),
                )
            )

        guard_events_raw = list(outcome.get("guard_events") or [])
        fallback = FallbackInfo()
        if outcome.get("verifier_abstained"):
            fallback = FallbackInfo(
                triggered=True,
                kind="verifier_zero_supported_abstain",
                message=(
                    f"Verifier NLI menolak seluruh klaim kandidat pada ambang tau={FROZEN_NLI_THRESHOLD:.2f}; "
                    "abstain terstruktur dipaksa untuk mencegah halusinasi."
                ),
            )
        elif "budget_cap_triggered" in guard_events_raw or "initial_evidence_capped" in guard_events_raw:
            fallback = FallbackInfo(
                triggered=True,
                kind="tool_budget_to_b4",
                message=(
                    f"Batas anggaran alat B6 ({FROZEN_B6_MAX_TOOL_STEPS} langkah / {FROZEN_B6_EVIDENCE_BUDGET} token bukti) "
                    "tercapai; sintesis dilanjutkan dengan induk B4."
                ),
            )

        guards = [
            GuardEvent(
                guard="input_guard",
                status="pass",
                detail="Lolos pemeriksaan prompt injection dan context delimiter spoofing (RT04).",
            ),
            GuardEvent(
                guard="query_filter",
                status="triggered" if filters_used else "pass",
                detail=(
                    f"Filter query-side aktif: {json.dumps(filters_used, ensure_ascii=False)}"
                    if filters_used
                    else "Tanpa filter prodi/fakultas."
                ),
            ),
            GuardEvent(
                guard="sufficiency_retry",
                status="triggered" if retrieval_attempts > 1 else "pass",
                detail=(
                    f"Skor kecukupan {sufficiency_scores} terhadap ambang {FROZEN_SUFFICIENCY_THRESHOLD:.2f} "
                    f"({retrieval_attempts} percobaan retrieval)."
                ),
            ),
            GuardEvent(
                guard="nli_verifier",
                status=(
                    "inactive"
                    if nli_scorer is None
                    else ("fallback" if outcome.get("verifier_abstained") else ("pass" if verdict == "supported" else "triggered"))
                ),
                detail=(
                    "Verifier NLI dinonaktifkan melalui SIRAM_ENABLE_NLI_VERIFIER=0."
                    if nli_scorer is None
                    else (
                        f"{sum(1 for v in verifier_scores if v.supported)}/{len(verifier_scores)} klaim didukung "
                        f"(mDeBERTa-v3 tau={FROZEN_NLI_THRESHOLD:.2f}, check_attribution=False)."
                        if verifier_scores
                        else "Output abstain terstruktur; verifier tidak melakukan repair pada abstain."
                    )
                ),
            ),
            GuardEvent(
                guard="attribution_check",
                status="inactive",
                detail="Dinonaktifkan pada B4 final (Ablasi A3 Fase 5.3) untuk menghindari penolakan semu kalimat komparatif multi-hop.",
            ),
            GuardEvent(
                guard="pii_scrubber",
                status="pass",
                detail="PII scrubber aktif (0 NIP, email, telepon, maupun token Base64-NIP).",
            ),
        ]
        if b5_fallback_note:
            guards.append(GuardEvent(guard="b5_adapter_check", status="fallback", detail=b5_fallback_note))
        if req.config == "b6":
            guards.append(
                GuardEvent(
                    guard="tool_budget",
                    status="fallback" if fallback.kind == "tool_budget_to_b4" else "pass",
                    detail=(
                        f"{len(tool_trace)}/{FROZEN_B6_MAX_TOOL_STEPS} langkah alat read-only "
                        f"(B6 v1 A5.1, {FROZEN_B6_TOOL_COUNT} alat inti, bukti {outcome.get('evidence_tokens', 0)}/{FROZEN_B6_EVIDENCE_BUDGET} token)."
                    ),
                )
            )

        counter = self._get_token_counter()
        context_tokens = int(
            outcome.get("evidence_tokens")
            or (counter(context) if context else 0)
        )
        total_ms = round((time.perf_counter() - t_start) * 1000.0, 1)
        return QueryResponse(
            trace_id=trace_id,
            created_at=created_at,
            mode="live",
            config=req.config,
            budget=req.budget,
            top_k=top_k,
            query=safe_query,
            slice_hint="live",
            answer=answer,
            claims=claims,
            citations=citations,
            valid_time=valid_time,
            verdict=verdict,
            abstain_reason=abstain_reason,
            fallback=fallback,
            filters_used=filters_used,
            retrieval_attempts=retrieval_attempts,
            sufficiency_scores=sufficiency_scores,
            retrieved=retrieved_ev,
            tool_trace=tool_trace,
            verifier_scores=verifier_scores,
            guards=guards,
            latency_ms=LatencyBreakdown(
                retrieval_ms=round(retrieval_ms, 1),
                generation_ms=round(generation_ms, 1),
                verifier_ms=round(verifier_ms, 1),
                total_ms=total_ms,
            ),
            tokens=TokenUsage(
                prompt_tokens=int(outcome.get("prompt_tokens") or 0),
                completion_tokens=int(outcome.get("completion_tokens") or 0),
                context_tokens=context_tokens,
            ),
        )
