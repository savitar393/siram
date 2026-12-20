"""Komponen self-corrective/adaptive RAG (B4).

Empat fitur spec B4 dipetakan ke fungsi murni di sini agar dapat diuji tanpa
Qdrant/Ollama:

1. **query planner**   -> :func:`make_plan` (deterministik default, ``llm`` opsional)
2. **sufficiency score** -> :func:`evidence_sufficiency`
3. **retry bounded**   -> :func:`run_adaptive_retrieval`
4. **claim verifier**  -> :func:`verify_claims` (+ :func:`build_verifier_instruction`)

Ambang ``sufficiency_threshold`` dan ``claim_overlap_threshold`` bersifat
heuristik; kalibrasi di split **dev**, bukan test (lihat docs/project.md).
"""

from __future__ import annotations

import hashlib
import re
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence

from siram.generation.config import AdaptiveConfig, GenerationConfig
from siram.generation.entities import (
    EntityLexicon,
    QueryEntity,
    entity_coverage,
    entity_subqueries,
    extract_entities,
)
from siram.generation.rag import RetrievedPassage, build_context, _quote_supported
from siram.generation.schema import extract_json_object
from siram.retrieval.api import restrict_filters_to_query
from siram.retrieval.query_filters import resolve_query_filters

# ---------------------------------------------------------------- query planner

PLANNER_SYSTEM = (
    "Anda merancang rencana pencarian untuk sistem RAG RPS akademik. "
    "Kembalikan HANYA satu objek JSON: "
    '{"subqueries": ["...", "..."], "filters": {"prodi": "...", "kode_fakultas": "..."}}. '
    "Pecah pertanyaan majemuk menjadi sub-pertanyaan yang mandiri (maks beberapa). "
    "JANGAN memecah nama mata kuliah atau nama prodi walau mengandung kata 'dan' (contoh: "
    "'Akuntansi Pengantar dan Pajak' adalah dua mata kuliah hanya bila pertanyaan membandingkan keduanya; "
    "'Ilmu Hukum dan Kenegaraan' bisa satu nama). Salin nama persis seperti di pertanyaan. "
    "Bila pertanyaan hanya tentang satu hal, kembalikan satu subquery yang sama dengan pertanyaan. "
    "Isi filters HANYA dengan nilai yang benar-benar disebut di pertanyaan; kosongkan bila ragu."
)
PLANNER_USER = "Pertanyaan: {query}"

_CLAUSE_SPLIT = re.compile(r"\s+dan\s+|\s+serta\s+|;|\?|\n", re.IGNORECASE)
_WORD = re.compile(r"[^a-z0-9]+")
STOPWORDS = frozenset(
    {
        "yang", "untuk", "dengan", "pada", "dari", "adalah", "dalam", "akan",
        "tidak", "atau", "dan", "ini", "itu", "apa", "serta", "agar", "agar",
        "adakah", "apakah", "bagaimana", "the", "and", "for", "with",
    }
)


@dataclass
class QueryPlan:
    subqueries: List[str]
    filters: Optional[Dict[str, Any]]
    planner: str
    prompt_fingerprint: str = ""
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_s: float = 0.0
    # 5.2: filter per subquery (sejajar dengan ``subqueries``) dan entitas yang dikenali di query asli.
    subquery_filters: List[Optional[Dict[str, Any]]] = field(default_factory=list)
    entities: List[QueryEntity] = field(default_factory=list)

    def filters_for(self, index: int) -> Optional[Dict[str, Any]]:
        if 0 <= index < len(self.subquery_filters):
            return self.subquery_filters[index]
        return self.filters


def planner_prompt_fingerprint() -> str:
    blob = f"{PLANNER_SYSTEM}\n{PLANNER_USER}".encode("utf-8")
    return hashlib.sha256(blob).hexdigest()


def deterministic_subqueries(query: str, max_subqueries: int = 2) -> List[str]:
    """Pecah query majemuk tanpa panggilan model; selalu mempertahankan query asli."""
    base = " ".join(str(query).split()).strip()
    if not base:
        return []
    parts: List[str] = [base]
    for raw in _CLAUSE_SPLIT.split(base):
        candidate = " ".join(raw.split()).strip(" ,.")
        if len(candidate.split()) >= 3 and candidate.casefold() not in {p.casefold() for p in parts}:
            parts.append(candidate)
    return parts[: max(1, int(max_subqueries))]


def _subquery_filters(
    subqueries: Sequence[str], filters: Optional[Dict[str, Any]], enabled: bool
) -> List[Optional[Dict[str, Any]]]:
    """Filter per subquery: dari teks subquery sendiri, jatuh ke filter query asli bila tidak ada isyarat."""
    out: List[Optional[Dict[str, Any]]] = []
    for index, sub in enumerate(subqueries):
        if index == 0:
            out.append(filters)
        else:
            out.append((resolve_query_filters(sub, enabled=enabled) if enabled else None) or filters)
    return out


def make_plan(
    query: str,
    filters: Optional[Dict[str, Any]],
    adaptive: AdaptiveConfig,
    config: GenerationConfig,
    client: Optional[Any] = None,
    lexicon: Optional[EntityLexicon] = None,
) -> QueryPlan:
    entities = extract_entities(query, lexicon)
    enabled = bool(config.retrieval.use_query_filters)
    if adaptive.planner == "llm" and client is not None:
        try:
            plan = _plan_with_llm(client, config, query, filters, adaptive.max_subqueries)
            plan.entities = entities
            plan.subquery_filters = _subquery_filters(plan.subqueries, filters, enabled)
            return plan
        except Exception:  # noqa: BLE001 - planner LLM gagal -> fallback ke planner entitas
            pass
    if adaptive.planner == "none":
        # A6 (kebijakan tetap): tanpa pemecahan; query asli saja.
        subs = [" ".join(str(query).split())]
        name = "none"
    elif adaptive.planner == "deterministic":
        subs = deterministic_subqueries(query, adaptive.max_subqueries)
        name = "deterministic"
    else:
        subs = entity_subqueries(query, entities, adaptive.max_subqueries) or [query]
        name = "entity"
    return QueryPlan(
        subqueries=subs,
        filters=filters,
        planner=name,
        subquery_filters=_subquery_filters(subs, filters, enabled),
        entities=entities,
    )


def _plan_with_llm(
    client: Any,
    config: GenerationConfig,
    query: str,
    filters: Optional[Dict[str, Any]],
    max_subqueries: int,
) -> QueryPlan:
    messages = [
        {"role": "system", "content": PLANNER_SYSTEM},
        {"role": "user", "content": PLANNER_USER.format(query=query)},
    ]
    t0 = time.perf_counter()
    result = client.chat(
        messages,
        options=config.sampling.to_options(),
        json_mode=True,
        think=False,
        keep_alive=config.keep_alive,
        model=config.model,
    )
    total_s = time.perf_counter() - t0
    obj = extract_json_object(result.content)
    if not isinstance(obj, dict):
        raise ValueError("planner LLM tidak mengembalikan objek JSON")
    subqueries = [str(s).strip() for s in (obj.get("subqueries") or []) if str(s).strip()]
    if not subqueries:
        raise ValueError("planner LLM tidak mengembalikan subqueries")
    raw_filters = obj.get("filters") if isinstance(obj.get("filters"), dict) else filters
    clamped = restrict_filters_to_query(raw_filters, query)
    ordered = [" ".join(str(query).split())]
    for sub in subqueries:
        if sub.casefold() not in {o.casefold() for o in ordered}:
            ordered.append(sub)
    return QueryPlan(
        subqueries=ordered[: max(1, int(max_subqueries))],
        filters=clamped,
        planner="llm",
        prompt_fingerprint=planner_prompt_fingerprint(),
        prompt_tokens=int(result.prompt_tokens or 0),
        completion_tokens=int(result.completion_tokens or 0),
        total_s=total_s,
    )


# ------------------------------------------------------------ sufficiency score

def _terms(text: str) -> List[str]:
    return [t for t in _WORD.split(str(text).casefold()) if len(t) >= 4 and t not in STOPWORDS]


def evidence_sufficiency(
    passages: Sequence[RetrievedPassage],
    query: str,
    top_k: int = 5,
) -> float:
    """Proxy kecukupan bukti (0..1): cakupan term query + keragaman dokumen.

    Tidak memakai skor mentah retrieval karena skalanya berbeda antar-mode
    (cosine vs logit reranker).
    """
    if not passages:
        return 0.0
    query_terms = set(_terms(query))
    passage_terms: set = set()
    for passage in passages:
        passage_terms.update(_terms(passage.text))
    coverage = (len(query_terms & passage_terms) / len(query_terms)) if query_terms else 0.0
    keys = {(p.doc_id, p.section) for p in passages if p.doc_id}
    diversity = len(keys) / len(passages) if passages else 0.0
    return round(0.7 * coverage + 0.3 * diversity, 4)


def calibrated_sufficiency(
    passages: Sequence[RetrievedPassage],
    entities: Sequence[QueryEntity],
    *,
    rerank_weight: float = 0.6,
    top_n: int = 2,
) -> Dict[str, Any]:
    """Skor kecukupan terkalibrasi (0..1) = bobot * rerata ``rerank_prob`` top-N + (1-bobot) * cakupan entitas.

    ``rerank_prob`` berasal dari reranker (skala sama antar-query). Tanpa ``rerank_prob`` dipakai ``score``
    yang dipotong ke [0,1]. Cakupan entitas = bagian entitas query (MK/prodi/kode) yang punya passage.
    """
    if not passages:
        return {"score": 0.0, "mean_top_rerank_prob": 0.0, "entity_coverage": 0.0, "entities": len(entities)}
    ordered = sorted(passages, key=lambda p: p.score, reverse=True)[: max(1, int(top_n))]
    probs = [
        float(p.rerank_prob) if p.rerank_prob is not None else min(1.0, max(0.0, float(p.score)))
        for p in ordered
    ]
    mean_prob = sum(probs) / len(probs)
    coverage, covered, total = entity_coverage(entities, passages)
    weight = min(1.0, max(0.0, float(rerank_weight)))
    return {
        "score": round(weight * mean_prob + (1.0 - weight) * coverage, 4),
        "mean_top_rerank_prob": round(mean_prob, 4),
        "entity_coverage": coverage,
        "entities": total,
        "entities_covered": covered,
    }


# ----------------------------------------------------------------- claim verifier

@dataclass
class VerificationResult:
    n_claims: int
    n_claims_verified: int
    unsupported_claims: List[str]
    verifier_passed: bool
    n_verified_citations: int


def _overlap(tokens_a: set, tokens_b: Sequence[str]) -> float:
    if not tokens_a:
        return 0.0
    return len(tokens_a & set(tokens_b)) / len(tokens_a)


def verify_claims(
    parsed: Optional[Dict[str, Any]],
    passages: Sequence[RetrievedPassage],
    overlap_threshold: float = 0.5,
) -> VerificationResult:
    """Verifikasi tiap klaim terhadap passage yang sitasinya lolos kutipan verbatim."""
    if not isinstance(parsed, dict):
        return VerificationResult(0, 0, [], False, 0)

    claims = [str(c).strip() for c in (parsed.get("claims") or []) if str(c).strip()]
    by_key: Dict[tuple, List[RetrievedPassage]] = {}
    for passage in passages:
        by_key.setdefault((passage.doc_id, passage.section), []).append(passage)
    verified_passages: List[RetrievedPassage] = []
    n_verified_citations = 0
    for citation in parsed.get("citations") or []:
        if not isinstance(citation, dict):
            continue
        quote = str(citation.get("quote") or "")
        if not quote:
            continue
        candidates = by_key.get((str(citation.get("doc_id", "")), str(citation.get("section", ""))), [])
        matched = next(
            (candidate for candidate in candidates if _quote_supported(quote, candidate.text)),
            None,
        )
        if matched is not None:
            n_verified_citations += 1
            verified_passages.append(matched)

    unsupported: List[str] = []
    n_verified = 0
    for claim in claims:
        claim_tokens = set(_terms(claim))
        supported = any(
            _overlap(claim_tokens, _terms(passage.text)) >= overlap_threshold
            for passage in verified_passages
        )
        if supported:
            n_verified += 1
        else:
            unsupported.append(claim)

    if claims:
        passed = n_verified == len(claims) and n_verified_citations > 0
    else:
        passed = n_verified_citations > 0
    return VerificationResult(len(claims), n_verified, unsupported, passed, n_verified_citations)


def build_verifier_instruction(unsupported_claims: Sequence[str]) -> str:
    detail = "; ".join(str(c) for c in list(unsupported_claims)[:5]) or "klaim tanpa sitasi terverifikasi"
    return (
        "Verifikasi menemukan klaim yang belum memiliki kutipan verbatim: "
        f"{detail}. Kirim ulang HANYA satu objek JSON. "
        "Pertahankan `answer` dan klaim yang memang didukung passage; jangan mengosongkan "
        "`answer` bila ada passage relevan. Untuk setiap klaim, tambahkan atau perbaiki "
        "`citations[].quote` agar berupa potongan VERBATIM dari passage yang dikutip, dan "
        "isi `citations[].doc_id` dengan penanda passage (S1, S2, ...). "
        "Abstain (answer=\"\" dan abstain_reason terisi) hanya bila benar-benar tidak ada "
        "passage yang mendukung jawaban."
    )


# --------------------------------------------------------------- adaptive retry

@dataclass
class AdaptiveRetrievalResult:
    passages: List[RetrievedPassage]
    filters: Optional[Dict[str, Any]]
    context: str
    retrieval_s: float
    attempts: int
    sufficiency_scores: List[float]
    n_subqueries: int
    plan: QueryPlan
    # 5.2: jejak per percobaan (untuk kalibrasi dan trace): doc_id top-k dan fitur skor kecukupan.
    attempt_doc_ids: List[List[str]] = field(default_factory=list)
    attempt_features: List[Dict[str, Any]] = field(default_factory=list)

    @property
    def sufficiency_gain(self) -> float:
        if len(self.sufficiency_scores) < 2:
            return 0.0
        return round(self.sufficiency_scores[-1] - self.sufficiency_scores[0], 4)


def _rerank(merged: Dict[str, RetrievedPassage], top_k: int) -> List[RetrievedPassage]:
    ordered = sorted(merged.values(), key=lambda p: (p.score, -p.rank), reverse=True)[:top_k]
    for index, passage in enumerate(ordered, start=1):
        passage.marker = f"S{index}"
        passage.rank = index
    return ordered


def run_adaptive_retrieval(
    retriever: Any,
    config: GenerationConfig,
    query: str,
    client: Optional[Any] = None,
    force_max_attempts: bool = False,
) -> AdaptiveRetrievalResult:
    """Retrieve dengan retry terbatas sampai skor kecukupan bukti tercapai.

    ``force_max_attempts`` hanya untuk probe kalibrasi: selalu menjalankan semua percobaan supaya
    hasil sebelum/sesudah retry bisa dibandingkan untuk tiap ambang tanpa mengulang retrieval.
    """
    retrieval = config.retrieval
    adaptive = config.adaptive
    # Filter hanya dari teks query (P2); record benchmark tidak pernah dilihat.
    filters = resolve_query_filters(query, enabled=retrieval.use_query_filters)
    lexicon = getattr(retriever, "entity_lexicon", None)
    plan = make_plan(query, filters, adaptive, config, client=client, lexicon=lexicon)

    relaxed = False
    top_k = int(retrieval.top_k)
    merged: Dict[str, RetrievedPassage] = {}
    scores: List[float] = []
    snapshots: List[List[str]] = []
    features: List[Dict[str, Any]] = []
    attempts = 0
    retrieval_s = 0.0
    max_attempts = max(1, int(adaptive.max_retrieval_retries) + 1)

    for attempt in range(1, max_attempts + 1):
        t0 = time.perf_counter()
        for index, subquery in enumerate(plan.subqueries):
            active = None if relaxed else plan.filters_for(index)
            for passage in retriever.retrieve(subquery, filters=active, top_k=top_k):
                key = passage.merge_key
                current = merged.get(key)
                # Gabung dengan skor tertinggi (bukan yang pertama terlihat) agar retry tidak menurunkan skor.
                if current is None or passage.score > current.score:
                    merged[key] = passage
        retrieval_s += time.perf_counter() - t0

        scored = _rerank(merged, top_k)
        if adaptive.sufficiency == "legacy":
            feature = {"score": evidence_sufficiency(scored, query, top_k=top_k)}
        else:
            feature = calibrated_sufficiency(
                scored,
                plan.entities,
                rerank_weight=adaptive.sufficiency_rerank_weight,
                top_n=adaptive.sufficiency_top_n,
            )
        score = float(feature["score"])
        scores.append(score)
        features.append(feature)
        snapshots.append([p.doc_id for p in _top_slice(scored, int(retrieval.top_k))])
        attempts = attempt
        if attempt >= max_attempts:
            break
        if score >= adaptive.sufficiency_threshold and not force_max_attempts:
            break
        top_k = min(top_k * int(adaptive.widen_factor), 50)
        if adaptive.relax_filters_on_retry:
            relaxed = True

    passages = _rerank(merged, int(retrieval.top_k))
    context = build_context(
        passages, retrieval.max_chars_per_passage, retrieval.max_chars_per_parent
    )
    return AdaptiveRetrievalResult(
        passages=passages,
        filters=None if relaxed else plan.filters,
        context=context,
        retrieval_s=retrieval_s,
        attempts=attempts,
        sufficiency_scores=scores,
        n_subqueries=len(plan.subqueries),
        plan=plan,
        attempt_doc_ids=snapshots,
        attempt_features=features,
    )


def _top_slice(passages: Sequence[RetrievedPassage], k: int) -> List[RetrievedPassage]:
    return list(passages)[: max(1, int(k))]


# ------------------------------------------------------------------- reporting

def summarize_adaptive(rows: Sequence[Dict[str, Any]], adaptive: AdaptiveConfig) -> Dict[str, Any]:
    """Agregat manifest B4: retry benefit, failure, dan biaya tambahan."""
    n = len(rows)
    attempts = [int(row.get("retrieval_attempts") or 1) for row in rows]
    gains: List[float] = []
    for row in rows:
        scores = row.get("sufficiency_scores") or []
        gains.append(float(scores[-1]) - float(scores[0]) if len(scores) >= 2 else 0.0)
    unsupported = [len(row.get("unsupported_claims") or []) for row in rows]
    verifier_rows = [row for row in rows if "verifier_passed" in row]

    def _mean(values: Sequence[float]) -> float:
        return round(sum(values) / n, 4) if n else 0.0

    nli_rows = [row["verifier"] for row in rows if isinstance(row.get("verifier"), dict)]
    n_nli_claims = sum(len(v.get("claims") or []) for v in nli_rows)
    n_nli_supported = sum(sum(1 for c in (v.get("claims") or []) if c.get("supported")) for v in nli_rows)
    nli_summary = {
        "n_items_verified": len(nli_rows),
        "n_items_skipped_abstain": sum(1 for row in rows if row.get("verifier_skipped")),
        "n_claims_judged": n_nli_claims,
        "n_claims_supported": n_nli_supported,
        "n_answers_pruned": sum(1 for v in nli_rows if v.get("answer_pruned")),
        "n_quotes_trimmed": sum(int(v.get("quotes_trimmed") or 0) for v in nli_rows),
        "n_attribution_rejected": sum(int(v.get("attribution_rejected") or 0) for v in nli_rows),
    }
    return {
        **adaptive.as_dict(),
        "nli_summary": nli_summary if nli_rows or adaptive.verifier == "nli" else None,
        "planner_prompt_fingerprint": planner_prompt_fingerprint(),
        "n_items": n,
        "retry_rate": round(sum(1 for a in attempts if a > 1) / n, 4) if n else 0.0,
        "split_rate": round(sum(1 for row in rows if int(row.get("n_subqueries") or 1) > 1) / n, 4) if n else 0.0,
        "mean_attempts": round(sum(attempts) / n, 3) if n else 0.0,
        "mean_sufficiency_gain": _mean(gains),
        "retry_benefit_rate": round(sum(1 for g in gains if g > 0) / n, 4) if n else 0.0,
        "unsupported_claim_rate": _mean(unsupported),
        "verifier_pass_rate": (
            round(sum(1 for row in verifier_rows if row.get("verifier_passed")) / len(verifier_rows), 4)
            if verifier_rows
            else None
        ),
        "n_verifier_abstained": sum(1 for row in rows if row.get("verifier_abstained")),
        "adaptive_repairs_total": sum(int(row.get("adaptive_repairs") or 0) for row in rows),
    }
