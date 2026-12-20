"""Runner eksperimen generasi B0-B6 (fokus B0/B1) pada benchmark terkunci.

Setiap run menghasilkan:
- ``items.jsonl``  : satu baris per query (raw output, output terparse, token, latency);
- ``manifest.json``: bukti reproducibility (model+digest, prompt+hash, hash benchmark,
  split, seed, sampling, commit, agregat token/latency).

Runner tidak melakukan evaluasi metrik; itu tugas ``siram eval-answer``.
"""

from __future__ import annotations

import hashlib
import json
import time
from dataclasses import dataclass, replace
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence

from siram.generation.client import (
    ChatResult,
    GenerationError,
    make_client,
    summarize_latency,
)
from siram.generation.config import (
    GenerationConfig,
    allows_citations,
    prompt_id_for,
    requires_retrieval,
    resolve_config_name,
    split_path,
    uses_adaptive,
)
from siram.generation.fewshot import (
    assert_fewshot_set_valid,
    build_fewshot_examples,
    describe_examples,
    load_fewshot_set,
    load_split_records,
)
from siram.generation.prompts import build_messages, get_prompt, prompt_metadata
from siram.generation.nli import NLIScorer, verify_with_nli
from siram.generation.rag import RagRetriever, _quote_supported, build_context, rewrite_citations
from siram.generation.adaptive import (
    build_verifier_instruction,
    run_adaptive_retrieval,
    summarize_adaptive,
    verify_claims,
)
from siram.retrieval.query_filters import resolve_query_filters
from siram.generation.schema import (
    coerce_output,
    contract_json_schema,
    extract_json_object,
    repair_instruction,
)
from siram.io_utils import compute_file_sha256, read_jsonl, write_json, write_jsonl
from siram.reproducibility import build_run_manifest

RESULT_SCHEMA_VERSION = "1.0"


@dataclass
class RunSummary:
    config: str
    split: str
    run_index: int
    seed: int
    items_path: Path
    manifest_path: Path
    n_items: int
    n_valid: int
    n_invalid: int
    n_abstain: int
    mean_latency_s: float
    run_manifest_path: Optional[Path] = None

    def as_dict(self) -> Dict[str, Any]:
        return {
            "config": self.config,
            "split": self.split,
            "run_index": self.run_index,
            "seed": self.seed,
            "items_path": str(self.items_path),
            "manifest_path": str(self.manifest_path),
            "run_manifest_path": str(self.run_manifest_path) if self.run_manifest_path else "",
            "n_items": self.n_items,
            "n_valid": self.n_valid,
            "n_invalid": self.n_invalid,
            "n_abstain": self.n_abstain,
            "mean_latency_s": round(self.mean_latency_s, 4),
        }


def _git_commit(repo_root: Optional[Path] = None) -> str:
    """Commit hash singkat (opsional; kosong bila bukan repo git)."""
    root = Path(repo_root) if repo_root else Path.cwd()
    head = root / ".git" / "HEAD"
    try:
        ref = head.read_text(encoding="utf-8").strip()
        if ref.startswith("ref:"):
            ref_path = root / ".git" / ref.split(" ", 1)[1]
            return ref_path.read_text(encoding="utf-8").strip()[:12]
        return ref[:12]
    except Exception:
        return ""


def _messages_fingerprint(messages: Sequence[Dict[str, str]]) -> str:
    blob = json.dumps(messages, ensure_ascii=False, sort_keys=True).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()


def _parse_once(
    content: str,
    allow_citations: bool,
    citation_rewriter=None,
):
    """Parse output mentah; opsional menulis ulang sitasi (penanda -> doc_id/section)."""
    obj = extract_json_object(content)
    if obj is None:
        return (
            None,
            ["output bukan JSON objek yang valid"],
            {"json_found": False, "warnings": [], "citation_problems": []},
            [],
        )
    accepted: List[Dict[str, Any]] = []
    citation_problems: List[str] = []
    if citation_rewriter is not None:
        obj, accepted, citation_problems = citation_rewriter(obj)
    output, errors, warnings = coerce_output(obj, allow_citations=allow_citations)
    if not allow_citations:
        accepted = []
    if output is not None and not str(output.answer).strip() and output.citations:
        warnings = list(warnings) + ["sitasi dibuang karena answer kosong (tidak konsisten)."]
        output.citations = []
        accepted = []
    meta = {
        "json_found": True,
        "warnings": list(warnings),
        "citation_problems": list(citation_problems),
    }
    return output, errors, meta, accepted


def _call_with_repair(
    client: Any,
    messages: List[Dict[str, str]],
    config: GenerationConfig,
    json_mode: bool,
    allow_citations: bool,
    citation_rewriter=None,
) -> Dict[str, Any]:
    """Panggil model, parse, dan lakukan satu kali perbaikan bila output tidak valid."""
    first: ChatResult = client.chat(
        messages,
        options=config.sampling.to_options(),
        json_mode=json_mode,
        think=config.think,
        keep_alive=config.keep_alive,
        model=config.model,
    )
    output, errors, meta, accepted = _parse_once(first.content, allow_citations, citation_rewriter)
    repair_result: Optional[ChatResult] = None
    citation_problems = list(meta.get("citation_problems", []))

    attempts = max(0, int(config.max_repair_attempts))
    # Repair dipicu galat skema ATAU masalah sitasi (penanda tak dikenal / kutipan tidak verbatim).
    # Masalah sitasi hanya relevan bila konfigurasi mengizinkan sitasi.
    first_citation_problems = list(citation_problems) if (allow_citations and citation_rewriter) else []
    first_truncated = first.finish_reason == "length"
    trigger = "errors" if errors else ("citation_problems" if first_citation_problems else "")
    if errors and first_truncated:
        trigger = "truncated"
    repair_adopted = False
    if trigger and attempts > 0:
        repair_messages = list(messages)
        repair_messages.append({"role": "assistant", "content": first.content})
        repair_messages.append(
            {
                "role": "user",
                "content": repair_instruction(
                    errors, first_citation_problems, truncated=bool(errors and first_truncated)
                ),
            }
        )
        repair_result = client.chat(
            repair_messages,
            options=config.sampling.to_options(),
            json_mode=json_mode,
            think=config.think,
            keep_alive=config.keep_alive,
            model=config.model,
        )
        repair_output, repair_errors, repair_meta, repair_accepted = _parse_once(
            repair_result.content, allow_citations, citation_rewriter
        )
        repair_citation_problems = list(repair_meta.get("citation_problems", []))
        # Perbaikan hanya dipakai bila valid dan (jawaban semula tidak valid, atau sitasinya
        # benar-benar berkurang); repair tidak boleh memperburuk jawaban yang sudah valid.
        improves = bool(errors) or len(repair_citation_problems) < len(first_citation_problems)
        if not repair_errors and repair_output is not None and improves:
            output = repair_output
            errors = []
            meta = repair_meta
            accepted = repair_accepted
            citation_problems = repair_citation_problems
            repair_adopted = True

    prompt_tokens = first.prompt_tokens + (repair_result.prompt_tokens if repair_result else 0)
    completion_tokens = first.completion_tokens + (repair_result.completion_tokens if repair_result else 0)
    total_s = first.total_s + (repair_result.total_s if repair_result else 0.0)
    eval_s = first.eval_s + (repair_result.eval_s if repair_result else 0.0)
    calls = [first] + ([repair_result] if repair_result else [])
    finish_reasons = [call.finish_reason for call in calls]
    output_truncated = any(reason == "length" for reason in finish_reasons)
    warnings_out = list(meta.get("warnings", []))
    if output_truncated:
        warnings_out.append("keluaran terpotong batas token (finish_reason=length); JSON bisa tidak lengkap.")

    return {
        "raw_output": first.content,
        "raw_output_repair": repair_result.content if repair_result else "",
        "parsed": output.as_dict() if output is not None else None,
        "valid": bool(output is not None and not errors),
        "errors": errors,
        "warnings": warnings_out,
        "citation_problems": citation_problems,
        # Pengaman konteks (3.3): dicatat per panggilan, diagregasi per item.
        "finish_reasons": finish_reasons,
        "output_truncated": output_truncated,
        "prompt_truncated": any(call.prompt_truncated for call in calls),
        "json_unenforced": any(call.json_unenforced for call in calls),
        "max_call_tokens": max(call.prompt_tokens + call.completion_tokens for call in calls),
        "n_citations_accepted": len(accepted),
        "n_citations_verified": sum(1 for c in accepted if c.get("quote_verified")),
        "json_found": bool(meta.get("json_found", False)),
        "repaired": repair_adopted,
        "repair_attempted": repair_result is not None,
        "repair_trigger": trigger if repair_result is not None else "",
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "total_s": total_s,
        "eval_s": eval_s,
        "tokens_per_second": round(completion_tokens / eval_s, 3) if eval_s > 0 else 0.0,
        "model": first.model,
        "digest": first.digest,
    }


def _apply_verifier(
    outcome: Dict[str, Any],
    *,
    passages: Sequence[Any],
    messages: List[Dict[str, str]],
    run_cfg: GenerationConfig,
    client: Any,
    allow_citations: bool,
    citation_rewriter=None,
    nli_scorer: Optional[NLIScorer] = None,
) -> Dict[str, Any]:
    """Verifikasi klaim B4 + satu repair terbatas + abstain bila tetap gagal."""
    adaptive = run_cfg.adaptive
    if not adaptive.use_verifier:
        return outcome
    if adaptive.verifier == "nli":
        if nli_scorer is None:
            raise GenerationError(
                "adaptive.verifier='nli' butuh penilai NLI (argumen `nli_scorer`); "
                "gunakan --verifier lexical untuk verifier leksikal lama."
            )
        return _apply_nli_verifier(
            outcome,
            passages=passages,
            messages=messages,
            run_cfg=run_cfg,
            client=client,
            allow_citations=allow_citations,
            citation_rewriter=citation_rewriter,
            nli_scorer=nli_scorer,
        )

    verification = verify_claims(outcome.get("parsed"), passages, adaptive.claim_overlap_threshold)

    if (
        not verification.verifier_passed
        and adaptive.max_verify_repairs > 0
        and outcome.get("valid")
    ):
        repair_messages = list(messages)
        repair_messages.append(
            {"role": "assistant", "content": str(outcome.get("raw_output") or "")}
        )
        repair_messages.append(
            {
                "role": "user",
                "content": build_verifier_instruction(verification.unsupported_claims),
            }
        )
        try:
            repaired = _call_with_repair(
                client,
                repair_messages,
                run_cfg,
                json_mode=run_cfg.json_mode,
                allow_citations=allow_citations,
                citation_rewriter=citation_rewriter,
            )
        except GenerationError:
            repaired = None
        if repaired is not None and repaired.get("valid"):
            for key in ("prompt_tokens", "completion_tokens"):
                repaired[key] = int(repaired.get(key) or 0) + int(outcome.get(key) or 0)
            for key in ("total_s", "eval_s"):
                repaired[key] = float(repaired.get(key) or 0.0) + float(outcome.get(key) or 0.0)
            repaired["tokens_per_second"] = (
                round(repaired["completion_tokens"] / repaired["eval_s"], 3)
                if repaired["eval_s"] > 0
                else 0.0
            )
            repaired["adaptive_repairs"] = 1
            repaired["finish_reasons"] = list(outcome.get("finish_reasons") or []) + list(repaired.get("finish_reasons") or [])
            repaired["output_truncated"] = bool(outcome.get("output_truncated") or repaired.get("output_truncated"))
            repaired["prompt_truncated"] = bool(outcome.get("prompt_truncated") or repaired.get("prompt_truncated"))
            repaired["json_unenforced"] = bool(outcome.get("json_unenforced") or repaired.get("json_unenforced"))
            repaired["max_call_tokens"] = max(int(outcome.get("max_call_tokens") or 0), int(repaired.get("max_call_tokens") or 0))
            outcome = repaired
            verification = verify_claims(
                outcome.get("parsed"), passages, adaptive.claim_overlap_threshold
            )

    outcome["n_claims"] = verification.n_claims
    outcome["n_claims_verified"] = verification.n_claims_verified
    outcome["unsupported_claims"] = verification.unsupported_claims
    outcome["verifier_passed"] = verification.verifier_passed
    outcome.setdefault("adaptive_repairs", 0)

    if not verification.verifier_passed and adaptive.force_abstain_on_fail:
        parsed = outcome.get("parsed")
        if isinstance(parsed, dict):
            parsed = dict(parsed)
            parsed["answer"] = ""
            parsed["abstain_reason"] = (
                str(parsed.get("abstain_reason") or "").strip()
                or "verifier: tidak ada klaim yang didukung sitasi terverifikasi"
            )
            parsed["verdict"] = "unknown"
            parsed["citations"] = []
            outcome["parsed"] = parsed
            outcome["n_citations_accepted"] = 0
            outcome["n_citations_verified"] = 0
            outcome["verifier_abstained"] = True
    return outcome


def _nli_verify_outcome(outcome: Dict[str, Any], passages: Sequence[Any], adaptive: Any, nli_scorer: NLIScorer):
    return verify_with_nli(
        outcome.get("parsed"),
        passages,
        nli_scorer,
        quote_checker=_quote_supported,
        threshold=adaptive.nli_threshold,
        top_windows=adaptive.nli_top_windows,
        window_sentences=adaptive.nli_window_sentences,
        prune_answer=adaptive.prune_answer,
        max_quote_chars=adaptive.max_quote_chars,
        check_attribution_enabled=bool(getattr(adaptive, "check_attribution", False)),
    )


def _apply_nli_verifier(
    outcome: Dict[str, Any],
    *,
    passages: Sequence[Any],
    messages: List[Dict[str, str]],
    run_cfg: GenerationConfig,
    client: Any,
    allow_citations: bool,
    citation_rewriter,
    nli_scorer: NLIScorer,
) -> Dict[str, Any]:
    """Verifier NLI (P9): pangkas selektif; repair 1x HANYA bila 0 unit didukung; jangan repair abstain."""
    adaptive = run_cfg.adaptive
    parsed = outcome.get("parsed")
    outcome.setdefault("adaptive_repairs", 0)
    if not isinstance(parsed, dict) or not str(parsed.get("answer") or "").strip():
        # P9(b): output yang sudah abstain/tidak valid tidak diverifikasi dan tidak di-repair.
        outcome["verifier_passed"] = True
        outcome["verifier_skipped"] = "already_abstained" if isinstance(parsed, dict) else "no_parsed_output"
        outcome["n_claims"] = outcome["n_claims_verified"] = 0
        outcome["unsupported_claims"] = []
        return outcome

    verification = _nli_verify_outcome(outcome, passages, adaptive, nli_scorer)

    if (
        not verification.verifier_passed
        and adaptive.max_verify_repairs > 0
        and outcome.get("valid")
    ):
        # P9(c): kirim output ter-parse TERBARU (bukan raw_output yang mungkin terpotong).
        repair_messages = list(messages)
        repair_messages.append(
            {"role": "assistant", "content": json.dumps(parsed, ensure_ascii=False)}
        )
        repair_messages.append(
            {"role": "user", "content": build_verifier_instruction(verification.unsupported_claims)}
        )
        try:
            repaired = _call_with_repair(
                client,
                repair_messages,
                run_cfg,
                json_mode=run_cfg.json_mode,
                allow_citations=allow_citations,
                citation_rewriter=citation_rewriter,
            )
        except GenerationError:
            repaired = None
        if repaired is not None and repaired.get("valid") and isinstance(repaired.get("parsed"), dict):
            for key in ("prompt_tokens", "completion_tokens"):
                repaired[key] = int(repaired.get(key) or 0) + int(outcome.get(key) or 0)
            for key in ("total_s", "eval_s"):
                repaired[key] = float(repaired.get(key) or 0.0) + float(outcome.get(key) or 0.0)
            repaired["tokens_per_second"] = (
                round(repaired["completion_tokens"] / repaired["eval_s"], 3) if repaired["eval_s"] > 0 else 0.0
            )
            repaired["adaptive_repairs"] = 1
            repaired["finish_reasons"] = list(outcome.get("finish_reasons") or []) + list(repaired.get("finish_reasons") or [])
            for flag in ("output_truncated", "prompt_truncated", "json_unenforced"):
                repaired[flag] = bool(outcome.get(flag) or repaired.get(flag))
            repaired["max_call_tokens"] = max(
                int(outcome.get("max_call_tokens") or 0), int(repaired.get("max_call_tokens") or 0)
            )
            outcome = repaired
            parsed = outcome.get("parsed")
            verification = _nli_verify_outcome(outcome, passages, adaptive, nli_scorer)

    outcome["n_claims"] = verification.n_claims
    outcome["n_claims_verified"] = verification.n_claims_supported
    outcome["unsupported_claims"] = verification.unsupported_claims
    outcome["verifier_passed"] = verification.verifier_passed
    outcome["verifier"] = {
        "kind": "nli",
        "model": adaptive.nli_model,
        "threshold": adaptive.nli_threshold,
        "premise_scope": verification.premise_scope,
        "n_premise_texts": verification.n_premise_texts,
        "claims": [j.as_dict() for j in verification.claims],
        "sentences": [j.as_dict() for j in verification.sentences],
        "n_sentences": verification.n_sentences,
        "n_sentences_supported": verification.n_sentences_supported,
        "quotes_trimmed": verification.quotes_trimmed,
        "attribution_rejected": verification.attribution_rejected,
        "answer_pruned": verification.answer_pruned,
        "answer_prune_skipped": verification.answer_prune_skipped,
    }
    outcome.setdefault("adaptive_repairs", 0)

    if verification.verifier_passed and verification.pruned is not None:
        outcome["parsed"] = verification.pruned
    elif not verification.verifier_passed and adaptive.force_abstain_on_fail and isinstance(outcome.get("parsed"), dict):
        abstained = dict(outcome["parsed"])
        abstained["answer"] = ""
        abstained["claims"] = []
        abstained["abstain_reason"] = (
            str(abstained.get("abstain_reason") or "").strip()
            or "verifier NLI: tidak ada klaim yang didukung passage"
        )
        abstained["verdict"] = "unknown"
        abstained["citations"] = []
        outcome["parsed"] = abstained
        outcome["n_citations_accepted"] = 0
        outcome["n_citations_verified"] = 0
        outcome["verifier_abstained"] = True
    return outcome


def _safe_server_info(client: Any) -> Dict[str, Any]:
    """Identitas server untuk manifest; tidak pernah menggagalkan run."""
    getter = getattr(client, "server_info", None)
    if getter is None:
        return {}
    try:
        return dict(getter())
    except Exception as exc:  # noqa: BLE001 - informasi tambahan saja
        return {"error": str(exc)[:200]}


def _resolve_context_limit(client: Any, cfg: GenerationConfig) -> "tuple[int, str]":
    """Batas konteks untuk pengaman: ``num_ctx`` konfigurasi, dikecilkan bila server melaporkan lebih kecil.

    vLLM melaporkan ``max_model_len`` lewat ``/v1/models``; Ollama dan server PEFT menerima ``num_ctx``
    per permintaan sehingga batasnya adalah nilai konfigurasi.
    """
    limit = int(cfg.sampling.num_ctx)
    getter = getattr(client, "server_context_limit", None)
    if getter is not None:
        try:
            server_limit = getter(cfg.model)
        except Exception:  # noqa: BLE001 - server tidak melaporkan
            server_limit = None
        if server_limit and int(server_limit) < limit:
            return int(server_limit), "server_max_model_len"
    return limit, "config_num_ctx"


def run_generation(
    config_name: str,
    split: str = "test",
    runs: int = 3,
    limit: Optional[int] = None,
    resume: bool = False,
    generation_config: Optional[GenerationConfig] = None,
    client: Optional[Any] = None,
    benchmark_dir: Optional[Path] = None,
    results_dir: Optional[Path] = None,
    fewshot_k: int = 6,
    fewshot_seed: int = 42,
    base_seed: int = 42,
    show_progress: bool = True,
    on_run_complete: Optional[Callable[[RunSummary], None]] = None,
    retrieval_preset: Optional[Dict[str, Any]] = None,
    token_counter: Optional[Callable[[str], int]] = None,
    nli_scorer: Optional[NLIScorer] = None,
    b6_parent: str | None = None,
    b6_tools: int = 6,
    b6_budget: int = 4000,
    b6_version: str = "v1",
) -> List[RunSummary]:
    """Jalankan ``runs`` run independen untuk satu konfigurasi B pada satu split."""
    config_name = resolve_config_name(config_name)
    prompt_id = prompt_id_for(config_name)
    allow_citations = allows_citations(config_name)

    if get_prompt(prompt_id).requires_fewshot and split == "all":
        raise ValueError(
            "Split 'all' tidak boleh dipakai untuk konfigurasi ber-few-shot (B1): "
            "contoh few-shot akan memuat item yang dievaluasi. Gunakan split 'test' atau 'dev'."
        )

    cfg = generation_config or GenerationConfig()
    if results_dir is not None:
        cfg = replace(cfg, results_dir=Path(results_dir))
    if benchmark_dir is not None:
        cfg = replace(cfg, benchmark_dir=Path(benchmark_dir))

    if runs < 1:
        raise ValueError("`runs` minimal 1 (spec meminta 3 run independen).")

    policy = None
    if config_name == "b6":
        from siram.generation.b6 import Agent, Policy, guard_query
        from siram.generation.b6_tools import Catalog

        if split not in ("dev", "test") or resume:
            raise ValueError("B6 hanya menerima split dev atau test tanpa resume. Gunakan direktori baru.")
        if not b6_parent or not callable(token_counter) or not callable(
            getattr(token_counter, "count_messages", None)
        ):
            raise ValueError("B6 membutuhkan --b6-parent dan tokenizer dengan count_messages")
        if b6_version == "v2":
            from siram.generation.b6_v2 import AgentV2, PolicyV2

            agent_class = AgentV2
            policy = PolicyV2(b6_parent, b6_tools, b6_budget)
        elif b6_version == "v1":
            agent_class = Agent
            policy = Policy(b6_parent, b6_tools, b6_budget)
        else:
            raise ValueError("Versi B6 tidak dikenal")
        if (
            not cfg.adaptive.use_verifier
            or cfg.adaptive.verifier != "nli"
            or nli_scorer is None
            or not cfg.adaptive.force_abstain_on_fail
            or cfg.guided_json
            or not cfg.json_mode
        ):
            raise ValueError("B6 membutuhkan verifier NLI, abstain, dan JSON object")
        if (
            cfg.retrieval.strategy != "section_aware"
            or cfg.retrieval.mode != "hybrid_rerank"
            or not cfg.retrieval.use_query_filters
        ):
            raise ValueError("B6 membutuhkan retrieval hybrid_rerank section_aware dengan filter query")
        if b6_parent == "b5" and (runs != 1 or cfg.model != f"b5_c0_s{base_seed}"):
            raise ValueError("Gunakan satu run per adapter b5_c0_s{seed} sesuai seed")
        if b6_parent == "b4" and cfg.model != "qwen3-1.7b":
            raise ValueError("Parent b4 menggunakan --model qwen3-1.7b")
        if any(cfg.run_dir(config_name, i).exists() for i in range(1, runs + 1)):
            raise ValueError("Direktori run B6 sudah ada. Pisahkan setiap kondisi A5.")
        catalog = Catalog(cfg.processed_dir) if policy.tools or b6_version == "v2" else None
    elif b6_parent is not None or b6_tools != 6 or b6_budget != 4000 or b6_version != "v1":
        raise ValueError("Opsi B6 hanya untuk --config b6")

    records = load_split_records(cfg.benchmark_dir, split)
    if limit is not None and limit >= 0:
        records = records[: int(limit)]
    if not records:
        raise ValueError(f"Split '{split}' kosong; tidak ada item untuk dijalankan.")

    active_client = client or make_client(
        cfg.backend,
        host=cfg.host,
        api_base=cfg.api_base,
        model=cfg.model,
        timeout_s=cfg.request_timeout_s,
        json_schema=contract_json_schema() if cfg.guided_json else None,
    )
    model_digest = active_client.model_digest(cfg.model)
    server_info = _safe_server_info(active_client)
    context_limit, context_limit_source = _resolve_context_limit(active_client, cfg)
    count_messages = getattr(token_counter, "count_messages", None)

    fewshot_examples: List[Dict[str, Any]] = []
    fewshot_manifest: List[Dict[str, str]] = []
    template = get_prompt(prompt_id)
    if template.fewshot_set:
        # Set tetap (P5): divalidasi terhadap split yang dievaluasi. split 'train'/'all'
        # otomatis ditolak karena memuat query contoh.
        fewshot_set = load_fewshot_set(template.fewshot_set)
        assert_fewshot_set_valid(
            fewshot_set,
            cfg.benchmark_dir,
            evaluated_records=load_split_records(cfg.benchmark_dir, split),
        )
        fewshot_manifest = fewshot_set.describe()
    elif template.requires_fewshot:
        fewshot_examples = build_fewshot_examples(
            cfg.benchmark_dir,
            heldout_split=split,
            k=fewshot_k,
            seed=fewshot_seed,
        )
        fewshot_manifest = describe_examples(fewshot_examples)

    use_retrieval = requires_retrieval(config_name)
    retriever: Optional[RagRetriever] = None
    if use_retrieval:
        retriever = RagRetriever(cfg, show_progress=False)

    benchmark_file = split_path(cfg.benchmark_dir, split)
    benchmark_sha = compute_file_sha256(benchmark_file)
    prompt_meta = prompt_metadata(prompt_id, fewshot_examples)
    commit = _git_commit()

    summaries: List[RunSummary] = []
    for run_index in range(1, int(runs) + 1):
        seed = int(base_seed) + run_index - 1
        run_cfg = cfg.with_seed(seed)
        run_dir = run_cfg.run_dir(config_name, run_index)
        run_dir.mkdir(parents=True, exist_ok=True)
        items_path = run_dir / "items.jsonl"
        manifest_path = run_dir / "manifest.json"

        done_ids = set()
        existing_rows: List[Dict[str, Any]] = []
        if resume and items_path.exists():
            raw_existing = read_jsonl(items_path)
            dedup_existing: Dict[str, Dict[str, Any]] = {}
            for row in raw_existing:
                qid = str(row.get("query_id") or "")
                if qid:
                    dedup_existing[qid] = row
            done_ids = {
                qid
                for qid, row in dedup_existing.items()
                if row.get("valid")
            }
            existing_rows = list(dedup_existing.values())

        todo = [r for r in records if str(r.get("query_id")) not in done_ids]
        todo_ids = {str(r.get("query_id")) for r in todo}
        if existing_rows:
            existing_rows = [
                row
                for row in existing_rows
                if str(row.get("query_id") or "") not in todo_ids
            ]
        iterator = todo
        if show_progress:
            try:
                from tqdm import tqdm

                iterator = tqdm(todo, desc=f"{config_name} run{run_index}", unit="query")
            except Exception:  # pragma: no cover - tqdm opsional
                iterator = todo

        started_at = datetime.now().isoformat()
        new_rows: List[Dict[str, Any]] = []
        for record in iterator:
            query_id = str(record.get("query_id", ""))
            query = str(record.get("query", ""))
            t0 = time.perf_counter()
            blocked = False
            if policy:
                query, blocked = guard_query(query)
            passages = []
            context = None
            rewriter = None
            filters = None
            adaptive_result = None
            retrieval_error = ""
            if retriever is not None and not blocked:
                t_ret = time.perf_counter()
                try:
                    if uses_adaptive(config_name):
                        adaptive_result = run_adaptive_retrieval(
                            retriever, run_cfg, query, client=active_client
                        )
                        passages = adaptive_result.passages
                        filters = adaptive_result.filters
                        context = adaptive_result.context
                    else:
                        filters = resolve_query_filters(
                            query, enabled=run_cfg.retrieval.use_query_filters
                        )
                        passages = retriever.retrieve(query, filters=filters)
                        context = build_context(
                            passages,
                            run_cfg.retrieval.max_chars_per_passage,
                            run_cfg.retrieval.max_chars_per_parent,
                        )
                    def _rewrite_citations(obj, _p=passages):
                        return rewrite_citations(obj, _p)

                    rewriter = _rewrite_citations
                except Exception as exc:  # noqa: BLE001 - retrieval gagal untuk satu item
                    passages = []
                    retrieval_error = type(exc).__name__ if policy else str(exc)
                    context = build_context(
                            passages,
                            run_cfg.retrieval.max_chars_per_passage,
                            run_cfg.retrieval.max_chars_per_parent,
                        )
                retrieval_s = (
                    adaptive_result.retrieval_s
                    if adaptive_result is not None
                    else time.perf_counter() - t_ret
                )
            else:
                retrieval_s = 0.0
            if policy:
                agent = agent_class(policy, catalog, retriever, query, passages, run_cfg, token_counter, context_limit)
                if blocked:
                    agent.reason = "Permintaan ditolak oleh pemeriksaan masukan."
                    agent.events.append("input_blocked")
                else:
                    agent.run(active_client)
                passages = agent.passages
                context = agent.context(passages)

                def rewriter(obj, _p=passages):
                    return rewrite_citations(obj, _p)

            messages = build_messages(prompt_id, query, fewshot_examples, context=context)
            # Pra-pemeriksaan (3.3): prompt + jatah keluaran harus muat di konteks. Server PEFT lokal
            # memotong prompt dari KIRI (system/few-shot hilang) tanpa memberi tanda, jadi pemeriksaan
            # ini dilakukan sebelum memanggil model, dengan tokenizer yang sama dengan model.
            preflight_tokens = int(count_messages(messages)) if count_messages else None
            preflight_risk = (
                preflight_tokens is not None
                and preflight_tokens + int(run_cfg.sampling.num_predict) > context_limit
            )
            if preflight_risk and run_cfg.strict_context:
                raise GenerationError(
                    f"{query_id}: prompt {preflight_tokens} token + jatah keluaran "
                    f"{run_cfg.sampling.num_predict} melebihi konteks {context_limit}. "
                    "Naikkan num_ctx/max_model_len, kurangi context_top_k, atau matikan --strict-context."
                )
            try:
                outcome = agent.refusal() if policy and agent.reason else _call_with_repair(
                    active_client,
                    messages,
                    run_cfg,
                    json_mode=run_cfg.json_mode,
                    allow_citations=allow_citations,
                    citation_rewriter=rewriter,
                )
            except GenerationError as exc:
                outcome = {
                    "raw_output": "",
                    "raw_output_repair": "",
                    "parsed": None,
                    "valid": False,
                    "errors": [f"generation_error: {exc}"],
                    "warnings": [],
                    "citation_problems": [],
                    "n_citations_accepted": 0,
                    "json_found": False,
                    "repaired": False,
                    "prompt_tokens": 0,
                    "completion_tokens": 0,
                    "total_s": time.perf_counter() - t0,
                    "eval_s": 0.0,
                    "tokens_per_second": 0.0,
                    "model": cfg.model,
                    "digest": model_digest,
                }
            if uses_adaptive(config_name):
                outcome = _apply_verifier(
                    outcome,
                    passages=passages,
                    messages=messages,
                    run_cfg=run_cfg,
                    client=active_client,
                    allow_citations=allow_citations,
                    citation_rewriter=rewriter,
                    nli_scorer=nli_scorer,
                )
            if policy:
                outcome = agent.finalize(outcome)
                outcome["wall_s"] = time.perf_counter() - t0
            row = {
                "schema_version": RESULT_SCHEMA_VERSION,
                "config": config_name,
                "split": split,
                "run_index": run_index,
                "seed": seed,
                "query_id": query_id,
                "slice": record.get("slice", ""),
                "answerability": record.get("answerability", ""),
                "query": query,
                "prompt_id": prompt_meta["prompt_id"],
                "prompt_fingerprint": prompt_meta["prompt_fingerprint"],
                "messages_sha256": _messages_fingerprint(messages),
                "created_at": datetime.now().isoformat(),
                "retrieval_s": round(retrieval_s, 4),
                "retrieval_error": retrieval_error,
                "filters_used": filters or None,
                "retrieved": [passage.as_dict(include_text=True) for passage in passages],
                "n_retrieved": len(passages),
                # A7: "budget" = token konteks retrieval; total prompt (prompt_tokens, dari klien) dicatat
                # terpisah. context_tokens terisi bila `token_counter` (tokenizer model) diberikan.
                "context_limit": context_limit,
                "prompt_tokens_preflight": preflight_tokens,
                "context_overflow_risk": bool(
                    preflight_risk
                    or outcome.get("prompt_truncated")
                    or int(outcome.get("max_call_tokens") or 0) > context_limit
                ),
                "context_chars": len(context) if context else 0,
                "context_tokens": (int(token_counter(context)) if (token_counter and context) else None),
                **outcome,
            }
            if uses_adaptive(config_name):
                row["retrieval_attempts"] = adaptive_result.attempts if adaptive_result else 0
                row["sufficiency_scores"] = (
                    adaptive_result.sufficiency_scores if adaptive_result else []
                )
                row["n_subqueries"] = adaptive_result.n_subqueries if adaptive_result else 0
                row["subqueries"] = adaptive_result.plan.subqueries if adaptive_result else []
                row["n_entities"] = len(adaptive_result.plan.entities) if adaptive_result else 0
                row["sufficiency_features"] = adaptive_result.attempt_features if adaptive_result else []
                row["planner"] = (
                    adaptive_result.plan.planner if adaptive_result else run_cfg.adaptive.planner
                )
                if adaptive_result is not None and adaptive_result.plan.planner == "llm":
                    row["planner_tokens"] = (
                        adaptive_result.plan.prompt_tokens + adaptive_result.plan.completion_tokens
                    )
                    row["prompt_tokens"] = int(row.get("prompt_tokens") or 0) + adaptive_result.plan.prompt_tokens
                    row["completion_tokens"] = (
                        int(row.get("completion_tokens") or 0) + adaptive_result.plan.completion_tokens
                    )
                    row["total_s"] = float(row.get("total_s") or 0.0) + adaptive_result.plan.total_s
            new_rows.append(row)

        rows = existing_rows + new_rows
        write_jsonl(rows, items_path)

        latencies = [float(row.get("total_s") or 0.0) for row in rows]
        prompt_tokens = sum(int(row.get("prompt_tokens") or 0) for row in rows)
        completion_tokens = sum(int(row.get("completion_tokens") or 0) for row in rows)
        n_valid = sum(1 for row in rows if row.get("valid"))
        n_abstain = sum(
            1
            for row in rows
            if isinstance(row.get("parsed"), dict)
            and not str(row["parsed"].get("answer", "")).strip()
            and str(row["parsed"].get("abstain_reason", "")).strip()
        )

        manifest = {
            "schema_version": RESULT_SCHEMA_VERSION,
            "created_at": datetime.now().isoformat(),
            "started_at": started_at,
            "finished_at": datetime.now().isoformat(),
            "git_commit": commit,
            "config": {
                "name": config_name,
                "prompt_id": prompt_meta["prompt_id"],
                "prompt_version": prompt_meta["prompt_version"],
                "prompt_fingerprint": prompt_meta["prompt_fingerprint"],
                "allow_citations": allow_citations,
                "fewshot_count": prompt_meta["fewshot_count"],
                "fewshot_set": prompt_meta.get("fewshot_set"),
                "fewshot_set_sha256": prompt_meta.get("fewshot_set_sha256"),
                "fewshot_mode": prompt_meta.get("fewshot_mode"),
                "fewshot_examples": fewshot_manifest,
                "fewshot_seed": fewshot_seed,
                "retrieval_preset": retrieval_preset,
                "context_format": prompt_meta.get("context_format"),
            },
            "generator": {
                **run_cfg.fingerprint(),
                "model": run_cfg.model,
                "model_digest": model_digest,
                "seed": seed,
                "server": server_info,
                "context_limit": context_limit,
                "context_limit_source": context_limit_source,
                "token_counter": token_counter.describe() if hasattr(token_counter, "describe") else None,
            },
            "retrieval": (
                {
                    **run_cfg.retrieval.as_dict(),
                    "reranker_model": run_cfg.reranker_model_name,
                    "n_items_with_filter": sum(1 for row in rows if row.get("filters_used")),
                    "resolved_collection": retriever.collection_name if retriever else None,
                }
                if use_retrieval
                else None
            ),
            "adaptive": (
                summarize_adaptive(rows, run_cfg.adaptive) if uses_adaptive(config_name) else None
            ),
            "benchmark": {
                "split": split,
                "file": str(benchmark_file),
                "sha256": benchmark_sha,
                "n_records_total": len(records),
                "n_items_in_run": len(rows),
                "limit": limit,
            },
            "run": {"index": run_index, "runs_total": int(runs)},
            "stats": {
                "n_items": len(rows),
                "n_valid": n_valid,
                "n_invalid": len(rows) - n_valid,
                "n_abstain": n_abstain,
                # Gerbang 3.3: ketiganya harus 0 pada run resmi.
                "n_context_overflow_risk": sum(1 for row in rows if row.get("context_overflow_risk")),
                "n_output_truncated": sum(1 for row in rows if row.get("output_truncated")),
                "n_prompt_truncated": sum(1 for row in rows if row.get("prompt_truncated")),
                # Server meminta JSON tetapi tidak menegakkannya (server PEFT lokal): hasil TIDAK setara dengan vLLM.
                "n_json_unenforced": sum(1 for row in rows if row.get("json_unenforced")),
                "valid_rate": round(n_valid / len(rows), 4) if rows else 0.0,
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "latency_s": summarize_latency(latencies),
            },
            "notes": (
                "Konfigurasi tanpa retrieval: citations dipaksa [] dan verdict=unknown; "
                "yang diukur adalah parametric correctness + prompt adherence, bukan groundedness."
                if not allow_citations
                else ""
            ),
        }
        if policy:
            from siram.eval.a5 import tool_metrics

            manifest["agent"] = policy.describe()
            manifest["a5"] = tool_metrics(rows, b6_budget)
        write_json(manifest, manifest_path)
        n_json_unenforced = manifest["stats"]["n_json_unenforced"]
        if n_json_unenforced:
            print(
                f"[PERINGATAN] {config_name} run {run_index}: {n_json_unenforced}/{len(rows)} item diminta JSON tetapi server "
                "tidak menegakkannya (server PEFT lokal). Hasil tidak setara dengan vLLM/Colab; jangan dicampur dalam satu tabel."
            )

        run_manifest_path = run_dir / "run_manifest.json"
        run_manifest = build_run_manifest(
            run_id=f"{config_name}_{split}_run{run_index}",
            config_name=config_name,
            split=split,
            run_index=run_index,
            seed=seed,
            model=run_cfg.model,
            model_digest=model_digest,
            prompt=prompt_meta,
            sampling=run_cfg.sampling.as_dict(),
            retrieval=run_cfg.retrieval.as_dict() if use_retrieval else None,
            benchmark_file=benchmark_file,
            benchmark_sha256=benchmark_sha,
            qrels_path=cfg.benchmark_dir / "qrels.jsonl",
            split_manifest_path=cfg.benchmark_dir / "split_manifest.json",
            result_manifest_path=manifest_path,
            extra={
                **({"agent": policy.describe()} if policy else {}),
                "adaptive": run_cfg.adaptive.as_dict() if uses_adaptive(config_name) else None,
                "fewshot_seed": fewshot_seed,
                "retrieval_preset": retrieval_preset,
            },
        )
        write_json(run_manifest, run_manifest_path)

        summary = RunSummary(
            config=config_name,
            split=split,
            run_index=run_index,
            seed=seed,
            items_path=items_path,
            manifest_path=manifest_path,
            n_items=len(rows),
            n_valid=n_valid,
            n_invalid=len(rows) - n_valid,
            n_abstain=n_abstain,
            mean_latency_s=float(sum(latencies) / len(latencies)) if latencies else 0.0,
            run_manifest_path=run_manifest_path,
        )
        summaries.append(summary)
        if on_run_complete is not None:
            on_run_complete(summary)

    if retriever is not None:
        retriever.close()
    return summaries
