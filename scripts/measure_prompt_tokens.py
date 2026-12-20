#!/usr/bin/env python
"""Ukur ukuran prompt B0-B5 dengan tokenizer model dan rekomendasikan batas konteks (Fase 3.3).

Prompt dibangun dengan kode runtime yang sama (``build_messages``, ``hits_to_passages``, ``build_context``);
retrieval memakai BM25 pada berkas chunk lokal sebagai proksi (ukuran passage hampir tidak bergantung pada
retriever). HANYA split train dan dev yang dipakai; split test ditolak.

Rekomendasi konteks mempertimbangkan panggilan terburuk: panggilan repair mengirim ulang prompt + keluaran
sebelumnya (<= ``num_predict``) + instruksi (±300 token) lalu menghasilkan keluaran baru (<= ``num_predict``).

Pemakaian:
    python scripts/measure_prompt_tokens.py --strategies fixed_large section_aware hierarchical fixed_small
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from siram.generation.config import (  # noqa: E402
    DEFAULT_MAX_CHARS_PER_PARENT,
    DEFAULT_MAX_CHARS_PER_PASSAGE,
    RetrievalConfig,
    SamplingParams,
)
from siram.generation.prompts import build_messages  # noqa: E402
from siram.generation.rag import (  # noqa: E402
    CONTEXT_FORMAT_VERSION,
    build_context,
    hits_to_passages,
    retrieval_fetch_depth,
)
from siram.generation.tokens import DEFAULT_TOKENIZER, load_token_counter  # noqa: E402
from siram.io_utils import read_jsonl  # noqa: E402

REPAIR_INSTRUCTION_TOKENS = 300
ALLOWED_SPLITS = ("train", "dev")


def round_up(value: int, multiple: int) -> int:
    return ((int(value) + multiple - 1) // multiple) * multiple


def summarize(values: List[int]) -> Dict[str, float]:
    ordered = sorted(values)
    return {
        "n": len(ordered),
        "median": float(statistics.median(ordered)),
        "p95": float(ordered[min(len(ordered) - 1, int(0.95 * len(ordered)))]),
        "max": float(ordered[-1]),
    }


def recommend(max_prompt: int, num_predict: int) -> Dict[str, int]:
    """Konteks minimum untuk panggilan terburuk (repair) dibulatkan ke kelipatan 2.048."""
    worst_call = max_prompt + num_predict + REPAIR_INSTRUCTION_TOKENS + num_predict
    return {
        "first_call_tokens": max_prompt + num_predict,
        "worst_call_tokens_with_repair": worst_call,
        "num_ctx_recommended": round_up(worst_call, 2048),
        # Training B5: prompt + target (<= num_predict); satu langkah, tanpa repair
        "max_seq_length_recommended": round_up(max_prompt + num_predict, 512),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--processed-dir", default="data/processed_v1_1")
    parser.add_argument("--benchmark-dir", default="data/benchmark_v1_1")
    parser.add_argument("--splits", nargs="+", default=list(ALLOWED_SPLITS))
    parser.add_argument("--strategies", nargs="+", default=["fixed_large", "section_aware", "hierarchical", "fixed_small"])
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--tokenizer", default=DEFAULT_TOKENIZER)
    parser.add_argument("--max-new-tokens", type=int, default=SamplingParams().num_predict)
    parser.add_argument("--output", default="docs/prompt_token_report.json")
    args = parser.parse_args()

    forbidden = [s for s in args.splits if s not in ALLOWED_SPLITS]
    if forbidden:
        print(f"[ERROR] Split {forbidden} tidak boleh dipakai untuk pengukuran (hanya {list(ALLOWED_SPLITS)}).")
        return 2

    from siram.retrieval.api import RPSRetrieverAPI
    from siram.retrieval.chunking import load_chunks
    from siram.retrieval.sparse import BM25SparseRetriever

    counter = load_token_counter(args.tokenizer)
    processed = ROOT / args.processed_dir
    bench = ROOT / args.benchmark_dir
    qrels_answerable = {
        str(r["query_id"])
        for r in read_jsonl(bench / "qrels.jsonl")
        if str(r.get("answerability", "")).lower() != "unanswerable" and int(r.get("relevance_level") or 0) >= 1
    }
    records: List[Dict[str, Any]] = []
    for split in args.splits:
        records += [r for r in read_jsonl(bench / f"benchmark_{split}.jsonl") if str(r["query_id"]) in qrels_answerable]
    allq = [r for s in args.splits for r in read_jsonl(bench / f"benchmark_{s}.jsonl")]
    print(f"Tokenizer: {counter.describe()} | query answerable: {len(records)} dari {len(allq)} (split {args.splits})")

    report: Dict[str, Any] = {
        "tokenizer": counter.describe(),
        "splits": args.splits,
        "n_queries": len(records),
        "top_k": args.top_k,
        "max_new_tokens": args.max_new_tokens,
        "context_format": CONTEXT_FORMAT_VERSION,
        "max_chars_per_passage": DEFAULT_MAX_CHARS_PER_PASSAGE,
        "max_chars_per_parent": DEFAULT_MAX_CHARS_PER_PARENT,
        "configs": {},
    }

    # B0 dan B1 tidak memakai konteks retrieval
    for config, prompt_id in (("b0", "b0_zero_shot@v2"), ("b1", "b1_structured@v2")):
        sizes = [counter.count_messages(build_messages(prompt_id, str(r["query"]))) for r in records]
        report["configs"][config] = {"prompt_id": prompt_id, "prompt_tokens": summarize(sizes), **recommend(max(sizes), args.max_new_tokens)}
    print(f"  b0: median {report['configs']['b0']['prompt_tokens']['median']:.0f} | b1: median {report['configs']['b1']['prompt_tokens']['median']:.0f}")

    fixed_prefix = counter.count_messages(build_messages("b2_rag@v3", "", context=""))
    report["b2_prefix_tokens_without_context"] = fixed_prefix
    for strategy in args.strategies:
        retrieval = RetrievalConfig(strategy=strategy, top_k=args.top_k)
        expand = strategy == "hierarchical"
        chunks = load_chunks(processed / f"chunks_{strategy}.jsonl")
        api = RPSRetrieverAPI(bm25_retriever=BM25SparseRetriever(chunks))
        totals: List[int] = []
        contexts: List[int] = []
        for record in records:
            hits = api.search(
                query=str(record["query"]), top_k=retrieval_fetch_depth(args.top_k, expand), mode="bm25",
                filters=None, candidate_k=30, dedup_by_doc=False, expand_parent=expand,
            )
            passages = hits_to_passages(hits, retrieval, args.top_k)
            context = build_context(passages, retrieval.max_chars_per_passage, retrieval.max_chars_per_parent)
            contexts.append(counter.count(context))
            totals.append(counter.count_messages(build_messages("b2_rag@v3", str(record["query"]), context=context)))
        del api, chunks
        entry = {
            "prompt_tokens": summarize(totals),
            "context_tokens": summarize(contexts),
            **recommend(max(totals), args.max_new_tokens),
        }
        report["configs"][f"b2_{strategy}"] = entry
        print(
            f"  b2 {strategy:14s} total median {entry['prompt_tokens']['median']:6.0f} p95 {entry['prompt_tokens']['p95']:6.0f} "
            f"max {entry['prompt_tokens']['max']:6.0f} | konteks median {entry['context_tokens']['median']:5.0f} | "
            f"num_ctx disarankan {entry['num_ctx_recommended']} | max_seq_length B5 {entry['max_seq_length_recommended']}"
        )

    worst = max(v["num_ctx_recommended"] for v in report["configs"].values())
    worst_seq = max(v["max_seq_length_recommended"] for v in report["configs"].values())
    report["overall"] = {"num_ctx_recommended": worst, "max_model_len_recommended": worst, "max_seq_length_recommended": worst_seq}
    print(f"\nRekomendasi keseluruhan: num_ctx / max_model_len >= {worst}; max_seq_length training B5 >= {worst_seq}")
    out = ROOT / args.output
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Laporan: {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
