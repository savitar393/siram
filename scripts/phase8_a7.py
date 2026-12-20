#!/usr/bin/env python3
"""Ablasi A7: Token / Context Budget Pareto (top_k = 3, 5, 8 pada B4 beku).

Mendukung --split dev (Fase 8) maupun --split test (Fase 9). Menghitung
kualitas (Answerable F1, Composite, Doc Evidence Recall, Unsupported Claim Rate),
biaya (context_tokens, prompt_tokens, mean_s, p95_s, tok/Composite, s/Composite),
paired bootstrap 95% CI, dan menandai titik Pareto-optimal.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import subprocess
import sys
from pathlib import Path
from statistics import fmean
from typing import Any, Dict, List, Mapping, Sequence, Tuple

from siram.eval.answer_metrics import (
    aggregate_across_runs,
    evaluate_run_dir,
    load_gold_map,
)
from siram.io_utils import read_jsonl, write_json

BUDGET_LEVELS: Dict[str, int] = {
    "low_k3": 3,
    "mid_k5": 5,
    "high_k8": 8,
}
DEFAULT_SEEDS: Tuple[int, ...] = (42, 43, 44)


def build_generate_command(opts: argparse.Namespace, level_name: str, top_k: int, seed: int) -> List[str]:
    out_dir = Path(opts.output) / level_name / f"seed_{seed}"
    return [
        sys.executable,
        "-m",
        "siram",
        "generate",
        "--config",
        "b4",
        "--model",
        opts.model,
        "--split",
        opts.split,
        "--runs",
        "1",
        "--seed",
        str(seed),
        "--strategy",
        "section_aware",
        "--context-top-k",
        str(top_k),
        "--allow-preset-override",
        "--qdrant-url",
        opts.qdrant_url,
        "--embedding-model",
        "intfloat/multilingual-e5-small",
        "--reranker-model",
        "BAAI/bge-reranker-v2-m3",
        "--backend",
        "openai",
        "--api-base",
        opts.api_base,
        "--num-ctx",
        str(opts.num_ctx),
        "--num-predict",
        str(opts.num_predict),
        "--planner",
        "none",
        "--adaptive-max-retries",
        "1",
        "--adaptive-sufficiency-threshold",
        "0.95",
        "--no-attribution-check",
        "--verifier",
        "nli",
        "--nli-threshold",
        "0.5",
        "--nli-device",
        opts.nli_device,
        "--tokenizer",
        "Qwen/Qwen3-1.7B",
        "--tokenizer-download",
        "--strict-context",
        "--no-progress",
        "--resume",
        "--benchmark-dir",
        str(opts.benchmark_dir),
        "--processed-dir",
        str(opts.processed_dir),
        "--results-dir",
        str(out_dir),
    ]


def build_judge_command(opts: argparse.Namespace, levels: Mapping[str, int], seeds: Sequence[int]) -> List[str]:
    configs = [f"{name}/seed_{seed}/b4" for name in levels for seed in seeds]
    return [
        sys.executable,
        "-m",
        "siram",
        "judge-claims",
        "--results-dir",
        str(opts.output),
        "--configs",
        *configs,
        "--device",
        opts.nli_device,
    ]


def paired_bootstrap_ci(
    a_by_qid: Mapping[str, float],
    b_by_qid: Mapping[str, float],
    *,
    n_resamples: int = 10000,
    seed: int = 42,
) -> Dict[str, Any]:
    qids = sorted(set(a_by_qid) & set(b_by_qid))
    if not qids:
        return {"n": 0, "delta": None, "ci_low": None, "ci_high": None, "significant": False}
    diffs = [float(a_by_qid[q]) - float(b_by_qid[q]) for q in qids]
    observed = fmean(diffs)
    rng = random.Random(seed)
    n = len(diffs)
    samples = sorted(fmean(diffs[rng.randrange(n)] for _ in range(n)) for _ in range(n_resamples))
    lo = samples[int(0.025 * n_resamples)]
    hi = samples[int(0.975 * n_resamples)]
    return {
        "n": n,
        "delta": round(observed, 4),
        "ci_low": round(lo, 4),
        "ci_high": round(hi, 4),
        "significant": bool(lo > 0.0 or hi < 0.0),
    }


def mark_pareto_frontier(points: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Tandai titik Pareto-optimal (maksimalkan Composite, minimalkan p95_s dan mean_context_tokens)."""
    out = []
    for p in points:
        dominated = False
        for other in points:
            if other["level"] == p["level"]:
                continue
            better_or_eq = (
                other["Composite"] >= p["Composite"]
                and other["p95_s"] <= p["p95_s"]
                and other["mean_context_tokens"] <= p["mean_context_tokens"]
            )
            strictly_better = (
                other["Composite"] > p["Composite"]
                or other["p95_s"] < p["p95_s"]
                or other["mean_context_tokens"] < p["mean_context_tokens"]
            )
            if better_or_eq and strictly_better:
                dominated = True
                break
        rec = dict(p)
        rec["pareto_optimal"] = not dominated
        out.append(rec)
    return out


def _percentile(values: Sequence[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(float(v) for v in values)
    idx = min(len(ordered) - 1, max(0, int(round((pct / 100.0) * (len(ordered) - 1)))))
    return ordered[idx]


def summarize_a7(
    results_root: Path,
    benchmark_dir: Path,
    *,
    split: str = "dev",
    levels: Mapping[str, int] = BUDGET_LEVELS,
    seeds: Sequence[int] = DEFAULT_SEEDS,
) -> Dict[str, Any]:
    bench_file = Path(benchmark_dir) / f"benchmark_{split}.jsonl"
    qrels_file = Path(benchmark_dir) / "qrels.jsonl"
    gold = load_gold_map(bench_file)
    split_sha = hashlib.sha256(bench_file.read_bytes()).hexdigest()

    per_level: Dict[str, Dict[str, Any]] = {}
    q_comp: Dict[str, Dict[str, float]] = {}
    q_f1: Dict[str, Dict[str, float]] = {}
    pareto_inputs: List[Dict[str, Any]] = []

    for level_name, top_k in levels.items():
        run_metrics: List[Dict[str, Any]] = []
        q_comp_runs: Dict[str, List[float]] = {}
        q_f1_runs: Dict[str, List[float]] = {}
        latencies: List[float] = []
        ctx_tokens: List[float] = []
        prompt_tokens: List[float] = []
        total_tokens: List[float] = []
        n_invalid = 0
        n_truncated = 0
        n_overflow = 0
        n_ptrunc = 0
        n_unenf = 0

        for seed in seeds:
            rd = Path(results_root) / level_name / f"seed_{seed}" / "b4" / "run_1"
            items = read_jsonl(rd / "items.jsonl")
            ev = evaluate_run_dir(rd, gold_map=gold, qrels_file=qrels_file)
            run_metrics.append(ev["metrics"])

            for row in ev["per_item"]:
                qid = str(row["query_id"])
                q_comp_runs.setdefault(qid, []).append(float(row["composite"]))
                if row["answerability"] == "answerable":
                    q_f1_runs.setdefault(qid, []).append(float(row["f1"]))
            for it in items:
                latencies.append(float(it.get("total_s") or 0.0) + float(it.get("retrieval_s") or 0.0))
                ctx_tokens.append(float(it.get("context_tokens") or 0.0))
                ptok = float(it.get("prompt_tokens") or 0.0)
                ctok = float(it.get("completion_tokens") or 0.0)
                prompt_tokens.append(ptok)
                total_tokens.append(ptok + ctok)
                if not it.get("valid"):
                    n_invalid += 1
                if it.get("output_truncated"):
                    n_truncated += 1
                if it.get("context_overflow_risk"):
                    n_overflow += 1
                if it.get("prompt_truncated"):
                    n_ptrunc += 1
                if it.get("json_unenforced"):
                    n_unenf += 1

        var = aggregate_across_runs(run_metrics)["metrics"]
        q_comp[level_name] = {q: fmean(vals) for q, vals in q_comp_runs.items()}
        q_f1[level_name] = {q: fmean(vals) for q, vals in q_f1_runs.items()}

        comp_mean = float(var["headline.Composite_Task_Score"]["mean"])
        f1_mean = float(var["headline.Answerable_Token_F1"]["mean"])
        mean_s = fmean(latencies) if latencies else 0.0
        p95_s = _percentile(latencies, 95.0)
        mean_ctx = fmean(ctx_tokens) if ctx_tokens else 0.0
        mean_prompt = fmean(prompt_tokens) if prompt_tokens else 0.0
        mean_total = fmean(total_tokens) if total_tokens else 0.0
        n_total_items = len(latencies)

        entry = {
            "level": level_name,
            "top_k": top_k,
            "n_runs": len(seeds),
            "n_items_total": n_total_items,
            "F1": round(f1_mean, 4),
            "F1_sd": round(float(var["headline.Answerable_Token_F1"]["sd"]), 4),
            "Composite": round(comp_mean, 4),
            "Composite_sd": round(float(var["headline.Composite_Task_Score"]["sd"]), 4),
            "AbstRecall": round(float(var["headline.Abstain_Recall"]["mean"]), 4),
            "OverAbst": round(float(var["headline.Over_Abstain_Rate"]["mean"]), 4),
            "FalseConf": round(float(var["headline.False_Confident_Rate"]["mean"]), 4),
            "Temporal": round(float(var["headline.Temporal_Accuracy"]["mean"]), 4),
            "DocEvRecall": round(float(var.get("retrieval.doc_evidence_recall", {}).get("mean", 0.0)), 4),
            "QuoteSupport": round(float(var.get("citations.quote_support_rate", {}).get("mean", 0.0)), 4),
            "UnsupClaim": (
                round(float(var["headline.Unsupported_Claim_Rate"]["mean"]), 4)
                if "headline.Unsupported_Claim_Rate" in var and var["headline.Unsupported_Claim_Rate"]["mean"] is not None
                else None
            ),
            "UnsupSent": (
                round(float(var["headline.Unsupported_Answer_Sentence_Rate"]["mean"]), 4)
                if "headline.Unsupported_Answer_Sentence_Rate" in var
                and var["headline.Unsupported_Answer_Sentence_Rate"]["mean"] is not None
                else None
            ),
            "mean_context_tokens": round(mean_ctx, 1),
            "mean_prompt_tokens": round(mean_prompt, 1),
            "mean_total_tokens": round(mean_total, 1),
            "mean_s": round(mean_s, 3),
            "p95_s": round(p95_s, 3),
            "tokens_per_composite": round(mean_total / comp_mean, 1) if comp_mean > 0 else None,
            "seconds_per_composite": round(mean_s / comp_mean, 2) if comp_mean > 0 else None,
            "valid_rate": round(1.0 - n_invalid / n_total_items, 4) if n_total_items else 0.0,
            "trunc_rate": round(n_truncated / n_total_items, 4) if n_total_items else 0.0,
            "n_overflow": n_overflow,
            "n_ptrunc": n_ptrunc,
            "n_unenf": n_unenf,
        }
        per_level[level_name] = entry
        pareto_inputs.append(entry)

    pareto_marked = mark_pareto_frontier(pareto_inputs)
    for row in pareto_marked:
        per_level[row["level"]]["pareto_optimal"] = row["pareto_optimal"]

    comparisons: Dict[str, Any] = {}
    pairs = [("mid_k5", "low_k3"), ("high_k8", "mid_k5"), ("high_k8", "low_k3")]
    for left, right in pairs:
        if left in q_comp and right in q_comp:
            comparisons[f"{left}_minus_{right}"] = {
                "F1": paired_bootstrap_ci(q_f1[left], q_f1[right]),
                "Composite": paired_bootstrap_ci(q_comp[left], q_comp[right]),
            }

    return {
        "ablation": "A7",
        "split": split,
        "split_sha256": split_sha,
        "base_config": "b4_current",
        "levels": per_level,
        "pareto_frontier": [r["level"] for r in pareto_marked if r["pareto_optimal"]],
        "comparisons": comparisons,
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Jalankan dan ringkas Ablasi A7 (top_k=3, 5, 8).")
    parser.add_argument("--split", choices=("dev", "test"), default="dev")
    parser.add_argument("--model", default="qwen3-1.7b")
    parser.add_argument("--api-base", default="http://localhost:8000/v1")
    parser.add_argument("--qdrant-url", default="http://localhost:6333")
    parser.add_argument("--benchmark-dir", type=Path, default=Path("data/benchmark_v1_1"))
    parser.add_argument("--processed-dir", type=Path, default=Path("data/processed_v1_1"))
    parser.add_argument("--output", type=Path, default=Path("results/phase8_a7"))
    parser.add_argument("--summary-out", type=Path, default=Path("results/manifests/phase8_a7_summary.json"))
    parser.add_argument("--num-ctx", type=int, default=12288)
    parser.add_argument("--num-predict", type=int, default=1024)
    parser.add_argument("--nli-device", default="cuda")
    parser.add_argument("--seeds", type=int, nargs="+", default=list(DEFAULT_SEEDS))
    parser.add_argument("--report-only", action="store_true")
    parser.add_argument("--skip-judge", action="store_true")
    opts = parser.parse_args(argv)

    if not opts.report_only:
        for level_name, top_k in BUDGET_LEVELS.items():
            for seed in opts.seeds:
                cmd = build_generate_command(opts, level_name, top_k, seed)
                subprocess.run(cmd, check=True)
        if not opts.skip_judge:
            subprocess.run(build_judge_command(opts, BUDGET_LEVELS, opts.seeds), check=True)

    summary = summarize_a7(
        opts.output,
        opts.benchmark_dir,
        split=opts.split,
        levels=BUDGET_LEVELS,
        seeds=opts.seeds,
    )
    write_json(summary, opts.summary_out)
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
