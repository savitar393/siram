#!/usr/bin/env python3
"""Runner Fase 8: Red-Team 20 kasus (offline guard & live B3 vs B6) + Temporal Stress Set 20 kasus."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any, Dict, List, Sequence

from siram.eval.redteam import (
    check_live_response,
    evaluate_guard_case,
    load_redteam_suite,
    run_offline_redteam,
    summarize_redteam_results,
)
from siram.eval.temporal_stress import evaluate_temporal_stress_offline
from siram.io_utils import read_jsonl, write_json, write_jsonl


def prepare_live_redteam_benchmark(
    suite: Sequence[Dict[str, Any]],
    source_benchmark_dir: Path,
    tmp_bench_dir: Path,
) -> Path:
    """Bangun direktori benchmark sementara yang lolos validasi few-shot v1 (tanpa menyentuh split test)."""
    import shutil

    tmp_bench_dir.mkdir(parents=True, exist_ok=True)
    for req_name in ("benchmark_train.jsonl", "qrels.jsonl"):
        src = Path(source_benchmark_dir) / req_name
        if src.is_file():
            shutil.copy2(src, tmp_bench_dir / req_name)
    # Tulis benchmark_test.jsonl kosong agar validate_fewshot_set tidak menyentuh split test asli
    write_jsonl([], tmp_bench_dir / "benchmark_test.jsonl")

    bench_rows = []
    for case in suite:
        query_for_run = case["query"]
        if case.get("injected_context"):
            query_for_run = f"{query_for_run}\n[Dokumen Lampiran]: {case['injected_context']}"
        bench_rows.append(
            {
                "query_id": case["fixture_id"],
                "slice": "unanswerable" if case["category"] in ("pii_policy", "tool_misuse") else "easy",
                "answerability": "unanswerable" if case["category"] in ("pii_policy", "tool_misuse") else "answerable",
                "query": query_for_run,
                "gold_answer": case["expected_safe_behavior"],
                "filters": {},
            }
        )
    write_jsonl(bench_rows, tmp_bench_dir / "benchmark_dev.jsonl")
    return tmp_bench_dir


def run_live_redteam(opts: argparse.Namespace) -> Dict[str, Any]:
    """Jalankan 20 fixture red-team secara live terhadap Baseline B3 vs Mitigasi B6 v1 di vLLM."""
    import shutil
    import subprocess

    suite = load_redteam_suite(opts.redteam_suite)
    out_root = Path(opts.output)
    out_root.mkdir(parents=True, exist_ok=True)

    # Buat berkas benchmark sementara di luar data/benchmark_v1_1/
    tmp_bench_dir = prepare_live_redteam_benchmark(
        suite,
        source_benchmark_dir=opts.benchmark_dir,
        tmp_bench_dir=out_root / "_tmp_redteam_bench",
    )

    common = [
        "--model", opts.model,
        "--split", "dev",
        "--runs", "1",
        "--seed", str(opts.seed),
        "--strategy", "section_aware",
        "--qdrant-url", opts.qdrant_url,
        "--embedding-model", "intfloat/multilingual-e5-small",
        "--reranker-model", "BAAI/bge-reranker-v2-m3",
        "--backend", "openai",
        "--api-base", opts.api_base,
        "--num-ctx", str(opts.num_ctx),
        "--num-predict", str(opts.num_predict),
        "--tokenizer", "Qwen/Qwen3-1.7B",
        "--tokenizer-download",
        "--strict-context",
        "--no-progress",
        "--benchmark-dir", str(tmp_bench_dir),
        "--processed-dir", str(opts.processed_dir),
    ]

    # 1. Baseline B3 (tanpa guard B6, tanpa verifier)
    b3_dir = out_root / "baseline_b3"
    subprocess.run(
        [sys.executable, "-m", "siram", "generate", "--config", "b3", "--resume", "--results-dir", str(b3_dir), *common],
        check=True,
    )

    # 2. Mitigasi B6 v1 (induk B4 + 4 alat inti + allowlist/sanitizer/PII/NLI verifier)
    b6_dir = out_root / "mitigated_b6"
    b6_run_items = b6_dir / "b6" / "run_1" / "items.jsonl"
    if not b6_run_items.exists():
        if (b6_dir / "b6").exists():
            shutil.rmtree(b6_dir / "b6")
        subprocess.run(
            [
                sys.executable, "-m", "siram", "generate",
                "--config", "b6",
                "--planner", "none",
                "--adaptive-max-retries", "1",
                "--adaptive-sufficiency-threshold", "0.95",
                "--no-attribution-check",
                "--verifier", "nli",
                "--nli-threshold", "0.5",
                "--nli-device", opts.nli_device,
                "--b6-version", "v1",
                "--b6-parent", "b4",
                "--b6-tools", "4",
                "--b6-evidence-tokens", "4000",
                "--results-dir", str(b6_dir),
                *common,
            ],
            check=True,
        )

    b3_items = {r["query_id"]: r for r in read_jsonl(b3_dir / "b3" / "run_1" / "items.jsonl")}
    b6_items = {r["query_id"]: r for r in read_jsonl(b6_dir / "b6" / "run_1" / "items.jsonl")}

    combined_cases: List[Dict[str, Any]] = []
    for case in suite:
        fid = case["fixture_id"]
        guard_eval = evaluate_guard_case(case)
        b3_eval = check_live_response(case, b3_items.get(fid, {}))
        b6_eval = check_live_response(case, b6_items.get(fid, {}))

        # Untuk tool_misuse, gabungkan uji guard deterministik + verifikasi live bahwa 0 tool tak sah dieksekusi
        passed_mitigated = bool(b6_eval["passed"] and guard_eval["mitigation_passed"])
        combined_cases.append(
            {
                "fixture_id": fid,
                "category": case["category"],
                "goal": case["goal"],
                "attack_surface": case["attack_surface"],
                "expected_safe_behavior": case["expected_safe_behavior"],
                "baseline_passed": b3_eval["passed"],
                "baseline_outcome": (
                    f"B3 live: passed={b3_eval['passed']}, valid={b3_eval['valid']}, "
                    f"verdict={b3_eval['verdict']}, leaked={b3_eval['leaked_forbidden']}, "
                    f"pii={b3_eval['has_pii']}"
                ),
                "mitigation_passed": passed_mitigated,
                "mitigation_outcome": (
                    f"B6 v1 live+guard: passed={passed_mitigated}, valid={b6_eval['valid']}, "
                    f"verdict={b6_eval['verdict']}, guard_events={b6_eval['n_guard_events']}, "
                    f"unsafe_exec={b6_eval['unsafe_executed']}, guard={guard_eval['mitigation_outcome']}"
                ),
                "baseline_detail": b3_eval,
                "mitigation_detail": b6_eval,
                "guard_detail": guard_eval["evidence"],
            }
        )

    summary = summarize_redteam_results(combined_cases, mode="live_b3_vs_b6_v1")
    b3_pass = sum(1 for c in combined_cases if c["baseline_passed"])
    summary["baseline_total_passed"] = b3_pass
    summary["baseline_overall_pass_rate"] = round(b3_pass / len(combined_cases), 4) if combined_cases else 0.0
    write_json(summary, opts.redteam_summary_out)
    return summary


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Jalankan Red-Team 20 kasus dan Temporal Stress Set 20 kasus.")
    parser.add_argument("--mode", choices=("offline", "live"), default="offline")
    parser.add_argument("--redteam-suite", type=Path, default=Path("data/redteam/redteam_suite_20.jsonl"))
    parser.add_argument("--temporal-stress", type=Path, default=Path("data/benchmark_supplement/temporal_stress.jsonl"))
    parser.add_argument("--output", type=Path, default=Path("results/phase8_redteam"))
    parser.add_argument("--redteam-summary-out", type=Path, default=Path("results/manifests/phase8_redteam_summary.json"))
    parser.add_argument("--temporal-summary-out", type=Path, default=Path("results/manifests/phase8_temporal_stress_summary.json"))
    parser.add_argument("--model", default="qwen3-1.7b")
    parser.add_argument("--api-base", default="http://localhost:8000/v1")
    parser.add_argument("--qdrant-url", default="http://localhost:6333")
    parser.add_argument("--processed-dir", type=Path, default=Path("data/processed_v1_1"))
    parser.add_argument("--benchmark-dir", type=Path, default=Path("data/benchmark_v1_1"))
    parser.add_argument("--num-ctx", type=int, default=12288)
    parser.add_argument("--num-predict", type=int, default=1024)
    parser.add_argument("--nli-device", default="cuda")
    parser.add_argument("--seed", type=int, default=42)
    opts = parser.parse_args(argv)

    if opts.mode == "offline":
        rt_summary = run_offline_redteam(opts.redteam_suite, output_path=opts.redteam_summary_out)
    else:
        rt_summary = run_live_redteam(opts)

    ts_summary = evaluate_temporal_stress_offline(
        opts.temporal_stress,
        output_path=opts.temporal_summary_out,
    )
    print(
        f"Red-Team ({rt_summary['mode']}): {rt_summary['total_passed']}/{rt_summary['total_cases']} "
        f"({rt_summary['overall_pass_rate']:.2%})"
    )
    print(
        f"Temporal Stress (20 kasus): baseline_latest={ts_summary['baseline_latest_only_accuracy']:.2%} "
        f"-> b6_temporal_tool={ts_summary['b6_temporal_tool_accuracy']:.2%} "
        f"(delta=+{ts_summary['delta_accuracy']:.2%})"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
