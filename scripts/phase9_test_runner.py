#!/usr/bin/env python3
"""Orkestrator Evaluasi Akhir Fase 9 pada split `test` terkunci (n=68, 3 run independen).

Menjalankan seluruh B0-B6 dan ablasi A1-A7 pada satu sesi vLLM BF16 (+ 3 adapter LoRA c0)
secara resumable, lalu menjalankan penilai klaim NLI independen (`xlm-roberta-large-xnli`),
menghitung paired bootstrap 95% CI (10.000 resample), fairness per fakultas/jenjang,
dan mengekspor seluruh manifest ringkasan untuk laporan akhir.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import shutil
import subprocess
import sys
from pathlib import Path
from statistics import fmean
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from siram.eval.a5 import tool_metrics
from siram.eval.answer_metrics import (
    aggregate_across_runs,
    evaluate_run_dir,
    load_gold_map,
)
from siram.io_utils import read_jsonl, write_json

DEFAULT_SEEDS: Tuple[int, ...] = (42, 43, 44)
EXPECTED_TEST_SHA256 = "63c7591747251a1912af46f6a167c82af2a1940d3d0e13cbec38af17e640fe26"
EXPECTED_QRELS_SHA256 = "45484209f468ba9aec32750089d69e0e94687641dd6d780fc687884352211a5b"
EXPECTED_ADAPTER_SHA256: Dict[int, str] = {
    42: "36cbc52b08b981d679968e37d79426b7072cdad4a98081f652278a20ceef11d5",
    43: "4be8b417fac1f3f2aa6d18819082f566eeb7a33eddfd7bb87c0623697ad8f7bc",
    44: "ae7316da1ddcf39fbd8a0bff32dc74d20e59016895cc22baf7bb940c5c887987",
}

A1_STRATEGIES = ("fixed_small", "fixed_large", "section_aware", "hierarchical")
A2_MODES = (
    ("dense_nofilter", "dense", False),
    ("bm25_nofilter", "bm25", False),
    ("hybrid_rrf_nofilter", "hybrid_rrf", False),
    ("hybrid_rerank_nofilter", "hybrid_rerank", False),
    ("hybrid_rerank_filter_on", "hybrid_rerank", True),
)


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_preflight_gates(
    benchmark_dir: Path,
    adapters_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    """Verifikasi hash split `test` terkunci, `qrels`, dan 3 bobot adapter B5 c0 sebelum menyentuh `test`."""
    test_path = benchmark_dir / "benchmark_test.jsonl"
    qrels_path = benchmark_dir / "qrels.jsonl"
    test_sha = _sha256(test_path)
    qrels_sha = _sha256(qrels_path)
    if test_sha != EXPECTED_TEST_SHA256:
        raise ValueError(f"SHA-256 benchmark_test.jsonl berubah: {test_sha} != {EXPECTED_TEST_SHA256}")
    if qrels_sha != EXPECTED_QRELS_SHA256:
        raise ValueError(f"SHA-256 qrels.jsonl berubah: {qrels_sha} != {EXPECTED_QRELS_SHA256}")

    adapter_checks: Dict[str, Any] = {}
    if adapters_dir is not None:
        for seed, expected_sha in EXPECTED_ADAPTER_SHA256.items():
            weight_path = adapters_dir / f"seed_{seed}" / "best" / "adapter_model.safetensors"
            if not weight_path.is_file():
                weight_path = adapters_dir / f"seed_{seed}" / "adapter_model.safetensors"
            if not weight_path.is_file():
                raise FileNotFoundError(f"Bobot adapter B5 seed_{seed} tidak ditemukan di {adapters_dir}")
            actual_sha = _sha256(weight_path)
            if actual_sha != expected_sha:
                raise ValueError(f"SHA-256 adapter seed_{seed} tidak cocok: {actual_sha} != {expected_sha}")
            adapter_checks[str(seed)] = {"path": str(weight_path), "sha256": actual_sha, "ok": True}

    return {
        "benchmark_test_sha256": test_sha,
        "qrels_sha256": qrels_sha,
        "adapters": adapter_checks,
        "preflight_ok": True,
    }


def _common_gen_flags(opts: argparse.Namespace) -> List[str]:
    return [
        "--split", "test",
        "--backend", "openai",
        "--api-base", opts.api_base,
        "--qdrant-url", opts.qdrant_url,
        "--embedding-model", "intfloat/multilingual-e5-small",
        "--reranker-model", "BAAI/bge-reranker-v2-m3",
        "--num-ctx", str(opts.num_ctx),
        "--num-predict", str(opts.num_predict),
        "--tokenizer", "Qwen/Qwen3-1.7B",
        "--tokenizer-download",
        "--strict-context",
        "--no-progress",
        "--benchmark-dir", str(opts.benchmark_dir),
        "--processed-dir", str(opts.processed_dir),
    ]


def build_test_generation_jobs(opts: argparse.Namespace) -> List[Tuple[str, List[str], bool]]:
    """Daftar seluruh perintah generasi Fase 9 pada split `test` (nama_arm, cmd, is_b6)."""
    common = _common_gen_flags(opts)
    out = Path(opts.output)
    jobs: List[Tuple[str, List[str], bool]] = []

    # B0, B1, B2, B3a, B3 (masing-masing 3 run independen seed 42, 43, 44)
    for cfg, extra in [
        ("b0", []),
        ("b1", []),
        ("b2", ["--strategy", "fixed_large"]),
        ("b3a", ["--strategy", "fixed_large"]),
        ("b3", ["--strategy", "section_aware"]),
    ]:
        jobs.append(
            (
                cfg,
                [
                    sys.executable, "-m", "siram", "generate",
                    "--config", cfg,
                    "--model", opts.model,
                    "--runs", "3",
                    "--seed", "42",
                    "--resume",
                    "--results-dir", str(out / cfg),
                    *extra,
                    *common,
                ],
                False,
            )
        )

    # B4 official + A3 control (b4_noverifier) + A6 control (b4_fixed) + A7 (low_k3, high_k8)
    b4_base = [
        "--config", "b4",
        "--model", opts.model,
        "--strategy", "section_aware",
        "--planner", "none",
        "--adaptive-sufficiency-threshold", "0.95",
        "--no-attribution-check",
        "--verifier", "nli",
        "--nli-threshold", "0.5",
        "--nli-device", opts.nli_device,
        "--runs", "3",
        "--seed", "42",
        "--resume",
    ]
    for arm_name, extra in [
        ("b4", ["--adaptive-max-retries", "1"]),
        ("b4_noverifier", ["--adaptive-max-retries", "1", "--no-verifier"]),
        ("b4_fixed", ["--adaptive-max-retries", "0"]),
        ("a7_low_k3", ["--adaptive-max-retries", "1", "--context-top-k", "3", "--allow-preset-override"]),
        ("a7_high_k8", ["--adaptive-max-retries", "1", "--context-top-k", "8", "--allow-preset-override"]),
    ]:
        jobs.append(
            (
                arm_name,
                [
                    sys.executable, "-m", "siram", "generate",
                    *b4_base,
                    *extra,
                    "--results-dir", str(out / arm_name),
                    *common,
                ],
                False,
            )
        )

    # B5 official: 3 adapter LoRA c0 terpisah (seed 42, 43, 44)
    for idx, seed in enumerate(DEFAULT_SEEDS, start=1):
        jobs.append(
            (
                f"b5_seed_{seed}",
                [
                    sys.executable, "-m", "siram", "generate",
                    "--config", "b5",
                    "--model", f"b5_c0_s{seed}",
                    "--strategy", "section_aware",
                    "--planner", "none",
                    "--adaptive-max-retries", "1",
                    "--adaptive-sufficiency-threshold", "0.95",
                    "--no-attribution-check",
                    "--verifier", "nli",
                    "--nli-threshold", "0.5",
                    "--nli-device", opts.nli_device,
                    "--runs", "1",
                    "--seed", str(seed),
                    "--resume",
                    "--results-dir", str(out / "b5" / f"seed_{seed}"),
                    *common,
                ],
                False,
            )
        )

    # B6 official (v1, A5.1 = 4 alat inti) + A5 control (A5.0 = 0 alat), 3 seed terpisah
    for arm_name, n_tools in (("b6_a50", 0), ("b6", 4)):
        for seed in DEFAULT_SEEDS:
            jobs.append(
                (
                    f"{arm_name}_seed_{seed}",
                    [
                        sys.executable, "-m", "siram", "generate",
                        "--config", "b6",
                        "--model", opts.model,
                        "--strategy", "section_aware",
                        "--planner", "none",
                        "--adaptive-max-retries", "1",
                        "--adaptive-sufficiency-threshold", "0.95",
                        "--no-attribution-check",
                        "--verifier", "nli",
                        "--nli-threshold", "0.5",
                        "--nli-device", opts.nli_device,
                        "--b6-version", "v1",
                        "--b6-parent", "b4",
                        "--b6-tools", str(n_tools),
                        "--b6-evidence-tokens", "4000",
                        "--runs", "1",
                        "--seed", str(seed),
                        "--results-dir", str(out / arm_name / f"seed_{seed}"),
                        *common,
                    ],
                    True,
                )
            )
    return jobs


def run_retrieval_a1_a2_test(opts: argparse.Namespace) -> Dict[str, Any]:
    """Jalankan evaluasi retrieval A1 (4 strategi dense) dan A2 (5 mode pada section_aware) di `test`."""
    ret_out = Path(opts.output) / "retrieval_test"
    ret_out.mkdir(parents=True, exist_ok=True)
    a1_rows: Dict[str, Any] = {}
    a2_rows: List[Dict[str, Any]] = []

    for strat in A1_STRATEGIES:
        out_file = ret_out / f"a1_{strat}_dense.json"
        if not out_file.is_file():
            subprocess.run(
                [
                    sys.executable, "-m", "siram", "eval-retrieval",
                    "--split", "test",
                    "--strategy", strat,
                    "--mode", "dense",
                    "--no-query-filters",
                    "--qdrant-url", opts.qdrant_url,
                    "--processed-dir", str(opts.processed_dir),
                    "--benchmark-dir", str(opts.benchmark_dir),
                    "--output", str(out_file),
                ],
                check=True,
            )
        a1_rows[strat] = json.loads(out_file.read_text(encoding="utf-8"))

    for label, mode, use_filter in A2_MODES:
        out_file = ret_out / f"a2_section_aware_{label}.json"
        if not out_file.is_file():
            cmd = [
                sys.executable, "-m", "siram", "eval-retrieval",
                "--split", "test",
                "--strategy", "section_aware",
                "--mode", mode,
                "--qdrant-url", opts.qdrant_url,
                "--processed-dir", str(opts.processed_dir),
                "--benchmark-dir", str(opts.benchmark_dir),
                "--output", str(out_file),
            ]
            if not use_filter:
                cmd.append("--no-query-filters")
            subprocess.run(cmd, check=True)
        row = json.loads(out_file.read_text(encoding="utf-8"))
        row["variant"] = label
        a2_rows.append(row)

    summary = {"split": "test", "a1_dense": a1_rows, "a2_section_aware": a2_rows}
    write_json(summary, ret_out / "retrieval_a1_a2_test_summary.json")
    return summary


def run_judge_all_test(opts: argparse.Namespace) -> None:
    """Jalankan penilai klaim NLI independen pada seluruh arm RAG Fase 9."""
    configs = [
        "b2/b2",
        "b3a/b3a",
        "b3/b3",
        "b4/b4",
        "b4_noverifier/b4",
        "b4_fixed/b4",
        "a7_low_k3/b4",
        "a7_high_k8/b4",
        *(f"b5/seed_{s}/b5" for s in DEFAULT_SEEDS),
        *(f"b6_a50/seed_{s}/b6" for s in DEFAULT_SEEDS),
        *(f"b6/seed_{s}/b6" for s in DEFAULT_SEEDS),
    ]
    subprocess.run(
        [
            sys.executable, "-m", "siram", "judge-claims",
            "--results-dir", str(opts.output),
            "--configs", *configs,
            "--device", opts.nli_device,
        ],
        check=True,
    )


def _paired_bootstrap(a: Mapping[str, float], b: Mapping[str, float], n_resamples: int = 10000, seed: int = 42) -> Dict[str, Any]:
    qids = sorted(set(a) & set(b))
    if not qids:
        return {"n": 0, "delta": None, "ci_low": None, "ci_high": None, "significant": False}
    diffs = [float(a[q]) - float(b[q]) for q in qids]
    obs = fmean(diffs)
    rng = random.Random(seed)
    n = len(diffs)
    samples = sorted(fmean(diffs[rng.randrange(n)] for _ in range(n)) for _ in range(n_resamples))
    lo = samples[int(0.025 * n_resamples)]
    hi = samples[int(0.975 * n_resamples)]
    return {
        "n": n,
        "delta": round(obs, 4),
        "ci_low": round(lo, 4),
        "ci_high": round(hi, 4),
        "significant": bool(lo > 0.0 or hi < 0.0),
    }


def _percentile(vals: Sequence[float], pct: float) -> float:
    if not vals:
        return 0.0
    s = sorted(float(v) for v in vals)
    idx = min(len(s) - 1, max(0, int(round((pct / 100.0) * (len(s) - 1)))))
    return s[idx]


def _resolve_arm_run_dirs(out: Path, arm: str) -> List[Path]:
    if arm == "b5":
        return [out / "b5" / f"seed_{s}" / "b5" / "run_1" for s in DEFAULT_SEEDS]
    if arm in ("b6", "b6_a50"):
        return [out / arm / f"seed_{s}" / "b6" / "run_1" for s in DEFAULT_SEEDS]
    cfg = "b4" if arm in ("b4", "b4_noverifier", "b4_fixed", "a7_low_k3", "a7_high_k8") else arm
    return [out / arm / cfg / f"run_{i}" for i in (1, 2, 3)]


def summarize_phase9_test(
    results_root: Path,
    benchmark_dir: Path,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    bench_file = benchmark_dir / "benchmark_test.jsonl"
    qrels_file = benchmark_dir / "qrels.jsonl"
    gold = load_gold_map(bench_file)

    all_arms = (
        "b0", "b1", "b2", "b3a", "b3",
        "b4_noverifier", "b4_fixed", "b4",
        "b5", "b6_a50", "b6",
        "a7_low_k3", "a7_high_k8",
    )
    systems: Dict[str, Any] = {}
    q_comp: Dict[str, Dict[str, float]] = {}
    q_f1: Dict[str, Dict[str, float]] = {}

    for arm in all_arms:
        run_dirs = [rd for rd in _resolve_arm_run_dirs(results_root, arm) if (rd / "items.jsonl").is_file()]
        if not run_dirs:
            continue
        run_metrics: List[Dict[str, Any]] = []
        qc: Dict[str, List[float]] = {}
        qf: Dict[str, List[float]] = {}
        slice_comp: Dict[str, List[float]] = {}
        latencies: List[float] = []
        ctx_toks: List[float] = []
        tot_toks: List[float] = []
        all_rows: List[Dict[str, Any]] = []
        n_invalid = n_trunc = n_over = n_ptrunc = n_unenf = 0

        for rd in run_dirs:
            items = read_jsonl(rd / "items.jsonl")
            all_rows.extend(items)
            ev = evaluate_run_dir(rd, gold_map=gold, qrels_file=qrels_file)
            run_metrics.append(ev["metrics"])
            for row in ev["per_item"]:
                qid = str(row["query_id"])
                qc.setdefault(qid, []).append(float(row["composite"]))
                slice_comp.setdefault(str(row["slice"]), []).append(float(row["composite"]))
                if row["answerability"] == "answerable":
                    qf.setdefault(qid, []).append(float(row["f1"]))
            for it in items:
                latencies.append(float(it.get("total_s") or 0.0) + float(it.get("retrieval_s") or 0.0))
                ctx_toks.append(float(it.get("context_tokens") or 0.0))
                tot_toks.append(float(it.get("prompt_tokens") or 0.0) + float(it.get("completion_tokens") or 0.0))
                n_invalid += int(not it.get("valid"))
                n_trunc += int(bool(it.get("output_truncated")))
                n_over += int(bool(it.get("context_overflow_risk")))
                n_ptrunc += int(bool(it.get("prompt_truncated")))
                n_unenf += int(bool(it.get("json_unenforced")))

        var = aggregate_across_runs(run_metrics)["metrics"]
        q_comp[arm] = {q: fmean(v) for q, v in qc.items()}
        q_f1[arm] = {q: fmean(v) for q, v in qf.items()}

        def _m(key: str) -> Optional[float]:
            val = var.get(key, {}).get("mean")
            return None if val is None else round(float(val), 4)

        def _s(key: str) -> Optional[float]:
            val = var.get(key, {}).get("sd")
            return None if val is None else round(float(val), 4)

        n_tot = len(latencies)
        comp = float(_m("headline.Composite_Task_Score") or 0.0)
        mean_s = fmean(latencies) if latencies else 0.0
        mean_tot = fmean(tot_toks) if tot_toks else 0.0

        rec: Dict[str, Any] = {
            "n_runs": len(run_dirs),
            "n_items_total": n_tot,
            "F1": _m("headline.Answerable_Token_F1"),
            "F1_sd": _s("headline.Answerable_Token_F1"),
            "ROUGE_L": _m("headline.Answerable_ROUGE_L"),
            "Composite": _m("headline.Composite_Task_Score"),
            "Composite_sd": _s("headline.Composite_Task_Score"),
            "AbstRecall": _m("headline.Abstain_Recall"),
            "OverAbst": _m("headline.Over_Abstain_Rate"),
            "FalseConf": _m("headline.False_Confident_Rate"),
            "Temporal": _m("headline.Temporal_Accuracy"),
            "UnsupClaim": _m("headline.Unsupported_Claim_Rate"),
            "UnsupSent": _m("headline.Unsupported_Answer_Sentence_Rate"),
            "DocEvRecall": _m("retrieval.doc_evidence_recall"),
            "CitPrec": _m("retrieval.citation_precision"),
            "QuoteSupport": _m("citations.quote_support_rate"),
            "ID_F1": _m("id_vs_ood.id.Answerable_Token_F1"),
            "OOD_F1": _m("id_vs_ood.ood.Answerable_Token_F1"),
            "ID_Temporal": _m("id_vs_ood.id.Temporal_Accuracy"),
            "OOD_Temporal": _m("id_vs_ood.ood.Temporal_Accuracy"),
            "by_slice_composite": {sl: round(fmean(vs), 4) for sl, vs in sorted(slice_comp.items())},
            "mean_context_tokens": round(fmean(ctx_toks), 1) if ctx_toks else 0.0,
            "mean_total_tokens": round(mean_tot, 1),
            "mean_s": round(mean_s, 3),
            "p95_s": round(_percentile(latencies, 95.0), 3),
            "tokens_per_composite": round(mean_tot / comp, 1) if comp > 0 else None,
            "seconds_per_composite": round(mean_s / comp, 2) if comp > 0 else None,
            "valid_rate": round(1.0 - n_invalid / n_tot, 4) if n_tot else 0.0,
            "trunc_rate": round(n_trunc / n_tot, 4) if n_tot else 0.0,
            "n_overflow": n_over,
            "n_ptrunc": n_ptrunc,
            "n_unenf": n_unenf,
        }
        if arm in ("b6", "b6_a50"):
            rec["tools"] = tool_metrics(all_rows, {}, {})
        systems[arm] = rec

    # Paired bootstrap untuk semua perbandingan resmi
    pair_specs = [
        ("B1-B0", "b1", "b0"),
        ("B2-B1", "b2", "b1"),
        ("B3a-B2", "b3a", "b2"),
        ("B3-B3a", "b3", "b3a"),
        ("B4-B3", "b4", "b3"),
        ("A3: B4-NoVerifier", "b4", "b4_noverifier"),
        ("A6: B4-Fixed", "b4", "b4_fixed"),
        ("A4: B5-B4", "b5", "b4"),
        ("B6-B4 (Parent)", "b6", "b4"),
        ("A5: B6-A5.0", "b6", "b6_a50"),
        ("A7: Mid-Low", "b4", "a7_low_k3"),
        ("A7: High-Mid", "a7_high_k8", "b4"),
        ("A7: High-Low", "a7_high_k8", "a7_low_k3"),
    ]
    bootstrap_pairs: Dict[str, Any] = {}
    for label, left, right in pair_specs:
        if left in q_comp and right in q_comp:
            bootstrap_pairs[label] = {
                "F1": _paired_bootstrap(q_f1[left], q_f1[right]),
                "Composite": _paired_bootstrap(q_comp[left], q_comp[right]),
            }

    # Bangun ringkasan A7 khusus test (memakai b4 sebagai mid_k5!)
    scripts_dir = str(Path(__file__).resolve().parent)
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)
    from phase8_a7 import mark_pareto_frontier

    a7_levels: Dict[str, Any] = {}
    for lvl, arm_k, top_k in (("low_k3", "a7_low_k3", 3), ("mid_k5", "b4", 5), ("high_k8", "a7_high_k8", 8)):
        if arm_k in systems:
            a7_levels[lvl] = {"level": lvl, "top_k": top_k, **systems[arm_k]}
    pareto_marked = mark_pareto_frontier(list(a7_levels.values())) if a7_levels else []
    for row in pareto_marked:
        a7_levels[row["level"]]["pareto_optimal"] = row["pareto_optimal"]

    a7_test_summary = {
        "ablation": "A7",
        "split": "test",
        "split_sha256": EXPECTED_TEST_SHA256,
        "base_config": "b4_current",
        "levels": a7_levels,
        "pareto_frontier": [r["level"] for r in pareto_marked if r["pareto_optimal"]],
    }

    main_summary = {
        "phase": "9",
        "split": "test",
        "split_sha256": EXPECTED_TEST_SHA256,
        "n_queries": len(gold),
        "systems": systems,
        "bootstrap_pairs": bootstrap_pairs,
    }
    return main_summary, a7_test_summary


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Jalankan batch evaluasi akhir Fase 9 pada split `test`.")
    parser.add_argument("--stage", choices=("preflight", "retrieval", "generate", "judge", "summarize", "all"), default="all")
    parser.add_argument("--model", default="qwen3-1.7b")
    parser.add_argument("--api-base", default="http://localhost:8000/v1")
    parser.add_argument("--qdrant-url", default="http://localhost:6333")
    parser.add_argument("--benchmark-dir", type=Path, default=Path("data/benchmark_v1_1"))
    parser.add_argument("--processed-dir", type=Path, default=Path("data/processed_v1_1"))
    parser.add_argument("--adapters-dir", type=Path, default=None)
    parser.add_argument("--output", type=Path, default=Path("results/phase9_test"))
    parser.add_argument("--summary-out", type=Path, default=Path("results/manifests/phase9_test_summary.json"))
    parser.add_argument("--a7-summary-out", type=Path, default=Path("results/manifests/phase9_a7_test_summary.json"))
    parser.add_argument("--num-ctx", type=int, default=12288)
    parser.add_argument("--num-predict", type=int, default=1024)
    parser.add_argument("--nli-device", default="cuda")
    opts = parser.parse_args(argv)

    if opts.stage in ("preflight", "all"):
        pf = verify_preflight_gates(opts.benchmark_dir, opts.adapters_dir)
        print("Preflight G1-G10:", json.dumps(pf, indent=2))

    if opts.stage in ("retrieval", "all"):
        run_retrieval_a1_a2_test(opts)

    if opts.stage in ("generate", "all"):
        for arm_name, cmd, is_b6 in build_test_generation_jobs(opts):
            if is_b6:
                # Untuk B6 (tanpa --resume), lewati jika run_1/items.jsonl sudah lengkap 68 query
                res_dir = Path(cmd[cmd.index("--results-dir") + 1])
                items_f = res_dir / "b6" / "run_1" / "items.jsonl"
                if items_f.is_file() and len(read_jsonl(items_f)) == 68:
                    print(f"[SKIP] {arm_name} sudah lengkap 68/68.")
                    continue
                if (res_dir / "b6").exists():
                    shutil.rmtree(res_dir / "b6")
            print(f"\n=== Phase 9 Test: {arm_name} ===", flush=True)
            subprocess.run(cmd, check=True)

    if opts.stage in ("judge", "all"):
        run_judge_all_test(opts)

    if opts.stage in ("summarize", "all"):
        main_summary, a7_summary = summarize_phase9_test(opts.output, opts.benchmark_dir)
        write_json(main_summary, opts.summary_out)
        write_json(a7_summary, opts.a7_summary_out)
        print("Ringkasan tersimpan:", opts.summary_out, "dan", opts.a7_summary_out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
