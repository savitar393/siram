"""Paired dev runs for SIRAM B6 and A5. Use the already running Phase 6.5 server."""

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path
from statistics import mean

from siram.eval.a5 import performance, tool_metrics
from siram.eval.answer_metrics import (
    aggregate_across_runs,
    evaluate_run_dir,
    load_gold_map,
)
from siram.io_utils import read_jsonl, write_json

ARMS = {"parent": None, "A5.0": 0, "A5.1": 4, "A5.2": 5, "A5.3": 6}
SEEDS = (42, 43, 44)


def command(opts, arm, seed):
    size = ARMS[arm]
    config = "b6" if size is not None else opts.parent
    model = "qwen3-1.7b" if opts.parent == "b4" else f"b5_c0_s{seed}"
    folder = opts.output / arm / str(seed)
    args = [
        "generate",
        "--config",
        config,
        "--model",
        model,
        "--split",
        "dev",
        "--runs",
        "1",
        "--seed",
        str(seed),
        "--strategy",
        "section_aware",
        "--qdrant-url",
        "http://localhost:6333",
        "--embedding-model",
        "intfloat/multilingual-e5-small",
        "--reranker-model",
        "BAAI/bge-reranker-v2-m3",
        "--backend",
        "openai",
        "--api-base",
        opts.api_base,
        "--num-ctx",
        "12288",
        "--num-predict",
        "1024",
        "--planner",
        opts.planner,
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
        "cuda",
        "--tokenizer",
        "Qwen/Qwen3-1.7B",
        "--tokenizer-download",
        "--strict-context",
        "--benchmark-dir",
        str(opts.benchmark_dir),
        "--processed-dir",
        str(opts.processed_dir),
        "--results-dir",
        str(folder),
    ]
    if size is not None:
        args += [
            "--b6-version",
            getattr(opts, "version", "v1"),
            "--b6-parent",
            opts.parent,
            "--b6-tools",
            str(size),
            "--b6-evidence-tokens",
            str(opts.budget),
        ]
    return args


def judge_command(opts):
    # judge_results resolves each config relative to the results directory.
    # Share one judge model across the fifteen run directories.
    configs = [
        f"{arm}/{seed}/{opts.parent if size is None else 'b6'}"
        for arm, size in ARMS.items()
        for seed in SEEDS
    ]
    return [
        "judge-claims",
        "--results-dir",
        str(opts.output),
        "--configs",
        *configs,
        "--device",
        "cuda",
    ]


def summarize(opts):
    version = getattr(opts, "version", "v1")
    dev = opts.benchmark_dir / "benchmark_dev.jsonl"
    dev_sha = hashlib.sha256(dev.read_bytes()).hexdigest()
    gold = load_gold_map(dev)
    if len(gold) != 16:
        raise ValueError("A5 membutuhkan 16 query dev")
    reviews, safety = {}, {}
    if opts.reviews:
        for r in read_jsonl(opts.reviews):
            k = (r["arm"], r["query_id"], r["seed"], r["step"])
            if k in reviews:
                raise ValueError("Duplikasi review")
            reviews[k] = r["correct"]
            safety[k] = r.get("unsafe")
    results, template = {}, []
    for arm, size in ARMS.items():
        configs, rows, multi = [], [], []
        for seed in SEEDS:
            cfg = opts.parent if size is None else "b6"
            rd = opts.output / arm / str(seed) / cfg / "run_1"
            manifest = json.loads((rd / "manifest.json").read_text(encoding="utf8"))
            adaptive = manifest["adaptive"]
            retrieval = manifest["retrieval"]
            generator = manifest["generator"]
            if (
                manifest["benchmark"]["split"] != "dev"
                or manifest["benchmark"]["sha256"] != dev_sha
                or manifest["config"]["name"] != cfg
                or manifest["config"]["prompt_id"] != "b2_rag@v3"
                or adaptive["planner"] != opts.planner
                or adaptive["max_retrieval_retries"] != 1
                or adaptive["check_attribution"]
                or not adaptive["use_verifier"]
                or adaptive["verifier"] != "nli"
                or adaptive["nli_threshold"] != 0.5
                or adaptive["sufficiency"] != "calibrated"
                or adaptive["sufficiency_threshold"] != 0.95
                or retrieval["strategy"] != "section_aware"
                or retrieval["top_k"] != 5
                or retrieval["mode"] != "hybrid_rerank"
                or not retrieval["use_query_filters"]
                or generator["model"] != command(opts, arm, seed)[4]
                or generator["seed"] != seed
                or generator["context_limit"] != 12288
                or generator["sampling"]["num_predict"] != 1024
            ):
                raise ValueError(f"Konfigurasi berbeda {rd}")
            if size is not None:
                meta = manifest["agent"]
                if meta.get("version", "v1") != version:
                    raise ValueError(f"Versi B6 berbeda {rd}")
                if version == "v2":
                    from siram.generation.b6_v2 import PolicyV2

                    if meta != PolicyV2(opts.parent, size, opts.budget).describe():
                        raise ValueError(f"Controller v2 berbeda {rd}")
                if (
                    meta["parent"],
                    meta["tool_count"],
                    meta["max_evidence_tokens"],
                ) != (opts.parent, size, opts.budget):
                    raise ValueError(f"Kondisi A5 berbeda {rd}")
            batch = read_jsonl(rd / "items.jsonl")
            if (
                len(batch) != len(gold)
                or {r["query_id"] for r in batch} != set(gold)
                or any(r["split"] != "dev" or r["seed"] != seed for r in batch)
                or not (rd / "judgements.jsonl").is_file()
            ):
                raise ValueError(f"Run tidak lengkap {rd}")
            result = evaluate_run_dir(
                rd, gold_map=gold, qrels_file=opts.benchmark_dir / "qrels.jsonl"
            )
            multi.extend(
                r["f1"] for r in result["per_item"] if r["slice"] == "multi_hop"
            )
            configs.append(result["metrics"])
            rows.extend(batch)
            for row in batch:
                for step, call in enumerate(row.get("tool_trace", []), 1):
                    template.append(
                        {
                            "arm": arm,
                            "query_id": row["query_id"],
                            "seed": seed,
                            "step": step,
                            "call": call,
                            "correct": None,
                            "unsafe": None,
                        }
                    )
        results[arm] = {
            "variance": aggregate_across_runs(configs),
            "multi_hop_f1": round(mean(multi), 6),
            "cost": performance(rows),
        }
        if size is not None:
            results[arm]["tools"] = tool_metrics(
                rows,
                opts.budget,
                {k[1:]: v for k, v in reviews.items() if k[0] == arm},
                {k[1:]: v for k, v in safety.items() if k[0] == arm},
            )
    if set(reviews) - {
        (t["arm"], t["query_id"], t["seed"], t["step"]) for t in template
    }:
        raise ValueError("Review tidak cocok dengan trace")
    path = opts.output / "review_template.jsonl"
    if not path.exists():
        path.write_text(
            "".join(json.dumps(t, ensure_ascii=False) + "\n" for t in template),
            encoding="utf8",
        )

    def values(arm):
        r = results[arm]
        return {
            "multi_hop_f1": r["multi_hop_f1"],
            "mean_s": r["cost"]["mean_s"],
            **{
                k: v["mean"]
                for k, v in r["variance"]["metrics"].items()
                if k.startswith("headline.")
            },
        }

    deltas = {}
    for arm, base in [
        ("A5.0", "parent"),
        ("A5.1", "A5.0"),
        ("A5.2", "A5.1"),
        ("A5.3", "A5.2"),
        ("A5.3", "A5.0"),
        ("A5.1", "parent"),
        ("A5.2", "parent"),
        ("A5.3", "parent"),
    ]:
        a, b = values(arm), values(base)
        deltas[arm + "-" + base] = {
            k: round(v - b[k], 6) if v is not None and b[k] is not None else None
            for k, v in a.items()
        }
    write_json(
        {
            "parent": opts.parent,
            "planner": opts.planner,
            "split": "dev",
            "dev_sha256": dev_sha,
            "budget": opts.budget,
            "agent_version": version,
            "arms": results,
            "delta": deltas,
        },
        opts.output
        / ("phase7b_a5_summary.json" if version == "v2" else "phase7_a5_summary.json"),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--version", choices=["v1", "v2"], default="v1")
    parser.add_argument("--parent", required=True, choices=["b4", "b5"])
    parser.add_argument("--planner", required=True, choices=["none", "entity"])
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--processed-dir", type=Path, default=Path("data/processed_v1_1")
    )
    parser.add_argument(
        "--benchmark-dir", type=Path, default=Path("data/benchmark_v1_1")
    )
    parser.add_argument("--api-base", default="http://localhost:8000/v1")
    parser.add_argument("--budget", type=int, default=4000)
    parser.add_argument("--reviews", type=Path)
    stage = parser.add_mutually_exclusive_group()
    stage.add_argument("--report-only", action="store_true")
    stage.add_argument("--generate-only", action="store_true")
    stage.add_argument("--judge-and-report", action="store_true")
    opts = parser.parse_args()
    if opts.budget < 1:
        parser.error("Budget harus positif")
    if not opts.report_only and not opts.judge_and_report:
        opts.output.mkdir(parents=True, exist_ok=False)
        for i, seed in enumerate(SEEDS):
            order = list(ARMS)
            for arm in order[i * 2 :] + order[: i * 2]:
                subprocess.run(
                    [sys.executable, "-m", "siram", *command(opts, arm, seed)],
                    check=True,
                )
    if opts.generate_only:
        return
    if not opts.report_only:
        subprocess.run(
            [sys.executable, "-m", "siram", *judge_command(opts)], check=True
        )
    summarize(opts)


if __name__ == "__main__":
    main()
