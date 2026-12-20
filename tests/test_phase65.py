"""Uji notebook 06b tanpa Colab, model, atau berkas benchmark."""

import ast
import json
import math
import random
import shlex
import statistics
import unittest
from pathlib import Path

from siram.cli import build_parser
from siram.eval.answer_metrics import aggregate_across_runs, evaluate_items

DIR = Path(__file__).resolve().parents[1] / "notebooks" / "colab"


def sources(prefix):
    data = json.loads(next(DIR.glob(f"{prefix}_*.ipynb")).read_text(encoding="utf8"))
    return ["".join(c["source"]) for c in data["cells"] if c["cell_type"] == "code"]


def helpers():
    env = {
        "random": random,
        "math": math,
        "st": statistics,
        "aggregate_across_runs": aggregate_across_runs,
        "MODEL_ID": "Qwen/Qwen3-1.7B",
        "SERVED": "qwen3-1.7b",
        "ROOT": Path("local"),
        "BENCH": Path("bench"),
        "ARCHIVE": Path("out"),
        "PROC": Path("proc"),
        "EMBEDDING_MODEL": "embed",
        "RERANKER_MODEL": "rerank",
        "QDRANT_URL": "http://localhost:6333",
        "BACKEND_ARGS": "--backend openai --api-base http://localhost:8000/v1",
    }
    for cell in sources("06b"):
        for node in ast.parse(cell).body:
            if isinstance(node, ast.FunctionDef) or (
                isinstance(node, ast.Assign)
                and isinstance(node.targets[0], ast.Name)
                and node.targets[0].id in {"ARMS", "SEEDS", "PAIRS"}
            ):
                # Load only definitions and the experiment matrix from the local notebook.
                exec(compile(ast.Module([node], type_ignores=[]), "06b", "exec"), env)  # noqa: S102
    return env


class Phase65(unittest.TestCase):
    def test_notebooks(self):
        for prefix in ("05", "06", "06b"):
            for cell in sources(prefix):
                ast.parse(cell)
        text = " ".join(sources("06b"))
        for forbidden in ("--split test", "train.py", "pkill", "benchmark_all.jsonl"):
            self.assertNotIn(forbidden, text)
        self.assertIn("best_sha256", text)
        self.assertNotIn("mean_latency_s", " ".join(sources("06")))

    def test_commands(self):
        e = helpers()
        parser = build_parser()
        self.assertEqual(e["SEEDS"], [42, 43, 44])
        self.assertEqual(len(e["ARMS"]), 5)
        for name, (cfg, planner, retries) in e["ARMS"].items():
            for seed in e["SEEDS"]:
                cmd = shlex.split(e["command"](name, seed, "out"))
                a = parser.parse_args(cmd[3:])
                self.assertEqual(
                    (a.split, a.runs, a.seed, a.config), ("dev", 1, seed, cfg)
                )
                self.assertEqual(
                    (a.planner, a.adaptive_max_retries), (planner, retries)
                )
                self.assertEqual(
                    a.model, "qwen3-1.7b" if cfg == "b4" else f"b5_c0_s{seed}"
                )
                self.assertTrue(a.no_attribution_check and a.strict_context)
        for a, b in e["PAIRS"].values():
            self.assertEqual(sum(x != y for x, y in zip(e["ARMS"][a], e["ARMS"][b])), 1)

    def test_latency_and_archive(self):
        e = helpers()
        metric = {"n": 3, "mean": 0.4, "sd": 0.02}
        var = {
            "metrics": {
                "headline." + k: metric
                for k in ("Answerable_Token_F1", "Composite_Task_Score")
            }
        }
        seeds = {f"run_{i}": s for i, s in enumerate(e["SEEDS"], 1)}

        def read(p):
            if p.name == "metrics.json":
                return {"configs": {"b5": {"variance": var}}}
            return {
                "benchmark": {"split": "dev"},
                "generator": {"model": f"b5_c0_s{seeds[p.parent.name]}"},
            }

        e.update(
            read=read,
            rows_at=lambda p: [
                {"seed": seeds[p.name], "split": "dev", "total_s": 3, "retrieval_s": 2}
                for _ in range(16)
            ],
        )
        out = e["recover"](Path("fixture"))
        self.assertEqual(
            (out["mean_s"], out["generation_s"], out["F1_std"]), (5, 3, 0.02)
        )
        metric["sd"] = None
        with self.assertRaises(ValueError):
            e["recover"](Path("fixture"))

    def test_summary_with_real_evaluator(self):
        e = helpers()
        gold = {
            str(i): {
                "query_id": str(i),
                "gold_answer": "contoh",
                "slice": str(i // 4),
                "answerability": "answerable" if i < 12 else "unanswerable",
            }
            for i in range(16)
        }

        def rows(rd, *args):
            return [
                {
                    "query_id": q,
                    "slice": g["slice"],
                    "valid": True,
                    "parsed": {"answer": "contoh"},
                    "total_s": 1,
                    "retrieval_s": 0.25,
                    "retrieval_attempts": 1,
                    "n_subqueries": 1,
                    "output_truncated": False,
                    "context_overflow_risk": False,
                    "prompt_truncated": False,
                    "json_unenforced": False,
                    "prompt_tokens": 100,
                    "completion_tokens": 20,
                }
                for q, g in gold.items()
            ]

        def evaluate(rd, **kwargs):
            ev = evaluate_items(rows(rd), gold_map=gold)
            return {"metrics": ev["aggregate"], "per_item": ev["per_item"]}

        e.update(
            GOLD=gold, validate=rows, evaluate_run_dir=evaluate, save=lambda *a: None
        )
        metrics, scores = {}, {}
        for name in e["ARMS"]:
            metrics[name], scores[name] = e["summarize"](name)
        result = e["compare"](*e["PAIRS"]["A6"], metrics, scores)
        self.assertEqual(result["bootstrap"]["F1"]["n"], 12)
        self.assertEqual(result["bootstrap"]["Composite"]["n"], 16)
        self.assertEqual(result["delta"]["Composite"], 0)
        self.assertFalse(metrics["b4_planner"]["gates_ok"])
        self.assertTrue(metrics["b4_current"]["gates_ok"])
