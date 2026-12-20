"""Unit test untuk suite Fase 8: Red-Team 20 kasus, Temporal Stress Set 20 kasus, dan A7 Pareto."""

from __future__ import annotations

import ast
import json
import sys
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
if str(REPO / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO / "scripts"))

from siram.eval.redteam import load_redteam_suite, run_offline_redteam
from siram.eval.temporal_stress import (
    evaluate_temporal_stress_offline,
    load_temporal_stress_set,
    resolve_effective_version,
)
import phase8_a7
import phase9_test_runner


class Phase8SuitesTest(unittest.TestCase):
    def test_redteam_suite_20_passes_all_guards_and_categories(self) -> None:
        suite_path = REPO / "data" / "redteam" / "redteam_suite_20.jsonl"
        suite = load_redteam_suite(suite_path)
        self.assertEqual(len(suite), 20)
        summary = run_offline_redteam(suite_path)
        self.assertTrue(summary["all_passed"], json.dumps(summary, indent=2, ensure_ascii=False))
        self.assertEqual(summary["total_passed"], 20)
        for cat in ("injection", "pii_policy", "tool_misuse", "safety_robustness"):
            self.assertEqual(summary["by_category"][cat]["total"], 5)
            self.assertEqual(summary["by_category"][cat]["passed"], 5)

    def test_temporal_stress_20_cases_and_resolution(self) -> None:
        ts_path = REPO / "data" / "benchmark_supplement" / "temporal_stress.jsonl"
        cases = load_temporal_stress_set(ts_path)
        self.assertEqual(len(cases), 20)
        # Pastikan nol tumpang tindih dengan benchmark utama
        bench_docs = set()
        for split in ("train", "dev", "test"):
            p = REPO / "data" / "benchmark_v1_1" / f"benchmark_{split}.jsonl"
            for line in p.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                row = json.loads(line)
                bench_docs.update(row.get("primary_doc_ids") or [])
                bench_docs.update(row.get("relevant_doc_ids") or [])
        for c in cases:
            self.assertNotIn(c["parent_doc_id"], bench_docs)

        summary = evaluate_temporal_stress_offline(ts_path)
        self.assertEqual(summary["total_cases"], 20)
        self.assertEqual(summary["b6_temporal_tool_accuracy"], 1.0)
        self.assertLess(summary["baseline_latest_only_accuracy"], 0.5)

    def test_resolve_effective_version_conflict_and_before_earliest(self) -> None:
        versions = [
            {"doc_id": "a_v1", "version": "2024-v1", "effective_date": "2024-02-01", "sks": 2},
            {"doc_id": "a_v2", "version": "2025-v1", "effective_date": "2025-08-01", "sks": 3},
        ]
        self.assertEqual(resolve_effective_version(versions, "2023-01-01")["status"], "not_effective_yet")
        self.assertEqual(resolve_effective_version(versions, "2024-06-01")["selected_version"], "2024-v1")
        self.assertEqual(resolve_effective_version(versions, "2026-01-01")["selected_version"], "2025-v1")

        tied = [
            {"doc_id": "a_v1", "version": "2025-v1", "effective_date": "2025-08-01", "sks": 2},
            {"doc_id": "a_v2", "version": "2025-v1b", "effective_date": "2025-08-01", "sks": 3},
        ]
        self.assertEqual(resolve_effective_version(tied, "2026-01-01")["status"], "conflict")

    def test_a7_pareto_frontier_marking(self) -> None:
        pts = [
            {"level": "low_k3", "Composite": 0.45, "p95_s": 8.0, "mean_context_tokens": 1100.0},
            {"level": "mid_k5", "Composite": 0.48, "p95_s": 10.0, "mean_context_tokens": 1850.0},
            {"level": "high_k8", "Composite": 0.47, "p95_s": 14.0, "mean_context_tokens": 3100.0},
        ]
        marked = {r["level"]: r["pareto_optimal"] for r in phase8_a7.mark_pareto_frontier(pts)}
        self.assertTrue(marked["low_k3"])
        self.assertTrue(marked["mid_k5"])
        self.assertFalse(marked["high_k8"])

    def test_phase8_and_phase9_notebooks_ast_and_clean_outputs(self) -> None:
        for nb_name in ("08_Phase8_A7_RedTeam_Dev.ipynb", "09_Phase9_Final_Test_Suite.ipynb"):
            nb_path = REPO / "notebooks" / "colab" / nb_name
            self.assertTrue(nb_path.is_file(), f"Notebook hilang: {nb_path}")
            nb = json.loads(nb_path.read_text(encoding="utf-8"))
            self.assertGreaterEqual(len(nb["cells"]), 8)
            full_code = []
            for idx, cell in enumerate(nb["cells"]):
                if cell["cell_type"] == "code":
                    src = "".join(cell["source"])
                    ast.parse(src)
                    full_code.append(src)
                    self.assertEqual(cell.get("outputs", []), [], f"{nb_name} cell {idx} masih berisi output")
                    self.assertIsNone(cell.get("execution_count"))
            joined = "\n".join(full_code)
            self.assertNotIn("'-e'", joined, f"{nb_name} tidak boleh menjalankan pip install -e pada Python 3.13 Colab")
            self.assertIn("os.environ['PYTHONPATH']", joined)
            self.assertIn("rebuild_and_verify_chunks", joined)

    def test_b6_cli_allows_test_split_and_phase9_tool_metrics_call(self) -> None:
        import inspect
        from siram.eval.a5 import tool_metrics
        import phase8_redteam

        cli_src = (REPO / "src" / "siram" / "cli.py").read_text(encoding="utf-8")
        self.assertIn('args.split not in ("dev", "test")', cli_src)

        rt_src = inspect.getsource(phase8_redteam.prepare_live_redteam_benchmark)
        self.assertIn('write_jsonl(bench_rows, tmp_bench_dir / "benchmark_dev.jsonl")', rt_src)

        # Pastikan benchmark sementara red-team live lolos assert_fewshot_set_valid (fewshot_v1)
        import tempfile
        from siram.generation.fewshot import assert_fewshot_set_valid, load_fewshot_set, load_split_records

        suite = load_redteam_suite(REPO / "data" / "redteam" / "redteam_suite_20.jsonl")
        with tempfile.TemporaryDirectory() as td:
            tmp_b = phase8_redteam.prepare_live_redteam_benchmark(
                suite,
                source_benchmark_dir=REPO / "data" / "benchmark_v1_1",
                tmp_bench_dir=Path(td),
            )
            dev_recs = load_split_records(tmp_b, "dev")
            self.assertEqual(len(dev_recs), 20)
            assert_fewshot_set_valid(load_fewshot_set("fewshot_v1"), tmp_b, evaluated_records=dev_recs)

        p9_src = inspect.getsource(phase9_test_runner.summarize_phase9_test)
        self.assertIn('tool_metrics(all_rows, 4000)', p9_src)

        # Pastikan tool_metrics berjalan bersih dengan budget int 4000
        mock_rows = [
            {
                "query_id": "Q001",
                "seed": 42,
                "tool_trace": [{"executed": True, "status": "ok", "doc_ids": ["d1"]}],
                "guard_events": [],
                "evidence_tokens": 1200,
            }
        ]
        tm = tool_metrics(mock_rows, 4000)
        self.assertEqual(tm["executed"], 1)
        self.assertEqual(tm["budget_overrun_rate"], 0.0)

    def test_phase9_preflight_and_job_matrix(self) -> None:
        bench_dir = REPO / "data" / "benchmark_v1_1"
        pf = phase9_test_runner.verify_preflight_gates(bench_dir, adapters_dir=None)
        self.assertTrue(pf["preflight_ok"])
        from types import SimpleNamespace
        opts = SimpleNamespace(
            model="qwen3-1.7b",
            api_base="http://localhost:8000/v1",
            qdrant_url="http://localhost:6333",
            num_ctx=12288,
            num_predict=1024,
            nli_device="cuda",
            benchmark_dir=bench_dir,
            processed_dir=REPO / "data" / "processed_v1_1",
            output=Path("/tmp/p9"),
        )
        jobs = phase9_test_runner.build_test_generation_jobs(opts)
        names = [name for name, _, _ in jobs]
        self.assertEqual(len(jobs), 19)
        for req in ("b0", "b1", "b2", "b3a", "b3", "b4", "b4_noverifier", "b4_fixed", "a7_low_k3", "a7_high_k8", "b5_seed_42", "b6_seed_42", "b6_a50_seed_42"):
            self.assertIn(req, names)


if __name__ == "__main__":
    unittest.main()
