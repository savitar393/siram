"""A5 CLI matrix and end-to-end offline report on fabricated dev rows."""

import ast
import hashlib
import json
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from scripts.audit_phase7_a5 import audit
from scripts.build_phase7_notebook import (
    BASE,
    COLAB,
    FILES,
    ROOT,
    V1,
    V2_FILES,
    V2_NAME,
)
from scripts.phase7_a5 import ARMS, SEEDS, command, judge_command, summarize
from siram.cli import build_parser
from siram.eval.claim_judge import judge_results
from siram.generation.b6_v2 import PolicyV2
from siram.io_utils import write_json, write_jsonl


class TestA5(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        path = Path(tmp.name)
        self.opts = SimpleNamespace(
            benchmark_dir=path,
            processed_dir=path,
            api_base="http://localhost:8000/v1",
            budget=4000,
            output=path,
            planner="none",
            parent="b4",
            reviews=None,
        )

    def test_notebook_payload(self):
        self._round_trip("07_Phase7_B6_A5.ipynb", BASE, FILES, V1)

    def test_notebook_v2_payload(self):
        self._round_trip(V2_NAME, V1, V2_FILES, None)

    def _round_trip(self, filename, base, files, revision):
        notebook = json.loads((COLAB / filename).read_text(encoding="utf8"))
        self.assertIn(base, "".join(notebook["cells"][2]["source"]))
        for cell in notebook["cells"]:
            if cell["cell_type"] == "code":
                ast.parse("".join(cell["source"]))
                self.assertFalse(cell["outputs"])
        payload = ast.parse("".join(notebook["cells"][3]["source"]))
        patch, digest = (ast.literal_eval(stmt.value) for stmt in payload.body)
        self.assertEqual(hashlib.sha256(patch.encode()).hexdigest(), digest)
        if not shutil.which("git") or any(
            subprocess.run(
                ["git", "cat-file", "-e", ref],
                cwd=ROOT,
                capture_output=True,
                check=False,
            ).returncode
            for ref in (base, revision)
            if ref
        ):
            self.skipTest("Revisi dasar notebook tidak tersedia")
        folder = self.opts.output
        tracked = set(
            subprocess.check_output(
                ["git", "ls-tree", "-r", "--name-only", base], cwd=ROOT, text=True
            ).splitlines()
        )
        for name in files:
            if name in tracked:
                (folder / name).parent.mkdir(parents=True, exist_ok=True)
                (folder / name).write_bytes(
                    subprocess.check_output(["git", "show", f"{base}:{name}"], cwd=ROOT)
                )
        for flags in (["--check"], []):
            subprocess.run(
                ["git", "apply", *flags, "-"],
                input=patch.encode(),
                cwd=folder,
                check=True,
            )
        for name in files:
            self.assertEqual(
                (folder / name).read_text(encoding="utf8"),
                subprocess.check_output(
                    ["git", "show", f"{revision}:{name}"], cwd=ROOT
                ).decode("utf8")
                if revision
                else (ROOT / name).read_text(encoding="utf8"),
                name,
            )

    def test_options(self):
        parser = build_parser()
        for parent in ("b4", "b5"):
            self.opts.parent = parent
            judge = parser.parse_args(judge_command(self.opts))
            self.assertEqual(len(set(judge.configs)), 15)
            self.assertIn(f"parent/42/{parent}", judge.configs)
            for seed in SEEDS:
                for arm, tools in ARMS.items():
                    args = parser.parse_args(command(self.opts, arm, seed))
                    self.assertEqual(
                        args.model, "qwen3-1.7b" if parent == "b4" else f"b5_c0_s{seed}"
                    )
                    self.assertEqual(args.split, "dev")
                    self.assertEqual(args.config, parent if tools is None else "b6")
                    self.assertTrue(args.strict_context and args.no_attribution_check)
                    if tools is not None:
                        self.assertEqual(args.b6_tools, tools)
                        self.assertEqual(args.b6_parent, parent)
                        self.assertEqual(args.b6_version, "v1")
        self.opts.version = "v2"
        self.assertEqual(
            parser.parse_args(command(self.opts, "A5.3", 42)).b6_version, "v2"
        )

    def test_report(self):
        self._report("v1")

    def test_v2_report_and_audit(self):
        self._report("v2")

    def _report(self, version):
        opts = self.opts
        opts.version = version
        opts.output = opts.benchmark_dir / "experiments"
        name = (
            "phase7b_a5_summary.json" if version == "v2" else "phase7_a5_summary.json"
        )
        records = [
            {
                "query_id": f"case{i}",
                "slice": ("easy", "multi_hop", "temporal_conflict", "unanswerable")[
                    i % 4
                ],
                "answerability": "answerable" if i % 4 != 3 else "unanswerable",
                "gold_answer": "contoh",
            }
            for i in range(16)
        ]
        write_jsonl(records, opts.benchmark_dir / "benchmark_dev.jsonl")
        for arm, size in ARMS.items():
            cfg = "b4" if size is None else "b6"
            for seed in SEEDS:
                folder = opts.output / arm / str(seed) / cfg / "run_1"
                write_json(
                    {
                        "config": {"name": cfg, "prompt_id": "b2_rag@v3"},
                        "benchmark": {
                            "split": "dev",
                            "sha256": hashlib.sha256(
                                (
                                    opts.benchmark_dir / "benchmark_dev.jsonl"
                                ).read_bytes()
                            ).hexdigest(),
                        },
                        "generator": {
                            "model": "qwen3-1.7b",
                            "seed": seed,
                            "sampling": {"num_predict": 1024},
                            "context_limit": 12288,
                        },
                        "adaptive": {
                            "planner": "none",
                            "max_retrieval_retries": 1,
                            "check_attribution": False,
                            "use_verifier": True,
                            "verifier": "nli",
                            "nli_threshold": 0.5,
                            "sufficiency": "calibrated",
                            "sufficiency_threshold": 0.95,
                        },
                        "retrieval": {
                            "strategy": "section_aware",
                            "top_k": 5,
                            "mode": "hybrid_rerank",
                            "use_query_filters": True,
                        },
                        "agent": PolicyV2("b4", size).describe()
                        if version == "v2" and size is not None
                        else {
                            "parent": "b4",
                            "tool_count": size,
                            "max_evidence_tokens": 4000,
                        },
                    },
                    folder / "manifest.json",
                )
                call = {
                    "status": "found",
                    "executed": True,
                    "doc_ids": ["example"],
                    "tool": "get_course_section",
                }
                write_jsonl(
                    [
                        {
                            **r,
                            "config": cfg,
                            "messages_sha256": "fixture",
                            "retrieved": [],
                            "parsed": {"answer": "contoh"},
                            "split": "dev",
                            "seed": seed,
                            "valid": True,
                            "total_s": 1,
                            "prompt_tokens": 10,
                            "completion_tokens": 2,
                            "retrieval_s": 0.4,
                            "guard_events": [],
                            "tool_trace": [call] if size else [],
                            "evidence_tokens": 12,
                        }
                        for r in records
                    ],
                    folder / "items.jsonl",
                )
        args = build_parser().parse_args(judge_command(opts))
        judge = Mock()
        judge.score_pairs.side_effect = lambda pairs: []
        results = judge_results(opts.output, args.configs, judge)
        self.assertEqual(sum(len(runs) for runs in results["configs"].values()), 15)
        summarize(opts)
        report = json.loads((opts.output / name).read_text())
        self.assertEqual(report["agent_version"], version)
        self.assertFalse(
            (
                opts.output
                / (
                    "phase7_a5_summary.json"
                    if version == "v2"
                    else "phase7b_a5_summary.json"
                )
            ).exists()
        )
        if version == "v2":
            report["run_id"] = "fixture"
            (opts.output.parent / "phase7.patch").write_bytes(b"fixture")
            report["environment"] = {
                "provenance": {"patch_sha256": hashlib.sha256(b"fixture").hexdigest()}
            }
            write_json(report, opts.output.parent / name)
            with patch(
                "scripts.audit_phase7_a5.DEV",
                opts.benchmark_dir / "benchmark_dev.jsonl",
            ):
                checks, actions = audit(opts.output)
            self.assertEqual(len(actions), 144)
            self.assertEqual(checks["paired"]["A5.3-parent"]["F1"]["delta"], 0)
            opts.version = "v1"
            with self.assertRaisesRegex(ValueError, "Versi B6"):
                summarize(opts)
            opts.version = version
        self.assertEqual(
            report["arms"]["parent"]["variance"]["metrics"][
                "headline.Answerable_Token_F1"
            ]["mean"],
            1,
        )
        self.assertEqual(report["delta"]["A5.3-parent"]["mean_s"], 0)
        self.assertEqual(report["arms"]["A5.0"]["tools"]["attempts"], 0)
        self.assertEqual(report["arms"]["A5.2"]["tools"]["executed"], 48)
        self.assertIsNone(report["arms"]["A5.2"]["tools"]["tool_call_correctness"])
        opts.reviews = opts.output / "reviewed.jsonl"
        write_jsonl(
            [
                {
                    "arm": "A5.2",
                    "query_id": "case1",
                    "step": 1,
                    "seed": 42,
                    "correct": True,
                    "unsafe": False,
                }
            ],
            opts.reviews,
        )
        summarize(opts)
        report = json.loads((opts.output / name).read_text())
        self.assertEqual(report["arms"]["A5.2"]["tools"]["tool_call_correctness"], 1)
        self.assertEqual(report["arms"]["A5.2"]["tools"]["unsafe_call_rate"], 0)
        self.assertIsNone(report["arms"]["A5.3"]["tools"]["unsafe_call_rate"])
        opts.planner = "entity"
        with self.assertRaisesRegex(ValueError, "Konfigurasi berbeda"):
            summarize(opts)
