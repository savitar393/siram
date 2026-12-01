"""Unit test untuk konfigurasi B3, filter aman, dan metrik retrieval/sitasi."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from siram.eval.answer_metrics import evaluate_items
from siram.eval.report_b0_b1 import build_report
from siram.generation.config import (
    RetrievalConfig,
    allows_citations,
    requires_retrieval,
    resolve_config_name,
)
from siram.io_utils import write_jsonl
from siram.retrieval.api import restrict_filters_to_query


class B3ConfigTest(unittest.TestCase):
    def test_b3_is_registered_as_rag_config(self) -> None:
        self.assertEqual(resolve_config_name("B3"), "b3")
        self.assertTrue(allows_citations("b3"))
        self.assertTrue(requires_retrieval("b3"))

    def test_rrf_k_is_recorded_in_manifest_dict(self) -> None:
        self.assertEqual(RetrievalConfig(rrf_k=42).as_dict()["rrf_k"], 42)


class QuerySafeFilterTest(unittest.TestCase):
    def test_filter_not_stated_in_query_is_dropped(self) -> None:
        filters = {"kode_fakultas": "FAPERTA", "prodi": "Agroteknologi"}
        kept = restrict_filters_to_query(
            filters, "Apa komponen penilaian mata kuliah PANCASILA di FAPERTA?"
        )
        self.assertEqual(kept, {"kode_fakultas": "FAPERTA"})

    def test_filter_stated_in_query_is_kept(self) -> None:
        filters = {"prodi": "Informatika"}
        kept = restrict_filters_to_query(filters, "Mata kuliah di prodi S1 Informatika")
        self.assertEqual(kept, {"prodi": "Informatika"})

    def test_no_filter_returns_none(self) -> None:
        self.assertIsNone(restrict_filters_to_query(None, "query"))
        self.assertIsNone(restrict_filters_to_query({"prodi": "X"}, "query lain"))


class RetrievalMetricScopeTest(unittest.TestCase):
    def test_evidence_metrics_ignore_unanswerable_and_report_retrieval_latency(self) -> None:
        gold = {
            "Q1": {"gold_answer": "jawaban", "answerability": "answerable", "slice": "easy"},
            "Q2": {"gold_answer": "tidak ada", "answerability": "unanswerable", "slice": "unanswerable"},
        }
        qrels = {
            "Q1": {("doc1", "sec1"): 1},
            "Q2": {("doc2", "sec2"): 1},
        }
        rows = [
            {
                "query_id": "Q1",
                "valid": True,
                "parsed": {"answer": "jawaban", "abstain_reason": "", "citations": []},
                "retrieved": [{"doc_id": "doc1", "section": "sec1"}],
                "total_s": 2.0,
                "retrieval_s": 0.5,
            },
            {
                "query_id": "Q2",
                "valid": True,
                "parsed": {"answer": "", "abstain_reason": "tidak ada bukti", "citations": []},
                "retrieved": [{"doc_id": "doc2", "section": "sec2"}],
                "total_s": 1.0,
                "retrieval_s": 0.2,
            },
        ]
        aggregate = evaluate_items(rows, gold, qrels_map=qrels)["aggregate"]
        self.assertEqual(aggregate["retrieval"]["n_items_with_retrieval"], 1)
        self.assertEqual(aggregate["retrieval"]["evidence_recall"], 1.0)
        self.assertEqual(aggregate["cost"]["retrieval_s"]["p95"], 0.5)


class ReportQrelsTest(unittest.TestCase):
    def test_report_loads_qrels_and_computes_evidence_recall(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            benchmark_dir = root / "benchmark"
            benchmark_dir.mkdir()
            query = {
                "query_id": "Q1",
                "slice": "easy",
                "answerability": "answerable",
                "query": "pertanyaan",
                "gold_answer": "jawaban",
            }
            qrel = {
                "query_id": "Q1",
                "doc_id": "doc1",
                "section": "sec1",
                "relevance_level": 1,
                "answerability": "answerable",
            }
            write_jsonl([query], benchmark_dir / "benchmark_test.jsonl")
            write_jsonl([qrel], benchmark_dir / "qrels.jsonl")

            run_dir = root / "results" / "b3" / "run_1"
            run_dir.mkdir(parents=True)
            write_jsonl(
                [
                    {
                        "query_id": "Q1",
                        "valid": True,
                        "parsed": {"answer": "jawaban", "abstain_reason": "", "citations": []},
                        "retrieved": [{"doc_id": "doc1", "section": "sec1"}],
                        "total_s": 1.0,
                        "retrieval_s": 0.4,
                    }
                ],
                run_dir / "items.jsonl",
            )
            (run_dir / "manifest.json").write_text(
                json.dumps({"benchmark": {"split": "test"}}), encoding="utf-8"
            )

            report = build_report(
                results_dir=root / "results",
                benchmark_dir=benchmark_dir,
                configs=["b3"],
                output_dir=root / "out",
            )
            metrics = report["configs"]["b3"]["runs"][0]["metrics"]
            self.assertEqual(metrics["retrieval"]["evidence_recall"], 1.0)
            self.assertEqual(metrics["cost"]["retrieval_s"]["p50"], 0.4)


if __name__ == "__main__":
    unittest.main()
