"""Unit test regresi untuk perbaikan Fase 1: runner resume, verifier count, dan metrik."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from siram.eval.answer_metrics import aggregate_across_runs, evaluate_items
from siram.generation.adaptive import AdaptiveConfig
from siram.generation.client import MockOllamaClient
from siram.generation.config import GenerationConfig
from siram.generation.rag import RetrievedPassage
from siram.generation.runner import _apply_verifier, _parse_once, run_generation
from siram.io_utils import read_jsonl, write_json, write_jsonl


class VerifierAndParseCitationResetTest(unittest.TestCase):
    def test_apply_verifier_resets_citation_counts_on_abstain(self) -> None:
        passage = RetrievedPassage(
            marker="S1",
            chunk_id="d1__full_core__000",
            doc_id="d1",
            section="full_core",
            kode_mk="MK1",
            nama_mk="MK Satu",
            prodi="Prodi",
            score=0.9,
            rank=1,
            text="Mata kuliah ini berbobot tiga sks.",
        )
        outcome = {
            "parsed": {
                "answer": "Klaim tidak nyambung.",
                "claims": ["Topik kuantum relativistik"],
                "citations": [{"doc_id": "d1", "section": "full_core", "quote": "berbobot tiga sks"}],
                "verdict": "supported",
                "abstain_reason": "",
            },
            "valid": True,
            "raw_output": "",
            "n_citations_accepted": 1,
            "n_citations_verified": 1,
        }
        cfg = GenerationConfig(adaptive=AdaptiveConfig(max_verify_repairs=0, force_abstain_on_fail=True, verifier="lexical"))
        res = _apply_verifier(
            outcome,
            passages=[passage],
            messages=[],
            run_cfg=cfg,
            client=MockOllamaClient([]),
            allow_citations=True,
        )
        self.assertTrue(res["verifier_abstained"])
        self.assertEqual(res["parsed"]["citations"], [])
        self.assertEqual(res["n_citations_accepted"], 0)
        self.assertEqual(res["n_citations_verified"], 0)

    def test_parse_once_clears_accepted_when_answer_empty(self) -> None:
        raw = json.dumps(
            {
                "answer": "",
                "claims": [],
                "citations": [{"doc_id": "S1", "section": "s1", "quote": "abc"}],
                "valid_time": "",
                "verdict": "unknown",
                "abstain_reason": "tidak ada bukti",
            }
        )

        def rewriter(obj):
            return obj, [{"doc_id": "d1", "section": "s1", "quote": "abc", "quote_verified": True}], []

        output, errors, _meta, accepted = _parse_once(raw, allow_citations=True, citation_rewriter=rewriter)
        self.assertIsNotNone(output)
        self.assertEqual(errors, [])
        self.assertEqual(output.citations, [])
        self.assertEqual(accepted, [])


class ResumeDedupTest(unittest.TestCase):
    def test_resume_replaces_invalid_rows_without_duplicates(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            bdir = root / "benchmark"
            rdir = root / "results"
            bdir.mkdir()
            write_jsonl(
                [
                    {
                        "query_id": "Q1",
                        "slice": "easy",
                        "answerability": "answerable",
                        "query": "Pertanyaan 1?",
                        "gold_answer": "Jawaban 1",
                    },
                    {
                        "query_id": "Q2",
                        "slice": "easy",
                        "answerability": "answerable",
                        "query": "Pertanyaan 2?",
                        "gold_answer": "Jawaban 2",
                    },
                ],
                bdir / "benchmark_dev.jsonl",
            )
            write_json({}, bdir / "split_manifest.json")
            write_jsonl([], bdir / "qrels.jsonl")

            run_dir = rdir / "b0" / "run_1"
            run_dir.mkdir(parents=True)
            write_jsonl(
                [
                    {
                        "query_id": "Q1",
                        "valid": True,
                        "parsed": {
                            "answer": "Jawaban 1",
                            "claims": ["Jawaban 1"],
                            "citations": [],
                            "valid_time": "",
                            "verdict": "unknown",
                            "abstain_reason": "",
                        },
                        "prompt_tokens": 10,
                        "completion_tokens": 5,
                        "total_s": 0.1,
                    },
                    {
                        "query_id": "Q2",
                        "valid": False,
                        "parsed": None,
                        "prompt_tokens": 10,
                        "completion_tokens": 5,
                        "total_s": 0.1,
                    },
                ],
                run_dir / "items.jsonl",
            )

            valid_q2 = json.dumps(
                {
                    "answer": "Jawaban 2",
                    "claims": ["Jawaban 2"],
                    "citations": [],
                    "valid_time": "",
                    "verdict": "unknown",
                    "abstain_reason": "",
                }
            )
            client = MockOllamaClient([valid_q2])
            cfg = GenerationConfig(benchmark_dir=bdir, results_dir=rdir, max_repair_attempts=0)
            summaries = run_generation(
                config_name="b0",
                split="dev",
                runs=1,
                resume=True,
                generation_config=cfg,
                client=client,
                show_progress=False,
            )
            rows = read_jsonl(summaries[0].items_path)
            self.assertEqual(len(rows), 2)
            self.assertEqual([r["query_id"] for r in rows], ["Q1", "Q2"])
            self.assertTrue(all(r["valid"] for r in rows))
            self.assertEqual(len(client.calls), 1)


class MetricsFixesTest(unittest.TestCase):
    def test_doc_level_metrics_quote_cap_and_latency_aggregate(self) -> None:
        gold = {
            "Q1": {"gold_answer": "jawaban", "answerability": "answerable", "slice": "easy"},
        }
        qrels = {
            "Q1": {("doc1", "deskripsi_bahan_kajian"): 2},
        }
        rows = [
            {
                "query_id": "Q1",
                "valid": True,
                "parsed": {
                    "answer": "",
                    "abstain_reason": "verifier abstain",
                    "citations": [],
                },
                "n_citations_verified": 2,  # artefak lama yg tidak kereset
                "retrieved": [{"doc_id": "doc1", "section": "full_core"}],
                "total_s": 2.0,
                "retrieval_s": 0.5,
            },
        ]
        m1 = evaluate_items(rows, gold, qrels_map=qrels)["aggregate"]
        self.assertIsNone(m1["citations"]["quote_support_rate"])
        self.assertEqual(m1["retrieval"]["evidence_recall"], 0.0)
        self.assertEqual(m1["retrieval"]["doc_evidence_recall"], 1.0)
        self.assertEqual(m1["retrieval"]["doc_citation_recall"], 0.0)

        rows2 = [
            {
                "query_id": "Q1",
                "valid": True,
                "parsed": {
                    "answer": "jawaban",
                    "abstain_reason": "",
                    "citations": [{"doc_id": "doc1", "section": "full_core", "quote": "jawaban"}],
                },
                "n_citations_verified": 5,  # melebihi len(citations)=1
                "retrieved": [{"doc_id": "doc1", "section": "full_core"}],
                "total_s": 4.0,
                "retrieval_s": 0.7,
            },
        ]
        m2 = evaluate_items(rows2, gold, qrels_map=qrels)["aggregate"]
        self.assertEqual(m2["citations"]["quote_support_rate"], 1.0)
        self.assertEqual(m2["retrieval"]["doc_citation_precision"], 1.0)
        self.assertEqual(m2["retrieval"]["doc_citation_recall"], 1.0)

        agg = aggregate_across_runs([m1, m2])["metrics"]
        self.assertEqual(agg["cost.latency_s.p50"]["mean"], 3.0)
        self.assertEqual(agg["cost.latency_s.p95"]["mean"], 3.0)
        self.assertEqual(agg["cost.retrieval_s.p50"]["mean"], 0.6)
        self.assertEqual(agg["cost.retrieval_s.p95"]["mean"], 0.6)
        self.assertEqual(agg["citations.quote_support_rate"]["mean"], 1.0)
        self.assertEqual(agg["retrieval.doc_evidence_recall"]["mean"], 1.0)


if __name__ == "__main__":
    unittest.main()
