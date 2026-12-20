"""Tes P13 / gerbang G3 (bagian IR): metrik retrieval tunggal."""

from __future__ import annotations

import json
import math
import random
import tempfile
import unittest
from pathlib import Path
from typing import Any, Dict, List
from unittest.mock import patch

import pandas as pd

from siram.cli import build_parser
from siram.eval import ir_metrics
from siram.eval.ir_metrics import (
    QueryQrels,
    evaluate_query,
    load_qrels,
    mrr_at_k,
    ndcg_at_k,
    qrels_from_record,
    rank_documents,
    recall_at_k,
    summarize,
)
from siram.eval.metrics import compute_ndcg_at_k, evaluate_retrieval_pipeline

ROOT = Path(__file__).resolve().parents[1]
BENCHMARK_DIR = ROOT / "data" / "benchmark_v1_1"
QRELS = BENCHMARK_DIR / "qrels.jsonl"


def hit(doc_id: str, text: str = "", section: str = "full_core") -> Dict[str, Any]:
    return {"doc_id": doc_id, "text": text, "metadata": {"section": section, "doc_id": doc_id}}


class DocLevelMetricTest(unittest.TestCase):
    def test_ndcg_matches_hand_computation(self) -> None:
        gains = {"a": 2, "b": 1}
        # DCG = 0 + 1/log2(3) + 3/log2(4); IDCG = 3/log2(2) + 1/log2(3)
        dcg = 1 / math.log2(3) + 3 / math.log2(4)
        idcg = 3 / math.log2(2) + 1 / math.log2(3)
        self.assertAlmostEqual(ndcg_at_k(["x", "b", "a"], gains, 10), dcg / idcg)

    def test_perfect_ranking_is_one_and_gradation_matters(self) -> None:
        gains = {"a": 2, "b": 1}
        self.assertAlmostEqual(ndcg_at_k(["a", "b"], gains), 1.0)
        self.assertLess(ndcg_at_k(["b", "a"], gains), 1.0)  # dokumen level 2 harus di atas

    def test_duplicates_cannot_push_ndcg_above_one(self) -> None:
        hits = [hit("a"), hit("a"), hit("a"), hit("b"), hit("a")]
        ranked = rank_documents(hits)
        self.assertEqual(ranked, ["a", "b"])
        self.assertLessEqual(ndcg_at_k(ranked, {"a": 2, "b": 1}), 1.0)
        # pembungkus lama juga tidak boleh melewati 1,0 walau daftar tidak unik
        self.assertLessEqual(compute_ndcg_at_k(["a", "a", "a", "b"], ["a", "b"], k=10), 1.0)

    def test_recall_and_mrr_respect_cutoff(self) -> None:
        ranked = ["x1", "x2", "x3", "x4", "x5", "rel", "x7"]
        gains = {"rel": 1}
        self.assertEqual(recall_at_k(ranked, gains, 5), 0.0)
        self.assertEqual(recall_at_k(ranked, gains, 10), 1.0)
        self.assertAlmostEqual(mrr_at_k(ranked, gains, 10), 1 / 6)
        self.assertEqual(mrr_at_k(ranked, gains, 5), 0.0)

    def test_no_relevant_docs_gives_zero_not_error(self) -> None:
        self.assertEqual(ndcg_at_k(["a"], {}), 0.0)
        self.assertEqual(recall_at_k(["a"], {}, 5), 0.0)

    def test_fixed_strategy_chunks_are_not_penalised_for_section(self) -> None:
        """Bug lama: semua chunk fixed_* bersection `full_core` -> skor 0,000."""
        qrels = QueryQrels("Q1", True, {"d1": 2}, (("d1", "bobot sks mata kuliah adalah tiga sks"),))
        hits = [hit("d9"), hit("d1", "bobot sks mata kuliah adalah tiga sks", section="full_core")]
        row = evaluate_query(hits, qrels)
        self.assertEqual(row["Recall@10"], 1.0)
        self.assertGreater(row["nDCG@10"], 0.0)
        self.assertEqual(row["Passage_Recall@10"], 1.0)


class EvidenceSpanTest(unittest.TestCase):
    SPAN = "mahasiswa mampu menjelaskan konsep regresi linear dan asumsi klasik secara lengkap"

    def _row(self, hits, spans=None, gains=None):
        qrels = QueryQrels("Q", True, gains or {"d1": 2}, tuple(spans or [("d1", self.SPAN)]))
        return evaluate_query(hits, qrels)

    def test_span_split_across_two_chunks_of_same_doc_is_covered(self) -> None:
        words = self.SPAN.split()
        # overlap 4 kata (= SHINGLE_WORDS - 1): tiap shingle utuh berada di salah satu chunk
        first, second = " ".join(words[:7]), " ".join(words[3:])
        row = self._row([hit("d1", first), hit("d1", second)])
        self.assertEqual(row["Passage_Recall@10"], 1.0)
        self.assertEqual(row["Evidence_Coverage@10"], 1.0)

    def test_short_overlap_loses_boundary_shingles_but_span_still_counts(self) -> None:
        words = self.SPAN.split()
        first, second = " ".join(words[:7]), " ".join(words[5:])  # overlap hanya 2 kata
        row = self._row([hit("d1", first), hit("d1", second)])
        self.assertLess(row["Evidence_Coverage@10"], 1.0)  # shingle di batas hilang
        self.assertEqual(row["Passage_Recall@10"], 1.0)  # tetap >= ambang 0,5

    def test_span_found_only_in_another_document_does_not_count(self) -> None:
        row = self._row([hit("d2", self.SPAN), hit("d1", "teks lain sama sekali")])
        self.assertEqual(row["Passage_Recall@10"], 0.0)

    def test_unrelated_chunk_of_relevant_doc_gives_zero(self) -> None:
        row = self._row([hit("d1", "komponen penilaian terdiri dari uts dan uas")])
        self.assertEqual(row["Passage_Recall@10"], 0.0)

    def test_partial_coverage_uses_threshold(self) -> None:
        words = self.SPAN.split()
        half = " ".join(words[:7])  # 3 dari 8 shingle lima kata -> < 0,5
        row = self._row([hit("d1", half)])
        self.assertEqual(row["Passage_Recall@10"], 0.0)
        self.assertGreater(row["Evidence_Coverage@10"], 0.0)
        three_quarters = " ".join(words[:10])
        self.assertEqual(self._row([hit("d1", three_quarters)])["Passage_Recall@10"], 1.0)

    def test_parent_context_is_not_counted_by_default(self) -> None:
        h = hit("d1", "potongan kecil tidak relevan")
        h["context_text"] = self.SPAN  # teks parent hasil ekspansi
        self.assertEqual(self._row([h])["Passage_Recall@10"], 0.0)
        qrels = QueryQrels("Q", True, {"d1": 2}, (("d1", self.SPAN),))
        with_ctx = evaluate_query([h], qrels, use_context_text=True)
        self.assertEqual(with_ctx["Passage_Recall@10"], 1.0)

    def test_short_span_must_match_as_a_sequence(self) -> None:
        qrels = QueryQrels("Q", True, {"d1": 1}, (("d1", "bobot tiga sks"),))
        self.assertEqual(evaluate_query([hit("d1", "bobot tiga sks")], qrels)["Passage_Recall@10"], 1.0)
        self.assertEqual(evaluate_query([hit("d1", "sks tiga bobot")], qrels)["Passage_Recall@10"], 0.0)

    def test_cutoff_is_k_documents_not_k_chunks(self) -> None:
        qrels = QueryQrels("Q", True, {"d1": 2}, (("d1", self.SPAN),))
        filler = [hit(f"x{i}", "isi lain") for i in range(5)]
        row = evaluate_query(filler + [hit("d1", self.SPAN)], qrels)
        self.assertEqual(row["Passage_Recall@5"], 0.0)
        self.assertEqual(row["Passage_Recall@10"], 1.0)


class QrelsLoadingTest(unittest.TestCase):
    def test_load_qrels_keeps_max_level_and_skips_zero_rows(self) -> None:
        rows = [
            {"query_id": "Q1", "doc_id": "a", "relevance_level": 1, "answerability": "answerable", "evidence_span": "satu dua"},
            {"query_id": "Q1", "doc_id": "a", "relevance_level": 2, "answerability": "answerable", "evidence_span": "tiga empat"},
            {"query_id": "Q1", "doc_id": "n", "relevance_level": 0, "answerability": "answerable", "evidence_span": ""},
            {"query_id": "Q2", "doc_id": "z", "relevance_level": 1, "answerability": "unanswerable", "evidence_span": ""},
        ]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "qrels.jsonl"
            path.write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
            qrels = load_qrels(path)
        self.assertEqual(dict(qrels["Q1"].gains), {"a": 2})
        self.assertEqual(len(qrels["Q1"].spans), 2)
        self.assertTrue(qrels["Q1"].scored)
        self.assertFalse(qrels["Q2"].scored)  # unanswerable tidak dinilai walau ada rel=1

    def test_unanswerable_query_is_skipped_by_evaluate_query_and_summary(self) -> None:
        qrels = QueryQrels("Q2", False, {"z": 1}, ())
        self.assertIsNone(evaluate_query([hit("z")], qrels))
        self.assertEqual(summarize([])["nDCG@10"], 0.0)


@unittest.skipUnless(QRELS.exists(), "benchmark v1.1 tidak ada")
class RealBenchmarkTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.qrels = load_qrels(QRELS)
        with (BENCHMARK_DIR / "benchmark_all.jsonl").open(encoding="utf-8") as fh:
            cls.records = [json.loads(line) for line in fh if line.strip()]
        with QRELS.open(encoding="utf-8") as fh:
            cls.rows = [json.loads(line) for line in fh if line.strip()]

    def test_scored_queries_are_exactly_the_75_answerable_ones(self) -> None:
        scored = [q for q in self.qrels.values() if q.scored]
        self.assertEqual(len(scored), 75)
        self.assertEqual(len(self.rows), 304)
        for record in self.records:
            self.assertEqual(self.qrels[record["query_id"]].scored, record["answerability"] == "answerable")

    def test_qrels_from_record_agrees_with_qrels_file_for_answerable_queries(self) -> None:
        for record in self.records:
            if record["answerability"] != "answerable":
                continue
            self.assertEqual(
                dict(qrels_from_record(record).gains),
                dict(self.qrels[record["query_id"]].gains),
                record["query_id"],
            )

    def test_oracle_retrieval_scores_one_everywhere(self) -> None:
        """Gold sebagai input: ranking sempurna + teks = span -> semua metrik 1,0."""
        for qrels in self.qrels.values():
            if not qrels.scored:
                continue
            ordered = sorted(qrels.gains, key=lambda d: -qrels.gains[d])
            texts: Dict[str, List[str]] = {}
            for doc_id, span in qrels.spans:
                texts.setdefault(doc_id, []).append(span)
            hits = [hit(d, " ".join(texts.get(d, []))) for d in ordered]
            row = evaluate_query(hits, qrels)
            for key in ("Recall@5", "Recall@10", "MRR@10", "nDCG@10", "Passage_Recall@10"):
                self.assertAlmostEqual(row[key], 1.0, msg=f"{qrels.query_id} {key}")

    def test_ndcg_never_exceeds_one_on_all_304_qrels_under_random_rankings(self) -> None:
        rng = random.Random(13)
        all_docs = sorted({r["doc_id"] for r in self.rows})
        worst = 0.0
        for qrels in self.qrels.values():
            if not qrels.scored:
                continue
            for _ in range(20):
                pool = list(qrels.gains) * 3 + rng.sample(all_docs, 25)  # banyak duplikat
                rng.shuffle(pool)
                ranked = rank_documents([hit(d) for d in pool])
                value = ndcg_at_k(ranked, qrels.gains, 10)
                worst = max(worst, value)
                self.assertGreaterEqual(value, 0.0)
                self.assertLessEqual(value, 1.0 + 1e-12)
        self.assertGreater(worst, 0.5)  # uji ini tidak sepele


class FakeApi:
    def __init__(self, hits_by_query: Dict[str, List[Dict[str, Any]]]) -> None:
        self.hits_by_query = hits_by_query
        self.calls: List[Dict[str, Any]] = []

    def search(self, query, top_k, mode, filters, **kwargs):
        self.calls.append({"query": query, "top_k": top_k, "filters": filters, **kwargs})
        return self.hits_by_query[query]


class PipelineIntegrationTest(unittest.TestCase):
    def _records(self) -> List[Dict[str, Any]]:
        return [
            {
                "query_id": "Q1",
                "query": "Bobot SKS pada prodi S1 Informatika?",
                "answerability": "answerable",
                "relevant_doc_ids": ["d1"],
                "primary_doc_ids": ["d1"],
                "evidence_spans": ["bobot sks mata kuliah adalah tiga sks"],
                "slice": "easy",
                "filters": {"kode_fakultas": "BOCOR", "prodi": "BOCOR"},
            },
            {
                "query_id": "Q2",
                "query": "Siapa rektor tahun 2030?",
                "answerability": "unanswerable",
                "relevant_doc_ids": [],
                "primary_doc_ids": [],
                "evidence_spans": [],
                "slice": "unanswerable",
            },
        ]

    def test_pipeline_uses_single_evaluator_skips_unanswerable_and_ignores_gold_filters(self) -> None:
        records = self._records()
        api = FakeApi({"Bobot SKS pada prodi S1 Informatika?": [hit("d1", "bobot sks mata kuliah adalah tiga sks")]})
        summary, df = evaluate_retrieval_pipeline(api, records, mode="dense", use_filters=True, depth=30)
        self.assertIsInstance(df, pd.DataFrame)
        self.assertEqual(len(df), 1)
        self.assertEqual(summary["N_Queries_Scored"], 1.0)
        self.assertEqual(summary["N_Queries_Skipped"], 1.0)
        self.assertEqual(summary["nDCG@10"], 1.0)
        self.assertEqual(summary["Passage_Recall@10"], 1.0)
        call = api.calls[0]
        self.assertEqual(call["top_k"], 30)
        self.assertEqual(call["filters"], {"kode_fakultas": "FATISDA", "prodi": "Informatika", "jenjang": "S1"})
        self.assertNotIn("BOCOR", json.dumps(call["filters"]))

    def test_filters_off_sends_none(self) -> None:
        records = self._records()[:1]
        api = FakeApi({records[0]["query"]: [hit("d1")]})
        evaluate_retrieval_pipeline(api, records, mode="dense", use_filters=False)
        self.assertIsNone(api.calls[0]["filters"])


class CliContractTest(unittest.TestCase):
    def test_eval_retrieval_exposes_depth_and_no_longer_has_include_unanswerable(self) -> None:
        parser = build_parser()
        args = parser.parse_args(["eval-retrieval", "--depth", "40"])
        self.assertEqual(args.depth, 40)
        with self.assertRaises(SystemExit):
            parser.parse_args(["eval-retrieval", "--include-unanswerable"])

    def test_metric_summary_keys_are_stable(self) -> None:
        self.assertEqual(
            ir_metrics.SUMMARY_KEYS,
            (
                "Recall@5",
                "Recall@10",
                "MRR@10",
                "nDCG@10",
                "Passage_Recall@5",
                "Passage_Recall@10",
                "Evidence_Coverage@10",
            ),
        )

    def test_eval_retrieval_records_latency_and_forwards_reranker_model(self) -> None:
        from siram.cli import cmd_eval_retrieval

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            proc = root / "proc"
            bench = root / "bench"
            out_path = root / "out" / "ret.json"
            proc.mkdir()
            bench.mkdir()
            (proc / "chunks_fixed_large.jsonl").write_text(
                json.dumps({"chunk_id": "c1", "doc_id": "d1", "text": "bobot sks tiga sks", "metadata": {"doc_id": "d1", "section": "full_core"}}) + "\n",
                encoding="utf-8",
            )
            (bench / "benchmark_dev.jsonl").write_text(
                "\n".join([
                    json.dumps({"query_id": "q1", "query": "Berapa SKS mata kuliah?", "slice": "easy", "answerability": "answerable"}),
                    json.dumps({"query_id": "q2", "query": "Apa kebijakan fiktif?", "slice": "unanswerable", "answerability": "unanswerable"}),
                ]) + "\n",
                encoding="utf-8",
            )
            (bench / "qrels.jsonl").write_text(
                "\n".join([
                    json.dumps({"query_id": "q1", "doc_id": "d1", "relevance_level": 2, "answerability": "answerable", "evidence_span": "bobot sks tiga sks"}),
                    json.dumps({"query_id": "q2", "doc_id": "d1", "relevance_level": 0, "answerability": "unanswerable"}),
                ]) + "\n",
                encoding="utf-8",
            )

            seen_rerankers: List[str] = []

            class DummyEmbedder:
                dim = 384
                def __init__(self, *a, **kw): pass

            class DummyDense:
                def __init__(self, *a, **kw): pass

            class DummyBM25:
                def __init__(self, chunks): self.chunks = chunks

            class DummyReranker:
                def __init__(self, model_name): seen_rerankers.append(model_name)

            class DummyAPI:
                def __init__(self, **kw): pass
                def search(self, **kw):
                    return [hit("d1", "bobot sks tiga sks")]

            parser = build_parser()
            args = parser.parse_args([
                "eval-retrieval",
                "--strategy", "fixed_large",
                "--processed-dir", str(proc),
                "--benchmark-dir", str(bench),
                "--split", "dev",
                "--mode", "hybrid_rerank",
                "--reranker-model", "custom/reranker-test",
                "--output", str(out_path),
            ])
            with (
                patch("siram.retrieval.embedder.Embedder", DummyEmbedder),
                patch("siram.retrieval.dense.QdrantDenseRetriever", DummyDense),
                patch("siram.retrieval.sparse.BM25SparseRetriever", DummyBM25),
                patch("siram.retrieval.reranker.CrossEncoderReranker", DummyReranker),
                patch("siram.retrieval.api.RPSRetrieverAPI", DummyAPI),
            ):
                rc = cmd_eval_retrieval(args)

            self.assertEqual(rc, 0)
            self.assertEqual(seen_rerankers, ["custom/reranker-test"])
            payload = json.loads(out_path.read_text(encoding="utf-8"))
            summary = payload["summary"]
            self.assertIn("latency_ms", summary)
            self.assertEqual(summary["latency_ms"]["count"], 1.0)
            self.assertGreaterEqual(summary["Avg_Latency_ms"], 0.0)
            self.assertGreaterEqual(summary["p50_Latency_ms"], 0.0)
            self.assertGreaterEqual(summary["p95_Latency_ms"], 0.0)
            self.assertEqual(len(payload["per_query"]), 1)
            self.assertIn("latency_ms", payload["per_query"][0])
            self.assertIn("Avg_Latency_ms", payload["by_slice"]["easy"])
            self.assertIn("p95_Latency_ms", payload["by_slice"]["easy"])


if __name__ == "__main__":
    unittest.main()
