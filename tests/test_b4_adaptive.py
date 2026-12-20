"""Unit test B4 (self-corrective/adaptive RAG) tanpa Qdrant/Ollama sungguhan."""

from __future__ import annotations

import unittest

from siram.generation.adaptive import (
    AdaptiveConfig,
    deterministic_subqueries,
    evidence_sufficiency,
    make_plan,
    run_adaptive_retrieval,
    summarize_adaptive,
    verify_claims,
)
from siram.generation.client import MockOllamaClient
from siram.generation.config import (
    GenerationConfig,
    RetrievalConfig,
    allows_citations,
    prompt_id_for,
    requires_retrieval,
    resolve_config_name,
)
from siram.generation.rag import RetrievedPassage
from siram.generation.runner import _apply_verifier


def passage(marker: str, doc_id: str, section: str, text: str, score: float = 0.9) -> RetrievedPassage:
    return RetrievedPassage(
        marker=marker,
        chunk_id=f"{doc_id}__{section}__{marker}",
        doc_id=doc_id,
        section=section,
        kode_mk="MK1",
        nama_mk="MK",
        prodi="Prodi",
        score=score,
        rank=int(marker.lstrip("S")),
        text=text,
    )


ON_TOPIC = (
    "Mata kuliah pengembangan masyarakat berbobot tiga sks dan dilaksanakan semester lima "
    "dengan materi pemberdayaan komunitas pertanian."
)
OFF_TOPIC = "Jadwal ujian akhir semester dan tata tertib ruang kelas dilaporkan oleh bagian akademik."


class FakeRetriever:
    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = []

    def retrieve(self, query, filters=None, top_k=None):
        self.calls.append({"query": query, "filters": filters, "top_k": top_k})
        if not self.responses:
            return []
        return self.responses.pop(0)


class B4ConfigTest(unittest.TestCase):
    def test_b4_registered_with_b2_prompt_and_retrieval(self) -> None:
        self.assertEqual(resolve_config_name("B4"), "b4")
        self.assertEqual(prompt_id_for("b4"), "b2_rag@v3")
        self.assertTrue(allows_citations("b4"))
        self.assertTrue(requires_retrieval("b4"))

    def test_adaptive_config_defaults_are_recorded(self) -> None:
        data = AdaptiveConfig().as_dict()
        self.assertEqual(data["planner"], "none")
        self.assertEqual(data["sufficiency_threshold"], 0.95)
        self.assertEqual(data["max_retrieval_retries"], 1)
        self.assertEqual(data["sufficiency"], "calibrated")
        self.assertFalse(data["check_attribution"])
        self.assertTrue(data["use_verifier"])


class QueryPlannerTest(unittest.TestCase):
    def test_deterministic_planner_keeps_query_and_splits_clause(self) -> None:
        query = "Apa CPL mata kuliah Komunikasi Massa dan apa materi pokoknya?"
        plan = deterministic_subqueries(query, max_subqueries=2)
        self.assertEqual(plan[0], query)
        self.assertGreaterEqual(len(plan), 2)
        self.assertLessEqual(len(plan), 2)

    def test_deterministic_planner_caps_subqueries(self) -> None:
        plan = deterministic_subqueries("satu dua tiga; empat lima enam; tujuh delapan sembilan", 3)
        self.assertLessEqual(len(plan), 3)

    def test_llm_planner_uses_parsed_subqueries(self) -> None:
        client = MockOllamaClient(['{"subqueries": ["sub a", "sub b"], "filters": {}}'])
        plan = make_plan(
            "pertanyaan panjang", None, AdaptiveConfig(planner="llm"), GenerationConfig(), client=client
        )
        self.assertEqual(plan.planner, "llm")
        self.assertEqual(plan.subqueries, ["pertanyaan panjang", "sub a", "sub b"])

    def test_llm_planner_falls_back_on_bad_json(self) -> None:
        client = MockOllamaClient(["bukan json"])
        plan = make_plan(
            "Apa CPL Komunikasi Massa dan materi pokoknya?",
            None,
            AdaptiveConfig(planner="llm"),
            GenerationConfig(),
            client=client,
        )
        self.assertEqual(plan.planner, "entity")
        self.assertTrue(plan.subqueries)


class SufficiencyTest(unittest.TestCase):
    def test_on_topic_scores_higher_than_off_topic(self) -> None:
        query = "Berapa bobot sks mata kuliah pengembangan masyarakat?"
        on = [passage("S1", "d1", "s1", ON_TOPIC)]
        off = [passage("S1", "d2", "s2", OFF_TOPIC)]
        self.assertGreater(evidence_sufficiency(on, query), evidence_sufficiency(off, query))

    def test_empty_passages_score_zero(self) -> None:
        self.assertEqual(evidence_sufficiency([], "apa saja"), 0.0)


class BoundedRetryTest(unittest.TestCase):
    def _config(self, retries: int) -> GenerationConfig:
        return GenerationConfig(
            retrieval=RetrievalConfig(top_k=2, use_query_filters=False),
            adaptive=AdaptiveConfig(
                max_subqueries=1,
                sufficiency="legacy",
                sufficiency_threshold=0.8,
                max_retrieval_retries=retries,
            ),
        )

    def test_retry_improves_sufficiency_and_stops(self) -> None:
        retriever = FakeRetriever(
            [
                [passage("S1", "d2", "s2", OFF_TOPIC, score=0.5)],
                [
                    passage("S1", "d1", "s1", ON_TOPIC, score=0.9),
                    passage("S2", "d3", "s3", ON_TOPIC, score=0.8),
                ],
            ]
        )
        result = run_adaptive_retrieval(
            retriever, self._config(retries=1), "bobot sks pengembangan masyarakat"
        )
        self.assertEqual(result.attempts, 2)
        self.assertGreater(result.sufficiency_gain, 0.0)
        self.assertEqual(len(retriever.calls), 2)

    def test_retry_is_bounded(self) -> None:
        retriever = FakeRetriever([[passage("S1", "d2", "s2", OFF_TOPIC)]] * 10)
        result = run_adaptive_retrieval(retriever, self._config(retries=2), "pengembangan masyarakat")
        self.assertEqual(result.attempts, 3)
        self.assertEqual(len(retriever.calls), 3)


class ClaimVerifierTest(unittest.TestCase):
    def test_claim_with_verbatim_citation_passes(self) -> None:
        passages = [passage("S1", "d1", "s1", ON_TOPIC)]
        parsed = {
            "claims": ["Bobot tiga sks"],
            "citations": [{"doc_id": "d1", "section": "s1", "quote": "berbobot tiga sks"}],
        }
        result = verify_claims(parsed, passages)
        self.assertTrue(result.verifier_passed)
        self.assertEqual(result.n_claims_verified, 1)
        self.assertEqual(result.unsupported_claims, [])

    def test_claim_with_non_verbatim_quote_fails(self) -> None:
        passages = [passage("S1", "d1", "s1", ON_TOPIC)]
        parsed = {
            "claims": ["Bobot tiga sks"],
            "citations": [{"doc_id": "d1", "section": "s1", "quote": "kalimat yang tidak ada di passage"}],
        }
        result = verify_claims(parsed, passages)
        self.assertFalse(result.verifier_passed)
        self.assertEqual(result.unsupported_claims, ["Bobot tiga sks"])

    def test_multiple_chunks_same_doc_section_do_not_overwrite_each_other(self) -> None:
        passages = [
            passage("S1", "d1", "full_core", ON_TOPIC, score=0.95),
            passage("S2", "d1", "full_core", OFF_TOPIC, score=0.80),
        ]
        parsed = {
            "claims": ["Bobot tiga sks"],
            "citations": [{"doc_id": "d1", "section": "full_core", "quote": "berbobot tiga sks"}],
        }
        result = verify_claims(parsed, passages)
        self.assertTrue(result.verifier_passed)
        self.assertEqual(result.n_claims_verified, 1)
        self.assertEqual(result.n_verified_citations, 1)

    def test_verifier_abstains_when_enabled(self) -> None:
        passages = [passage("S1", "d1", "s1", ON_TOPIC)]
        outcome = {
            "parsed": {
                "answer": "Bobot tiga sks.",
                "claims": ["Bobot tiga sks"],
                "citations": [
                    {"doc_id": "d1", "section": "s1", "quote": "kalimat yang tidak ada di passage"}
                ],
                "verdict": "supported",
                "abstain_reason": "",
            },
            "valid": False,
            "raw_output": "",
        }
        cfg = GenerationConfig(adaptive=AdaptiveConfig(max_verify_repairs=0, force_abstain_on_fail=True, verifier="lexical"))
        result = _apply_verifier(
            outcome,
            passages=passages,
            messages=[],
            run_cfg=cfg,
            client=MockOllamaClient([]),
            allow_citations=True,
            citation_rewriter=None,
        )
        self.assertTrue(result["verifier_abstained"])
        self.assertEqual(result["parsed"]["answer"], "")
        self.assertEqual(result["parsed"]["verdict"], "unknown")


class AdaptiveSummaryTest(unittest.TestCase):
    def test_summary_reports_retry_benefit_failure_and_cost(self) -> None:
        rows = [
            {
                "retrieval_attempts": 2,
                "sufficiency_scores": [0.2, 0.7],
                "unsupported_claims": [],
                "verifier_passed": True,
                "adaptive_repairs": 0,
            },
            {
                "retrieval_attempts": 1,
                "sufficiency_scores": [0.6],
                "unsupported_claims": ["klaim x"],
                "verifier_passed": False,
                "verifier_abstained": True,
                "adaptive_repairs": 1,
            },
        ]
        summary = summarize_adaptive(rows, AdaptiveConfig())
        self.assertEqual(summary["retry_rate"], 0.5)
        self.assertAlmostEqual(summary["mean_sufficiency_gain"], 0.25)
        self.assertEqual(summary["adaptive_repairs_total"], 1)
        self.assertEqual(summary["verifier_pass_rate"], 0.5)
        self.assertEqual(summary["n_verifier_abstained"], 1)


if __name__ == "__main__":
    unittest.main()