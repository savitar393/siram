"""Fase 5.2: planner berbasis entitas, skor kecukupan terkalibrasi, retry terbatas, dan pemeriksaan atribusi."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

from siram.generation.adaptive import (
    calibrated_sufficiency,
    make_plan,
    run_adaptive_retrieval,
)
from siram.generation.config import AdaptiveConfig, GenerationConfig, RetrievalConfig
from siram.generation.entities import (
    EntityLexicon,
    check_attribution,
    entity_coverage,
    entity_subqueries,
    extract_entities,
)
from siram.generation.nli import NLIScore, verify_with_nli
from siram.generation.probe import (
    doc_recall,
    evaluate_threshold,
    run_retrieval_probe,
    select_threshold,
)
from siram.generation.rag import RetrievedPassage, _quote_supported, hits_to_passages

LEXICON = EntityLexicon(
    frozenset(
        {
            "etnomatematika",
            "geometri datar",
            "hidroponik",
            "komputasi fisika",
            "akuntansi pengantar dan pajak",  # satu nama MK yang mengandung kata "dan"
            "pemrograman berorientasi objek",
            "pengembangan aplikasi bergerak",
            "kewirausahaan",
        }
    ),
    frozenset({"09323120234"}),
)


def make_passage(
    marker: str,
    doc_id: str,
    nama_mk: str,
    prodi: str,
    *,
    score: float = 0.9,
    rerank_prob: Optional[float] = 0.9,
    text: str = "Bobot 3 SKS.",
    kode_mk: str = "MK1",
) -> RetrievedPassage:
    return RetrievedPassage(
        marker=marker,
        chunk_id=f"{doc_id}__{marker}",
        doc_id=doc_id,
        section="identitas",
        kode_mk=kode_mk,
        nama_mk=nama_mk,
        prodi=prodi,
        score=score,
        rank=int(marker.lstrip("S")),
        text=text,
        rerank_prob=rerank_prob,
    )


class EntityPlannerTest(unittest.TestCase):
    def test_course_name_with_dan_is_not_split(self) -> None:
        query = "Apa bobot SKS mata kuliah Akuntansi Pengantar dan Pajak di prodi D3 Akuntansi?"
        entities = extract_entities(query, LEXICON)
        courses = [e for e in entities if e.kind == "course"]
        self.assertEqual([c.value for c in courses], ["akuntansi pengantar dan pajak"])
        self.assertEqual(entity_subqueries(query, entities), [query])

    def test_two_courses_in_same_prodi_become_two_subqueries(self) -> None:
        query = "Bagaimana perbedaan antara mata kuliah ETNOMATEMATIKA dan Geometri Datar di S1 Pendidikan Matematika?"
        entities = extract_entities(query, LEXICON)
        subs = entity_subqueries(query, entities, max_subqueries=3)
        self.assertEqual(subs[0], query)
        self.assertIn("mata kuliah ETNOMATEMATIKA prodi S1 Pendidikan Matematika", subs)
        self.assertIn("mata kuliah Geometri Datar prodi S1 Pendidikan Matematika", subs)

    def test_one_course_in_two_prodi_become_per_prodi_subqueries(self) -> None:
        query = "Bandingkan fokus mata kuliah HIDROPONIK antara prodi S1 Agroteknologi dan S1 Agribisnis"
        subs = entity_subqueries(query, extract_entities(query, LEXICON))
        self.assertEqual(len(subs), 3)
        self.assertTrue(any(s.endswith("S1 Agroteknologi") for s in subs))
        self.assertTrue(any(s.endswith("S1 Agribisnis") for s in subs))

    def test_prodi_name_that_is_also_a_course_name_is_a_prodi(self) -> None:
        lex = EntityLexicon(frozenset({"fisika", "komputasi fisika", "komunikasi pertanian", "komunikasi massa"}), frozenset())
        q1 = "Berapa SKS mata kuliah Komputasi Fisika di Fisika?"
        ents = extract_entities(q1, lex)
        self.assertEqual([(e.kind, e.value) for e in ents], [("course", "komputasi fisika"), ("prodi", "fisika")])
        self.assertEqual(entity_subqueries(q1, ents), [q1])
        q2 = "Apakah mata kuliah KOMUNIKASI MASSA di S1 Penyuluhan dan Komunikasi Pertanian sudah efektif 2026?"
        ents2 = extract_entities(q2, lex)
        self.assertEqual(sorted(e.kind for e in ents2), ["course", "prodi"])
        self.assertEqual(entity_subqueries(q2, ents2), [q2])

    def test_query_without_entities_is_untouched(self) -> None:
        query = "Bagaimana tata cara peminjaman buku di Perpustakaan Pusat UNS?"
        self.assertEqual(extract_entities(query, LEXICON), [])
        self.assertEqual(entity_subqueries(query, []), [query])

    def test_course_code_is_an_entity_only_if_in_corpus(self) -> None:
        known = extract_entities("mata kuliah Komputasi Fisika (09323120234)", LEXICON)
        self.assertIn("09323120234", [e.value for e in known if e.kind == "kode"])
        unknown = extract_entities("kode 99999999999", LEXICON)
        self.assertEqual([e for e in unknown if e.kind == "kode"], [])

    def test_make_plan_sets_per_subquery_filters(self) -> None:
        query = "Bandingkan fokus mata kuliah HIDROPONIK antara prodi S1 Agroteknologi dan S1 Agribisnis"
        cfg = GenerationConfig(retrieval=RetrievalConfig(use_query_filters=True))
        plan = make_plan(query, None, AdaptiveConfig(planner="entity"), cfg, lexicon=LEXICON)
        self.assertEqual(plan.planner, "entity")
        self.assertEqual(len(plan.subqueries), 3)
        self.assertIsNone(plan.filters_for(0))
        prodi_filters = [plan.filters_for(i) for i in (1, 2)]
        self.assertTrue(all(f and f.get("prodi") for f in prodi_filters))
        self.assertNotEqual(prodi_filters[0]["prodi"], prodi_filters[1]["prodi"])

    def test_planner_none_keeps_only_the_original_query(self) -> None:
        query = "Bandingkan fokus mata kuliah HIDROPONIK antara prodi S1 Agroteknologi dan S1 Agribisnis"
        cfg = GenerationConfig(retrieval=RetrievalConfig(use_query_filters=True))
        plan = make_plan(query, None, AdaptiveConfig(planner="none"), cfg, lexicon=LEXICON)
        self.assertEqual(plan.planner, "none")
        self.assertEqual(plan.subqueries, [query])

    def test_filters_off_means_no_subquery_filters(self) -> None:
        query = "Bandingkan fokus mata kuliah HIDROPONIK antara prodi S1 Agroteknologi dan S1 Agribisnis"
        cfg = GenerationConfig(retrieval=RetrievalConfig(use_query_filters=False))
        plan = make_plan(query, None, AdaptiveConfig(planner="entity"), cfg, lexicon=LEXICON)
        self.assertTrue(all(plan.filters_for(i) is None for i in range(len(plan.subqueries))))


class CalibratedSufficiencyTest(unittest.TestCase):
    def setUp(self) -> None:
        self.query = "Bandingkan mata kuliah HIDROPONIK antara prodi S1 Agroteknologi dan S1 Agribisnis"
        self.entities = extract_entities(self.query, LEXICON)

    def test_full_coverage_and_high_rerank_scores_high(self) -> None:
        passages = [
            make_passage("S1", "d1", "HIDROPONIK", "S1 Agroteknologi", rerank_prob=0.95),
            make_passage("S2", "d2", "HIDROPONIK", "S1 Agribisnis", rerank_prob=0.90, score=0.8),
        ]
        out = calibrated_sufficiency(passages, self.entities)
        self.assertEqual(out["entity_coverage"], 1.0)
        self.assertGreater(out["score"], 0.9)

    def test_missing_prodi_lowers_score(self) -> None:
        passages = [
            make_passage("S1", "d1", "HIDROPONIK", "S1 Agroteknologi", rerank_prob=0.95),
            make_passage("S2", "d3", "HIDROPONIK", "S1 Agroteknologi", rerank_prob=0.90, score=0.8),
        ]
        out = calibrated_sufficiency(passages, self.entities)
        self.assertLess(out["entity_coverage"], 1.0)
        full = calibrated_sufficiency(
            passages + [make_passage("S3", "d2", "HIDROPONIK", "S1 Agribisnis", rerank_prob=0.2, score=0.5)],
            self.entities,
        )
        self.assertGreater(full["score"], out["score"])

    def test_low_rerank_prob_lowers_score_without_entities(self) -> None:
        low = calibrated_sufficiency([make_passage("S1", "d1", "X", "P", rerank_prob=0.05)], [])
        high = calibrated_sufficiency([make_passage("S1", "d1", "X", "P", rerank_prob=0.95)], [])
        self.assertLess(low["score"], high["score"])
        self.assertEqual(low["entity_coverage"], 1.0)  # tanpa entitas, cakupan netral

    def test_falls_back_to_score_when_no_rerank_prob(self) -> None:
        out = calibrated_sufficiency([make_passage("S1", "d1", "X", "P", rerank_prob=None, score=0.5)], [])
        self.assertAlmostEqual(out["mean_top_rerank_prob"], 0.5, places=4)

    def test_empty_passages_score_zero(self) -> None:
        self.assertEqual(calibrated_sufficiency([], self.entities)["score"], 0.0)

    def test_entity_coverage_counts_codes_and_courses(self) -> None:
        entities = extract_entities("Komputasi Fisika (09323120234)", LEXICON)
        passages = [make_passage("S1", "d1", "Komputasi Fisika", "S1 Fisika", kode_mk="09323120234")]
        ratio, covered, total = entity_coverage(entities, passages)
        self.assertEqual((covered, total), (total, total))
        self.assertEqual(ratio, 1.0)


class _Retriever:
    """Retriever tiruan: hasil bergantung pada query dan filter; mencatat panggilan."""

    entity_lexicon = LEXICON

    def __init__(self) -> None:
        self.calls: List[dict] = []

    def retrieve(self, query, filters=None, top_k=None):
        self.calls.append({"query": query, "filters": filters, "top_k": top_k})
        if "Agribisnis" in query:
            return [make_passage("S1", "agri", "HIDROPONIK", "S1 Agribisnis", score=0.8, rerank_prob=0.9)]
        if "Agroteknologi" in query:
            return [make_passage("S1", "agro", "HIDROPONIK", "S1 Agroteknologi", score=0.85, rerank_prob=0.9)]
        # query asli dengan filter -> hanya satu prodi; tanpa filter + top_k lebih besar -> dua-duanya
        out = [make_passage("S1", "agro", "HIDROPONIK", "S1 Agroteknologi", score=0.5, rerank_prob=0.5)]
        return out


class AdaptiveRetrievalP52Test(unittest.TestCase):
    QUERY = "Bandingkan mata kuliah HIDROPONIK antara prodi S1 Agroteknologi dan S1 Agribisnis"

    def _cfg(self, threshold: float, retries: int = 1) -> GenerationConfig:
        return GenerationConfig(
            retrieval=RetrievalConfig(top_k=3, use_query_filters=True),
            adaptive=AdaptiveConfig(planner="entity", sufficiency_threshold=threshold, max_retrieval_retries=retries),
        )

    def test_subqueries_cover_both_prodi_and_merge_keeps_best_score(self) -> None:
        retriever = _Retriever()
        result = run_adaptive_retrieval(retriever, self._cfg(threshold=0.1), self.QUERY)
        self.assertEqual(result.attempts, 1)  # skor sudah di atas ambang -> tidak retry
        self.assertEqual({p.doc_id for p in result.passages}, {"agro", "agri"})
        agro = next(p for p in result.passages if p.doc_id == "agro")
        self.assertAlmostEqual(agro.score, 0.85)  # skor tertinggi dari subquery, bukan 0.5 dari query asli
        self.assertEqual(result.plan.planner, "entity")
        self.assertEqual(len(result.attempt_doc_ids), 1)

    def test_retry_is_bounded_and_relaxes_filters_and_widens(self) -> None:
        retriever = _Retriever()
        result = run_adaptive_retrieval(retriever, self._cfg(threshold=2.0, retries=1), self.QUERY)
        self.assertEqual(result.attempts, 2)
        first = [c for c in retriever.calls[: len(result.plan.subqueries)]]
        retry = retriever.calls[len(result.plan.subqueries) :]
        self.assertTrue(all(c["top_k"] == 3 for c in first))
        self.assertTrue(all(c["top_k"] == 6 for c in retry))
        self.assertTrue(all(c["filters"] is None for c in retry))
        self.assertEqual(len(result.attempt_features), 2)
        self.assertEqual(len(result.sufficiency_scores), 2)

    def test_force_max_attempts_runs_retry_even_when_sufficient(self) -> None:
        result = run_adaptive_retrieval(
            _Retriever(), self._cfg(threshold=0.0, retries=1), self.QUERY, force_max_attempts=True
        )
        self.assertEqual(result.attempts, 2)

    def test_zero_retries_never_retries(self) -> None:
        result = run_adaptive_retrieval(_Retriever(), self._cfg(threshold=2.0, retries=0), self.QUERY)
        self.assertEqual(result.attempts, 1)


class AttributionTest(unittest.TestCase):
    def setUp(self) -> None:
        self.pab = make_passage("S1", "d1", "Pengembangan Aplikasi Bergerak", "S1 Informatika (PSDKU)")
        self.pbo = make_passage("S2", "d2", "Pemrograman Berorientasi Objek", "S1 Informatika (PSDKU)")
        self.kwu = make_passage("S3", "d3", "Kewirausahaan", "S1 Sains Data")
        self.context = [self.pab, self.pbo, self.kwu]

    def test_abbreviation_of_other_course_is_rejected(self) -> None:
        verdict = check_attribution("Bahan kajian PBO di S1 Informatika fokus pada Kotlin", self.pab, self.context)
        self.assertFalse(verdict.ok)
        self.assertEqual(verdict.reason, "mata_kuliah")

    def test_full_name_of_same_course_passes(self) -> None:
        verdict = check_attribution("Pengembangan Aplikasi Bergerak memakai Kotlin", self.pab, self.context)
        self.assertTrue(verdict.ok)

    def test_wrong_prodi_is_rejected(self) -> None:
        verdict = check_attribution("RPS Kewirausahaan di S1 Informatika berversi 2026-v1", self.kwu, self.context)
        self.assertFalse(verdict.ok)
        self.assertEqual(verdict.reason, "prodi")

    def test_matching_prodi_passes(self) -> None:
        verdict = check_attribution("RPS Kewirausahaan di S1 Sains Data berversi 2026-v1", self.kwu, self.context)
        self.assertTrue(verdict.ok)

    def test_text_without_entities_passes(self) -> None:
        self.assertTrue(check_attribution("Bobot SKS adalah 3", self.kwu, self.context).ok)

    def test_prodi_inside_course_name_is_not_a_prodi_mention(self) -> None:
        fisika = make_passage("S1", "d1", "Komputasi Fisika", "S1 Fisika")
        self.assertTrue(check_attribution("Komputasi Fisika berbobot 2 SKS", fisika, [fisika]).ok)


class _AlwaysEntails:
    def score_pairs(self, pairs: Sequence[Tuple[str, str]]) -> List[NLIScore]:
        return [NLIScore(0.95, 0.03, 0.02) for _ in pairs]


class VerifierAttributionTest(unittest.TestCase):
    def _parsed(self) -> dict:
        return {
            "answer": "Bahan kajian PBO fokus pada Kotlin.",
            "claims": ["Bahan kajian PBO di S1 Informatika fokus pada Kotlin"],
            "citations": [],
            "abstain_reason": "",
        }

    def _passages(self) -> List[RetrievedPassage]:
        return [
            make_passage(
                "S1", "d1", "Pengembangan Aplikasi Bergerak", "S1 Informatika (PSDKU)",
                text="Aplikasi seluler native Android memakai Kotlin dan arsitektur MVVM.",
            ),
            make_passage("S2", "d2", "Pemrograman Berorientasi Objek", "S1 Informatika (PSDKU)", text="DRAFT"),
        ]

    def test_attribution_check_rejects_misattributed_claim(self) -> None:
        result = verify_with_nli(
            self._parsed(), self._passages(), _AlwaysEntails(),
            quote_checker=_quote_supported, check_attribution_enabled=True,
        )
        self.assertFalse(result.verifier_passed)
        self.assertEqual(result.attribution_rejected, 2)  # klaim + kalimat jawaban
        self.assertEqual(result.claims[0].attribution, "mata_kuliah")

    def test_attribution_check_off_keeps_old_behaviour(self) -> None:
        result = verify_with_nli(
            self._parsed(), self._passages(), _AlwaysEntails(),
            quote_checker=_quote_supported, check_attribution_enabled=False,
        )
        self.assertTrue(result.verifier_passed)
        self.assertEqual(result.attribution_rejected, 0)


class RerankProbPassThroughTest(unittest.TestCase):
    def test_hits_to_passages_keeps_rerank_prob(self) -> None:
        hits = [
            {"chunk_id": "c1", "doc_id": "d1", "score": 0.7, "rerank_prob": 0.81, "text": "abc",
             "metadata": {"doc_id": "d1", "section": "identitas", "nama_mk": "X", "prodi": "P", "kode_mk": "K"}},
            {"chunk_id": "c2", "doc_id": "d2", "score": 0.6, "text": "def",
             "metadata": {"doc_id": "d2", "section": "identitas"}},
        ]
        passages = hits_to_passages(hits, RetrievalConfig(), 5)
        self.assertAlmostEqual(passages[0].rerank_prob, 0.81)
        self.assertIsNone(passages[1].rerank_prob)
        self.assertEqual(passages[0].as_dict()["rerank_prob"], 0.81)
        self.assertNotIn("rerank_prob", passages[1].as_dict())


class ProbeTest(unittest.TestCase):
    QUERY = AdaptiveRetrievalP52Test.QUERY

    def _bench(self, tmp: str) -> Path:
        bench = Path(tmp) / "bench"
        bench.mkdir()
        rec = {"query_id": "Q1", "slice": "multi_hop", "answerability": "answerable", "query": self.QUERY,
               "relevant_doc_ids": ["agro", "agri"]}
        for split in ("train", "dev", "test"):
            (bench / f"benchmark_{split}.jsonl").write_text(json.dumps(rec) + "\n", encoding="utf-8")
        return bench

    def _cfg(self, bench: Path) -> GenerationConfig:
        return GenerationConfig(
            benchmark_dir=bench,
            retrieval=RetrievalConfig(top_k=3, use_query_filters=True),
            adaptive=AdaptiveConfig(planner="entity", sufficiency_threshold=0.5, max_retrieval_retries=1),
        )

    def test_probe_rejects_test_split(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(ValueError):
                run_retrieval_probe(self._cfg(self._bench(tmp)), "test", Path(tmp) / "o.jsonl", retriever=_Retriever())

    def test_probe_records_both_stages_and_recall(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "probe.jsonl"
            rows = run_retrieval_probe(self._cfg(self._bench(tmp)), "dev", out, retriever=_Retriever())
            self.assertEqual(len(rows), 1)
            row = rows[0]
            self.assertEqual(len(row["attempt_doc_ids"]), 2)  # semua percobaan dipaksa
            self.assertEqual(row["recall_fixed"], 0.5)  # retrieval tetap hanya menemukan satu prodi
            self.assertEqual(row["recall_attempt1"], 1.0)  # planner entitas menemukan keduanya
            self.assertTrue(out.exists())
            self.assertEqual(json.loads(out.read_text().splitlines()[0])["query_id"], "Q1")

    def test_doc_recall_none_for_unanswerable(self) -> None:
        self.assertIsNone(doc_recall([], ["a"]))
        self.assertEqual(doc_recall(["a", "b"], ["a"]), 0.5)

    @staticmethod
    def _rows(spec: dict) -> list:
        rows = []
        for name, scores in spec.items():
            for i, first in enumerate(scores):
                rows.append({"slice": name, "sufficiency_scores": [first, first], "recall_attempt1": 0.5,
                             "recall_final": 1.0})
        return rows

    def test_threshold_rule_picks_largest_with_easy_under_cap(self) -> None:
        rows = self._rows({"easy": [0.9, 0.85, 0.8, 0.6], "multi_hop": [0.5, 0.4, 0.7, 0.3]})
        picked = select_threshold(rows, [0.3, 0.5, 0.7, 0.85, 0.95], max_easy_retry_rate=0.25)
        # retry iff skor < tau. easy [0.9,0.85,0.8,0.6]: tau 0.7 -> 1/4 (lolos); tau 0.85 -> 2/4 (gugur)
        self.assertEqual(picked["chosen"], 0.7)
        row = next(t for t in picked["table"] if t["threshold"] == 0.7)
        self.assertEqual(row["slices"]["easy"]["retry_rate"], 0.25)
        self.assertEqual(row["slices"]["multi_hop"]["retry_rate"], 0.75)

    def test_threshold_rule_returns_none_when_no_candidate_fits(self) -> None:
        rows = self._rows({"easy": [0.1, 0.1, 0.1, 0.1]})
        self.assertIsNone(select_threshold(rows, [0.3, 0.5], max_easy_retry_rate=0.25)["chosen"])

    def test_evaluate_threshold_recall_uses_retry_only_when_triggered(self) -> None:
        rows = self._rows({"easy": [0.9, 0.2]})
        item = evaluate_threshold(rows, 0.5)["slices"]["easy"]
        self.assertEqual(item["retry_rate"], 0.5)
        self.assertEqual(item["recall_with_policy"], 0.75)  # (0.5 tanpa retry + 1.0 dengan retry)/2
        self.assertEqual(item["recall_no_retry"], 0.5)


class CliFlagsTest(unittest.TestCase):
    def test_generate_help_exposes_52_flags(self) -> None:
        import subprocess
        import sys

        out = subprocess.run(
            [sys.executable, "-m", "siram", "generate", "--help"], capture_output=True, text=True, check=True
        ).stdout
        for flag in (
            "--probe-retrieval",
            "--sufficiency",
            "--attribution-check",
            "--no-attribution-check",
            "--sufficiency-rerank-weight",
        ):
            self.assertIn(flag, out)

    def test_cli_defaults_match_frozen_phase52b_calibration(self) -> None:
        from siram.cli import build_parser

        parser = build_parser()
        args = parser.parse_args(["generate", "--config", "b4", "--strategy", "section_aware"])
        self.assertEqual(args.planner, "none")
        self.assertAlmostEqual(args.adaptive_sufficiency_threshold, 0.95)
        self.assertEqual(args.adaptive_max_retries, 1)
        self.assertEqual(args.sufficiency, "calibrated")
        self.assertEqual(args.verifier, "nli")
        self.assertAlmostEqual(args.nli_threshold, 0.5)
        self.assertFalse(args.attribution_check)
        opt_in = parser.parse_args(
            ["generate", "--config", "b4", "--strategy", "section_aware", "--attribution-check"]
        )
        self.assertTrue(opt_in.attribution_check)


if __name__ == "__main__":
    unittest.main()
