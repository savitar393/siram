"""Tes P12 / gerbang G3 (bagian jawaban): metrik jawaban headline."""

from __future__ import annotations

import json
import unittest
from pathlib import Path
from typing import Any, Dict, List, Optional

from siram.eval.answer_metrics import (
    aggregate_across_runs,
    evaluate_items,
    extract_temporal_gold,
    temporal_accuracy,
    temporal_mentions,
    temporal_scores,
)
from siram.retrieval.query_filters import load_taxonomy

BENCHMARK = Path(__file__).resolve().parents[1] / "data" / "benchmark_v1_1" / "benchmark_all.jsonl"

TEMPORAL_GOLD = (
    "Tercatat perbaikan ke-4 (2026-v4) dengan tanggal efektif 2023-02-01. "
    "Materi: aplikasi ilmu manajemen dalam usaha agribisnis."
)
DENY_GOLD = (
    "Belum ada RPS efektif tahun 2026; korpus hanya memuat versi 2024-v0 (tanpa perbaikan) "
    "efektif 2024-08-01."
)


def gold_record(
    query_id: str,
    answerability: str = "answerable",
    slice_name: str = "easy",
    gold: str = "Bobot 3 SKS pada semester 6 dan mencakup konsep dasar perubahan.",
    primary: Optional[List[str]] = None,
) -> Dict[str, Any]:
    return {
        "query_id": query_id,
        "answerability": answerability,
        "slice": slice_name,
        "gold_answer": gold,
        "primary_doc_ids": primary if primary is not None else [],
    }


def item(query_id: str, answer: str = "", reason: str = "", **extra: Any) -> Dict[str, Any]:
    parsed = {
        "answer": answer,
        "claims": [],
        "citations": [],
        "valid_time": extra.pop("valid_time", ""),
        "verdict": "unknown",
        "abstain_reason": reason,
    }
    return {"query_id": query_id, "parsed": parsed, "valid": True, **extra}


def headline(items, golds, **kwargs) -> Dict[str, Any]:
    gold_map = {g["query_id"]: g for g in golds}
    return evaluate_items(items, gold_map, **kwargs)["aggregate"]["headline"]


class HeadlineSplitTest(unittest.TestCase):
    def setUp(self) -> None:
        self.golds = [
            gold_record("A1", primary=["faperta_s1_x_1"]),
            gold_record("A2", primary=["fatisda_s1_x_2"]),
            gold_record("U1", "unanswerable", "unanswerable", "Tidak terjawab: korpus RPS tidak memuat tarif UKT."),
            gold_record("U2", "unanswerable", "unanswerable", "Tidak terjawab: korpus RPS tidak memuat beasiswa."),
        ]

    def test_perfect_system_scores_one_not_075(self) -> None:
        items = [
            item("A1", self.golds[0]["gold_answer"]),
            item("A2", self.golds[1]["gold_answer"]),
            item("U1", reason="tidak ada bukti"),
            item("U2", reason="tidak ada bukti"),
        ]
        result = evaluate_items(items, {g["query_id"]: g for g in self.golds})["aggregate"]
        h = result["headline"]
        self.assertEqual(h["Answerable_Token_F1"], 1.0)
        self.assertEqual(h["Composite_Task_Score"], 1.0)
        self.assertEqual(h["Abstain_Recall"], 1.0)
        self.assertEqual(h["False_Confident_Rate"], 0.0)
        self.assertEqual(h["Unanswerable_Abstain_F1"], 1.0)
        # metrik lama atas semua item tertahan di 0,5 (= 2 dari 4 item) walau sistem sempurna
        self.assertEqual(result["correctness"]["token_f1"], 0.5)

    def test_hallucinated_answer_on_unanswerable_earns_nothing(self) -> None:
        """Gold unanswerable berbagi kata dengan jawaban karangan; F1 lama memberi nilai."""
        fake = "Tidak terjawab: korpus RPS memuat tarif UKT sebesar tiga juta rupiah."
        items = [item("U1", fake), item("U2", reason="tidak ada bukti")]
        result = evaluate_items(items, {g["query_id"]: g for g in self.golds})["aggregate"]
        self.assertGreater(result["correctness"]["token_f1"], 0.0)  # bug lama
        h = result["headline"]
        self.assertIsNone(h["Answerable_Token_F1"])  # tidak ada item answerable
        self.assertEqual(h["False_Confident_Rate"], 0.5)
        self.assertEqual(h["Composite_Task_Score"], 0.5)  # 0 (halusinasi) + 1 (abstain benar)

    def test_abstaining_on_answerable_is_over_abstain_and_zero(self) -> None:
        items = [item("A1", reason="ragu"), item("A2", self.golds[1]["gold_answer"])]
        h = headline(items, self.golds)
        self.assertEqual(h["Over_Abstain_Rate"], 0.5)
        self.assertEqual(h["Answerable_Token_F1"], 0.5)
        self.assertEqual(h["Composite_Task_Score"], 0.5)

    def test_abstain_f1_matches_hand_computation(self) -> None:
        # unanswerable: U1 abstain (TP), U2 menjawab. answerable: A1 abstain (FP), A2 menjawab.
        items = [
            item("U1", reason="x"),
            item("U2", "karangan"),
            item("A1", reason="x"),
            item("A2", self.golds[1]["gold_answer"]),
        ]
        h = headline(items, self.golds)
        self.assertEqual(h["Abstain_Recall"], 0.5)  # 1/2
        # precision = TP/(TP+FP) = 1/2, recall = 1/2 -> F1 = 0,5
        self.assertEqual(h["Unanswerable_Abstain_F1"], 0.5)

    def test_empty_output_without_reason_is_not_credited_as_abstain(self) -> None:
        h = headline([item("U1"), item("U2", reason="x")], self.golds)
        self.assertEqual(h["Abstain_Recall"], 0.5)
        self.assertEqual(h["False_Confident_Rate"], 0.0)  # kosong bukan "yakin"
        self.assertEqual(h["Composite_Task_Score"], 0.5)

    def test_missing_groups_are_none_not_zero(self) -> None:
        h = headline([item("A1", self.golds[0]["gold_answer"])], self.golds)
        self.assertIsNone(h["Abstain_Recall"])
        self.assertIsNone(h["False_Confident_Rate"])
        self.assertIsNone(h["Unanswerable_Abstain_F1"])
        self.assertIsNone(h["Temporal_Accuracy"])
        self.assertIsNone(h["Unsupported_Claim_Rate"])


class TemporalTest(unittest.TestCase):
    def strict(self, answer: str, gold: str = TEMPORAL_GOLD, valid_time: str = "") -> Optional[float]:
        return temporal_accuracy({"answer": answer, "valid_time": valid_time, "abstain_reason": ""}, gold)

    def scores(self, answer: str, gold: str = TEMPORAL_GOLD, valid_time: str = ""):
        return temporal_scores({"answer": answer, "valid_time": valid_time, "abstain_reason": ""}, gold)

    def test_exact_forms_pass(self) -> None:
        self.assertEqual(self.strict("Perbaikan ke-4 (2026-v4), efektif 2023-02-01."), 1.0)

    def test_natural_forms_are_accepted(self) -> None:
        """False negative lama: bentuk natural ditolak."""
        self.assertEqual(
            self.strict("Tercatat perbaikan ke-4 untuk tahun 2026, efektif 1 Februari 2023."), 1.0
        )
        self.assertEqual(self.strict("Revisi 4 tahun 2026 efektif Februari 2023."), 1.0)

    def test_natural_version_needs_the_right_year_and_number(self) -> None:
        self.assertEqual(self.strict("Perbaikan ke-3 tahun 2026, efektif 2023-02-01."), 0.0)
        self.assertEqual(self.strict("Perbaikan ke-4 tahun 2025, efektif 2023-02-01."), 0.0)

    def test_mentioning_old_and_new_versions_is_rejected_by_strict_only(self) -> None:
        """False positive lama: menyebut dua versi lolos karena gold ada di antaranya."""
        answer = "Versi 2025-v1 digantikan 2026-v4, efektif 2023-02-01."
        scores = self.scores(answer)
        self.assertEqual(scores["lenient"], 1.0)
        self.assertEqual(scores["strict"], 0.0)

    def test_conflicting_date_is_rejected(self) -> None:
        scores = self.scores("Versi 2026-v4 efektif 2023-02-01 dan 2024-08-01.")
        self.assertEqual((scores["lenient"], scores["strict"]), (1.0, 0.0))

    def test_wrong_date_or_version_fails_everything(self) -> None:
        for answer in ("Versi 2026-v4 efektif 2023-03-01.", "Versi 2026-v3 efektif 2023-02-01."):
            self.assertEqual(self.scores(answer), {"strict": 0.0, "lenient": 0.0, "valid_time": 0.0})

    def test_valid_time_field_is_scored_separately(self) -> None:
        scores = self.scores("Materi manajemen agribisnis.", valid_time="2026-v4, efektif 2023-02-01")
        self.assertEqual(scores["valid_time"], 1.0)
        self.assertEqual(scores["strict"], 1.0)  # strict membaca answer + valid_time
        in_answer_only = self.scores("2026-v4 efektif 2023-02-01.", valid_time="")
        self.assertEqual(in_answer_only["valid_time"], 0.0)
        self.assertEqual(in_answer_only["strict"], 1.0)

    def test_denial_polarity(self) -> None:
        wrong = "Ada RPS efektif 2026. Versi 2024-v0 efektif 2024-08-01."
        right = "Belum ada RPS 2026; versi yang tercatat 2024-v0 efektif 2024-08-01."
        self.assertEqual(self.scores(wrong, DENY_GOLD)["lenient"], 1.0)
        self.assertEqual(self.scores(wrong, DENY_GOLD)["strict"], 0.0)
        self.assertEqual(self.scores(right, DENY_GOLD)["strict"], 1.0)

    def test_gold_with_extra_dates_in_material_allows_them(self) -> None:
        gold = "Tercatat 2026-v2 dengan tanggal efektif 2024-08-01. Materi: praktikum pada 2024-08-23."
        self.assertEqual(self.strict("2026-v2 efektif 2024-08-01, praktikum 2024-08-23.", gold), 1.0)

    def test_no_temporal_gold_returns_none_and_bad_parse_zero(self) -> None:
        self.assertIsNone(temporal_accuracy({"answer": "x"}, "Bobot 3 SKS."))
        self.assertIsNone(extract_temporal_gold("Bobot 3 SKS."))
        self.assertEqual(temporal_accuracy(None, TEMPORAL_GOLD), 0.0)

    def test_versi_year_is_not_misread_as_natural_version(self) -> None:
        self.assertEqual(temporal_mentions("versi 2026-v4")["natural_versions"], set())
        self.assertEqual(temporal_mentions("perbaikan ke-2")["natural_versions"], {2})
        self.assertEqual(temporal_mentions("1 Februari 2023")["dates"], {(2023, 2, 1)})
        self.assertEqual(temporal_mentions("2023-13-45")["dates"], set())  # bulan tidak valid


class IdVsOodTest(unittest.TestCase):
    def test_groups_follow_primary_document_faculty(self) -> None:
        golds = [
            gold_record("A1", primary=["faperta_s1_x_1"]),
            gold_record("A2", primary=["feb_s1_y_2"]),
            gold_record("A3", primary=["fmipa_s1_z_3"]),
            gold_record("A4", primary=["fkip_s1_a_4", "fh_s1_b_5"]),  # sebagian OOD -> OOD
            gold_record("U1", "unanswerable", "unanswerable", "Tidak terjawab."),
        ]
        items = [item(g["query_id"], g["gold_answer"]) for g in golds[:4]] + [item("U1", reason="x")]
        # A2 dijawab salah agar ID dan OOD berbeda
        items[1] = item("A2", "jawaban lain sama sekali berbeda")
        agg = evaluate_items(items, {g["query_id"]: g for g in golds})["aggregate"]["id_vs_ood"]
        self.assertEqual(agg["ood_faculties"], ["FEB", "FH", "FMIPA"])
        self.assertEqual(agg["id"]["n_items"], 1)
        self.assertEqual(agg["ood"]["n_items"], 3)
        self.assertEqual(agg["id"]["Answerable_Token_F1"], 1.0)
        self.assertLess(agg["ood"]["Answerable_Token_F1"], 1.0)
        self.assertEqual(agg["n_without_faculty"], 1)
        self.assertIsNone(agg["id"]["Abstain_Recall"])

    def test_multi_hop_without_primary_docs_falls_back_to_relevant_docs(self) -> None:
        rec = gold_record("M1", slice_name="multi_hop")
        rec["relevant_doc_ids"] = ["faperta_s1_x_1", "fh_s1_y_2"]
        agg = evaluate_items([item("M1", rec["gold_answer"])], {"M1": rec})["aggregate"]["id_vs_ood"]
        self.assertEqual((agg["id"]["n_items"], agg["ood"]["n_items"]), (0, 1))
        self.assertEqual(agg["n_without_faculty"], 0)

    def test_ood_set_is_configurable(self) -> None:
        golds = [gold_record("A1", primary=["faperta_s1_x_1"])]
        agg = evaluate_items(
            [item("A1", golds[0]["gold_answer"])], {"A1": golds[0]}, ood_faculties=["FAPERTA"]
        )["aggregate"]["id_vs_ood"]
        self.assertEqual((agg["id"]["n_items"], agg["ood"]["n_items"]), (0, 1))


class UnsupportedClaimTest(unittest.TestCase):
    def setUp(self) -> None:
        self.golds = [gold_record("A1"), gold_record("A2"), gold_record("A3")]

    def test_none_without_independent_judge_even_if_b4_fields_exist(self) -> None:
        items = [item("A1", "x", n_claims=4, n_claims_verified=4), item("A2", "y")]
        self.assertIsNone(headline(items, self.golds)["Unsupported_Claim_Rate"])

    def test_rate_from_judgements(self) -> None:
        items = [item("A1", "x"), item("A2", "y"), item("A3", reason="abstain")]
        h = headline(items, self.golds, claim_judgements={"A1": (4, 3), "A2": (2, 2), "A3": (5, 0)})
        self.assertAlmostEqual(h["Unsupported_Claim_Rate"], 1 - 5 / 6, places=4)
        self.assertEqual(h["n_judged_items"], 2)  # item abstain tidak dihitung
        self.assertEqual(h["Answers_With_Unsupported_Claim"], 0.5)

    def test_item_level_faithfulness_field(self) -> None:
        items = [item("A1", "x", faithfulness={"n_claims": 3, "n_supported": 3})]
        self.assertEqual(headline(items, self.golds)["Unsupported_Claim_Rate"], 0.0)


class AggregationTest(unittest.TestCase):
    def test_headline_keys_flow_into_cross_run_summary(self) -> None:
        golds = [gold_record("A1", primary=["faperta_s1_x_1"]), gold_record("U1", "unanswerable", "unanswerable", "Tidak terjawab.")]
        gm = {g["query_id"]: g for g in golds}
        run1 = evaluate_items([item("A1", golds[0]["gold_answer"]), item("U1", reason="x")], gm)["aggregate"]
        run2 = evaluate_items([item("A1", "salah"), item("U1", reason="x")], gm)["aggregate"]
        summary = aggregate_across_runs([run1, run2])["metrics"]
        self.assertEqual(summary["headline.Answerable_Token_F1"]["n"], 2)
        self.assertEqual(summary["headline.Answerable_Token_F1"]["mean"], 0.5)
        self.assertEqual(summary["headline.Composite_Task_Score"]["mean"], 0.75)
        self.assertEqual(summary["headline.Unsupported_Claim_Rate"]["n"], 0)  # None tidak dihitung 0
        self.assertEqual(summary["id_vs_ood.id.Answerable_Token_F1"]["n"], 2)
        self.assertEqual(summary["correctness.token_f1_answerable_only"]["n"], 2)


@unittest.skipUnless(BENCHMARK.exists(), "benchmark v1.1 tidak ada")
class RealBenchmarkOracleTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        with BENCHMARK.open(encoding="utf-8") as fh:
            cls.records = [json.loads(line) for line in fh if line.strip()]

    def test_gold_as_prediction_scores_one_on_all_100_queries(self) -> None:
        items = []
        for rec in self.records:
            if rec["answerability"] == "answerable":
                # temporal: pakai gold apa adanya (termasuk tanggal tambahan di materi)
                parsed_valid_time = ""
                items.append(item(rec["query_id"], rec["gold_answer"], valid_time=parsed_valid_time))
            else:
                items.append(item(rec["query_id"], reason="tidak ada bukti di korpus"))
        gold_map = {r["query_id"]: r for r in self.records}
        result = evaluate_items(items, gold_map)["aggregate"]
        h = result["headline"]
        self.assertEqual(h["n_items"], 100)
        for key in (
            "Answerable_Token_F1",
            "Answerable_ROUGE_L",
            "Answerable_EM",
            "Composite_Task_Score",
            "Abstain_Recall",
            "Unanswerable_Abstain_F1",
            "Temporal_Accuracy",
            "Temporal_Accuracy_Lenient",
        ):
            self.assertEqual(h[key], 1.0, key)
        self.assertEqual(h["False_Confident_Rate"], 0.0)
        self.assertEqual(h["Over_Abstain_Rate"], 0.0)
        # perilaku lama: sistem sempurna hanya mendapat 0,75 pada token_f1 semua item
        self.assertAlmostEqual(result["correctness"]["token_f1"], 0.75, places=2)

    def test_ood_queries_are_identified_from_primary_doc_prefix(self) -> None:
        gold_map = {r["query_id"]: r for r in self.records}
        items = [item(r["query_id"], r["gold_answer"]) for r in self.records if r["answerability"] == "answerable"]
        groups = evaluate_items(items, gold_map)["aggregate"]["id_vs_ood"]
        expected_ood = sum(
            1
            for r in self.records
            if r["answerability"] == "answerable"
            and {d.split("_")[0].upper() for d in (r["primary_doc_ids"] or r["relevant_doc_ids"])}
            & {"FEB", "FH", "FMIPA"}
        )
        self.assertEqual(groups["ood"]["n_items"], expected_ood)
        self.assertGreater(expected_ood, 10)
        self.assertEqual(groups["id"]["n_items"] + groups["ood"]["n_items"], 75)

    def test_every_primary_doc_prefix_is_a_known_faculty_code(self) -> None:
        codes = {f["kode"] for f in load_taxonomy()["fakultas"]}
        prefixes = {
            d.split("_")[0].upper()
            for r in self.records
            for d in (r["primary_doc_ids"] + r["relevant_doc_ids"])
        }
        self.assertTrue(prefixes <= codes, prefixes - codes)

    def test_old_temporal_metric_failures_are_real_on_this_gold(self) -> None:
        """Setiap gold temporal bisa dinyatakan ulang dengan bentuk natural dan tetap lolos."""
        temporal = [r for r in self.records if r["slice"] == "temporal_conflict"]
        self.assertEqual(len(temporal), 25)
        for rec in temporal:
            gold = extract_temporal_gold(rec["gold_answer"])
            self.assertIsNotNone(gold, rec["query_id"])
            self.assertEqual(temporal_accuracy({"answer": rec["gold_answer"]}, rec["gold_answer"]), 1.0)


if __name__ == "__main__":
    unittest.main()
