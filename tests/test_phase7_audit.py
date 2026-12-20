"""Offline checks for the paired trace audit."""

import unittest

from scripts.audit_phase7_a5 import ROOT, audit, compare, evidence_delta


class TestPhase7Audit(unittest.TestCase):
    def test_query_is_sampling_unit(self):
        def entries(shift):
            return {
                (q, s): {
                    "answerability": "answerable" if q == "a" else "unanswerable",
                    "f1": shift if q == "a" else 0,
                    "composite": shift if q == "a" else 1,
                }
                for q in ("a", "u")
                for s in (42, 43, 44)
            }

        result = compare(entries(1), entries(0))
        self.assertEqual(result["F1"], {"n": 1, "delta": 1, "ci95": [1, 1]})
        self.assertEqual(result["Composite"]["n"], 2)
        self.assertEqual(result["Composite"]["delta"], 0.5)
        with self.assertRaises(ValueError):
            compare(entries(1), {})

    def test_score_only_change_is_not_new_evidence(self):
        def row(score, reason):
            return {
                "retrieved": [{"chunk_id": "a", "score": score}],
                "messages_sha256": "same",
                "parsed": {"answer": "", "abstain_reason": reason},
            }

        d = evidence_delta(row(1, "x"), row(2, "y"))
        self.assertEqual(d["added_chunks"], 0)
        self.assertFalse(d["answer_changed"])
        self.assertTrue(d["parsed_changed"])
        self.assertFalse(d["prompt_changed"])

    def test_archived_dev(self):
        folder = next(
            (ROOT / "results/phase7_a5").glob("**/349252bcce84/experiments"), None
        )
        if folder is None:
            self.skipTest("Arsip lokal 07 tidak tersedia")
        result, actions = audit(folder)
        self.assertEqual(len(actions), 219)
        self.assertEqual(sum(x["executed"] for x in actions), 83)
        self.assertEqual(result["same_search_query"], 62)
        self.assertEqual(
            result["by_step"][2],
            {"duplicate_call": 65, "invalid_prodi": 4, "invalid_action": 8},
        )
        self.assertEqual(
            result["new_evidence_single_execution"],
            {"Q007": 3, "Q011": 1, "Q075": 2, "Q076": 3},
        )
        self.assertEqual(result["vs_guard"]["A5.2"]["answer_changed"], 0)
        self.assertEqual(result["vs_guard"]["A5.3"]["prompt_changed"], 6)
        self.assertEqual(
            result["paired"]["A5.3-A5.0"]["F1"]["ci95"], [-0.037551, 0.013961]
        )
