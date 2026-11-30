import csv
import tempfile
import unittest
from pathlib import Path

from siram.eval.annotation import adjudicate_annotations


class TestDisagreementLog(unittest.TestCase):
    def test_full_passage_and_query_gold_fallback(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            common = dict(query_id="Q001", slice="easy", query="Question?",
                          doc_id="doc", version="v1", effective_date="2026-01-01",
                          kode_fakultas="F", prodi="P", jenjang="S1", kode_mk="MK",
                          nama_mk="Course", section="cpl_cpmk", answerability="answerable",
                          evidence_span="", annotator_note="")
            a = [dict(common, item_id="ITEM_0001", relevance_level="2",
                      passage_full="Full first passage", gold_answer="Answer A"),
                 dict(common, item_id="ITEM_0002", relevance_level="0",
                      passage_full="Full second passage\nSecond line", gold_answer="")]
            b = [dict(a[0], gold_answer="Answer B"), dict(a[1], relevance_level="1")]
            paths = [root / "annotation_A.csv", root / "annotation_B.csv"]

            def write_inputs():
                for path, rows in zip(paths, (a, b)):
                    with path.open("w", encoding="utf-8-sig", newline="") as handle:
                        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
                        writer.writeheader()
                        writer.writerows(rows)

            write_inputs()
            report = adjudicate_annotations(*paths, root)
            self.assertEqual(report["disagreed_items"], 1)
            with (root / "disagreement_log.csv").open(encoding="utf-8-sig", newline="") as handle:
                row, = csv.DictReader(handle)
            self.assertEqual(row["passage_full"], a[1]["passage_full"])
            self.assertEqual(row["gold_answer_A"], "Answer A")
            self.assertEqual(row["gold_answer_B"], "Answer B")
            self.assertEqual(row["gold_answer"], "Answer A")
            self.assertEqual(row["final_gold_answer"], "Answer A")
            self.assertEqual(row["final_relevance_level"], "")

            # A missing passage or query-level gold must not generate a broken log.
            a[1]["passage_full"] = b[1]["passage_full"] = ""
            write_inputs()
            with self.assertRaisesRegex(ValueError, "passage.*kosong"):
                adjudicate_annotations(*paths, root)
            a[1]["passage_full"] = b[1]["passage_full"] = "Full second passage"
            a[0]["gold_answer"] = b[0]["gold_answer"] = ""
            write_inputs()
            with self.assertRaisesRegex(ValueError, "gold_answer.*kosong"):
                adjudicate_annotations(*paths, root)
