import tempfile
import unittest
from pathlib import Path

from siram.eval.annotation import export_full_passages_csv, load_full_passages
from siram.io_utils import compute_file_sha256, write_jsonl
from siram.eval.annotation import _write_csv, _read_csv, ANNOTATION_FIELDNAMES


class TestFullPassages(unittest.TestCase):
    def test_full_passage_is_untruncated_and_readonly(self) -> None:
        long_text = "kata " * 1000
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            corpus = root / "corpus.jsonl"
            write_jsonl(
                [{"doc_id": "d1", "sections": {"cpl_cpmk": long_text}, "core_text": "core"}],
                corpus,
            )
            sheet = root / "annotator_A.csv"
            _write_csv(
                [
                    {
                        "item_id": "ITEM_0001",
                        "query_id": "Q001",
                        "doc_id": "d1",
                        "section": "cpl_cpmk",
                        "passage_snippet": "kata ...",
                    }
                ],
                ANNOTATION_FIELDNAMES,
                sheet,
            )
            before = compute_file_sha256(sheet)

            res = load_full_passages(sheet, corpus, item_ids=["ITEM_0001"])
            self.assertEqual(res[0]["passage_full"], long_text)
            self.assertEqual(res[0]["char_count"], len(long_text))

            out = export_full_passages_csv(sheet, corpus, root / "full.csv")
            self.assertEqual(len(_read_csv(out)), 1)
            self.assertEqual(compute_file_sha256(sheet), before)

            with self.assertRaises(ValueError):
                load_full_passages(sheet, corpus, item_ids=["ITEM_9999"])


if __name__ == "__main__":
    unittest.main()
