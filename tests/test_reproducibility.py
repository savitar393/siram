"""Unit test untuk hash konten, normalisasi path, dan manifest run."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from siram.ingestion.corpus import compute_corpus_content_sha256
from siram.ingestion.scanner import scan_dataset_directory
from siram.io_utils import compute_records_sha256, write_json, write_jsonl
from siram.reproducibility import build_run_manifest
from siram.retrieval.chunking import compute_chunk_texts_sha256


class ReproducibilityHashTest(unittest.TestCase):
    def test_records_hash_is_order_independent(self) -> None:
        fields = ("doc_id", "content_hash")
        first = [
            {"doc_id": "a", "content_hash": "h1"},
            {"doc_id": "b", "content_hash": "h2"},
        ]
        second = list(reversed(first))
        self.assertEqual(
            compute_records_sha256(first, fields, "doc_id"),
            compute_records_sha256(second, fields, "doc_id"),
        )

    def test_corpus_content_hash_ignores_source_path(self) -> None:
        base = {
            "doc_id": "a",
            "content_hash": "h1",
            "version": "2026-v0",
            "effective_date": "2026-08-01",
            "kode_mk": "MK1",
            "nama_mk": "MK Satu",
            "prodi": "Informatika",
            "jenjang": "S1",
            "word_count": 100,
        }
        first = [dict(base, source_local_path="dataset/a.pdf")]
        second = [dict(base, source_local_path="/absolute/dataset/a.pdf")]
        self.assertEqual(
            compute_corpus_content_sha256(first),
            compute_corpus_content_sha256(second),
        )

    def test_chunk_text_hash_ignores_metadata_path(self) -> None:
        first = [
            {
                "chunk_id": "a__fixed_large__000",
                "text": "teks chunk",
                "metadata": {"source_local_path": "dataset/a.pdf"},
            }
        ]
        second = [
            {
                "chunk_id": "a__fixed_large__000",
                "text": "teks chunk",
                "metadata": {"source_local_path": "/absolute/dataset/a.pdf"},
            }
        ]
        self.assertEqual(compute_chunk_texts_sha256(first), compute_chunk_texts_sha256(second))

    def test_write_json_and_jsonl_always_use_lf_line_endings(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            jsonl_path = write_jsonl([{"a": 1}, {"b": 2}], root / "items.jsonl")
            json_path = write_json({"a": [1, 2], "b": {"c": 3}}, root / "manifest.json")
            self.assertNotIn(b"\r\n", jsonl_path.read_bytes())
            self.assertIn(b"\n", jsonl_path.read_bytes())
            self.assertNotIn(b"\r\n", json_path.read_bytes())
            self.assertIn(b"\n", json_path.read_bytes())


class ScannerPathTest(unittest.TestCase):
    def test_local_pdf_path_is_relative_to_dataset_root(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "dataset"
            prodi = root / "FATISDA" / "Informatika"
            prodi.mkdir(parents=True)
            payload = "RPS " * 80
            (prodi / "INF101_2025.txt").write_text(payload, encoding="utf-8")
            df = scan_dataset_directory(root, verbose=False)
            self.assertEqual(len(df), 1)
            self.assertEqual(df.iloc[0]["local_pdf_path"], "FATISDA/Informatika/INF101_2025.txt")
            self.assertTrue(Path(df.iloc[0]["resolved_pdf_path"]).is_absolute())


class RunManifestTest(unittest.TestCase):
    def test_run_manifest_contains_provenance(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            split = root / "benchmark_test.jsonl"
            qrels = root / "qrels.jsonl"
            split_manifest = root / "split_manifest.json"
            result_manifest = root / "manifest.json"
            for path in (split, qrels, split_manifest, result_manifest):
                path.write_text("{}\n", encoding="utf-8")
            manifest = build_run_manifest(
                run_id="b0_test_run1",
                config_name="b0",
                split="test",
                run_index=1,
                seed=42,
                model="qwen3:1.7B",
                model_digest="digest",
                prompt={"prompt_id": "b0_zero_shot@v1"},
                sampling={"temperature": 0.2},
                retrieval=None,
                benchmark_file=split,
                benchmark_sha256="abc",
                qrels_path=qrels,
                split_manifest_path=split_manifest,
                result_manifest_path=result_manifest,
            )
            self.assertEqual(manifest["run_id"], "b0_test_run1")
            self.assertIn("environment", manifest)
            self.assertIn("qrels_sha256", manifest["benchmark"])
            self.assertTrue(manifest["benchmark"]["qrels_sha256"])


if __name__ == "__main__":
    unittest.main()
