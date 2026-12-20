"""Uji skrip Fase 1: benchmark v1.1 dan perbandingan chunk."""

from __future__ import annotations

import importlib.util
import json
import tempfile
import unittest
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"


def _load(name: str):
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


bench = _load("build_benchmark_v1_1")
compare = _load("compare_chunks")


class BenchmarkV11Test(unittest.TestCase):
    def test_parse_mdy(self) -> None:
        self.assertEqual(bench.parse_mdy("2/1/2024"), "2024-02-01")
        self.assertEqual(bench.parse_mdy("12/31/2025"), "2025-12-31")
        self.assertIsNone(bench.parse_mdy("2024-02-01"))
        self.assertIsNone(bench.parse_mdy("13/40/2024"))

    def test_fix_qrels_changes_dates_but_never_labels(self) -> None:
        corpus = {"d1": {"effective_date": "2024-02-01", "version": "2024-v1"}, "d2": {"effective_date": "2026-08-01", "version": "2026-v0"}}
        qrels = [
            {"qrel_id": "Q1", "query_id": "A", "doc_id": "d1", "effective_date": "2/1/2024", "version": "2024-v1", "relevance_level": 2},
            {"qrel_id": "Q2", "query_id": "B", "doc_id": "d2", "effective_date": "2006-08-01", "version": "2006-v8", "relevance_level": 0},
            {"qrel_id": "Q3", "query_id": "C", "doc_id": "d2", "effective_date": "2026-08-01", "version": "2026-v0", "relevance_level": 1},
        ]
        changes = bench.fix_qrels(qrels, corpus)
        self.assertEqual(qrels[0]["effective_date"], "2024-02-01")
        self.assertEqual((qrels[1]["effective_date"], qrels[1]["version"]), ("2026-08-01", "2026-v0"))
        self.assertEqual([c["qrel_id"] for c in changes], ["Q1", "Q2", "Q2"])
        self.assertEqual([r["relevance_level"] for r in qrels], [2, 0, 1])
        self.assertIn("format_mdy_ke_iso", changes[0]["reasons"])

    def test_unknown_doc_id_aborts(self) -> None:
        with self.assertRaises(SystemExit):
            bench.fix_qrels([{"qrel_id": "Q", "query_id": "A", "doc_id": "x", "effective_date": "2024-01-01", "version": "v"}], {})

    def test_evidence_span_report(self) -> None:
        corpus = {"d": {"sections": {"identitas": "Nama   Mata Kuliah: Statistika"}, "core_text": "isi lain"}}
        ok = {"qrel_id": "1", "doc_id": "d", "section": "identitas", "evidence_span": "mata kuliah: statistika"}
        bad = {"qrel_id": "2", "doc_id": "d", "section": "identitas", "evidence_span": "tidak ada"}
        report = bench.evidence_span_report([ok, bad], corpus)
        self.assertEqual(report, {"checked": 2, "missing": ["2"]})


class CompareChunksTest(unittest.TestCase):
    def test_expected_changed_docs_and_load(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            old = tmp_path / "old.jsonl"
            new = tmp_path / "new.jsonl"
            base = {"effective_date": "2026-08-01", "version": "2026-v0", "tahun_rps": "2026", "content_hash": "h"}
            old.write_text("\n".join(json.dumps({"doc_id": d, **base}) for d in ("a", "b")), encoding="utf-8")
            new.write_text(
                "\n".join(
                    [json.dumps({"doc_id": "a", **base}), json.dumps({"doc_id": "b", **{**base, "content_hash": "h2"}})]
                ),
                encoding="utf-8",
            )
            self.assertEqual(compare.expected_changed_docs(old, new), {"b"})
            chunks = tmp_path / "chunks.jsonl"
            chunks.write_text(
                json.dumps({"chunk_id": "c1", "doc_id": "a", "text": "x", "metadata": {"section": "s"}}) + "\n",
                encoding="utf-8",
            )
            loaded = compare.load_chunks(chunks)
            self.assertEqual(loaded["c1"][0], "a")
            self.assertEqual(loaded["c1"][2], "s")


if __name__ == "__main__":
    unittest.main()
