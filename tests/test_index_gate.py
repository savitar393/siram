"""Uji Index Gate (P15) dengan Qdrant palsu: lulus pada data benar, gagal pada kontaminasi."""

from __future__ import annotations

import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "index_gate.py"
spec = importlib.util.spec_from_file_location("index_gate", SCRIPT)
gate = importlib.util.module_from_spec(spec)
assert spec.loader is not None
spec.loader.exec_module(gate)

DOCS = ["fh_s1_ilmu_hukum_001", "feb_s1_akuntansi_002"]


class FakeStore:
    payloads: list = []

    def __init__(self, *_args, **_kwargs) -> None:
        pass

    def ping(self) -> bool:
        return True

    def collection_exists(self, _name: str) -> bool:
        return True

    def count(self, _name: str) -> int:
        return len(self.payloads)

    def iter_payloads(self, _name, fields=None, batch_size=2000):
        yield from self.payloads

    def count_filtered(self, _name, filters):
        return sum(1 for p in self.payloads if p.get("prodi") == filters["prodi"])


def _write(path: Path, rows) -> None:
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")


class PureChecksTest(unittest.TestCase):
    def test_all_pass(self) -> None:
        payloads = [{"chunk_id": "c1", "doc_id": DOCS[0], "text": "isi"}, {"chunk_id": "c2", "doc_id": DOCS[1], "text": "isi"}]
        results = gate.check_payloads(payloads, 2, {"c1", "c2"}, set(DOCS), set(DOCS))
        self.assertTrue(all(r["ok"] for r in results), results)

    def test_detects_legacy_doc_id_and_missing_chunk(self) -> None:
        payloads = [{"chunk_id": "c1", "doc_id": "feb_s1_akuntansi_s1_002", "text": "isi"}]
        results = {r["check"]: r for r in gate.check_payloads(payloads, 1, {"c1", "c2"}, set(DOCS), set(DOCS))}
        self.assertFalse(results["3a doc_id payload ada di korpus"]["ok"])
        self.assertFalse(results["3b tidak ada doc_id bergaya lama"]["ok"])
        self.assertFalse(results["2 chunk_id payload == chunk_id file"]["ok"])
        self.assertFalse(results["4 semua doc_id qrels ada di payload"]["ok"])

    def test_detects_pii_and_count_mismatch(self) -> None:
        payloads = [{"chunk_id": "c1", "doc_id": DOCS[0], "text": "hubungi dosen@staff.uns.ac.id"}]
        results = {r["check"]: r for r in gate.check_payloads(payloads, 5, {"c1"}, set(DOCS), {DOCS[0]})}
        self.assertFalse(results["5 tanpa PII di text payload"]["ok"])
        self.assertFalse(results["1 jumlah titik == jumlah chunk"]["ok"])


class MainTest(unittest.TestCase):
    def _run(self, payloads) -> int:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            processed, bench = root / "processed", root / "bench"
            processed.mkdir()
            bench.mkdir()
            _write(processed / "corpus_structured.jsonl", [{"doc_id": d, "prodi": p, "jenjang": "S1"} for d, p in zip(DOCS, ["Ilmu Hukum", "Akuntansi"])])
            _write(processed / "chunks_fixed_large.jsonl", [{"chunk_id": "c1", "doc_id": DOCS[0]}, {"chunk_id": "c2", "doc_id": DOCS[1]}])
            _write(bench / "qrels.jsonl", [{"doc_id": DOCS[0]}, {"doc_id": DOCS[1]}])
            _write(bench / "benchmark_dev.jsonl", [])
            FakeStore.payloads = payloads
            argv = ["index_gate", "--processed-dir", str(processed), "--benchmark-dir", str(bench), "--strategies", "fixed_large", "--no-model"]
            with mock.patch.object(sys, "argv", argv), mock.patch("siram.retrieval.qdrant_store.QdrantVectorStore", FakeStore):
                return gate.main()

    def test_main_passes_on_clean_collection(self) -> None:
        good = [
            {"chunk_id": "c1", "doc_id": DOCS[0], "text": "x", "prodi": "Akuntansi"},
            {"chunk_id": "c2", "doc_id": DOCS[1], "text": "y", "prodi": "Akuntansi"},
        ]
        # prodi contoh = prodi dokumen pertama terurut (`feb_...` -> Akuntansi)
        self.assertEqual(self._run(good), 0)

    def test_main_fails_on_legacy_prodi(self) -> None:
        bad = [
            {"chunk_id": "c1", "doc_id": DOCS[0], "text": "x", "prodi": "Akuntansi S1"},
            {"chunk_id": "c2", "doc_id": DOCS[1], "text": "y", "prodi": "Akuntansi S1"},
        ]
        self.assertEqual(self._run(bad), 1)


if __name__ == "__main__":
    unittest.main()
