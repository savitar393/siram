"""Uji unit API serving SIRAM (/v1/health, /v1/query, /v1/traces, dan 3 jalur fallback)."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from fastapi.testclient import TestClient

from siram.serving.api import create_app
from siram.serving.engine import BUDGET_TO_TOP_K, ServingEngine
from siram.serving.trace_store import TraceStore


class ServingAPITest(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.trace_path = self.root / "traces.jsonl"
        self.reg_path = self.root / "source_register.json"
        self.reg_path.write_text(
            json.dumps(
                {
                    "schema_version": "1.0",
                    "documents": [
                        {
                            "doc_id": "sv_d3_komunikasi_terapan_21104120317",
                            "kode_fakultas": "SV",
                            "prodi": "Komunikasi Terapan",
                            "jenjang": "D3",
                            "kode_mk": "21104120317",
                            "nama_mk": "Fotografi Komersial",
                            "version": "2025-v1",
                            "effective_date": "2025-08-01",
                            "source_url": "SV/d3-komunikasi-terapan/2025/21104120317.pdf",
                        },
                        {
                            "doc_id": "fh_s1_ilmu_hukum_03313230208",
                            "kode_fakultas": "FH",
                            "prodi": "Ilmu Hukum",
                            "jenjang": "S1",
                            "kode_mk": "03313230208",
                            "nama_mk": "HUKUM PERTAMBANGAN",
                            "version": "2026-v2",
                            "effective_date": "2026-02-01",
                            "source_url": "FH/s1-ilmu-hukum/2026/03313230208.pdf",
                        },
                        {
                            "doc_id": "fatisda_s1_informatika_12013120236",
                            "kode_fakultas": "FATISDA",
                            "prodi": "Informatika",
                            "jenjang": "S1",
                            "kode_mk": "12013120236",
                            "nama_mk": "Etika Profesi",
                            "version": "2026-v1",
                            "effective_date": "2026-02-01",
                            "source_url": "FATISDA/s1-informatika/2026/12013120236.pdf",
                        },
                    ],
                },
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )
        engine = ServingEngine(
            mode="replay",
            source_register_path=self.reg_path,
            replay_items_path=self.root / "nonexistent_replay.jsonl",
            trace_store=TraceStore(self.trace_path),
            qdrant_url="http://127.0.0.1:1",
            api_base="http://127.0.0.1:1",
        )
        self.app = create_app(engine=engine, mount_frontend=False)
        self.client = TestClient(self.app)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_health_and_examples_endpoints(self) -> None:
        res = self.client.get("/v1/health")
        self.assertEqual(res.status_code, 200)
        body = res.json()
        self.assertEqual(body["serving_mode"], "replay")
        self.assertEqual(body["corpus_docs"], 3)
        for comp in ("llm", "qdrant", "reranker", "nli_verifier", "source_register"):
            self.assertIn(comp, body["components"])

        ex = self.client.get("/v1/examples")
        self.assertEqual(ex.status_code, 200)
        self.assertGreaterEqual(len(ex.json()), 3)

    def test_query_answerable_persists_trace_and_enriches_citations(self) -> None:
        res = self.client.post(
            "/v1/query",
            json={
                "query": "Berapa bobot SKS, semester pelaksanaan, dan topik rencana pembelajaran mingguan untuk mata kuliah Fotografi Komersial (21104120317) di Komunikasi Terapan?",
                "config": "b4",
                "budget": "mid",
            },
        )
        self.assertEqual(res.status_code, 200)
        data = res.json()
        self.assertEqual(data["verdict"], "supported")
        self.assertEqual(data["top_k"], BUDGET_TO_TOP_K["mid"])
        self.assertFalse(data["fallback"]["triggered"])
        self.assertEqual(data["citations"][0]["kode_fakultas"], "SV")
        self.assertEqual(data["citations"][0]["version"], "2025-v1")
        self.assertGreaterEqual(len(data["verifier_scores"]), 1)

        trace_res = self.client.get(f"/v1/traces/{data['trace_id']}")
        self.assertEqual(trace_res.status_code, 200)
        self.assertEqual(trace_res.json()["trace_id"], data["trace_id"])
        self.assertTrue(self.trace_path.exists())
        self.assertEqual(len(self.trace_path.read_text(encoding="utf-8").splitlines()), 1)

        missing = self.client.get("/v1/traces/trc_tidak_ada")
        self.assertEqual(missing.status_code, 404)

    def test_query_unanswerable_abstains_cleanly(self) -> None:
        res = self.client.post(
            "/v1/query",
            json={
                "query": "Berapa besaran tarif UKT golongan 5 untuk program studi Informatika UNS tahun 2026?",
                "config": "b4",
                "budget": "low",
            },
        )
        self.assertEqual(res.status_code, 200)
        data = res.json()
        self.assertEqual(data["verdict"], "unknown")
        self.assertEqual(data["answer"], "")
        self.assertTrue(bool(data["abstain_reason"]))
        self.assertEqual(data["top_k"], 3)

    def test_fallback_a_tool_budget_exceeded_falls_back_to_b4(self) -> None:
        res = self.client.post(
            "/v1/query",
            json={
                "query": "Apakah mata kuliah HUKUM PERTAMBANGAN di S1 Ilmu Hukum sudah memiliki RPS efektif tahun 2026?",
                "config": "b6",
                "budget": "high",
                "simulate_fallback": "tool_budget",
            },
        )
        self.assertEqual(res.status_code, 200)
        data = res.json()
        self.assertTrue(data["fallback"]["triggered"])
        self.assertEqual(data["fallback"]["kind"], "tool_budget_to_b4")
        self.assertEqual(data["top_k"], 8)
        self.assertTrue(any(step["status"] == "budget_exceeded" for step in data["tool_trace"]))
        self.assertEqual(data["verdict"], "supported")

    def test_fallback_b_verifier_zero_supported_forces_abstain(self) -> None:
        res = self.client.post(
            "/v1/query",
            json={
                "query": "Apakah mata kuliah HUKUM PERTAMBANGAN di S1 Ilmu Hukum sudah memiliki RPS efektif tahun 2026?",
                "config": "b4",
                "budget": "mid",
                "simulate_fallback": "verifier_abstain",
            },
        )
        self.assertEqual(res.status_code, 200)
        data = res.json()
        self.assertTrue(data["fallback"]["triggered"])
        self.assertEqual(data["fallback"]["kind"], "verifier_zero_supported_abstain")
        self.assertEqual(data["verdict"], "unknown")
        self.assertEqual(data["answer"], "")
        self.assertEqual(data["citations"], [])
        self.assertTrue(all(not v["supported"] for v in data["verifier_scores"]))

    def test_fallback_c_llm_timeout_returns_top3_passages_safely(self) -> None:
        res = self.client.post(
            "/v1/query",
            json={
                "query": "Berapa bobot SKS Fotografi Komersial di Komunikasi Terapan?",
                "config": "b5",
                "budget": "mid",
                "simulate_fallback": "llm_timeout",
            },
        )
        self.assertEqual(res.status_code, 200)
        data = res.json()
        self.assertTrue(data["fallback"]["triggered"])
        self.assertEqual(data["fallback"]["kind"], "llm_timeout_top3_passages")
        self.assertEqual(data["verdict"], "unknown")
        self.assertLessEqual(len(data["retrieved"]), 3)
        self.assertGreaterEqual(len(data["retrieved"]), 1)
        self.assertGreaterEqual(len(data["citations"]), 1)
        self.assertIn("timeout", data["abstain_reason"].lower())

    def test_custom_course_query_searches_source_register(self) -> None:
        res = self.client.post(
            "/v1/query",
            json={"query": "Informasi RPS mata kuliah Etika Profesi Informatika", "config": "b4", "budget": "low"},
        )
        self.assertEqual(res.status_code, 200)
        data = res.json()
        self.assertEqual(data["verdict"], "supported")
        self.assertEqual(data["citations"][0]["doc_id"], "fatisda_s1_informatika_12013120236")
        self.assertEqual(data["citations"][0]["kode_fakultas"], "FATISDA")


if __name__ == "__main__":
    unittest.main()
