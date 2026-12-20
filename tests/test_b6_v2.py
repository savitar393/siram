"""Tests for the 07b action menu and guarded execution, without model downloads."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from siram.generation.b6_tools import Catalog, Compare, Dates, Denied, Fetch, Search
from siram.generation.b6_v2 import AgentV2, PolicyV2, select, target_date
from siram.generation.client import MockOllamaClient
from siram.generation.config import GenerationConfig, RetrievalConfig
from siram.generation.runner import run_generation
from siram.generation.tokens import approximate_token_counter

CHOOSE = '{"action":"tool_call","choice":1}'
FINISH = '{"action":"finish"}'
QUERY = "Bandingkan bahan kajian mata kuliah Sistem Contoh antara prodi S1 Informatika dan S1 Teknik Mesin."
YEAR = "Versi efektif mata kuliah Sistem Contoh di prodi S1 Informatika tahun 2026?"


class TestV2(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)
        rows = []
        for did, program, level, title in [
            ("a", "Informatika", "S1", "Sistem Contoh"),
            ("b", "Teknik Mesin", "S1", "Sistem Contoh"),
            ("c", "Teknik Mesin", "S1", "Topik Lain"),
            ("d", "Informatika", "D3", "Sistem Contoh"),
        ]:
            for section in ["identitas", "deskripsi_bahan_kajian"]:
                rows.append(
                    {
                        "doc_id": did,
                        "chunk_id": did + "_" + section,
                        "text": title + " " + program + " " + section,
                        "metadata": {
                            "nama_mk": title,
                            "kode_mk": did,
                            "prodi": program,
                            "jenjang": level,
                            "kode_fakultas": "FT"
                            if program == "Teknik Mesin"
                            else "FATISDA",
                            "section": section,
                            "effective_date": "2026-02-01",
                            "version": "2026-v1",
                        },
                    }
                )
        (self.folder / "chunks_section_aware.jsonl").write_text(
            "".join(json.dumps(r) + "\n" for r in rows), encoding="utf8"
        )
        self.cat = Catalog(self.folder)
        self.cfg = GenerationConfig(
            processed_dir=self.folder,
            benchmark_dir=self.folder,
            results_dir=self.folder,
            retrieval=RetrievalConfig(mode="hybrid_rerank", strategy="section_aware"),
            model="qwen3-1.7b",
        )
        self.ret = Mock(collection_name="example", entity_lexicon=None)
        self.ret.retrieve.return_value = self.initial("bc")
        self.counter = approximate_token_counter()

    def initial(self, ids):
        return [next(self.cat.section(did, "identitas", 1)) for did in ids]

    def agent(self, query=QUERY, ids="ac", size=6):
        return AgentV2(
            PolicyV2("b4", size),
            self.cat,
            self.ret,
            query,
            self.initial(ids),
            self.cfg,
            self.counter,
            12288,
        )

    def test_grounded_three_steps(self):
        agent = self.agent()
        agent.run(MockOllamaClient([CHOOSE] * 3))
        self.assertEqual(
            [c["tool"] for c in agent.trace],
            ["resolve_course", "search_rps", "compare_courses"],
        )
        self.assertEqual(agent.trace[0]["arguments"]["prodi"], "Teknik Mesin")
        self.assertEqual(agent.trace[2]["arguments"]["doc_ids"], ["a", "b"])
        self.assertEqual(agent.trace[1]["doc_ids"], ["b"])
        self.assertNotEqual(self.ret.retrieve.call_args.args[0], QUERY)
        self.assertEqual(
            self.ret.retrieve.call_args.kwargs["filters"]["prodi"], "Teknik Mesin"
        )
        self.assertTrue(all(c["added_chunks"] for c in agent.trace))
        self.assertLessEqual(self.counter(agent.context(agent.passages)), 4000)
        with self.assertRaises(Denied):
            agent.session.execute(Compare(doc_ids=["b", "c"], fields=["identitas"]))
        with self.assertRaises(Denied):
            agent.session.execute(Search(query="arbitrary"))
        with self.assertRaises(Denied):
            agent.session.execute(Fetch(doc_id="c", section="identitas"))

    def test_date_and_degree(self):
        a = self.agent(YEAR)
        a.run(MockOllamaClient([CHOOSE] * 3))
        self.assertEqual(a.trace[0]["arguments"]["prodi"], "Informatika")
        self.assertEqual(a.trace[0]["doc_ids"], ["a"])
        self.assertEqual(a.trace[1]["arguments"]["target_date"], "2026-12-31")
        self.assertEqual(a.trace[1]["selected"], "a")
        self.assertFalse(a.reason)
        with self.assertRaises(Denied):
            a.session.execute(Dates(doc_ids=["a"], target_date="2026-02-01"))
        self.assertIsNone(target_date("antara tahun 2025 dan tahun 2026"))
        self.assertEqual(target_date("per 8 Maret 2026"), "2026-03-08")
        self.assertIsNone(target_date("2026-02-31"))

    def test_no_novel_evidence_stops(self):
        self.ret.retrieve.return_value = self.initial("c")
        a = self.agent(size=4)
        a.run(MockOllamaClient([CHOOSE] * 3))
        self.assertEqual(len(a.trace), 1)
        self.assertEqual(a.trace[0]["status"], "not_found")
        self.assertIn("no_new_evidence", a.events)

    def test_zero_tools_and_identity_guard(self):
        for size in (0, 4, 5, 6):
            a = self.agent(size=size)
            client = MockOllamaClient([FINISH])
            a.run(client)
            self.assertEqual(len(client.calls), int(size > 0))
            self.assertEqual(a.trace, [])
            res = a.finalize(
                {
                    "parsed": {
                        "answer": "ok",
                        "citations": [{"doc_id": "a"}, {"doc_id": "c"}],
                    },
                    "verifier_passed": True,
                }
            )
            self.assertEqual(res["parsed"]["verdict"], "unknown")
            self.assertIn("comparison_identity_mismatch", res["guard_events"])

    def test_out_of_scope_no_model(self):
        a = self.agent("Bagaimana mengakses akun kampus?")
        a.run(MockOllamaClient([]))
        self.assertIn("no_remaining_action", a.events)

    def test_no_freeform_arguments_or_sensitive_log(self):
        for v in (True, 0, 2, "1", None):
            with self.assertRaises(Denied):
                select(json.dumps({"action": "tool_call", "choice": v}), [1])
        with self.assertRaises(Denied):
            select('{"action":"finish","action":"finish"}', [])
        a = self.agent()
        a.run(
            MockOllamaClient(
                ['{"action":"tool_call","choice":1,"arguments":"private_marker"}']
            )
        )
        self.assertEqual(a.trace[0]["reason"], "invalid_shape")
        self.assertNotIn("private_marker", str(a.trace))
        self.ret.retrieve.assert_not_called()

    def test_runner_v2(self):
        r = {
            "query_id": "sample",
            "query": YEAR,
            "slice": "temporal_conflict",
            "answerability": "answerable",
        }
        (self.folder / "benchmark_dev.jsonl").write_text(
            json.dumps(r) + "\n", encoding="utf8"
        )
        self.ret.retrieve.return_value = self.initial("a")
        answer = json.dumps(
            {
                "answer": "",
                "abstain_reason": "Bukti kurang.",
                "claims": [],
                "citations": [],
                "valid_time": "",
                "verdict": "unknown",
            }
        )
        with (
            patch("siram.generation.runner.RagRetriever", return_value=self.ret),
            patch("siram.generation.runner.assert_fewshot_set_valid"),
        ):
            summary = run_generation(
                "b6",
                split="dev",
                runs=1,
                generation_config=self.cfg,
                client=MockOllamaClient([CHOOSE, CHOOSE, answer, answer]),
                token_counter=self.counter,
                nli_scorer=Mock(),
                b6_parent="b4",
                b6_version="v2",
                show_progress=False,
            )[0]
        record = json.loads(summary.items_path.read_bytes())
        self.assertEqual(record["agent_version"], "v2")
        self.assertEqual(len(record["controller_calls"]), 2)
        self.assertEqual(record["tool_trace"][1]["selected"], "a")
        self.assertEqual(
            json.loads(summary.manifest_path.read_bytes())["agent"],
            PolicyV2("b4").describe(),
        )
