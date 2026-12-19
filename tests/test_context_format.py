"""Tes format konteks v2 (baris penanda ringkas) dan pencatatan ukuran konteks per item (A7)."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from typing import List
from unittest import mock

from siram.generation import MockOllamaClient
from siram.generation.config import GenerationConfig
from siram.generation.prompts import build_messages, prompt_fingerprint, prompt_metadata
from siram.generation.rag import CONTEXT_FORMAT_VERSION, RetrievedPassage, build_context, rewrite_citations
from siram.generation.runner import run_generation
from siram.io_utils import read_jsonl

ROOT = Path(__file__).resolve().parents[1]
BENCHMARK = ROOT / "data" / "benchmark_v1_1"
TEXT = "[Fakultas: FEB - X | Prodi: S1 Akuntansi | Kode MK: 123 | Mata Kuliah: Teori Akuntansi | Versi: 2026-v1 | Efektif: 2026-02-01 | Seksi: full_core] Bobot Mata Kuliah (SKS) : 3"


def passage(marker="S1", rank=1, text=TEXT) -> RetrievedPassage:
    return RetrievedPassage(
        marker=marker, chunk_id=f"feb_s1_akuntansi_123__fixed_large__00{rank}", doc_id="feb_s1_akuntansi_123",
        section="full_core", kode_mk="123", nama_mk="Teori Akuntansi", prodi="Akuntansi", score=0.9123, rank=rank, text=text,
    )


class ContextFormatTest(unittest.TestCase):
    def test_v2_header_keeps_only_marker_doc_id_and_section(self) -> None:
        context = build_context([passage()])
        header = context.split("\n", 1)[0]
        self.assertEqual(header, "[S1] doc_id=feb_s1_akuntansi_123 | section=full_core")
        for dropped in ("skor=", "kode_mk=", "mk=", "prodi="):
            self.assertNotIn(dropped, header)

    def test_identity_fields_are_still_available_to_the_model_via_the_chunk_header(self) -> None:
        context = build_context([passage()])
        for field in ("Kode MK: 123", "Mata Kuliah: Teori Akuntansi", "Prodi: S1 Akuntansi", "Versi: 2026-v1", "Efektif: 2026-02-01"):
            self.assertIn(field, context)

    def test_v1_header_is_reproducible_for_old_runs(self) -> None:
        header = build_context([passage()], context_format=1).split("\n", 1)[0]
        self.assertEqual(
            header,
            "[S1] doc_id=feb_s1_akuntansi_123 | section=full_core | kode_mk=123 | mk=Teori Akuntansi | prodi=Akuntansi | skor=0.912",
        )

    def test_v2_is_shorter_per_passage_and_body_is_untouched(self) -> None:
        passages = [passage(f"S{i}", i) for i in range(1, 6)]
        v2, v1 = build_context(passages), build_context(passages, context_format=1)
        self.assertLess(len(v2), len(v1) - 5 * 60)
        self.assertEqual(v2.count(TEXT), 5)

    def test_citation_resolution_does_not_depend_on_the_header_format(self) -> None:
        obj = {"answer": "x", "citations": [{"doc_id": "S1", "section": "", "quote": "Bobot Mata Kuliah (SKS) : 3"}]}
        _, accepted, problems = rewrite_citations(obj, [passage()])
        self.assertEqual(problems, [])
        self.assertTrue(accepted[0]["quote_verified"])

    def test_default_version_is_two(self) -> None:
        self.assertEqual(CONTEXT_FORMAT_VERSION, 2)

    def test_few_shot_contexts_use_the_same_compact_format(self) -> None:
        messages = build_messages("b2_rag@v3", "q", context="CTX")
        shots = "\n".join(m["content"] for m in messages[1:-1] if m["role"] == "user")
        self.assertIn("[S1] doc_id=", shots)
        self.assertNotIn("skor=", shots)
        self.assertNotIn("kode_mk=", shots)


class FingerprintTest(unittest.TestCase):
    def test_context_format_changes_the_fingerprint_of_new_prompts_only(self) -> None:
        import siram.generation.prompts as prompts_module

        before = {pid: prompt_fingerprint(pid) for pid in ("b2_rag@v3", "b1_structured@v2", "b0_zero_shot@v2", "b2_naive_rag@v2", "b2_naive_rag@v1")}
        with mock.patch.object(prompts_module, "CONTEXT_FORMAT_VERSION", 1):
            after = {pid: prompt_fingerprint(pid) for pid in before}
        self.assertNotEqual(before["b2_rag@v3"], after["b2_rag@v3"])
        for pid in ("b1_structured@v2", "b0_zero_shot@v2", "b2_naive_rag@v2", "b2_naive_rag@v1"):
            self.assertEqual(before[pid], after[pid], pid)

    def test_metadata_records_context_format_only_where_a_context_exists(self) -> None:
        self.assertEqual(prompt_metadata("b2_rag@v3")["context_format"], 2)
        self.assertNotIn("context_format", prompt_metadata("b1_structured@v2"))
        self.assertNotIn("context_format", prompt_metadata("b2_naive_rag@v2"))


class StubRetriever:
    collection_name = "stub"

    def __init__(self, *args, **kwargs) -> None:
        self.calls: List[dict] = []

    def retrieve(self, query, filters=None, top_k=None):
        self.calls.append({"query": query, "filters": filters})
        return [passage("S1", 1), passage("S2", 2, text=TEXT.replace("SKS : 3", "SKS : 2"))]

    def close(self) -> None:
        pass


@unittest.skipUnless((BENCHMARK / "qrels.jsonl").exists(), "benchmark v1.1 tidak ada")
class RunnerContextSizeTest(unittest.TestCase):
    def run_b2(self, token_counter=None):
        answer = json.dumps(
            {
                "answer": "Bobot 3 SKS.", "claims": ["Bobot 3 SKS"],
                "citations": [{"doc_id": "S1", "section": "", "quote": "Bobot Mata Kuliah (SKS) : 3"}],
                "valid_time": "", "verdict": "supported", "abstain_reason": "",
            }
        )
        client = MockOllamaClient([answer, answer])
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        cfg = GenerationConfig(benchmark_dir=BENCHMARK, results_dir=Path(tmp.name), max_repair_attempts=0)
        with mock.patch("siram.generation.runner.RagRetriever", StubRetriever):
            summaries = run_generation(
                "b2", split="dev", runs=1, limit=2, generation_config=cfg, client=client,
                show_progress=False, token_counter=token_counter,
                retrieval_preset={"preset": "b2", "overrides": []},
            )
        return summaries[0], client

    def test_items_record_context_chars_and_tokens_and_manifest_records_format(self) -> None:
        summary, client = self.run_b2(token_counter=lambda text: len(text.split()))
        rows = read_jsonl(summary.items_path)
        self.assertEqual(len(rows), 2)
        for row in rows:
            self.assertGreater(row["context_chars"], 100)
            self.assertEqual(row["n_retrieved"], 2)
            self.assertIsInstance(row["context_tokens"], int)
            self.assertGreater(row["context_tokens"], 10)
        manifest = json.loads(summary.manifest_path.read_text(encoding="utf-8"))
        self.assertEqual(manifest["config"]["context_format"], 2)
        self.assertEqual(manifest["config"]["prompt_id"], "b2_rag@v3")
        # prompt yang dikirim memakai baris penanda v2
        sent = json.dumps(client.calls[0], ensure_ascii=False)
        self.assertIn("doc_id=feb_s1_akuntansi_123 | section=full_core", sent)
        self.assertNotIn("skor=0.9", sent)

    def test_context_tokens_is_none_without_a_token_counter(self) -> None:
        summary, _ = self.run_b2(token_counter=None)
        rows = read_jsonl(summary.items_path)
        self.assertTrue(all(row["context_tokens"] is None for row in rows))
        self.assertTrue(all(row["context_chars"] > 0 for row in rows))


if __name__ == "__main__":
    unittest.main()
