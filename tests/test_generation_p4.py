"""Tes P4 (2.6): kutipan fuzzy, ekspansi parent hierarkis, batas karakter, dan repair sitasi."""

from __future__ import annotations

import json
import re
import tempfile
import time
import unittest
from pathlib import Path
from typing import Any, Dict, List

from siram.cli import build_parser
from siram.generation import MockOllamaClient
from siram.generation.adaptive import run_adaptive_retrieval
from siram.generation.config import (
    DEFAULT_MAX_CHARS_PER_PARENT,
    DEFAULT_MAX_CHARS_PER_PASSAGE,
    AdaptiveConfig,
    GenerationConfig,
    RetrievalConfig,
)
from siram.generation.rag import (
    RagRetriever,
    RetrievedPassage,
    _quote_supported,
    build_context,
    limit_passage_text,
    quote_match_score,
    retrieval_expands_parent,
    rewrite_citations,
)
from siram.generation.runner import _call_with_repair
from siram.generation.schema import repair_instruction
from siram.retrieval.api import load_parent_text_map

ROOT = Path(__file__).resolve().parents[1]
PROCESSED = ROOT / "data" / "processed_v1_1"

PASSAGE = "Bobot Mata Kuliah (SKS) : 3 a. Bobot tatap muka : 3 b. Bobot Praktikum : 0 Dosen pengampu: Budi Santoso"


def old_prefix_rule(quote: str, passage: str) -> bool:
    """Aturan lama (sebelum P4): 80% kata pertama harus muncul persis berurutan."""
    norm = lambda t: re.sub(r"\s+", " ", (t or "").lower()).strip()  # noqa: E731
    q, p = norm(quote.strip(' ."\'')), norm(passage)
    if q in p:
        return True
    words = q.split(" ")
    if len(words) < 4:
        return False
    return " ".join(words[: max(4, int(len(words) * 0.8))]) in p


def passage(marker="S1", text=PASSAGE, rank=1, **kw) -> RetrievedPassage:
    return RetrievedPassage(
        marker=marker, chunk_id=kw.pop("chunk_id", f"d{rank}__fixed__000"), doc_id=kw.pop("doc_id", f"d{rank}"),
        section="full_core", kode_mk="1", nama_mk="MK", prodi="P", score=kw.pop("score", 0.9), rank=rank, text=text, **kw,
    )


class FuzzyQuoteTest(unittest.TestCase):
    def test_one_letter_typo_passes_but_the_old_rule_rejected_it(self) -> None:
        quote = "Bebot Mata Kuliah (SKS) : 3"
        self.assertFalse(old_prefix_rule(quote, PASSAGE))  # bug lama
        self.assertTrue(_quote_supported(quote, PASSAGE))
        self.assertEqual(quote_match_score(quote, PASSAGE), 1.0)

    def test_exact_case_whitespace_and_punctuation_variants(self) -> None:
        for quote in ("bobot   mata kuliah (sks) : 3", "Bobot Mata Kuliah SKS 3", '"Bobot Mata Kuliah (SKS) : 3."'):
            self.assertTrue(_quote_supported(quote, PASSAGE), quote)

    def test_changed_number_is_never_accepted(self) -> None:
        """Satu angka berubah adalah halusinasi, bukan salah ketik."""
        for quote in ("Bobot Mata Kuliah (SKS) : 5", "Bobot tatap muka : 4", "Bobot Praktikum : 7"):
            self.assertEqual(quote_match_score(quote, PASSAGE), 0.0, quote)
            self.assertFalse(_quote_supported(quote, PASSAGE), quote)

    def test_number_that_exists_elsewhere_but_not_in_the_window_is_rejected(self) -> None:
        self.assertFalse(_quote_supported("Bobot Mata Kuliah (SKS) : 0", PASSAGE))

    def test_fabricated_or_unrelated_quotes_are_rejected(self) -> None:
        self.assertFalse(_quote_supported("Mahasiswa wajib mengikuti ujian akhir semester secara daring", PASSAGE))
        self.assertFalse(_quote_supported("Dosen pengampu adalah Budi", PASSAGE))  # kata sisipan, < 80%
        self.assertFalse(_quote_supported("Kuliah mata bobot", PASSAGE))  # urutan terbalik

    def test_short_quotes_must_be_exact(self) -> None:
        self.assertTrue(_quote_supported("tatap muka : 3", PASSAGE))
        self.assertFalse(_quote_supported("tatap mukaa", PASSAGE))
        self.assertFalse(_quote_supported("", PASSAGE))
        self.assertFalse(_quote_supported("apa saja", ""))

    def test_typo_in_a_name_of_four_or_more_letters_is_tolerated_only_when_close_enough(self) -> None:
        self.assertTrue(_quote_supported("Dosen pengampu: Budi Santosa", PASSAGE))  # Santoso -> Santosa
        self.assertFalse(_quote_supported("Dosen pengampu: Buda Santoso", PASSAGE))  # Buda/Budi < ambang

    def test_matching_stays_fast_on_long_passages(self) -> None:
        big = ("kata lain " * 300) + "Bobot Mata Kuliah (SKS) : 3 sks"
        started = time.perf_counter()
        for _ in range(10):
            quote_match_score("Bebot Mata Kuliah (SKS) : 3 sks dan lainnya yang tidak ada", big)
        self.assertLess((time.perf_counter() - started) / 10, 0.05)


class RewriteCitationsTest(unittest.TestCase):
    def rewrite(self, quote: str):
        obj = {"answer": "x", "citations": [{"doc_id": "S1", "section": "", "quote": quote}]}
        return rewrite_citations(obj, [passage()])

    def test_typo_quote_is_verified_and_scored(self) -> None:
        _, accepted, problems = self.rewrite("Bebot Mata Kuliah (SKS) : 3")
        self.assertEqual(problems, [])
        self.assertTrue(accepted[0]["quote_verified"])
        self.assertEqual(accepted[0]["quote_score"], 1.0)

    def test_altered_number_becomes_a_citation_problem(self) -> None:
        _, accepted, problems = self.rewrite("Bobot Mata Kuliah (SKS) : 5")
        self.assertFalse(accepted[0]["quote_verified"])
        self.assertEqual(accepted[0]["quote_score"], 0.0)
        self.assertTrue(any("tidak verbatim" in p for p in problems))


class PassageLimitsTest(unittest.TestCase):
    def test_defaults_come_from_measured_percentiles(self) -> None:
        self.assertEqual((DEFAULT_MAX_CHARS_PER_PASSAGE, DEFAULT_MAX_CHARS_PER_PARENT), (2600, 4000))
        self.assertEqual(RetrievalConfig().max_chars_per_passage, 2600)
        self.assertEqual(RetrievalConfig().as_dict()["max_chars_per_parent"], 4000)
        args = build_parser().parse_args(["generate", "--config", "b0"])
        self.assertEqual((args.max_chars_per_passage, args.max_chars_per_parent), (2600, 4000))

    def test_limit_passage_text_marks_truncation_and_normalises_whitespace(self) -> None:
        self.assertEqual(limit_passage_text("a  b\n c", 100), "a b c")
        out = limit_passage_text("x" * 50, 20)
        self.assertEqual(len(out), 20)
        self.assertTrue(out.endswith("..."))

    def test_expanded_passage_uses_the_parent_limit(self) -> None:
        text = "k " * 1800  # 3600 karakter
        chunk = passage(text=text)
        parent = passage(text=text, parent_id="p1", context_expanded=True)
        short = build_context([chunk], 2600, 4000).split("\n", 1)[1]
        long = build_context([parent], 2600, 4000).split("\n", 1)[1]
        self.assertEqual(len(short), 2600)
        self.assertGreater(len(long), 3000)
        self.assertLessEqual(len(long), 4000)

    def test_passage_as_dict_adds_parent_info_only_when_expanded(self) -> None:
        self.assertNotIn("parent_id", passage().as_dict())
        data = passage(parent_id="p1", context_expanded=True).as_dict()
        self.assertEqual((data["parent_id"], data["context_expanded"]), ("p1", True))

    @unittest.skipUnless((PROCESSED / "chunks_fixed_large.jsonl").exists(), "chunk v1.1 tidak ada")
    def test_limits_cover_at_least_98_percent_of_real_chunks_and_parents(self) -> None:
        def lengths(name: str, limit: int, key: str = "text") -> List[int]:
            out: List[int] = []
            seen = set()
            with (PROCESSED / name).open(encoding="utf-8") as fh:
                for index, line in enumerate(fh):
                    if index >= limit:
                        break
                    row = json.loads(line)
                    if key == "parent_text":
                        if row["parent_id"] in seen:
                            continue
                        seen.add(row["parent_id"])
                    out.append(len(" ".join(row[key].split())))
            return out

        for name in ("chunks_fixed_small.jsonl", "chunks_fixed_large.jsonl", "chunks_section_aware.jsonl", "chunks_hierarchical.jsonl"):
            data = lengths(name, 8000)
            covered = sum(1 for n in data if n <= DEFAULT_MAX_CHARS_PER_PASSAGE) / len(data)
            self.assertGreaterEqual(covered, 0.98, f"{name}: {covered:.1%}")
        parents = lengths("chunks_hierarchical.jsonl", 30000, key="parent_text")
        self.assertGreaterEqual(sum(1 for n in parents if n <= DEFAULT_MAX_CHARS_PER_PARENT) / len(parents), 0.98)


class FakeApi:
    def __init__(self, hits: List[Dict[str, Any]]) -> None:
        self.hits = hits
        self.calls: List[Dict[str, Any]] = []

    def search(self, **kwargs):
        self.calls.append(kwargs)
        return list(self.hits)


def make_retriever(strategy: str, hits: List[Dict[str, Any]], **retrieval_kwargs) -> RagRetriever:
    retriever = RagRetriever.__new__(RagRetriever)
    retriever.generation_config = GenerationConfig()
    retriever.retrieval = RetrievalConfig(strategy=strategy, **retrieval_kwargs)
    retriever.show_progress = False
    retriever.collection_name = "x"
    retriever.expand_parent = retrieval_expands_parent(retriever.retrieval)
    retriever._api = FakeApi(hits)
    return retriever


def chunk_hit(index: int, parent: str, text: str = "teks anak", parent_text: str = "teks parent lengkap", expanded=True):
    hit = {
        "chunk_id": f"doc__hier__{index:03d}", "doc_id": "doc", "text": text, "score": 1.0 - index / 100,
        "metadata": {"doc_id": "doc", "section": "full_core", "parent_id": parent},
    }
    if expanded:
        hit.update(context_text=parent_text, context_expanded=True)
    else:
        hit.update(context_text=text, context_expanded=False)
    return hit


class ParentExpansionTest(unittest.TestCase):
    def test_only_hierarchical_expands_parents(self) -> None:
        self.assertTrue(retrieval_expands_parent(RetrievalConfig(strategy="hierarchical")))
        for strategy in ("fixed_small", "fixed_large", "section_aware"):
            self.assertFalse(retrieval_expands_parent(RetrievalConfig(strategy=strategy)))

    def test_hierarchical_requests_expansion_dedups_parents_and_keeps_child_chunk_id(self) -> None:
        hits = [
            chunk_hit(0, "pA", parent_text="PARENT A"),
            chunk_hit(1, "pA", parent_text="PARENT A"),  # anak kedua parent yang sama
            chunk_hit(2, "pB", parent_text="PARENT B"),
            chunk_hit(3, "pC", parent_text="PARENT C"),
        ]
        retriever = make_retriever("hierarchical", hits)
        passages = retriever.retrieve("q", top_k=3)
        call = retriever._api.calls[0]
        self.assertTrue(call["expand_parent"])
        self.assertEqual(call["top_k"], 12)  # k * 4 agar setelah dedup masih ada k passage
        self.assertEqual([p.text for p in passages], ["PARENT A", "PARENT B", "PARENT C"])
        self.assertEqual([p.marker for p in passages], ["S1", "S2", "S3"])
        self.assertEqual([p.chunk_id for p in passages], ["doc__hier__000", "doc__hier__002", "doc__hier__003"])
        self.assertTrue(all(p.context_expanded for p in passages))
        self.assertEqual(passages[0].parent_id, "pA")

    def test_fetch_depth_is_capped(self) -> None:
        retriever = make_retriever("hierarchical", [chunk_hit(0, "pA")])
        retriever.retrieve("q", top_k=20)
        self.assertEqual(retriever._api.calls[0]["top_k"], 40)

    def test_flat_strategies_never_expand_and_fetch_exactly_k(self) -> None:
        hits = [chunk_hit(i, f"p{i}", text=f"anak {i}", expanded=False) for i in range(5)]
        retriever = make_retriever("fixed_large", hits)
        passages = retriever.retrieve("q", top_k=3)
        call = retriever._api.calls[0]
        self.assertFalse(call["expand_parent"])
        self.assertEqual(call["top_k"], 3)
        self.assertEqual([p.text for p in passages], ["anak 0", "anak 1", "anak 2"])
        self.assertFalse(any(p.context_expanded for p in passages))
        self.assertEqual(passages[0].parent_id, "")

    def test_hit_without_known_parent_falls_back_to_the_child_text(self) -> None:
        retriever = make_retriever("hierarchical", [chunk_hit(0, "pX", text="hanya anak", expanded=False)])
        passage_ = retriever.retrieve("q", top_k=1)[0]
        self.assertEqual((passage_.text, passage_.context_expanded), ("hanya anak", False))

    def test_truncation_in_retrieve_is_what_citation_verification_sees(self) -> None:
        """Fakta di ekor chunk yang terpotong tidak boleh lolos verifikasi: model tidak melihatnya."""
        body = ("kata " * 560) + "Bobot Mata Kuliah (SKS) : 3"  # fakta di karakter >2.800
        retriever = make_retriever("fixed_large", [chunk_hit(0, "p", text=body, expanded=False)])
        shown = retriever.retrieve("q", top_k=1)
        self.assertTrue(shown[0].text.endswith("..."))
        self.assertLessEqual(len(shown[0].text), DEFAULT_MAX_CHARS_PER_PASSAGE)
        obj = {"answer": "x", "citations": [{"doc_id": "S1", "section": "", "quote": "Bobot Mata Kuliah (SKS) : 3"}]}
        _, accepted, problems = rewrite_citations(obj, shown)
        self.assertFalse(accepted[0]["quote_verified"])
        self.assertTrue(problems)

    def test_parent_text_gets_the_larger_limit(self) -> None:
        retriever = make_retriever("hierarchical", [chunk_hit(0, "p", parent_text="x " * 2500)])
        text = retriever.retrieve("q", top_k=1)[0].text
        self.assertGreater(len(text), DEFAULT_MAX_CHARS_PER_PASSAGE)
        self.assertLessEqual(len(text), DEFAULT_MAX_CHARS_PER_PARENT)

    def test_adaptive_merge_key_collapses_siblings_of_one_parent(self) -> None:
        a = passage(chunk_id="c1", parent_id="pA", context_expanded=True)
        b = passage(chunk_id="c2", parent_id="pA", context_expanded=True)
        c = passage(chunk_id="c3", parent_id="pA", context_expanded=False)
        self.assertEqual(a.merge_key, b.merge_key)
        self.assertEqual(c.merge_key, "c3")

    def test_adaptive_retrieval_merges_expanded_siblings(self) -> None:
        class StubRetriever:
            def retrieve(self, query, filters=None, top_k=None):
                return [
                    passage(marker="S1", chunk_id="c1", parent_id="pA", context_expanded=True, text="PARENT A pengembangan", rank=1, score=0.9),
                    passage(marker="S2", chunk_id="c2", parent_id="pA", context_expanded=True, text="PARENT A pengembangan", rank=2, score=0.8),
                ]

        cfg = GenerationConfig(
            retrieval=RetrievalConfig(top_k=5, strategy="hierarchical"),
            adaptive=AdaptiveConfig(max_retrieval_retries=0),
        )
        result = run_adaptive_retrieval(StubRetriever(), cfg, "pengembangan")
        self.assertEqual(len(result.passages), 1)


class ParentMapLoaderTest(unittest.TestCase):
    def test_streaming_loader_dedups_and_skips_rows_without_parent(self) -> None:
        rows = [
            {"chunk_id": "a", "parent_id": "p1", "parent_text": "T1", "metadata": {}},
            {"chunk_id": "b", "parent_id": "p1", "parent_text": "T1 lain", "metadata": {}},
            {"chunk_id": "c", "metadata": {"parent_id": "p2"}, "parent_text": "T2"},
            {"chunk_id": "d", "text": "tanpa parent"},
        ]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "chunks.jsonl"
            path.write_text("\n".join(json.dumps(r) for r in rows) + "\n\n", encoding="utf-8")
            self.assertEqual(load_parent_text_map(path), {"p1": "T1", "p2": "T2"})


class CitationRepairTest(unittest.TestCase):
    PASSAGES = [passage()]

    def reply(self, quote: str, answer: str = "Bobot 3 SKS.") -> str:
        return json.dumps(
            {
                "answer": answer, "claims": ["Bobot 3 SKS"],
                "citations": [{"doc_id": "S1", "section": "", "quote": quote}],
                "valid_time": "", "verdict": "supported", "abstain_reason": "",
            }
        )

    def run_call(self, replies: List[str], attempts: int = 1, allow_citations: bool = True):
        client = MockOllamaClient(replies)
        cfg = GenerationConfig(max_repair_attempts=attempts)
        rewriter = (lambda obj: rewrite_citations(obj, self.PASSAGES)) if allow_citations else None
        out = _call_with_repair(
            client, [{"role": "user", "content": "q"}], cfg, json_mode=True,
            allow_citations=allow_citations, citation_rewriter=rewriter,
        )
        return out, client

    def test_citation_problem_triggers_one_repair_and_better_output_is_adopted(self) -> None:
        out, client = self.run_call([self.reply("Bobot Mata Kuliah (SKS) : 5"), self.reply("Bobot Mata Kuliah (SKS) : 3")])
        self.assertEqual(len(client.calls), 2)
        self.assertTrue(out["valid"] and out["repaired"] and out["repair_attempted"])
        self.assertEqual(out["repair_trigger"], "citation_problems")
        self.assertEqual(out["citation_problems"], [])
        self.assertEqual(out["n_citations_verified"], 1)

    def test_repair_prompt_names_the_problem_and_asks_for_verbatim_quotes(self) -> None:
        _, client = self.run_call([self.reply("Bobot Mata Kuliah (SKS) : 5"), self.reply("Bobot Mata Kuliah (SKS) : 3")])
        sent = client.calls[1]["messages"][-1]["content"] if isinstance(client.calls[1], dict) else client.calls[1][0][-1]["content"]
        self.assertIn("Masalah sitasi", sent)
        self.assertIn("tidak verbatim", sent)
        self.assertIn("PERSIS", sent)

    def test_worse_or_equal_repair_is_not_adopted(self) -> None:
        bad = self.reply("Bobot Mata Kuliah (SKS) : 5")
        out, client = self.run_call([bad, self.reply("Bobot Mata Kuliah (SKS) : 9")])
        self.assertEqual(len(client.calls), 2)
        self.assertTrue(out["repair_attempted"])
        self.assertFalse(out["repaired"])
        self.assertTrue(out["citation_problems"])  # tetap menyimpan masalah jawaban semula
        self.assertEqual(out["parsed"]["citations"][0]["quote"], "Bobot Mata Kuliah (SKS) : 5")

    def test_repair_that_breaks_the_json_is_ignored(self) -> None:
        out, _ = self.run_call([self.reply("Bobot Mata Kuliah (SKS) : 5"), "bukan json sama sekali"])
        self.assertTrue(out["valid"])
        self.assertFalse(out["repaired"])

    def test_clean_citations_do_not_cost_an_extra_call(self) -> None:
        out, client = self.run_call([self.reply("Bobot Mata Kuliah (SKS) : 3")])
        self.assertEqual(len(client.calls), 1)
        self.assertFalse(out["repair_attempted"])
        self.assertEqual(out["repair_trigger"], "")

    def test_zero_repair_attempts_disables_citation_repair(self) -> None:
        out, client = self.run_call([self.reply("Bobot Mata Kuliah (SKS) : 5")], attempts=0)
        self.assertEqual(len(client.calls), 1)
        self.assertFalse(out["repair_attempted"])

    def test_schema_errors_still_trigger_repair_as_before(self) -> None:
        out, client = self.run_call(["{ rusak", self.reply("Bobot Mata Kuliah (SKS) : 3")])
        self.assertEqual(len(client.calls), 2)
        self.assertTrue(out["valid"] and out["repaired"])
        self.assertEqual(out["repair_trigger"], "errors")

    def test_configs_without_citations_never_repair_for_citation_reasons(self) -> None:
        no_citations = json.dumps(
            {"answer": "Bobot 3 SKS.", "claims": ["Bobot 3 SKS"], "citations": [], "valid_time": "",
             "verdict": "unknown", "abstain_reason": ""}
        )
        out, client = self.run_call([no_citations], allow_citations=False)
        self.assertEqual(len(client.calls), 1)
        self.assertTrue(out["valid"])
        self.assertFalse(out["repair_attempted"])

    def test_repair_instruction_is_backward_compatible(self) -> None:
        plain = repair_instruction(["verdict salah"])
        self.assertIn("verdict salah", plain)
        self.assertNotIn("Masalah sitasi", plain)
        both = repair_instruction([], ["kutipan tidak verbatim pada S1"])
        self.assertIn("Masalah sitasi: kutipan tidak verbatim pada S1", both)


if __name__ == "__main__":
    unittest.main()
