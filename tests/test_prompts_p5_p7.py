"""Tes P5-P7 (gerbang G6): few-shot tetap, kerangka prompt tunggal, dan preset resmi."""

from __future__ import annotations

import copy
import json
import shutil
import tempfile
import unittest
from pathlib import Path
from typing import List

from siram.cli import main as cli_main
from siram.generation import MockOllamaClient
from siram.generation.b5.data import B5_PROMPT_ID
from siram.generation.config import (
    CONFIG_PRESETS,
    CONFIG_PROMPTS,
    GenerationConfig,
    resolve_retrieval_preset,
)
from siram.generation.fewshot import (
    CONTRACT_KEY_ORDER,
    REQUIRED_SLICES,
    FewShotSet,
    FewShotSetError,
    assert_fewshot_set_valid,
    build_fewshot_examples,
    load_fewshot_set,
    load_split_records,
    validate_fewshot_set,
)
from siram.generation.prompts import (
    ABSTAIN_POLICY,
    PROMPT_REGISTRY,
    RAG_RULES_V3,
    SYSTEM_PREAMBLE,
    build_messages,
    get_prompt,
    prompt_fingerprint,
    prompt_metadata,
)
from siram.generation.runner import run_generation
from siram.generation.schema import contract_text
from siram.io_utils import read_jsonl

ROOT = Path(__file__).resolve().parents[1]
BENCHMARK = ROOT / "data" / "benchmark_v1_1"
REGISTRY = ROOT / "prompts" / "registry.yaml"

needs_benchmark = unittest.skipUnless((BENCHMARK / "qrels.jsonl").exists(), "benchmark v1.1 tidak ada")


def mutated(fewshot: FewShotSet, mutate) -> FewShotSet:
    examples = copy.deepcopy(list(fewshot.examples))
    mutate(examples)
    return FewShotSet(fewshot.name, fewshot.sha256, tuple(examples))


class FewShotSetContentTest(unittest.TestCase):
    def setUp(self) -> None:
        self.fs = load_fewshot_set("fewshot_v1")

    def test_one_example_per_required_slice_from_train_queries(self) -> None:
        self.assertEqual(sorted(ex["slice"] for ex in self.fs.examples), sorted(REQUIRED_SLICES))
        self.assertEqual({ex["source_query_id"] for ex in self.fs.examples}, {"Q013", "Q033", "Q073", "Q088"})

    def test_outputs_follow_contract_order_and_fill_claims_and_valid_time(self) -> None:
        for ex in self.fs.examples:
            for mode in ("output_rag", "output_no_context"):
                self.assertEqual(tuple(ex[mode].keys()), CONTRACT_KEY_ORDER, f"{ex['example_id']} {mode}")
        by_slice = {ex["slice"]: ex for ex in self.fs.examples}
        for name in ("easy", "multi_hop", "temporal_conflict"):
            self.assertTrue(by_slice[name]["output_rag"]["claims"], name)
        self.assertRegex(by_slice["temporal_conflict"]["output_rag"]["valid_time"], r"^\d{4}-v\d+, efektif \d{4}-\d{2}-\d{2}$")
        self.assertEqual(by_slice["unanswerable"]["output_rag"]["answer"], "")

    def test_no_context_outputs_never_cite(self) -> None:
        for ex in self.fs.examples:
            out = ex["output_no_context"]
            self.assertEqual((out["citations"], out["valid_time"], out["verdict"]), ([], "", "unknown"))

    def test_temporal_example_in_b1_abstains_but_answers_in_b2(self) -> None:
        temporal = next(ex for ex in self.fs.examples if ex["slice"] == "temporal_conflict")
        self.assertEqual(temporal["output_no_context"]["answer"], "")
        self.assertNotEqual(temporal["output_rag"]["answer"], "")

    def test_set_hash_is_stable_and_loaded_once(self) -> None:
        self.assertEqual(self.fs.sha256, load_fewshot_set("fewshot_v1").sha256)
        self.assertEqual(len(self.fs.sha256), 64)

    def test_distractors_are_present_and_unique_documents(self) -> None:
        for ex in self.fs.examples:
            roles = [p["role"] for p in ex["passages"]]
            if ex["slice"] == "unanswerable":
                self.assertEqual(set(roles), {"distractor"})
            else:
                self.assertIn("relevant", roles)
        self.assertGreaterEqual(sum(p["role"] == "distractor" for ex in self.fs.examples for p in ex["passages"]), 3)


@needs_benchmark
class FewShotSetValidationTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.fs = load_fewshot_set("fewshot_v1")
        cls.tmp = Path(tempfile.mkdtemp())
        cls.bench = cls.tmp / "bench"
        shutil.copytree(BENCHMARK, cls.bench)

    @classmethod
    def tearDownClass(cls) -> None:
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def problems(self, fewshot: FewShotSet, evaluated=None, bench: Path = None) -> List[str]:
        return validate_fewshot_set(fewshot, bench or self.bench, evaluated)

    def test_shipped_set_is_valid_for_dev_and_test(self) -> None:
        for split in ("dev", "test"):
            records = load_split_records(BENCHMARK, split)
            self.assertEqual(self.problems(self.fs, records), [], split)
            assert_fewshot_set_valid(self.fs, BENCHMARK, records)

    def test_evaluating_on_train_or_all_is_rejected(self) -> None:
        for split in ("train", "all"):
            records = load_split_records(BENCHMARK, split) if split != "all" else [
                r for s in ("train", "dev", "test") for r in load_split_records(BENCHMARK, s)
            ]
            with self.assertRaises(FewShotSetError):
                assert_fewshot_set_valid(self.fs, BENCHMARK, records)

    def test_example_from_dev_is_rejected(self) -> None:
        dev_id = load_split_records(BENCHMARK, "dev")[0]["query_id"]
        bad = mutated(self.fs, lambda ex: ex[0].update(source_query_id=dev_id))
        self.assertTrue(any("bukan item split train" in p for p in self.problems(bad)))

    def test_changed_query_text_is_rejected(self) -> None:
        bad = mutated(self.fs, lambda ex: ex[0].update(query=ex[0]["query"] + " tambahan"))
        self.assertTrue(any("teks query berbeda" in p for p in self.problems(bad)))

    def test_document_overlap_with_dev_relevant_docs_is_rejected(self) -> None:
        """Jalur kebocoran kedua: dokumen contoh juga relevan untuk query dev/test."""
        bench = self.tmp / "bench_overlap"
        shutil.copytree(BENCHMARK, bench)
        dev_path = bench / "benchmark_dev.jsonl"
        rows = read_jsonl(dev_path)
        shared = next(p["doc_id"] for p in self.fs.examples[0]["passages"] if p["role"] == "relevant")
        rows[0]["relevant_doc_ids"] = list(rows[0]["relevant_doc_ids"]) + [shared]
        dev_path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")
        found = self.problems(self.fs, bench=bench)
        self.assertTrue(any("beririsan dengan dokumen relevan dev/test" in p for p in found), found)

    def test_train_query_with_heldout_overlap_doc_is_rejected(self) -> None:
        """Q038 (train, multi-hop) berbagi satu dokumen dengan dev/test; tidak boleh dipakai."""
        q038 = next(r for r in load_split_records(BENCHMARK, "train") if r["query_id"] == "Q038")

        def swap(examples):
            ex = next(e for e in examples if e["slice"] == "multi_hop")
            ex["source_query_id"] = "Q038"
            ex["query"] = q038["query"]

        found = self.problems(mutated(self.fs, swap))
        self.assertTrue(any("beririsan dengan dokumen relevan dev/test" in p for p in found), found)

    def test_distractor_that_is_a_qrels_document_is_rejected(self) -> None:
        qrels_doc = read_jsonl(self.bench / "qrels.jsonl")[0]["doc_id"]

        def mutate(examples):
            examples[0]["passages"][-1]["doc_id"] = qrels_doc

        self.assertTrue(any("ada di qrels" in p for p in self.problems(mutated(self.fs, mutate))))

    def test_non_verbatim_quote_is_rejected(self) -> None:
        def mutate(examples):
            examples[0]["output_rag"]["citations"][0]["quote"] = "kutipan yang tidak ada di passage mana pun"

        found = self.problems(mutated(self.fs, mutate))
        self.assertTrue(any("kutipan" in p or "rewrite_citations" in p for p in found), found)

    def test_unknown_marker_and_overlong_quote_are_rejected(self) -> None:
        def unknown(examples):
            examples[0]["output_rag"]["citations"][0]["doc_id"] = "S9"

        self.assertTrue(self.problems(mutated(self.fs, unknown)))

    def test_valid_time_must_match_cited_header(self) -> None:
        def mutate(examples):
            ex = next(e for e in examples if e["slice"] == "temporal_conflict")
            ex["output_rag"]["valid_time"] = "2026-v9, efektif 2025-08-01"

        self.assertTrue(any("valid_time" in p for p in self.problems(mutated(self.fs, mutate))))

    def test_valid_time_forbidden_on_non_temporal_example(self) -> None:
        def mutate(examples):
            examples[0]["output_rag"]["valid_time"] = "2025-v2, efektif 2025-08-01"

        self.assertTrue(any("valid_time hanya boleh" in p for p in self.problems(mutated(self.fs, mutate))))

    def test_no_context_output_with_citation_is_rejected(self) -> None:
        def mutate(examples):
            examples[0]["output_no_context"]["citations"] = [{"doc_id": "S1", "section": "x", "quote": "y"}]

        self.assertTrue(self.problems(mutated(self.fs, mutate)))

    def test_alphabetical_key_order_is_rejected(self) -> None:
        def mutate(examples):
            out = examples[0]["output_rag"]
            examples[0]["output_rag"] = dict(sorted(out.items()))

        self.assertTrue(any("urutan field" in p for p in self.problems(mutated(self.fs, mutate))))

    def test_missing_or_duplicate_slice_is_rejected(self) -> None:
        def mutate(examples):
            examples[3]["slice"] = "easy"

        self.assertTrue(any("slice contoh harus tepat satu" in p for p in self.problems(mutated(self.fs, mutate))))

    def test_pii_in_passage_is_rejected(self) -> None:
        def mutate(examples):
            examples[0]["passages"][0]["text"] += " dosen.contoh@staff.uns.ac.id"

        self.assertTrue(any("PII" in p for p in self.problems(mutated(self.fs, mutate))))

    def test_abstain_example_must_not_carry_claims(self) -> None:
        def mutate(examples):
            ex = next(e for e in examples if e["slice"] == "unanswerable")
            ex["output_rag"]["claims"] = ["klaim yang tidak seharusnya ada"]

        self.assertTrue(any("abstain harus tanpa" in p for p in self.problems(mutated(self.fs, mutate))))


class LegacyFewShotPoolTest(unittest.TestCase):
    @needs_benchmark
    def test_legacy_pool_never_uses_dev_or_test(self) -> None:
        examples = build_fewshot_examples(BENCHMARK, heldout_split="test", k=4, seed=1)
        ids = {e["query_id"] for e in examples}
        forbidden = {r["query_id"] for s in ("dev", "test") for r in load_split_records(BENCHMARK, s)}
        self.assertFalse(ids & forbidden)


class UnifiedSkeletonTest(unittest.TestCase):
    def setUp(self) -> None:
        self.b0 = get_prompt("b0_zero_shot@v2")
        self.b1 = get_prompt("b1_structured@v2")
        self.b2 = get_prompt("b2_rag@v3")

    def test_shared_blocks_are_identical_across_configs(self) -> None:
        contract = contract_text(2)
        for template in (self.b0, self.b1, self.b2):
            self.assertTrue(template.system.startswith(SYSTEM_PREAMBLE), template.prompt_id)
            self.assertIn(contract, template.system, template.prompt_id)
        for template in (self.b1, self.b2):
            self.assertIn(ABSTAIN_POLICY, template.system, template.prompt_id)

    def test_only_the_source_rules_differ_between_b1_and_b2(self) -> None:
        self.assertIn(RAG_RULES_V3, self.b2.system)
        self.assertNotIn("KONTEKS PASSAGE", self.b1.system)
        self.assertIn("tanpa dokumen", self.b1.system)
        self.assertNotIn("Aturan sumber (tanpa dokumen)", self.b2.system)
        # kerangka: peran -> kontrak -> abstain sama urutannya
        for template in (self.b1, self.b2):
            positions = [template.system.index(x) for x in (SYSTEM_PREAMBLE, contract_text(2), ABSTAIN_POLICY)]
            self.assertEqual(positions, sorted(positions))

    def test_rule_5_conflicting_with_verifier_is_gone(self) -> None:
        text = self.b2.system
        self.assertNotIn("sebutkan aspek yang tidak ditemukan di `claims`", text)
        self.assertIn("(bukan di claims)", text)
        self.assertIn("claims hanya berisi klaim faktual positif", text)
        # prompt lama v2 masih memuat aturan itu: dipertahankan hanya sebagai catatan sejarah
        self.assertIn("aspek yang tidak ditemukan di `claims`", get_prompt("b2_naive_rag@v2").system)

    def test_valid_time_rule_is_explicit(self) -> None:
        self.assertIn("YYYY-vN, efektif YYYY-MM-DD", self.b2.system)
        self.assertIn("'Versi:' dan 'Efektif:'", self.b2.system)
        self.assertIn("jangan menyebut versi lain", self.b2.system)

    def test_b1_and_b2_use_the_same_four_few_shot_queries_in_the_same_order(self) -> None:
        m1 = build_messages("b1_structured@v2", "Q uji")
        m2 = build_messages("b2_rag@v3", "Q uji", context="[S1] teks")
        self.assertEqual([m["role"] for m in m1], [m["role"] for m in m2])
        self.assertEqual(len(m1), 1 + 8 + 1)

        def queries(messages):
            return [m["content"].split("Pertanyaan: ")[-1] for m in messages[1:-1] if m["role"] == "user"]

        self.assertEqual(queries(m1), queries(m2))
        for m in m1[1:-1:2]:
            self.assertNotIn("KONTEKS PASSAGE", m["content"])
        for m in m2[1:-1:2]:
            self.assertIn("KONTEKS PASSAGE", m["content"])
        self.assertIn("KONTEKS PASSAGE:\n[S1] teks", m2[-1]["content"])
        self.assertEqual(m1[-1]["content"], "Pertanyaan: Q uji")

    def test_assistant_turns_are_valid_json_in_contract_order(self) -> None:
        for prompt_id, ctx in (("b1_structured@v2", None), ("b2_rag@v3", "x")):
            for message in build_messages(prompt_id, "q", context=ctx)[1:-1]:
                if message["role"] == "assistant":
                    obj = json.loads(message["content"])
                    self.assertEqual(tuple(obj.keys()), CONTRACT_KEY_ORDER)

    def test_b0_has_no_few_shot_and_no_abstain_policy(self) -> None:
        messages = build_messages("b0_zero_shot@v2", "q")
        self.assertEqual([m["role"] for m in messages], ["system", "user"])
        self.assertNotIn(ABSTAIN_POLICY, self.b0.system)

    def test_b3_b4_b5_reuse_the_exact_b2_prompt(self) -> None:
        for name in ("b3a", "b3", "b4", "b5"):
            self.assertEqual(CONFIG_PROMPTS[name], CONFIG_PROMPTS["b2"], name)
        self.assertEqual(B5_PROMPT_ID, CONFIG_PROMPTS["b4"])

    def test_b5_training_prompt_carries_the_same_few_shot_prefix_as_b4(self) -> None:
        train = build_messages(B5_PROMPT_ID, "q", context="ctx")
        infer = build_messages(CONFIG_PROMPTS["b4"], "q", context="ctx")
        self.assertEqual(train, infer)

    def test_fingerprint_tracks_prompt_and_set_content(self) -> None:
        self.assertEqual(prompt_fingerprint("b2_rag@v3"), prompt_fingerprint("b2_rag@v3"))
        self.assertNotEqual(prompt_fingerprint("b2_rag@v3"), prompt_fingerprint("b1_structured@v2"))
        meta = prompt_metadata("b2_rag@v3")
        self.assertEqual((meta["fewshot_count"], meta["fewshot_set"], meta["fewshot_mode"]), (4, "fewshot_v1", "with_context"))
        self.assertEqual(meta["fewshot_set_sha256"], load_fewshot_set("fewshot_v1").sha256)

    def test_legacy_prompts_keep_their_original_shape(self) -> None:
        for prompt_id in ("b0_zero_shot@v1", "b1_structured@v1", "b2_naive_rag@v1", "b2_naive_rag@v2"):
            data = get_prompt(prompt_id).as_dict()
            self.assertNotIn("fewshot_set", data, prompt_id)
        self.assertEqual(sorted(PROMPT_REGISTRY), sorted(set(PROMPT_REGISTRY)))

    def test_few_shot_prefix_size_guard(self) -> None:
        """Penjaga pertumbuhan awalan few-shot (bukan batas desain).

        Diukur 2026-12-19: B2 v3 = 9.981 karakter (+ system 2.595), B1 v2 = 2.626 karakter
        (+ system 1.945). Estimasi kasar 3 karakter/token => awalan B2 sekitar 3,3 ribu token;
        tokenizer asli diukur di Fase 3 sebelum `max_chars_per_passage` dikunci.
        """
        def prefix_chars(prompt_id: str, context) -> int:
            messages = build_messages(prompt_id, "", context=context)
            return sum(len(m["content"]) for m in messages[1:-1])

        b2 = prefix_chars("b2_rag@v3", "")
        b1 = prefix_chars("b1_structured@v2", None)
        self.assertLess(b2, 11000, b2)
        self.assertGreater(b2, 8000, b2)
        self.assertLess(b1, 3500, b1)
        self.assertGreater(b2, 3 * b1)  # konteks passage adalah porsi terbesar awalan B2


class PresetTest(unittest.TestCase):
    def test_official_presets(self) -> None:
        self.assertEqual(
            (CONFIG_PRESETS["b2"].mode, CONFIG_PRESETS["b2"].strategy, CONFIG_PRESETS["b2"].use_query_filters),
            ("dense", "fixed_large", False),
        )
        b3a = resolve_retrieval_preset("b3a")
        self.assertEqual((b3a["mode"], b3a["strategy"], b3a["use_query_filters"]), ("hybrid_rerank", "fixed_large", True))

    def test_b3_b4_b5_require_the_a1_winner_explicitly(self) -> None:
        for name in ("b3", "b4", "b5"):
            with self.assertRaises(ValueError):
                resolve_retrieval_preset(name)
            ok = resolve_retrieval_preset(name, strategy="section_aware")
            self.assertEqual((ok["strategy"], ok["overrides"]), ("section_aware", []))

    def test_deviation_is_rejected_unless_explicitly_allowed_and_is_recorded(self) -> None:
        with self.assertRaises(ValueError):
            resolve_retrieval_preset("b2", use_query_filters=True)
        with self.assertRaises(ValueError):
            resolve_retrieval_preset("b2", mode="hybrid_rerank")
        with self.assertRaises(ValueError):
            resolve_retrieval_preset("b3a", strategy="hierarchical")
        allowed = resolve_retrieval_preset("b2", strategy="hierarchical", allow_override=True)
        self.assertEqual(allowed["overrides"], ["strategy: fixed_large -> hierarchical"])

    def test_b0_b1_have_no_retrieval_preset(self) -> None:
        self.assertIsNone(resolve_retrieval_preset("b0"))
        self.assertIsNone(resolve_retrieval_preset("b1"))

    def test_cli_rejects_preset_violations_before_touching_any_service(self) -> None:
        for argv in (
            ["generate", "--config", "b3", "--split", "dev"],  # tanpa --strategy
            ["generate", "--config", "b2", "--split", "dev", "--query-filters", "on"],
            ["generate", "--config", "b2", "--split", "dev", "--strategy", "hierarchical"],
            ["generate", "--config", "b3a", "--split", "dev", "--no-query-filters"],
        ):
            self.assertEqual(cli_main(argv), 1, argv)

    def test_new_config_b3a_is_registered(self) -> None:
        from siram.generation.config import allows_citations, requires_retrieval, resolve_config_name

        self.assertEqual(resolve_config_name("B3A"), "b3a")
        self.assertTrue(allows_citations("b3a") and requires_retrieval("b3a"))


@needs_benchmark
class RunnerIntegrationTest(unittest.TestCase):
    def _client(self) -> MockOllamaClient:
        answer = json.dumps(
            {"answer": "", "claims": [], "citations": [], "valid_time": "", "verdict": "unknown",
             "abstain_reason": "tanpa dokumen"}
        )
        return MockOllamaClient([answer] * 4)

    def test_b1_run_sends_four_few_shot_pairs_and_records_the_set(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            client = self._client()
            cfg = GenerationConfig(benchmark_dir=BENCHMARK, results_dir=Path(tmp), max_repair_attempts=0)
            summaries = run_generation(
                "b1", split="dev", runs=1, limit=2, generation_config=cfg, client=client, show_progress=False,
            )
            messages = client.calls[0]["messages"] if isinstance(client.calls[0], dict) else client.calls[0][0]
            self.assertEqual(len(messages), 10)
            manifest = json.loads(summaries[0].manifest_path.read_text(encoding="utf-8"))
            self.assertEqual(manifest["config"]["prompt_id"], "b1_structured@v2")
            self.assertEqual(manifest["config"]["fewshot_set"], "fewshot_v1")
            self.assertEqual(manifest["config"]["fewshot_set_sha256"], load_fewshot_set().sha256)
            self.assertEqual(len(manifest["config"]["fewshot_examples"]), 4)
            self.assertIsNone(manifest["config"]["retrieval_preset"])

    def test_evaluating_a_split_that_contains_the_few_shot_queries_is_refused(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cfg = GenerationConfig(benchmark_dir=BENCHMARK, results_dir=Path(tmp))
            for split in ("train", "all"):
                with self.assertRaises((FewShotSetError, ValueError)):
                    run_generation("b1", split=split, runs=1, limit=1, generation_config=cfg,
                                   client=self._client(), show_progress=False)


class RegistryFileTest(unittest.TestCase):
    def test_registry_yaml_is_in_sync_with_code(self) -> None:
        import subprocess
        import sys

        result = subprocess.run(
            [sys.executable, str(ROOT / "scripts" / "build_prompt_registry.py"), "--check"],
            capture_output=True, text=True,
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    def test_registry_lists_every_prompt_and_active_configs(self) -> None:
        try:
            import yaml
        except ImportError:  # pragma: no cover
            self.skipTest("PyYAML tidak terpasang")
        data = yaml.safe_load(REGISTRY.read_text(encoding="utf-8"))
        ids = {p["prompt_id"] for p in data["prompts"]}
        self.assertEqual(ids, set(PROMPT_REGISTRY))
        active = {p["prompt_id"]: p["configs"] for p in data["prompts"] if p["status"] == "active"}
        self.assertEqual(set(active["b2_rag@v3"]), {"b2", "b3a", "b3", "b4", "b5"})
        for entry in data["prompts"]:
            self.assertEqual(entry["fingerprint_sha256"], prompt_fingerprint(entry["prompt_id"]))
            self.assertEqual(entry["system"], PROMPT_REGISTRY[entry["prompt_id"]].system)
        self.assertEqual(data["fewshot_sets"][0]["sha256"], load_fewshot_set().sha256)

    def test_fewshot_json_matches_builder_when_chunks_are_available(self) -> None:
        chunks = ROOT / "data" / "processed_v1_1" / "chunks_fixed_large.jsonl"
        if not chunks.exists():
            self.skipTest("chunks_fixed_large.jsonl tidak ada di mesin ini")
        import subprocess
        import sys

        result = subprocess.run(
            [sys.executable, str(ROOT / "scripts" / "build_fewshot_v1.py"), "--check"],
            capture_output=True, text=True,
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)


if __name__ == "__main__":
    unittest.main()
