"""Tes Fase 5.1: verifier NLI independen, penilai klaim, pemangkasan, dan repair saat terpotong."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from typing import List, Sequence, Tuple

from siram.config import DEFAULT_NLI_JUDGE_MODEL, DEFAULT_NLI_VERIFIER_MODEL, NLI_MODEL_PROFILES
from siram.eval.answer_metrics import apply_judgements, evaluate_items
from siram.eval.claim_judge import JudgementError, judge_item, judge_run_dir
from siram.generation.client import ChatResult, MockOllamaClient
from siram.generation.config import AdaptiveConfig, GenerationConfig
from siram.generation.nli import (
    HFNLIScorer,
    NLIScore,
    answer_sentences,
    build_windows,
    content_terms,
    judge_units,
    rank_windows,
    resolve_label_indices,
    split_sentences,
    trim_quote,
    verify_with_nli,
)
from siram.generation.rag import RetrievedPassage, _quote_supported
from siram.generation.runner import _apply_verifier
from siram.generation.schema import TRUNCATION_REPAIR_NOTE, repair_instruction
from siram.io_utils import read_jsonl, write_jsonl


class ContainmentScorer:
    """Penilai tiruan: entailment tinggi bila semua term hipotesis ada di premis; kontradiksi bila 'bukan'."""

    def __init__(self) -> None:
        self.calls: List[int] = []

    def score_pairs(self, pairs: Sequence[Tuple[str, str]]) -> List[NLIScore]:
        self.calls.append(len(pairs))
        out: List[NLIScore] = []
        for premise, hypothesis in pairs:
            p_terms, h_terms = set(content_terms(premise)), set(content_terms(hypothesis))
            ratio = len(p_terms & h_terms) / len(h_terms) if h_terms else 0.0
            if ratio >= 0.99:
                out.append(NLIScore(0.95, 0.04, 0.01))
            elif "tidak" in h_terms and "tidak" not in p_terms and ratio >= 0.5:
                out.append(NLIScore(0.05, 0.15, 0.80))
            else:
                out.append(NLIScore(0.05 + 0.5 * ratio * 0.1, 0.9, 0.05))
        return out


def passage(marker: str, doc_id: str, text: str, section: str = "identitas") -> RetrievedPassage:
    return RetrievedPassage(
        marker=marker,
        chunk_id=f"{doc_id}__{section}__000",
        doc_id=doc_id,
        section=section,
        kode_mk="MK1",
        nama_mk="Mata Kuliah Satu",
        prodi="Informatika",
        score=0.9,
        rank=1,
        text=text,
    )


PASSAGE_TEXT = (
    "Bobot Mata Kuliah (SKS) : 3. Semester : 5. "
    "Mata kuliah ini membahas pemrograman berorientasi objek dan struktur data. "
    "Penilaian terdiri dari UTS 30% dan UAS 40%."
)


class TextHelpersTest(unittest.TestCase):
    def test_content_terms_keep_digits_and_short_abbreviations(self) -> None:
        terms = content_terms("Bobot SKS adalah 3 untuk CPL")
        self.assertIn("3", terms)
        self.assertIn("sks", terms)
        self.assertIn("cpl", terms)
        self.assertNotIn("untuk", terms)
        self.assertNotIn("adalah", terms)

    def test_split_sentences_merges_fragments_and_caps_length(self) -> None:
        self.assertEqual(split_sentences("A b c d. Ok. E f g h i."), ["A b c d. Ok.", "E f g h i."])
        long_sentence = " ".join(f"k{i}" for i in range(130))
        pieces = split_sentences(long_sentence, max_words=60)
        self.assertEqual([len(p.split()) for p in pieces], [60, 60, 10])

    def test_build_windows_slides_and_covers_tail(self) -> None:
        text = "Satu dua tiga. Empat lima enam. Tujuh delapan sembilan. Sepuluh sebelas duabelas. Tigabelas empatbelas limabelas."
        windows = build_windows(text, size=3, stride=1)
        self.assertEqual(len(windows), 3)
        self.assertTrue(windows[-1].endswith("limabelas."))
        self.assertEqual(build_windows("Hanya satu kalimat di sini.", size=3), ["Hanya satu kalimat di sini."])
        self.assertEqual(build_windows("", size=3), [])

    def test_rank_windows_prefers_overlap_and_is_stable(self) -> None:
        windows = ["alpha beta gamma", "kalkulus tiga sks", "kalkulus lain"]
        self.assertEqual(rank_windows("kalkulus tiga sks", windows, 2)[0], 1)
        self.assertEqual(rank_windows("tidak ada kecocokan", windows, 3), [0, 1, 2])

    def test_trim_quote_keeps_verbatim_prefix_on_word_boundary(self) -> None:
        quote = "kata " * 100
        short = trim_quote(quote, 50)
        self.assertLessEqual(len(short), 50)
        self.assertTrue(quote.startswith(short))
        self.assertTrue(short.endswith("kata"))
        self.assertEqual(trim_quote("pendek", 50), "pendek")

    def test_answer_sentences_cap_units(self) -> None:
        answer = " ".join(f"Kalimat nomor {i} ada di sini." for i in range(30))
        self.assertEqual(len(answer_sentences(answer)), 12)


class LabelAndProfileTest(unittest.TestCase):
    def test_label_indices_for_both_checkpoint_orders(self) -> None:
        self.assertEqual(
            resolve_label_indices({0: "entailment", 1: "neutral", 2: "contradiction"}),
            {"entailment": 0, "neutral": 1, "contradiction": 2},
        )
        self.assertEqual(
            resolve_label_indices({0: "contradiction", 1: "neutral", 2: "entailment"}),
            {"entailment": 2, "neutral": 1, "contradiction": 0},
        )
        with self.assertRaises(ValueError):
            resolve_label_indices({0: "LABEL_0", 1: "LABEL_1", 2: "LABEL_2"})

    def test_verifier_and_judge_are_different_pinned_models(self) -> None:
        self.assertNotEqual(DEFAULT_NLI_VERIFIER_MODEL, DEFAULT_NLI_JUDGE_MODEL)
        for name in (DEFAULT_NLI_VERIFIER_MODEL, DEFAULT_NLI_JUDGE_MODEL):
            revision = NLI_MODEL_PROFILES[name]["revision"]
            self.assertEqual(len(revision), 40)
        self.assertEqual(AdaptiveConfig().nli_model, DEFAULT_NLI_VERIFIER_MODEL)


class TokenizerFallbackTest(unittest.TestCase):
    class _Auto:
        calls: List[str] = []

        def __init__(self, fail_for: str) -> None:
            self.fail_for = fail_for
            self.calls = []

        def from_pretrained(self, name, **kwargs):
            self.calls.append((name, kwargs.get("revision")))
            if name == self.fail_for:
                raise ValueError("Error parsing line in sentencepiece.bpe.model")
            return f"tokenizer:{name}"

    def test_judge_profile_declares_fallback_with_pinned_revision(self) -> None:
        fb = NLI_MODEL_PROFILES[DEFAULT_NLI_JUDGE_MODEL]["tokenizer_fallback"]
        self.assertEqual(fb["name"], "FacebookAI/xlm-roberta-large")
        self.assertEqual(len(fb["revision"]), 40)

    def test_falls_back_when_primary_tokenizer_fails(self) -> None:
        scorer = HFNLIScorer(DEFAULT_NLI_JUDGE_MODEL)
        auto = self._Auto(fail_for=DEFAULT_NLI_JUDGE_MODEL)
        tok = scorer._load_tokenizer(auto, {"revision": scorer.revision})
        self.assertEqual(tok, "tokenizer:FacebookAI/xlm-roberta-large")
        self.assertEqual(len(auto.calls), 2)
        self.assertIn("FacebookAI/xlm-roberta-large", scorer.describe()["tokenizer_source"])

    def test_no_fallback_for_verifier_and_error_propagates(self) -> None:
        scorer = HFNLIScorer(DEFAULT_NLI_VERIFIER_MODEL)
        auto = self._Auto(fail_for=DEFAULT_NLI_VERIFIER_MODEL)
        with self.assertRaises(ValueError):
            scorer._load_tokenizer(auto, {})

    def test_primary_tokenizer_used_when_it_loads(self) -> None:
        scorer = HFNLIScorer(DEFAULT_NLI_JUDGE_MODEL)
        auto = self._Auto(fail_for="tidak-ada")
        tok = scorer._load_tokenizer(auto, {})
        self.assertEqual(tok, f"tokenizer:{DEFAULT_NLI_JUDGE_MODEL}")
        self.assertEqual(scorer.tokenizer_source, DEFAULT_NLI_JUDGE_MODEL)


class JudgeUnitsTest(unittest.TestCase):
    def test_max_over_windows_and_threshold(self) -> None:
        scorer = ContainmentScorer()
        judgements = judge_units(
            ["Bobot SKS 3", "Dosen pengampu adalah Budi"],
            [PASSAGE_TEXT],
            scorer,
            threshold=0.5,
        )
        self.assertTrue(judgements[0].supported)
        self.assertFalse(judgements[1].supported)
        self.assertGreater(judgements[0].entailment, judgements[1].entailment)
        self.assertEqual(len(scorer.calls), 1)  # satu panggilan batch untuk semua pasangan

    def test_contradiction_blocks_support(self) -> None:
        class Contradictory:
            def score_pairs(self, pairs):
                return [NLIScore(0.55, 0.0, 0.9) for _ in pairs]

        result = judge_units(["Bobot SKS 3"], [PASSAGE_TEXT], Contradictory(), threshold=0.5)
        self.assertFalse(result[0].supported)

    def test_empty_inputs(self) -> None:
        self.assertEqual(judge_units([], [PASSAGE_TEXT], ContainmentScorer()), [])
        result = judge_units(["klaim"], [], ContainmentScorer())
        self.assertFalse(result[0].supported)
        self.assertEqual(result[0].n_windows_scored, 0)


class VerifyWithNLITest(unittest.TestCase):
    def setUp(self) -> None:
        self.passages = [
            passage("S1", "d1", PASSAGE_TEXT),
            passage("S2", "d2", "Dokumen lain membahas kimia organik dan laboratorium.", section="penilaian"),
        ]
        self.parsed = {
            "answer": "Bobot SKS 3. Dosen pengampu adalah Budi.",
            "claims": ["Bobot SKS 3", "Dosen pengampu adalah Budi"],
            "citations": [{"doc_id": "d1", "section": "identitas", "quote": "Bobot Mata Kuliah (SKS) : 3"}],
            "valid_time": "",
            "verdict": "supported",
            "abstain_reason": "",
        }

    def verify(self, parsed=None, **kwargs):
        return verify_with_nli(
            parsed or self.parsed, self.passages, ContainmentScorer(), quote_checker=_quote_supported, **kwargs
        )

    def test_prunes_only_unsupported_claims_and_sentences(self) -> None:
        result = self.verify()
        self.assertTrue(result.verifier_passed)
        self.assertEqual(result.n_claims, 2)
        self.assertEqual(result.n_claims_supported, 1)
        self.assertEqual(result.unsupported_claims, ["Dosen pengampu adalah Budi"])
        self.assertEqual(result.pruned["claims"], ["Bobot SKS 3"])
        self.assertEqual(result.pruned["answer"], "Bobot SKS 3.")
        self.assertTrue(result.answer_pruned)
        self.assertEqual(result.premise_scope, "cited")
        self.assertEqual(result.n_premise_texts, 1)

    def test_answer_not_pruned_when_disabled(self) -> None:
        result = self.verify(prune_answer=False)
        self.assertEqual(result.pruned["answer"], self.parsed["answer"])
        self.assertFalse(result.answer_pruned)
        self.assertEqual(result.pruned["claims"], ["Bobot SKS 3"])

    def test_fails_only_when_no_unit_supported(self) -> None:
        parsed = dict(self.parsed, answer="Dosen pengampu adalah Budi.", claims=["Dosen pengampu adalah Budi"])
        result = self.verify(parsed)
        self.assertFalse(result.verifier_passed)
        self.assertEqual(result.n_claims_supported, 0)

    def test_already_abstained_is_not_verified(self) -> None:
        scorer = ContainmentScorer()
        parsed = dict(self.parsed, answer="", claims=[], abstain_reason="tidak ada bukti")
        result = verify_with_nli(parsed, self.passages, scorer, quote_checker=_quote_supported)
        self.assertTrue(result.verifier_passed)
        self.assertEqual(scorer.calls, [])
        self.assertIn("already_abstained_or_empty", result.notes)

    def test_no_claims_falls_back_to_answer_sentences(self) -> None:
        parsed = dict(self.parsed, claims=[], answer="Bobot SKS 3.")
        result = self.verify(parsed)
        self.assertEqual(result.n_claims, 0)
        self.assertTrue(result.verifier_passed)
        self.assertEqual(result.n_sentences_supported, 1)

    def test_scope_falls_back_to_context_without_verified_citation(self) -> None:
        parsed = dict(self.parsed)
        parsed["citations"] = [{"doc_id": "d1", "section": "identitas", "quote": "kutipan yang tidak ada di passage mana pun"}]
        result = self.verify(parsed)
        self.assertEqual(result.premise_scope, "context_fallback")
        self.assertEqual(result.n_premise_texts, 2)

    def test_long_quote_is_trimmed_but_stays_verbatim(self) -> None:
        long_quote = PASSAGE_TEXT * 4
        parsed = dict(self.parsed)
        parsed["citations"] = [{"doc_id": "d1", "section": "identitas", "quote": long_quote}]
        result = self.verify(parsed, max_quote_chars=120)
        self.assertEqual(result.quotes_trimmed, 1)
        quote = result.pruned["citations"][0]["quote"]
        self.assertLessEqual(len(quote), 120)
        self.assertTrue(PASSAGE_TEXT.startswith(quote[:60]))

    def test_does_not_mutate_input(self) -> None:
        before = json.dumps(self.parsed, sort_keys=True)
        self.verify()
        self.assertEqual(json.dumps(self.parsed, sort_keys=True), before)


class RunnerNLIVerifierTest(unittest.TestCase):
    def setUp(self) -> None:
        self.passages = [passage("S1", "d1", PASSAGE_TEXT)]
        self.cfg = GenerationConfig(adaptive=AdaptiveConfig(max_verify_repairs=1, force_abstain_on_fail=True))

    def outcome(self, answer: str, claims: List[str]) -> dict:
        parsed = {
            "answer": answer,
            "claims": claims,
            "citations": [{"doc_id": "d1", "section": "identitas", "quote": "Bobot Mata Kuliah (SKS) : 3"}],
            "valid_time": "",
            "verdict": "supported",
            "abstain_reason": "",
        }
        return {
            "parsed": parsed,
            "valid": True,
            "raw_output": json.dumps(parsed),
            "n_citations_accepted": 1,
            "n_citations_verified": 1,
            "prompt_tokens": 10,
            "completion_tokens": 5,
            "total_s": 1.0,
            "eval_s": 1.0,
        }

    def apply(self, outcome: dict, client: MockOllamaClient, scorer=None):
        return _apply_verifier(
            outcome,
            passages=self.passages,
            messages=[{"role": "user", "content": "tanya"}],
            run_cfg=self.cfg,
            client=client,
            allow_citations=True,
            nli_scorer=scorer or ContainmentScorer(),
        )

    def test_missing_scorer_is_an_explicit_error(self) -> None:
        from siram.generation.client import GenerationError

        with self.assertRaises(GenerationError):
            _apply_verifier(
                self.outcome("Bobot SKS 3.", ["Bobot SKS 3"]),
                passages=self.passages,
                messages=[],
                run_cfg=self.cfg,
                client=MockOllamaClient([]),
                allow_citations=True,
            )

    def test_passing_output_is_pruned_without_extra_calls(self) -> None:
        client = MockOllamaClient([])
        res = self.apply(self.outcome("Bobot SKS 3. Dosen adalah Budi.", ["Bobot SKS 3", "Dosen adalah Budi"]), client)
        self.assertTrue(res["verifier_passed"])
        self.assertEqual(res["parsed"]["claims"], ["Bobot SKS 3"])
        self.assertEqual(res["parsed"]["answer"], "Bobot SKS 3.")
        self.assertEqual(res["unsupported_claims"], ["Dosen adalah Budi"])
        self.assertEqual(res["verifier"]["kind"], "nli")
        self.assertEqual(client.calls, [])
        self.assertEqual(res["adaptive_repairs"], 0)

    def test_abstained_output_is_skipped_and_never_repaired(self) -> None:
        client = MockOllamaClient([])
        outcome = self.outcome("", [])
        outcome["parsed"]["abstain_reason"] = "tidak ada bukti"
        res = self.apply(outcome, client)
        self.assertEqual(res["verifier_skipped"], "already_abstained")
        self.assertTrue(res["verifier_passed"])
        self.assertEqual(client.calls, [])

    def test_failure_triggers_one_repair_with_parsed_output_then_succeeds(self) -> None:
        repaired = {
            "answer": "Bobot SKS 3.",
            "claims": ["Bobot SKS 3"],
            "citations": [{"doc_id": "d1", "section": "identitas", "quote": "Bobot Mata Kuliah (SKS) : 3"}],
            "valid_time": "",
            "verdict": "supported",
            "abstain_reason": "",
        }
        client = MockOllamaClient([json.dumps(repaired)])
        res = self.apply(self.outcome("Dosen adalah Budi.", ["Dosen adalah Budi"]), client)
        self.assertEqual(len(client.calls), 1)
        history = client.calls[0]["messages"]
        self.assertEqual(history[-2]["role"], "assistant")
        self.assertIn("Dosen adalah Budi", history[-2]["content"])  # parsed terbaru, bukan raw lama
        self.assertEqual(res["adaptive_repairs"], 1)
        self.assertTrue(res["verifier_passed"])
        self.assertEqual(res["parsed"]["answer"], "Bobot SKS 3.")
        self.assertNotIn("verifier_abstained", res)

    def test_failure_after_repair_forces_abstain(self) -> None:
        bad = {
            "answer": "Dosen adalah Budi.",
            "claims": ["Dosen adalah Budi"],
            "citations": [],
            "valid_time": "",
            "verdict": "unknown",
            "abstain_reason": "",
        }
        client = MockOllamaClient([json.dumps(bad)])
        res = self.apply(self.outcome("Dosen adalah Budi.", ["Dosen adalah Budi"]), client)
        self.assertTrue(res["verifier_abstained"])
        self.assertEqual(res["parsed"]["answer"], "")
        self.assertEqual(res["parsed"]["claims"], [])
        self.assertEqual(res["parsed"]["citations"], [])
        self.assertEqual(res["parsed"]["verdict"], "unknown")
        self.assertEqual(res["n_citations_accepted"], 0)

    def test_no_force_abstain_keeps_answer(self) -> None:
        cfg = GenerationConfig(adaptive=AdaptiveConfig(max_verify_repairs=0, force_abstain_on_fail=False))
        res = _apply_verifier(
            self.outcome("Dosen adalah Budi.", ["Dosen adalah Budi"]),
            passages=self.passages,
            messages=[],
            run_cfg=cfg,
            client=MockOllamaClient([]),
            allow_citations=True,
            nli_scorer=ContainmentScorer(),
        )
        self.assertFalse(res["verifier_passed"])
        self.assertEqual(res["parsed"]["answer"], "Dosen adalah Budi.")
        self.assertNotIn("verifier_abstained", res)


class TruncationRepairTest(unittest.TestCase):
    def test_instruction_adds_shortening_note_only_when_truncated(self) -> None:
        plain = repair_instruction(["output bukan JSON objek yang valid"])
        marked = repair_instruction(["output bukan JSON objek yang valid"], truncated=True)
        self.assertNotIn("TERPOTONG", plain)
        self.assertIn(TRUNCATION_REPAIR_NOTE, marked)
        self.assertIn("200 karakter", marked)

    def test_runner_sends_truncation_note_and_marks_trigger(self) -> None:
        from siram.generation.runner import _call_with_repair

        good = {
            "answer": "Bobot SKS 3.",
            "claims": ["Bobot SKS 3"],
            "citations": [],
            "valid_time": "",
            "verdict": "unknown",
            "abstain_reason": "",
        }
        first = ChatResult(content='{"answer": "terpotong di tengah', model="m", finish_reason="length")
        client = MockOllamaClient([first, json.dumps(good)])
        outcome = _call_with_repair(
            client, [{"role": "user", "content": "q"}], GenerationConfig(), True, allow_citations=False
        )
        self.assertEqual(outcome["repair_trigger"], "truncated")
        self.assertTrue(outcome["output_truncated"])
        self.assertTrue(outcome["valid"])
        self.assertTrue(outcome["repaired"])
        self.assertIn("TERPOTONG", client.calls[1]["messages"][-1]["content"])

    def test_untruncated_invalid_output_keeps_plain_trigger(self) -> None:
        from siram.generation.runner import _call_with_repair

        good = {"answer": "x", "claims": [], "citations": [], "valid_time": "", "verdict": "unknown", "abstain_reason": ""}
        client = MockOllamaClient(["bukan json", json.dumps(good)])
        outcome = _call_with_repair(
            client, [{"role": "user", "content": "q"}], GenerationConfig(), True, allow_citations=False
        )
        self.assertEqual(outcome["repair_trigger"], "errors")
        self.assertNotIn("TERPOTONG", client.calls[1]["messages"][-1]["content"])


class ClaimJudgeTest(unittest.TestCase):
    def item(self, answer: str, claims: List[str], with_text: bool = True) -> dict:
        retrieved = [{"marker": "S1", "doc_id": "d1", "section": "identitas"}]
        if with_text:
            retrieved[0]["text"] = PASSAGE_TEXT
        return {
            "query_id": "Q1",
            "parsed": {"answer": answer, "claims": claims, "citations": [], "verdict": "unknown", "abstain_reason": ""},
            "retrieved": retrieved,
        }

    def test_counts_claims_and_sentences(self) -> None:
        judged = judge_item(
            self.item("Bobot SKS 3. Dosen adalah Budi.", ["Bobot SKS 3", "Dosen adalah Budi", "Semester 5"]),
            ContainmentScorer(),
        )
        self.assertEqual(judged["faithfulness"], {"n_claims": 3, "n_supported": 2})
        self.assertEqual(judged["faithfulness_sentences"], {"n_claims": 2, "n_supported": 1})

    def test_abstained_item_is_not_judged(self) -> None:
        item = self.item("", [])
        item["parsed"]["abstain_reason"] = "tidak ada bukti"
        self.assertIsNone(judge_item(item, ContainmentScorer()))

    def test_run_without_passage_text_is_rejected(self) -> None:
        with self.assertRaises(JudgementError):
            judge_item(self.item("Bobot SKS 3.", ["Bobot SKS 3"], with_text=False), ContainmentScorer())

    def test_judgements_flow_into_headline_without_touching_items(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp) / "run_1"
            run_dir.mkdir()
            items = [self.item("Bobot SKS 3. Dosen adalah Budi.", ["Bobot SKS 3", "Dosen adalah Budi"])]
            items[0].update({"valid": True, "slice": "easy", "answerability": "answerable"})
            write_jsonl(items, run_dir / "items.jsonl")
            summary = judge_run_dir(run_dir, ContainmentScorer(), judge_meta={"model": "tiruan"})
            self.assertEqual(summary["n_claims"], 2)
            self.assertEqual(summary["unsupported_claim_rate"], 0.5)
            self.assertEqual(read_jsonl(run_dir / "items.jsonl")[0].get("faithfulness"), None)
            merged = apply_judgements(read_jsonl(run_dir / "items.jsonl"), run_dir / "judgements.jsonl")
            gold = {"Q1": {"query_id": "Q1", "slice": "easy", "answerability": "answerable", "gold_answer": "Bobot SKS 3"}}
            headline = evaluate_items(merged, gold)["aggregate"]["headline"]
            self.assertEqual(headline["Unsupported_Claim_Rate"], 0.5)
            self.assertEqual(headline["Unsupported_Answer_Sentence_Rate"], 0.5)

    def test_headline_stays_none_without_judgements(self) -> None:
        items = [self.item("Bobot SKS 3.", ["Bobot SKS 3"])]
        items[0].update({"valid": True})
        gold = {"Q1": {"query_id": "Q1", "slice": "easy", "answerability": "answerable", "gold_answer": "x"}}
        headline = evaluate_items(items, gold)["aggregate"]["headline"]
        self.assertIsNone(headline["Unsupported_Claim_Rate"])
        self.assertIsNone(headline["Unsupported_Answer_Sentence_Rate"])


class HFScorerSmokeTest(unittest.TestCase):
    """Penilai HF dengan model BERT mini lokal (tanpa jaringan)."""

    def test_scores_sum_to_one_and_respect_label_order(self) -> None:
        try:
            import torch  # noqa: F401
            from transformers import BertConfig, BertForSequenceClassification, BertTokenizerFast
        except Exception:  # pragma: no cover - lingkungan tanpa transformers
            self.skipTest("transformers/torch tidak tersedia")
        from siram.generation.nli import HFNLIScorer

        with tempfile.TemporaryDirectory() as tmp:
            vocab = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", "bobot", "sks", "tiga", "dosen", "budi", "mata", "kuliah"]
            Path(tmp, "vocab.txt").write_text("\n".join(vocab), encoding="utf-8")
            tokenizer = BertTokenizerFast(vocab_file=str(Path(tmp, "vocab.txt")))
            config = BertConfig(
                vocab_size=len(vocab), hidden_size=16, num_hidden_layers=1, num_attention_heads=2,
                intermediate_size=32, max_position_embeddings=64, num_labels=3,
                id2label={0: "contradiction", 1: "neutral", 2: "entailment"},
                label2id={"contradiction": 0, "neutral": 1, "entailment": 2},
            )
            model = BertForSequenceClassification(config)
            tokenizer.save_pretrained(tmp)
            model.save_pretrained(tmp)
            scorer = HFNLIScorer(tmp, revision=None, max_length=32, batch_size=2, device="cpu", local_files_only=True)
            long_premise = " ".join(["bobot sks tiga"] * 40)  # lebih panjang dari max_length -> harus terpotong, bukan error
            scores = scorer.score_pairs([(long_premise, "dosen budi"), ("mata kuliah", "bobot sks"), ("sks", "tiga")])
            self.assertEqual(len(scores), 3)
            for score in scores:
                self.assertAlmostEqual(score.entailment + score.neutral + score.contradiction, 1.0, places=4)
            self.assertEqual(scorer.describe()["labels"], {"contradiction": 0, "neutral": 1, "entailment": 2})
            self.assertEqual(scorer.score_pairs([]), [])


if __name__ == "__main__":
    unittest.main()


BENCHMARK_DIR = Path(__file__).resolve().parents[1] / "data" / "benchmark_v1_1"


class _StubRetriever:
    collection_name = "stub"

    def __init__(self, *args, **kwargs) -> None:
        pass

    def retrieve(self, query, filters=None, top_k=None):
        return [passage("S1", "d1", PASSAGE_TEXT)]

    def close(self) -> None:
        pass


@unittest.skipUnless((BENCHMARK_DIR / "qrels.jsonl").exists(), "benchmark v1.1 tidak ada")
class B4EndToEndTest(unittest.TestCase):
    def test_b4_run_prunes_records_verifier_and_stores_passage_text(self) -> None:
        from unittest import mock

        from siram.generation.runner import run_generation

        answer = json.dumps(
            {
                "answer": "Bobot SKS 3. Dosen pengampu adalah Budi.",
                "claims": ["Bobot SKS 3", "Dosen pengampu adalah Budi"],
                "citations": [{"doc_id": "S1", "section": "", "quote": "Bobot Mata Kuliah (SKS) : 3"}],
                "valid_time": "",
                "verdict": "supported",
                "abstain_reason": "",
            }
        )
        client = MockOllamaClient([answer, answer])
        with tempfile.TemporaryDirectory() as tmp:
            cfg = GenerationConfig(benchmark_dir=BENCHMARK_DIR, results_dir=Path(tmp), max_repair_attempts=0)
            with mock.patch("siram.generation.runner.RagRetriever", _StubRetriever):
                summaries = run_generation(
                    "b4", split="dev", runs=1, limit=2, generation_config=cfg, client=client,
                    show_progress=False, nli_scorer=ContainmentScorer(),
                    retrieval_preset={"preset": "b4", "overrides": []},
                )
            rows = read_jsonl(summaries[0].items_path)
            self.assertEqual(len(rows), 2)
            for row in rows:
                self.assertEqual(row["parsed"]["claims"], ["Bobot SKS 3"])
                self.assertEqual(row["parsed"]["answer"], "Bobot SKS 3.")
                self.assertEqual(row["verifier"]["kind"], "nli")
                self.assertEqual(row["unsupported_claims"], ["Dosen pengampu adalah Budi"])
                self.assertEqual(row["retrieved"][0]["text"], PASSAGE_TEXT)
            manifest = json.loads(summaries[0].manifest_path.read_text(encoding="utf-8"))
            adaptive = manifest["adaptive"]
            self.assertEqual(adaptive["verifier"], "nli")
            self.assertEqual(adaptive["nli_summary"]["n_claims_judged"], 4)
            self.assertEqual(adaptive["nli_summary"]["n_claims_supported"], 2)
            self.assertEqual(adaptive["nli_summary"]["n_answers_pruned"], 2)
            # penilai independen dapat menilai artefak ini tanpa mengubah items.jsonl
            summary = judge_run_dir(summaries[0].items_path.parent, ContainmentScorer(), judge_meta={"model": "tiruan"})
            self.assertEqual(summary["n_judged_items"], 2)
            self.assertEqual(summary["unsupported_claim_rate"], 0.0)  # klaim yang tersisa sudah bersih
