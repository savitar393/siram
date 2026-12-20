"""Tes P3: normalisasi RRF ke [0, 1] dan reranker BGE multibahasa (tanpa mengunduh model)."""

from __future__ import annotations

import math
import tempfile
import unittest
from pathlib import Path
from typing import Any, Dict, List
from unittest import mock

import numpy as np

from siram.cli import build_parser
from siram.config import DEFAULT_RERANKER_MODEL, RERANKER_MODEL_PROFILES
from siram.generation.config import GenerationConfig
from siram.retrieval.reranker import (
    CrossEncoderReranker,
    RRF_DEFAULT_MAX,
    _stable_sigmoid,
    normalized_rrf,
)
from siram.retrieval.sparse import reciprocal_rank_fusion


def hit(chunk_id: str, text: str = "teks") -> Dict[str, Any]:
    return {"chunk_id": chunk_id, "doc_id": chunk_id.split("__")[0], "text": text, "metadata": {}, "score": 0.0}


def make_fake(logits: List[float], param: str = "activation_fn"):
    state = {"calls": []}

    def body(self, inputs, activation, batch_size, show_progress_bar):
        state["calls"].append({"n": len(inputs), "activation": activation, "batch_size": batch_size})
        raw = np.asarray(logits[: len(inputs)], dtype=float)
        if activation is None:  # default model satu-label = sigmoid
            return 1.0 / (1.0 + np.exp(-raw))
        return raw

    if param == "activation_fn":
        class Fake:
            def predict(self, inputs, batch_size=32, show_progress_bar=None, activation_fn=None, **kw):
                return body(self, inputs, activation_fn, batch_size, show_progress_bar)
    elif param == "activation_fct":
        class Fake:  # type: ignore[no-redef]
            def predict(self, sentences, batch_size=32, show_progress_bar=None, activation_fct=None):
                return body(self, sentences, activation_fct, batch_size, show_progress_bar)
    else:
        class Fake:  # type: ignore[no-redef]
            def predict(self, sentences, batch_size=32, show_progress_bar=None):
                return body(self, sentences, None, batch_size, show_progress_bar)
    fake = Fake()
    fake.state = state  # type: ignore[attr-defined]
    return fake


class RrfNormalisationTest(unittest.TestCase):
    def test_old_formula_exceeded_one_and_new_norm_never_does(self) -> None:
        dense = [hit("a__0"), hit("b__0")]
        bm25 = [hit("a__0"), hit("c__0")]
        fused = reciprocal_rank_fusion(dense, bm25, rrf_k=60, top_k=10)
        top = fused[0]
        self.assertEqual(top["chunk_id"], "a__0")
        self.assertAlmostEqual(top["rrf_score"] * 60.0, 1.967, places=3)  # bug lama
        self.assertAlmostEqual(top["rrf_norm"], 1.0)
        for item in fused:
            self.assertGreater(item["rrf_norm"], 0.0)
            self.assertLessEqual(item["rrf_norm"], 1.0)

    def test_single_list_rank_one_is_one_half(self) -> None:
        fused = reciprocal_rank_fusion([hit("a__0")], [hit("b__0")], rrf_k=60, top_k=5)
        self.assertTrue(all(abs(item["rrf_norm"] - 0.5) < 1e-12 for item in fused))

    def test_norm_follows_custom_k_and_weights(self) -> None:
        fused = reciprocal_rank_fusion(
            [hit("a__0")], [hit("a__0")], rrf_k=10, w_dense=2.0, w_bm25=0.5, top_k=5
        )
        self.assertAlmostEqual(fused[0]["rrf_score"], (2.0 + 0.5) / 11)
        self.assertAlmostEqual(fused[0]["rrf_norm"], 1.0)

    def test_fallback_for_candidates_without_rrf_norm(self) -> None:
        self.assertAlmostEqual(normalized_rrf({"rrf_score": RRF_DEFAULT_MAX}), 1.0)
        self.assertAlmostEqual(normalized_rrf({"rrf_score": RRF_DEFAULT_MAX / 2}), 0.5)
        self.assertEqual(normalized_rrf({"rrf_score": 10.0}), 1.0)  # dijepit
        self.assertEqual(normalized_rrf({}), 0.0)


class RerankerScoringTest(unittest.TestCase):
    def rerank(self, logits, rrf_norms, top_k=10, **kwargs):
        cands = [
            {**hit(f"d{i}__0", f"teks {i}"), "rrf_norm": r, "rrf_score": r * RRF_DEFAULT_MAX}
            for i, r in enumerate(rrf_norms)
        ]
        reranker = CrossEncoderReranker(cross_encoder=make_fake(logits), **kwargs)
        return reranker.rerank("q", cands, top_k=top_k)

    def test_final_score_stays_within_unit_interval_even_for_extreme_logits(self) -> None:
        out = self.rerank([60.0, -60.0, 0.0], [1.0, 1.0, 1.0])
        for item in out:
            self.assertGreaterEqual(item["final_score"], 0.0)
            self.assertLessEqual(item["final_score"], 1.0)
        self.assertAlmostEqual(out[0]["final_score"], 1.0, places=6)

    def test_cross_encoder_outranks_a_strong_rrf_prior_but_old_formula_did_not(self) -> None:
        logit_a, logit_b = 2.9444, -1.3863  # prob ~0,95 dan ~0,20
        out = self.rerank([logit_a, logit_b], [0.1, 1.0])
        self.assertEqual(out[0]["chunk_id"], "d0__0")
        # rumus lama: 0,7*prob + 0,3*(rrf_score*60) dengan rrf_score = rrf_norm * (2/61)
        def old(logit, rrf_norm):
            return 0.7 * _stable_sigmoid(logit) + 0.3 * (rrf_norm * (2.0 / 61.0) * 60.0)

        self.assertGreater(old(logit_b, 1.0), old(logit_a, 0.1))  # lama: kandidat lemah menang

    def test_raw_logits_are_requested_so_probabilities_are_not_squashed(self) -> None:
        """BGE menyigmoid di predict; menyigmoid lagi memampatkan ke (0,5; 0,73)."""
        fake = make_fake([4.0, -4.0])
        reranker = CrossEncoderReranker(cross_encoder=fake)
        out = reranker.rerank("q", [{**hit("a__0"), "rrf_norm": 0.5}, {**hit("b__0"), "rrf_norm": 0.5}])
        by_id = {x["chunk_id"]: x for x in out}
        self.assertAlmostEqual(by_id["a__0"]["rerank_score"], 4.0)
        self.assertAlmostEqual(by_id["a__0"]["rerank_prob"], _stable_sigmoid(4.0))
        self.assertGreater(by_id["a__0"]["rerank_prob"], 0.98)
        self.assertLess(by_id["b__0"]["rerank_prob"], 0.02)
        self.assertEqual(fake.state["calls"][0]["activation"].__class__.__name__, "Identity")

    def test_old_double_sigmoid_range_is_what_we_avoid(self) -> None:
        # contoh: probabilitas 0,98 yang disigmoid lagi hanya ~0,727
        self.assertAlmostEqual(_stable_sigmoid(0.98), 0.727, places=2)
        self.assertLess(_stable_sigmoid(1.0), 0.74)

    def test_both_activation_argument_names_are_supported(self) -> None:
        for param in ("activation_fn", "activation_fct"):
            fake = make_fake([1.5], param=param)
            out = CrossEncoderReranker(cross_encoder=fake).rerank("q", [{**hit("a__0"), "rrf_norm": 0.2}])
            self.assertAlmostEqual(out[0]["rerank_score"], 1.5, msg=param)

    def test_fails_loudly_when_raw_logits_cannot_be_guaranteed(self) -> None:
        fake = make_fake([1.0], param="none")
        with self.assertRaises(RuntimeError):
            CrossEncoderReranker(cross_encoder=fake).rerank("q", [hit("a__0")])

    def test_ordering_metadata_and_top_k(self) -> None:
        out = self.rerank([0.0, 3.0, -2.0, 1.0], [0.5, 0.5, 0.5, 0.5], top_k=3)
        self.assertEqual([x["chunk_id"] for x in out], ["d1__0", "d3__0", "d0__0"])
        self.assertEqual([x["rerank_rank"] for x in out], [1, 2, 3])
        self.assertTrue(all(x["score"] == x["final_score"] for x in out))

    def test_empty_candidates_and_weight_validation(self) -> None:
        self.assertEqual(CrossEncoderReranker(cross_encoder=make_fake([])).rerank("q", []), [])
        with self.assertRaises(ValueError):
            CrossEncoderReranker(cross_encoder=make_fake([]), ce_weight=0.9, rrf_weight=0.3)
        with self.assertRaises(ValueError):
            CrossEncoderReranker(cross_encoder=make_fake([]), ce_weight=1.2, rrf_weight=-0.2)

    def test_scores_flow_from_rrf_through_rerank_without_exceeding_one(self) -> None:
        dense = [hit(f"d{i}__0", f"teks {i}") for i in range(5)]
        bm25 = [hit(f"d{i}__0", f"teks {i}") for i in (3, 1, 0, 4, 2)]
        fused = reciprocal_rank_fusion(dense, bm25, top_k=10)
        out = CrossEncoderReranker(cross_encoder=make_fake([0.5, 1.0, -1.0, 2.0, 0.0])).rerank("q", fused, top_k=5)
        self.assertTrue(all(0.0 <= x["final_score"] <= 1.0 for x in out))
        self.assertTrue(all("rrf_norm" in x and "rerank_prob" in x for x in out))


class RerankerModelProfileTest(unittest.TestCase):
    class DummyCE:
        calls: List[Dict[str, Any]] = []

        def __init__(self, model_name, **kwargs):
            type(self).calls.append({"model": model_name, **kwargs})

    def test_default_is_the_multilingual_bge_reranker_with_pinned_revision(self) -> None:
        self.assertEqual(DEFAULT_RERANKER_MODEL, "BAAI/bge-reranker-v2-m3")
        profile = RERANKER_MODEL_PROFILES[DEFAULT_RERANKER_MODEL]
        self.assertEqual(profile["max_length"], 1024)
        self.assertRegex(profile["revision"], r"^[0-9a-f]{40}$")
        self.assertEqual(GenerationConfig().reranker_model_name, DEFAULT_RERANKER_MODEL)
        args = build_parser().parse_args(["generate", "--config", "b0"])
        self.assertEqual(args.reranker_model, DEFAULT_RERANKER_MODEL)

    def test_loader_passes_max_length_and_revision_for_bge(self) -> None:
        self.DummyCE.calls = []
        with mock.patch("sentence_transformers.CrossEncoder", self.DummyCE):
            reranker = CrossEncoderReranker()
        call = self.DummyCE.calls[0]
        self.assertEqual(call["model"], "BAAI/bge-reranker-v2-m3")
        self.assertEqual(call["max_length"], 1024)
        self.assertEqual(call["revision"], RERANKER_MODEL_PROFILES[DEFAULT_RERANKER_MODEL]["revision"])
        info = reranker.describe()
        self.assertEqual((info["model"], info["max_length"], info["ce_weight"], info["rrf_weight"]), (DEFAULT_RERANKER_MODEL, 1024, 0.7, 0.3))

    def test_legacy_english_model_stays_loadable_without_a_pinned_revision(self) -> None:
        self.DummyCE.calls = []
        with mock.patch("sentence_transformers.CrossEncoder", self.DummyCE):
            CrossEncoderReranker("cross-encoder/ms-marco-MiniLM-L-6-v2")
        call = self.DummyCE.calls[0]
        self.assertEqual(call["max_length"], 512)
        self.assertNotIn("revision", call)

    def test_unknown_model_gets_no_forced_max_length(self) -> None:
        self.DummyCE.calls = []
        with mock.patch("sentence_transformers.CrossEncoder", self.DummyCE):
            CrossEncoderReranker("some/other-reranker")
        self.assertEqual(self.DummyCE.calls[0], {"model": "some/other-reranker"})

    def test_explicit_overrides_win_over_profile(self) -> None:
        self.DummyCE.calls = []
        with mock.patch("sentence_transformers.CrossEncoder", self.DummyCE):
            CrossEncoderReranker(max_length=256, revision="abc", device="cpu")
        call = self.DummyCE.calls[0]
        self.assertEqual((call["max_length"], call["revision"], call["device"]), (256, "abc", "cpu"))


class RealLibraryActivationTest(unittest.TestCase):
    """Bukti pada sentence-transformers asli (model BERT mini acak, dibuat lokal, tanpa unduhan)."""

    def test_default_predict_already_applies_sigmoid_and_our_loader_returns_the_raw_logit(self) -> None:
        try:
            import torch
            from transformers import BertConfig, BertForSequenceClassification, BertTokenizerFast
        except ImportError:  # pragma: no cover
            self.skipTest("transformers/torch tidak terpasang")
        with tempfile.TemporaryDirectory() as tmp:
            vocab = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", "hello", "world", "query", "text", "a", "b", "c"]
            (Path(tmp) / "vocab.txt").write_text("\n".join(vocab), encoding="utf-8")
            BertTokenizerFast(str(Path(tmp) / "vocab.txt")).save_pretrained(tmp)
            config = BertConfig(
                vocab_size=len(vocab), hidden_size=16, num_hidden_layers=1, num_attention_heads=2,
                intermediate_size=32, num_labels=1, max_position_embeddings=64,
            )
            torch.manual_seed(0)
            BertForSequenceClassification(config).save_pretrained(tmp)
            reranker = CrossEncoderReranker(tmp, max_length=32)
            pairs = [("hello world", "query text"), ("a b c", "hello hello")]
            default = np.asarray(reranker.cross_encoder.predict(pairs, show_progress_bar=False)).reshape(-1)
            raw = np.asarray(reranker._predict_logits(pairs))
        np.testing.assert_allclose(default, 1.0 / (1.0 + np.exp(-raw)), atol=1e-5)
        self.assertFalse(np.allclose(default, raw))  # predict bawaan BUKAN logit mentah


class SigmoidTest(unittest.TestCase):
    def test_stable_for_large_magnitudes(self) -> None:
        self.assertEqual(_stable_sigmoid(1000.0), 1.0)
        self.assertEqual(_stable_sigmoid(-1000.0), 0.0)
        self.assertTrue(math.isclose(_stable_sigmoid(0.0), 0.5))


if __name__ == "__main__":
    unittest.main()
