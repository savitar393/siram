"""Unit test utilitas data B5 tanpa GPU/Qdrant/Ollama."""

from __future__ import annotations

import unittest

from siram.generation.b5.data import (
    attach_oracle_evidence,
    build_target_from_record,
    normalize_ws,
    split_sentences,
    validate_target,
)
from siram.generation.b5.synthetic import generate_synthetic_examples, summarize_synthetic
from siram.generation.config import (
    allows_citations,
    prompt_id_for,
    requires_retrieval,
    resolve_config_name,
    uses_adaptive,
)
from siram.generation.rag import RetrievedPassage


def passage(
    marker: str,
    doc_id: str,
    section: str,
    text: str,
    rank: int = 1,
) -> RetrievedPassage:
    return RetrievedPassage(
        marker=marker,
        chunk_id=f"{doc_id}__{section}",
        doc_id=doc_id,
        section=section,
        kode_mk="MK1",
        nama_mk="MK Satu",
        prodi="Prodi",
        score=0.9,
        rank=rank,
        text=text,
    )


def record(answerability: str = "answerable") -> dict:
    if answerability == "unanswerable":
        return {
            "query_id": "Q1",
            "slice": "unanswerable",
            "answerability": "unanswerable",
            "query": "Apa biaya kuliah?",
            "gold_answer": "Tidak terjawab: korpus RPS tidak memuat biaya kuliah.",
            "relevant_doc_ids": [],
            "evidence_spans": [],
        }
    return {
        "query_id": "Q2",
        "slice": "easy",
        "answerability": "answerable",
        "query": "Berapa SKS mata kuliah MK Satu?",
        "gold_answer": "MK Satu berbobot 3 SKS.",
        "relevant_doc_ids": ["d1"],
        "evidence_spans": ["berbobot 3 SKS"],
    }


class TextHelpersTest(unittest.TestCase):
    def test_normalize_and_split(self) -> None:
        self.assertEqual(normalize_ws("  satu\n dua  "), "satu dua")
        self.assertEqual(split_sentences("Satu. Dua; Tiga!"), ["Satu.", "Dua;", "Tiga!"])
        self.assertEqual(split_sentences("tanpa titik"), ["tanpa titik"])


class TargetTest(unittest.TestCase):
    def test_answerable_target_has_verbatim_marker_citation(self) -> None:
        p = passage("S1", "d1", "identitas", "Mata kuliah MK Satu berbobot 3 SKS.")
        target = build_target_from_record(record(), [p])
        self.assertIsNotNone(target)
        assert target is not None
        self.assertEqual(target["citations"][0]["doc_id"], "S1")
        self.assertEqual(validate_target(target, [p]), [])

    def test_temporal_target_records_valid_time(self) -> None:
        p = passage("S1", "d1", "identitas", "Versi 2024-v2 efektif 2023-02-01.")
        temporal = record()
        temporal["slice"] = "temporal_conflict"
        temporal["gold_answer"] = "Tercatat versi 2024-v2 dengan tanggal efektif 2023-02-01."
        target = build_target_from_record(temporal, [p])
        self.assertIsNotNone(target)
        assert target is not None
        self.assertEqual(target["valid_time"], "2023-02-01")

    def test_unanswerable_target_abstains(self) -> None:
        target = build_target_from_record(record("unanswerable"), [])
        self.assertIsNotNone(target)
        assert target is not None
        self.assertEqual(target["answer"], "")
        self.assertEqual(target["citations"], [])
        self.assertEqual(target["verdict"], "unknown")
        self.assertTrue(target["abstain_reason"])
        self.assertEqual(validate_target(target), [])

    def test_target_without_evidence_returns_none(self) -> None:
        p = passage("S1", "other", "identitas", "Teks yang tidak relevan.")
        target = build_target_from_record(record(), [p])
        self.assertIsNone(target)

    def test_validate_rejects_non_verbatim_quote(self) -> None:
        p = passage("S1", "d1", "identitas", "Mata kuliah MK Satu berbobot 3 SKS.")
        target = {
            "answer": "3 SKS",
            "claims": ["3 SKS"],
            "citations": [{"doc_id": "S1", "section": "", "quote": "kutipan palsu"}],
            "valid_time": "",
            "verdict": "supported",
            "abstain_reason": "",
        }
        self.assertTrue(validate_target(target, [p]))


class OracleEvidenceTest(unittest.TestCase):
    def test_oracle_is_added_and_marker_reset(self) -> None:
        corpus = {
            "d1": {
                "doc_id": "d1",
                "kode_mk": "MK1",
                "nama_mk": "MK Satu",
                "prodi": "Prodi",
                "sections": {"identitas": "Mata kuliah MK Satu berbobot 3 SKS."},
            }
        }
        passages = attach_oracle_evidence([], record(), corpus, max_passages=5)
        self.assertEqual(len(passages), 1)
        self.assertEqual(passages[0].marker, "S1")
        self.assertEqual(passages[0].rank, 1)
        target = build_target_from_record(record(), passages)
        self.assertIsNotNone(target)
        assert target is not None
        self.assertEqual(target["citations"][0]["doc_id"], "S1")


class SyntheticTest(unittest.TestCase):
    def test_synthetic_uses_allowed_doc_and_has_marker(self) -> None:
        corpus = [
            {
                "doc_id": "d1",
                "kode_mk": "MK1",
                "nama_mk": "MK Satu",
                "prodi": "Prodi",
                "kode_fakultas": "F",
                "sks": 3,
                "semester": 1,
                "jenis_mk": "Wajib",
                "version": "2026-v1",
                "effective_date": "2026-08-01",
                "sections": {
                    "identitas": "Mata kuliah MK Satu berbobot 3 SKS.",
                    "deskripsi_bahan_kajian": "MK Satu membahas topik A.",
                },
            },
            {
                "doc_id": "d2",
                "kode_mk": "MK2",
                "nama_mk": "MK Dua",
                "prodi": "Prodi",
                "sections": {"identitas": "Dokumen terlarang."},
            },
        ]
        rows = generate_synthetic_examples(
            corpus,
            excluded_doc_ids={"d2"},
            excluded_kode_mk=set(),
            config={"easy": 2, "multi_hop": 0, "temporal_conflict": 0, "unanswerable": 0, "max_docs": 10},
        )
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["metadata"]["doc_ids"], ["d1"])
        self.assertEqual(rows[0]["target"]["citations"][0]["doc_id"], "S1")
        self.assertEqual(summarize_synthetic(rows)["by_slice"], {"easy": 1})


    def test_synthetic_excludes_kind_and_caps_answer_words(self) -> None:
        corpus = []
        for index in range(4):
            corpus.append(
                {
                    "doc_id": f"d{index}",
                    "kode_mk": f"MK{index}",
                    "nama_mk": f"MK {index}",
                    "prodi": "Prodi",
                    "kode_fakultas": "F",
                    "sks": 2,
                    "semester": 1,
                    "jenis_mk": "Wajib",
                    "version": "2026-v1",
                    "effective_date": "2026-08-01",
                    "sections": {
                        "identitas": "Mata kuliah berbobot 2 SKS.",
                        "deskripsi_bahan_kajian": "Membahas topik singkat.",
                        "cpl_cpmk": "CPL singkat.",
                        "penilaian_referensi": "Penilaian panjang. " * 50,
                    },
                }
            )
        rows = generate_synthetic_examples(
            corpus,
            excluded_doc_ids=set(),
            excluded_kode_mk=set(),
            config={
                "easy": 4,
                "multi_hop": 0,
                "temporal_conflict": 0,
                "unanswerable": 0,
                "max_docs": 10,
                "exclude_kinds": ["penilaian_referensi"],
                "max_answer_words": 20,
            },
        )
        self.assertEqual(len(rows), 3)
        self.assertTrue(all("penilaian" not in row["metadata"]["synthetic_kind"] for row in rows))


class B5RegistryTest(unittest.TestCase):
    def test_b5_registered_with_b4_pipeline(self) -> None:
        self.assertEqual(resolve_config_name("B5"), "b5")
        self.assertEqual(prompt_id_for("b5"), "b2_rag@v3")
        # A4: prompt B5 harus identik dengan B4 (adapter satu-satunya variabel)
        self.assertEqual(prompt_id_for("b5"), prompt_id_for("b4"))
        self.assertTrue(allows_citations("b5"))
        self.assertTrue(requires_retrieval("b5"))
        self.assertTrue(uses_adaptive("b5"))


if __name__ == "__main__":
    unittest.main()
