"""Unit test utilitas data B5 tanpa GPU/Qdrant/Ollama."""

from __future__ import annotations

import json
import unittest
from pathlib import Path

from siram.generation.b5.config import (
    B5TrainConfig,
    load_b5_data_config,
    load_b5_train_config,
)
from siram.generation.b5.data import (
    CONTRACT_KEY_ORDER,
    assert_no_ood_faculties,
    attach_oracle_evidence,
    build_target_from_record,
    build_training_example,
    format_valid_time,
    normalize_ws,
    split_sentences,
    validate_messages,
    validate_target,
)
from siram.generation.b5.synthetic import (
    _UNANSWERABLE_QUERIES,
    generate_synthetic_examples,
    summarize_synthetic,
)
from siram.generation.b5.train import _normalize_target_modules
from siram.generation.config import (
    allows_citations,
    prompt_id_for,
    requires_retrieval,
    resolve_config_name,
    uses_adaptive,
)
from siram.generation.nli import NLIScore
from siram.generation.rag import RetrievedPassage

ROOT = Path(__file__).resolve().parents[1]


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
        self.assertEqual(target["valid_time"], "2024-v2, efektif 2023-02-01")
        self.assertEqual(format_valid_time("2025-v1", "2025-08-01"), "2025-v1, efektif 2025-08-01")
        self.assertEqual(format_valid_time("", "2025-08-01"), "2025-08-01")

    def test_training_example_preserves_contract_key_order_and_fewshot_messages(self) -> None:
        p = passage("S1", "d1", "identitas", "Mata kuliah MK Satu berbobot 3 SKS.")
        target = build_target_from_record(record(), [p])
        assert target is not None
        row = build_training_example(record(), [p], target, source="benchmark_train")
        self.assertEqual(validate_messages(row["messages"], target), [])
        # b2_rag@v3 memuat system + 4x2 fewshot_v1 + user + target assistant = 11 pesan.
        self.assertEqual(len(row["messages"]), 11)
        parsed = json.loads(row["messages"][-1]["content"])
        self.assertEqual(tuple(parsed.keys()), CONTRACT_KEY_ORDER)

        # Pastikan urutan alfabetis (sort_keys=True) ditolak oleh validate_messages.
        bad_messages = list(row["messages"][:-1]) + [
            {"role": "assistant", "content": json.dumps(target, ensure_ascii=False, sort_keys=True)}
        ]
        self.assertTrue(any("urutan kunci" in err for err in validate_messages(bad_messages)))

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

    def test_synthetic_excludes_ood_faculties_by_default(self) -> None:
        corpus = [
            {
                "doc_id": "d_id",
                "kode_mk": "MK1",
                "nama_mk": "Algoritma",
                "prodi": "Informatika",
                "jenjang": "S1",
                "kode_fakultas": "FATISDA",
                "fakultas": "FAKULTAS TEKNOLOGI INFORMASI DAN SAINS DATA",
                "sks": 3,
                "semester": 2,
                "jenis_mk": "Wajib",
                "version": "2025-v1",
                "effective_date": "2024-08-01",
                "sections": {
                    "identitas": "Mata kuliah Algoritma berbobot 3 SKS semester 2.",
                    "deskripsi_bahan_kajian": "Algoritma membahas kompleksitas dan struktur data dasar.",
                },
            },
            {
                "doc_id": "d_feb",
                "kode_mk": "MK2",
                "nama_mk": "Akuntansi",
                "prodi": "Akuntansi",
                "kode_fakultas": "FEB",
                "sks": 3,
                "semester": 1,
                "version": "2025-v1",
                "effective_date": "2025-08-01",
                "sections": {"identitas": "Akuntansi dasar FEB 3 SKS."},
            },
            {
                "doc_id": "d_fh",
                "kode_mk": "MK3",
                "nama_mk": "Hukum Pidana",
                "prodi": "Ilmu Hukum",
                "kode_fakultas": "FH",
                "sks": 3,
                "semester": 3,
                "version": "2025-v1",
                "effective_date": "2025-08-01",
                "sections": {"identitas": "Hukum Pidana FH 3 SKS."},
            },
            {
                "doc_id": "d_fmipa",
                "kode_mk": "MK4",
                "nama_mk": "Kalkulus",
                "prodi": "Matematika",
                "kode_fakultas": "FMIPA",
                "sks": 3,
                "semester": 1,
                "version": "2025-v1",
                "effective_date": "2025-08-01",
                "sections": {"identitas": "Kalkulus FMIPA 3 SKS."},
            },
        ]
        rows = generate_synthetic_examples(
            corpus,
            excluded_doc_ids=set(),
            excluded_kode_mk=set(),
            config={"easy": 4, "multi_hop": 0, "temporal_conflict": 2, "unanswerable": 2, "max_docs": 10},
        )
        self.assertTrue(rows)
        corpus_map = {d["doc_id"]: d for d in corpus}
        assert_no_ood_faculties(rows, corpus_map)
        for row in rows:
            self.assertEqual(set(row["metadata"]["doc_ids"]), {"d_id"})

        # Uji assert_no_ood_faculties menolak bila ada passage OOD.
        bad_row = {"id": "bad", "metadata": {"doc_ids": ["d_feb"], "passages": [{"doc_id": "d_feb"}]}}
        with self.assertRaises(ValueError):
            assert_no_ood_faculties([bad_row], corpus_map)

    def test_unanswerable_pool_and_temporal_format_v4(self) -> None:
        self.assertGreaterEqual(len(set(_UNANSWERABLE_QUERIES)), 30)
        corpus = [
            {
                "doc_id": f"d{i}",
                "kode_mk": f"MK{i}",
                "nama_mk": f"Mata Kuliah {i}",
                "prodi": "Informatika",
                "jenjang": "S1",
                "kode_fakultas": "FATISDA",
                "fakultas": "FATISDA",
                "sks": 3,
                "semester": 3,
                "jenis_mk": "Wajib",
                "version": "2024-v2",
                "effective_date": "2023-08-01",
                "sections": {
                    "identitas": f"Mata Kuliah {i} versi 2024-v2 efektif 2023-08-01.",
                    "deskripsi_bahan_kajian": f"Mata Kuliah {i} membahas perancangan sistem perangkat lunak modern.",
                },
            }
            for i in range(6)
        ]
        rows = generate_synthetic_examples(
            corpus,
            excluded_doc_ids=set(),
            excluded_kode_mk=set(),
            config={"easy": 0, "multi_hop": 0, "temporal_conflict": 4, "unanswerable": 0, "max_docs": 10},
        )
        self.assertEqual(len(rows), 4)
        kinds = {r["metadata"]["synthetic_kind"] for r in rows}
        self.assertIn("temporal_not_yet_available", kinds)
        self.assertIn("temporal_single_version", kinds)
        for row in rows:
            self.assertEqual(row["target"]["valid_time"], "2024-v2, efektif 2023-08-01")
            self.assertEqual(validate_messages(row["messages"], row["target"]), [])

    def test_synthetic_retrieval_matched_and_nli_gate(self) -> None:
        corpus = [
            {
                "doc_id": f"d{i}",
                "kode_mk": f"MK{i}",
                "nama_mk": f"Jaringan {i}",
                "prodi": "Informatika",
                "jenjang": "S1",
                "kode_fakultas": "FATISDA",
                "fakultas": "FATISDA",
                "sks": 3,
                "semester": 4,
                "jenis_mk": "Wajib",
                "version": "2025-v1",
                "effective_date": "2025-02-01",
                "sections": {
                    "identitas": f"Jaringan {i} berbobot 3 SKS semester 4.",
                    "deskripsi_bahan_kajian": f"Jaringan {i} mengkaji protokol TCP/IP dan routing jaringan komputer.",
                },
            }
            for i in range(6)
        ]
        corpus.append(
            {
                "doc_id": "d_ood_leak",
                "kode_mk": "OOD1",
                "nama_mk": "Ekonomi",
                "prodi": "Ekonomi",
                "kode_fakultas": "FEB",
                "sections": {"identitas": "Dokumen OOD FEB."},
            }
        )

        class FakeRetriever:
            def retrieve(self, _query: str, top_k: int = 5):
                # Kembalikan 1 distraktor OOD (harus disaring) + 4 distraktor ID sah.
                out = [
                    passage("S1", "d_ood_leak", "identitas", "[Fakultas: FEB | Seksi: identitas] Dokumen OOD FEB.", 1),
                ]
                for rank, idx in enumerate((1, 2, 3, 4), start=2):
                    out.append(
                        passage(
                            f"S{rank}",
                            f"d{idx}",
                            "deskripsi_bahan_kajian",
                            f"[Fakultas: FATISDA - FATISDA | Prodi: S1 Informatika | Kode MK: MK{idx} | Mata Kuliah: Jaringan {idx} | Semester: 4 | SKS: 3 | Versi: 2025-v1 | Efektif: 2025-02-01 | Seksi: deskripsi_bahan_kajian] Jaringan {idx} mengkaji protokol TCP/IP dan routing jaringan komputer.",
                            rank,
                        )
                    )
                return out[:top_k]

        class PassingNLI:
            def score_pairs(self, pairs):
                return [NLIScore(entailment=0.88, neutral=0.10, contradiction=0.02) for _ in pairs]

        class RejectingNLI:
            def score_pairs(self, pairs):
                return [NLIScore(entailment=0.40, neutral=0.50, contradiction=0.10) for _ in pairs]

        rows_ok = generate_synthetic_examples(
            corpus,
            excluded_doc_ids=set(),
            excluded_kode_mk=set(),
            config={
                "easy": 2,
                "multi_hop": 0,
                "temporal_conflict": 0,
                "unanswerable": 1,
                "top_k": 5,
                "nli_threshold": 0.7,
                "max_docs": 10,
            },
            retriever=FakeRetriever(),
            nli_scorer=PassingNLI(),
        )
        self.assertEqual(len(rows_ok), 3)
        corpus_map = {d["doc_id"]: d for d in corpus}
        assert_no_ood_faculties(rows_ok, corpus_map)
        for row in rows_ok:
            self.assertTrue(row["metadata"]["retrieval_matched"])
            self.assertEqual(validate_messages(row["messages"], row["target"]), [])
            self.assertNotIn("d_ood_leak", row["metadata"]["doc_ids"])

        # NLI scorer dengan entailment 0.40 harus menolak semua contoh answerable, tetapi meloloskan unanswerable.
        rows_rej = generate_synthetic_examples(
            corpus,
            excluded_doc_ids=set(),
            excluded_kode_mk=set(),
            config={"easy": 2, "multi_hop": 0, "temporal_conflict": 0, "unanswerable": 1, "top_k": 5, "nli_threshold": 0.7},
            retriever=FakeRetriever(),
            nli_scorer=RejectingNLI(),
        )
        self.assertEqual(len(rows_rej), 1)
        self.assertEqual(rows_rej[0]["metadata"]["slice"], "unanswerable")


class B5V4ConfigAndTrainerHelpersTest(unittest.TestCase):
    def test_seri_c_configs_load_with_distinct_hashes_and_bf16_adr07(self) -> None:
        data_cfg = load_b5_data_config(ROOT / "configs" / "b5" / "data_v4.yaml")
        self.assertEqual(data_cfg.retrieval["strategy"], "section_aware")
        self.assertEqual(data_cfg.retrieval["planner"], "none")
        self.assertEqual(data_cfg.retrieval["sufficiency_threshold"], 0.95)
        self.assertFalse(data_cfg.retrieval["check_attribution"])
        self.assertEqual(set(data_cfg.synthetic["excluded_faculties"]), {"FEB", "FH", "FMIPA"})
        self.assertEqual(data_cfg.synthetic["nli_threshold"], 0.7)

        hashes = set()
        for code in ("c0", "c1", "c2", "c3", "c4", "c5", "c6", "c7"):
            cfg = load_b5_train_config(ROOT / "configs" / "b5" / f"train_v4_{code}.yaml")
            self.assertFalse(cfg.quantization["load_in_4bit"])
            self.assertEqual(cfg.max_seq_length, 9216)
            self.assertEqual(cfg.weight_decay, 0.01)
            self.assertEqual(cfg.optimizer, "adamw_torch_fused")
            self.assertEqual(cfg.seeds, [42, 43, 44])
            if code == "c7":
                self.assertEqual(cfg.train_files, ["train_core_strict.jsonl"])
            else:
                self.assertEqual(cfg.train_files, ["train_core_strict.jsonl", "train_synthetic.jsonl"])
            hashes.add(cfg.config_hash())
        self.assertEqual(len(hashes), 8)

    def test_normalize_target_modules_preserves_all_linear_string(self) -> None:
        self.assertEqual(_normalize_target_modules("all-linear"), "all-linear")
        self.assertEqual(_normalize_target_modules(["q_proj", "v_proj"]), ["q_proj", "v_proj"])
        self.assertEqual(len(B5TrainConfig().config_hash()), 64)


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
