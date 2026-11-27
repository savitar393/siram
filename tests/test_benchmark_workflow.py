"""Unit & integration tests untuk Fase 1 (draft, blind pooling, Cohen's Kappa, adjudication, & split locking)."""

from __future__ import annotations

import csv
import tempfile
import unittest
from pathlib import Path

from siram.cli import main as cli_main
from siram.eval.annotation import (
    adjudicate_annotations,
    build_blind_annotation_worksheets,
    check_query_duplicates,
    compute_cohens_kappa,
    compute_weighted_kappa,
    generate_query_draft,
    lock_benchmark_splits,
)
from siram.ingestion.corpus import build_source_register, save_corpus, save_source_register
from siram.io_utils import compute_file_sha256, read_json, read_jsonl


def _make_synthetic_corpus(n_docs: int = 8):
    faks = [("FATISDA", "Informatika"), ("FMIPA", "Matematika"), ("FT", "Teknik Elektro"), ("FEB", "Akuntansi")]
    docs = []
    for i in range(n_docs):
        fak, prodi = faks[i % len(faks)]
        year = "2023" if i % 3 == 0 else "2026"
        rev = 3 if i % 2 == 0 else 0
        doc_id = f"{fak.lower()}_s1_{prodi.lower().replace(' ', '_')}_mk{i:03d}"
        nama_mk = f"Topik Khusus {prodi} {i + 1}" if i < 6 else "Metodologi Penelitian"
        core_text = (
            f"Kode Mata Kuliah MK{i:03d} Nama Mata Kuliah {nama_mk} pada prodi {prodi}. "
            f"Capaian pembelajaran meliputi analisis sistem kuantitatif nomor {i + 1} dan evaluasi metode riset terapan."
        )
        docs.append(
            {
                "doc_id": doc_id,
                "kode_fakultas": fak,
                "fakultas": f"FAKULTAS {fak}",
                "prodi": prodi,
                "jenjang": "S1",
                "kode_mk": f"MK{i:03d}",
                "nama_mk": nama_mk,
                "sks": 3,
                "semester": (i % 6) + 1,
                "jenis_mk": "Wajib",
                "dosen_pengembang": "Dr. Pengajar",
                "kaprodi": "Dr. Kaprodi",
                "source_local_path": f"dataset/{fak}/{prodi}/MK{i:03d}.pdf",
                "source_url": f"https://ocw.uns.ac.id/mk{i:03d}",
                "source_s3_key": "",
                "tahun_rps": year,
                "version": f"{year}-v{rev}",
                "revision_number": rev,
                "created_date": f"{year}-07-01",
                "published_date": f"{year}-08-01",
                "effective_date": f"{year}-08-01",
                "num_pages": 4,
                "word_count": len(core_text.split()),
                "content_hash": f"hash_{i:03d}",
                "sections": {
                    "identitas": f"Kode Mata Kuliah MK{i:03d} Nama Mata Kuliah {nama_mk}",
                    "deskripsi_bahan_kajian": core_text,
                },
                "core_text": core_text,
                "full_normalized_text": core_text,
            }
        )
    return docs


class TestBenchmarkWorkflow(unittest.TestCase):
    def test_kappa_metrics(self) -> None:
        self.assertEqual(compute_cohens_kappa(["a", "b", "a", "b"], ["a", "b", "a", "b"]), 1.0)
        self.assertEqual(compute_weighted_kappa([0, 1, 2, 2], [0, 1, 2, 2]), 1.0)
        # Disagreement ringan (1 vs 2) harus punya weighted kappa lebih tinggi dibanding disagreement ekstrem (0 vs 2)
        k_mild = compute_weighted_kappa([0, 1, 2, 2], [0, 2, 2, 2])
        k_extreme = compute_weighted_kappa([0, 1, 2, 2], [2, 1, 2, 2])
        self.assertGreater(k_mild, k_extreme)

    def test_query_duplicate_and_leakage_detection(self) -> None:
        queries = [
            {"query_id": "Q001", "split": "train", "query": "Apa capaian pembelajaran mata kuliah Aljabar Linear?"},
            {"query_id": "Q002", "split": "test", "query": "Apa capaian pembelajaran mata kuliah Aljabar Linear?"},
            {"query_id": "Q003", "split": "test", "query": "Berapa tarif UKT golongan lima tahun 2026 di UNS?"},
        ]
        audit = check_query_duplicates(queries, near_dup_threshold=0.80)
        self.assertFalse(audit["passed"])
        self.assertEqual(len(audit["exact_duplicate_pairs"]), 1)
        self.assertEqual(len(audit["cross_split_leakage_pairs"]), 1)

    def test_full_cli_benchmark_workflow(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            proc_dir = root / "processed"
            bench_dir = root / "benchmark"

            corpus = _make_synthetic_corpus(n_docs=8)
            corpus_path = save_corpus(corpus, proc_dir / "corpus_structured.jsonl")
            reg = build_source_register(corpus, corpus_path, root / "dataset", {"final_corpus_count": len(corpus)})
            reg_path = save_source_register(reg, proc_dir / "source_register.json")

            # 1. init-draft via CLI
            draft_csv = bench_dir / "queries_draft.csv"
            rc = cli_main(
                [
                    "benchmark",
                    "init-draft",
                    "--source-register",
                    str(reg_path),
                    "--output-csv",
                    str(draft_csv),
                    "--n-easy",
                    "4",
                    "--n-multi-hop",
                    "2",
                    "--n-temporal",
                    "2",
                    "--n-unanswerable",
                    "2",
                    "--seed",
                    "42",
                ]
            )
            self.assertEqual(rc, 0)
            self.assertTrue(draft_csv.exists())

            # 2. pool via CLI -> menghasilkan annotator_A.csv & annotator_B.csv tanpa bocoran label
            rc = cli_main(
                [
                    "benchmark",
                    "pool",
                    "--draft-csv",
                    str(draft_csv),
                    "--benchmark-dir",
                    str(bench_dir),
                    "--corpus-path",
                    str(corpus_path),
                    "--top-k",
                    "2",
                ]
            )
            self.assertEqual(rc, 0)
            path_a = bench_dir / "annotator_A.csv"
            path_b = bench_dir / "annotator_B.csv"
            self.assertTrue(path_a.exists())
            self.assertTrue(path_b.exists())
            self.assertTrue((bench_dir / "annotation_guideline.json").exists())

            # Simulasi pengisian blind A & B (dengan 1 konflik sengaja di baris pertama)
            with path_a.open("r", encoding="utf-8-sig", newline="") as f:
                rows_a = list(csv.DictReader(f))
                fieldnames = list(rows_a[0].keys())
            self.assertNotIn("seed_doc_ids", fieldnames)

            rows_b = [dict(r) for r in rows_a]
            for idx, (ra, rb) in enumerate(zip(rows_a, rows_b)):
                is_unans = ra["slice"] == "unanswerable"
                if is_unans:
                    ra["answerability"] = "unanswerable"
                    rb["answerability"] = "unanswerable"
                    ra["relevance_level"] = "0"
                    rb["relevance_level"] = "0"
                    ra["gold_answer"] = "Di luar cakupan RPS UNS (abstain)."
                    rb["gold_answer"] = "Di luar cakupan RPS UNS (abstain)."
                else:
                    ra["answerability"] = "answerable"
                    rb["answerability"] = "answerable"
                    rel = "2" if ra["rank_pool"] == "1" else "1"
                    ra["relevance_level"] = rel
                    rb["relevance_level"] = rel
                    ra["evidence_span"] = "analisis sistem kuantitatif"
                    rb["evidence_span"] = "analisis sistem kuantitatif"
                    ra["gold_answer"] = "Ringkasan jawaban acuan."
                    rb["gold_answer"] = "Ringkasan jawaban acuan."
                if idx == 0:
                    # Konflik sengaja antara A (2) vs B (1)
                    rb["relevance_level"] = "1"
                    rb["annotator_note"] = "Menurut B hanya parsial"

            for out_p, rows_data in ((path_a, rows_a), (path_b, rows_b)):
                with out_p.open("w", encoding="utf-8-sig", newline="") as f:
                    w = csv.DictWriter(f, fieldnames=fieldnames)
                    w.writeheader()
                    w.writerows(rows_data)

            # 3. adjudicate via CLI
            rc = cli_main(
                [
                    "benchmark",
                    "adjudicate",
                    "--annotator-a",
                    str(path_a),
                    "--annotator-b",
                    str(path_b),
                    "--benchmark-dir",
                    str(bench_dir),
                ]
            )
            self.assertEqual(rc, 0)
            agree_report = read_json(bench_dir / "agreement_report.json")
            self.assertEqual(agree_report["disagreed_items"], 1)
            self.assertGreater(agree_report["answerability_cohens_kappa"], 0.9)

            # Isi keputusan adjudication pada disagreement_log.csv
            dis_path = bench_dir / "disagreement_log.csv"
            with dis_path.open("r", encoding="utf-8-sig", newline="") as f:
                dis_rows = list(csv.DictReader(f))
                dis_fields = list(dis_rows[0].keys())
            self.assertEqual(len(dis_rows), 1)
            dis_rows[0]["final_answerability"] = "answerable"
            dis_rows[0]["final_relevance_level"] = "2"
            dis_rows[0]["resolution_note"] = "Disepakati skor 2 karena bukti langsung menjawab CPL."
            with dis_path.open("w", encoding="utf-8-sig", newline="") as f:
                w = csv.DictWriter(f, fieldnames=dis_fields)
                w.writeheader()
                w.writerows(dis_rows)

            # 4. lock via CLI (dengan --allow-under-100 khusus unit test kecil)
            rc = cli_main(
                [
                    "benchmark",
                    "lock",
                    "--benchmark-dir",
                    str(bench_dir),
                    "--source-register",
                    str(reg_path),
                    "--allow-under-100",
                ]
            )
            self.assertEqual(rc, 0)

            manifest = read_json(bench_dir / "split_manifest.json")
            self.assertEqual(manifest["corpus_sha256"], reg["corpus_sha256"])
            self.assertEqual(manifest["adjudicated_conflicts"], 1)
            self.assertTrue(manifest["dedup_audit"]["passed"])
            self.assertEqual(
                manifest["files"]["test"]["sha256"],
                compute_file_sha256(bench_dir / "benchmark_test.jsonl"),
            )
            qrels = read_jsonl(bench_dir / "qrels.jsonl")
            self.assertGreater(len(qrels), 0)
            self.assertTrue(any(q["adjudicated"] for q in qrels))

    def test_real_source_register_draft_generation(self) -> None:
        real_reg = Path("data/processed/source_register.json")
        if not real_reg.exists():
            self.skipTest("data/processed/source_register.json lokal belum ada.")
        with tempfile.TemporaryDirectory() as tmp:
            out_csv = Path(tmp) / "queries_draft.csv"
            rows = generate_query_draft(
                source_register_path=real_reg,
                output_csv_path=out_csv,
                n_easy=40,
                n_multi_hop=30,
                n_temporal=25,
                n_unanswerable=25,
                seed=42,
            )
            self.assertEqual(len(rows), 120)
            slices = {r["slice"] for r in rows}
            self.assertEqual(slices, {"easy", "multi_hop", "temporal_conflict", "unanswerable"})
            faks = {r["fakultas_hint"] for r in rows if r["fakultas_hint"]}
            self.assertEqual(len(faks), 11)


if __name__ == "__main__":
    unittest.main()
