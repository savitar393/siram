"""Tes P2 / gerbang G2: filter metadata hanya dari teks query."""

from __future__ import annotations

import json
import re
import unittest
from pathlib import Path

from siram.retrieval.query_filters import (
    DEFAULT_TAXONOMY_PATH,
    build_taxonomy,
    extract_query_filters,
    load_taxonomy,
    resolve_query_filters,
)

ROOT = Path(__file__).resolve().parents[1]
BENCHMARK_DIR = ROOT / "data" / "benchmark_v1_1"
CORPUS = ROOT / "data" / "processed_v1_1" / "corpus_structured.jsonl"

TAXONOMY = {
    "version": 1,
    "fakultas": [
        {"kode": "FEB", "nama": "FAKULTAS EKONOMI DAN BISNIS"},
        {"kode": "FATISDA", "nama": "FAKULTAS TEKNOLOGI INFORMASI DAN SAINS DATA"},
        {"kode": "FK", "nama": "FAKULTAS KEDOKTERAN"},
        {"kode": "SV", "nama": "SEKOLAH VOKASI"},
    ],
    "prodi": [
        {"kode_fakultas": "FEB", "prodi": "Akuntansi", "jenjang": ["S1", "S2"]},
        {"kode_fakultas": "FEB", "prodi": "Manajemen", "jenjang": ["S1"]},
        {"kode_fakultas": "FATISDA", "prodi": "Informatika", "jenjang": ["S1"]},
        {"kode_fakultas": "FATISDA", "prodi": "Informatika (PSDKU)", "jenjang": ["S1"]},
        {"kode_fakultas": "FK", "prodi": "Kebidanan", "jenjang": ["S1"]},
        {"kode_fakultas": "SV", "prodi": "Kebidanan", "jenjang": ["D3"]},
    ],
    "jenjang": ["D3", "S1", "S2"],
}


def ex(query: str, **kwargs):
    return extract_query_filters(query, TAXONOMY, **kwargs)


class ExtractorUnitTest(unittest.TestCase):
    def test_prodi_with_level_cue(self) -> None:
        self.assertEqual(
            ex("Apa bobot SKS mata kuliah Basis Data pada prodi S1 Informatika?"),
            {"kode_fakultas": "FATISDA", "prodi": "Informatika", "jenjang": "S1"},
        )

    def test_level_disambiguates_prodi_present_in_two_levels(self) -> None:
        self.assertEqual(
            ex("Jelaskan penilaian di prodi S2 Akuntansi"),
            {"kode_fakultas": "FEB", "prodi": "Akuntansi", "jenjang": "S2"},
        )

    def test_prodi_inside_course_name_is_ignored(self) -> None:
        # "Manajemen" di sini bagian nama mata kuliah, bukan prodi.
        self.assertEqual(ex("Apa referensi mata kuliah Manajemen Perubahan?"), {})

    def test_prodi_closing_the_clause_with_di_is_accepted(self) -> None:
        self.assertEqual(
            ex("Berapa SKS Manajemen Perubahan di Manajemen?"),
            {"kode_fakultas": "FEB", "prodi": "Manajemen"},
        )

    def test_faculty_code_alone(self) -> None:
        self.assertEqual(
            ex("Apa komponen penilaian mata kuliah Hukum Pajak di FEB?"),
            {"kode_fakultas": "FEB"},
        )

    def test_faculty_code_is_case_sensitive_word(self) -> None:
        # "feb" huruf kecil atau bagian kata lain bukan kode fakultas.
        self.assertEqual(ex("Apa itu februari dan febrile"), {})
        self.assertEqual(ex("jadwal feb"), {})

    def test_prodi_with_faculty_in_parentheses(self) -> None:
        self.assertEqual(
            ex("Capaian pembelajaran Statistika Dasar, Akuntansi (FEB)"),
            {"kode_fakultas": "FEB", "prodi": "Akuntansi"},
        )

    def test_longest_prodi_name_wins(self) -> None:
        self.assertEqual(
            ex("Silabus pada prodi S1 Informatika (PSDKU)"),
            {"kode_fakultas": "FATISDA", "prodi": "Informatika (PSDKU)", "jenjang": "S1"},
        )

    def test_two_prodi_gives_empty(self) -> None:
        self.assertEqual(
            ex("Materi Statistika pada prodi S1 Informatika dan prodi S1 Manajemen"), {}
        )
        self.assertEqual(
            ex("Silabus S1 Informatika (FATISDA) dan S1 Informatika (PSDKU) (FATISDA)"), {}
        )

    def test_two_faculties_gives_empty(self) -> None:
        self.assertEqual(ex("Mata kuliah umum di FEB dan FK"), {})

    def test_comparative_word_gives_empty(self) -> None:
        for text in (
            "Bandingkan bobot SKS di prodi S1 Informatika",
            "Apa perbedaan penilaian di prodi S1 Manajemen",
            "Perbandingan silabus prodi S1 Akuntansi",
        ):
            self.assertEqual(ex(text), {}, text)

    def test_comparative_blanking_can_be_disabled(self) -> None:
        self.assertEqual(
            ex("Bandingkan bobot SKS di prodi S1 Informatika", blank_on_comparative=False),
            {"kode_fakultas": "FATISDA", "prodi": "Informatika", "jenjang": "S1"},
        )

    def test_ambiguous_prodi_across_faculties_has_no_faculty(self) -> None:
        result = ex("Capaian pembelajaran di prodi S1 Kebidanan")
        self.assertEqual(result, {"prodi": "Kebidanan", "jenjang": "S1"})

    def test_faculty_disambiguates_prodi(self) -> None:
        self.assertEqual(
            ex("Capaian pembelajaran prodi D3 Kebidanan (SV)"),
            {"kode_fakultas": "SV", "prodi": "Kebidanan", "jenjang": "D3"},
        )

    def test_prodi_contradicting_faculty_gives_empty(self) -> None:
        self.assertEqual(ex("Silabus prodi S1 Informatika di FEB"), {})

    def test_level_not_offered_by_prodi_is_dropped(self) -> None:
        self.assertEqual(
            ex("Silabus prodi D3 Informatika"),
            {"kode_fakultas": "FATISDA", "prodi": "Informatika"},
        )

    def test_empty_and_unrelated_queries(self) -> None:
        self.assertEqual(ex(""), {})
        self.assertEqual(ex("Apa itu kecerdasan buatan?"), {})

    def test_resolve_returns_none_when_disabled_or_empty(self) -> None:
        self.assertIsNone(resolve_query_filters("prodi S1 Informatika", enabled=False))
        self.assertIsNone(resolve_query_filters("Apa itu kecerdasan buatan?"))
        self.assertEqual(
            resolve_query_filters("jadwal di FEB?"), {"kode_fakultas": "FEB"}
        )


class TaxonomyFileTest(unittest.TestCase):
    def test_build_taxonomy_is_sorted_and_deduplicated(self) -> None:
        rows = [
            {"kode_fakultas": "FEB", "fakultas": "FAKULTAS EKONOMI", "prodi": "Akuntansi", "jenjang": "S2"},
            {"kode_fakultas": "FEB", "fakultas": "FAKULTAS EKONOMI", "prodi": "Akuntansi", "jenjang": "S1"},
            {"kode_fakultas": "FEB", "fakultas": "FAKULTAS EKONOMI", "prodi": "Akuntansi", "jenjang": "S1"},
            {"kode_fakultas": "", "prodi": "X"},
        ]
        tax = build_taxonomy(rows)
        self.assertEqual(len(tax["fakultas"]), 1)
        self.assertEqual(tax["prodi"], [{"kode_fakultas": "FEB", "prodi": "Akuntansi", "jenjang": ["S1", "S2"]}])

    def test_default_taxonomy_loads_and_has_no_pii(self) -> None:
        tax = load_taxonomy()
        self.assertEqual(len(tax["fakultas"]), 11)
        raw = DEFAULT_TAXONOMY_PATH.read_text(encoding="utf-8")
        self.assertIsNone(re.search(r"\b\d{18}\b", raw))
        self.assertNotIn("@", raw)

    @unittest.skipUnless(CORPUS.exists(), "korpus v1.1 tidak ada di mesin ini")
    def test_taxonomy_file_matches_corpus(self) -> None:
        with CORPUS.open(encoding="utf-8") as fh:
            expected = build_taxonomy(json.loads(line) for line in fh if line.strip())
        self.assertEqual(load_taxonomy(), expected)


@unittest.skipUnless(
    CORPUS.exists() and BENCHMARK_DIR.exists(), "korpus/benchmark v1.1 tidak ada di mesin ini"
)
class BenchmarkG2Test(unittest.TestCase):
    """Gerbang G2 pada 100 query benchmark nyata."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.meta = {}
        with CORPUS.open(encoding="utf-8") as fh:
            for line in fh:
                if line.strip():
                    row = json.loads(line)
                    cls.meta[row["doc_id"]] = {
                        k: row.get(k) for k in ("kode_fakultas", "prodi", "jenjang")
                    }
        cls.rows = cls._read(BENCHMARK_DIR / "benchmark_all.jsonl")
        cls.qrels = cls._read(BENCHMARK_DIR / "qrels.jsonl")

    @staticmethod
    def _read(path: Path):
        with path.open(encoding="utf-8") as fh:
            return [json.loads(line) for line in fh if line.strip()]

    def test_all_multi_hop_queries_get_no_filter(self) -> None:
        multi = [r for r in self.rows if r["slice"] == "multi_hop"]
        self.assertEqual(len(multi), 25)
        for row in multi:
            self.assertEqual(extract_query_filters(row["query"]), {}, row["query_id"])

    def test_fully_relevant_docs_always_pass_the_filter(self) -> None:
        """Keamanan: filter tidak boleh membuang dokumen berlabel relevan penuh (rel=2)."""
        by_query = {r["query_id"]: r for r in self.rows}
        checked = 0
        for qrel in self.qrels:
            if qrel["relevance_level"] != 2:
                continue
            filters = extract_query_filters(by_query[qrel["query_id"]]["query"])
            meta = self.meta[qrel["doc_id"]]
            for key, value in filters.items():
                self.assertEqual(
                    meta[key], value, f"{qrel['query_id']} {qrel['doc_id']} {key}"
                )
            checked += 1
        self.assertEqual(checked, 72)  # jumlah qrels level 2 pada benchmark v1.1

    def test_extractor_never_reads_gold_filters(self) -> None:
        """Mengubah `filters` pada record tidak boleh mengubah hasil: fungsi hanya menerima teks."""
        row = dict(self.rows[0])
        before = extract_query_filters(row["query"])
        row["filters"] = {"kode_fakultas": "XX", "prodi": "Bocor"}
        self.assertEqual(extract_query_filters(row["query"]), before)

    def test_single_target_queries_always_get_some_filter(self) -> None:
        """Regresi cakupan: easy + temporal_conflict (50 query) selalu menyebut prodi atau fakultas."""
        subset = [r for r in self.rows if r["slice"] in ("easy", "temporal_conflict")]
        self.assertEqual(len(subset), 50)
        self.assertTrue(all(extract_query_filters(r["query"]) for r in subset))
        with_prodi = sum(1 for r in subset if "prodi" in extract_query_filters(r["query"]))
        # 44 query menyebut prodi; 6 hanya menyebut fakultas ("... di FH?").
        self.assertEqual(with_prodi, 44)

    def test_gold_filters_were_stricter_than_the_query_for_fakultas_only_queries(self) -> None:
        """Bukti kebocoran lama: 5 dari 6 query yang hanya menyebut fakultas diberi prodi oleh gold."""
        leaked = []
        for row in self.rows:
            extracted = extract_query_filters(row["query"])
            gold = row.get("filters") or {}
            if "prodi" in gold and "prodi" not in extracted and extracted.get("kode_fakultas"):
                leaked.append(row["query_id"])
        self.assertGreaterEqual(len(leaked), 5)


class NoGoldFilterInRetrievalPathTest(unittest.TestCase):
    """G2: tidak ada pembacaan `filters` dari record benchmark di jalur retrieval."""

    FILES = (
        "src/siram/cli.py",
        "src/siram/eval/metrics.py",
        "src/siram/eval/experiments.py",
        "src/siram/generation/runner.py",
        "src/siram/generation/adaptive.py",
        "src/siram/retrieval/api.py",
        "scripts/b5/prepare_data.py",
    )
    PATTERN = re.compile(r"""(?:record|q_item|row|item)\s*(?:\.get\(\s*|\[\s*)["']filters["']""")

    def test_no_file_reads_record_filters(self) -> None:
        offenders = []
        for rel in self.FILES:
            path = ROOT / rel
            if not path.exists():
                continue
            for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
                if self.PATTERN.search(line):
                    offenders.append(f"{rel}:{number}: {line.strip()}")
        self.assertEqual(offenders, [])


if __name__ == "__main__":
    unittest.main()
