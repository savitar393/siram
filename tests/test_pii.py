"""Uji penyamaran PII (Fase 1.3): modul `pii`, redaksi path, dan integrasi korpus."""

from __future__ import annotations

import base64
import unittest
from unittest import mock

import pandas as pd

from siram.ingestion import corpus as corpus_module
from siram.ingestion.corpus import build_structured_corpus
from siram.ingestion.pii import (
    EMAIL_TOKEN,
    NIP_TOKEN,
    PHONE_TOKEN,
    decode_base64_nip,
    merge_counts,
    redact_path,
    scan_text,
    scrub_text,
)

NIP = "199001012015011001"  # sintetis, struktur valid
NIP_B64 = base64.b64encode(NIP.encode()).decode()  # 24 karakter


class NipTest(unittest.TestCase):
    def test_contiguous_nip_is_redacted(self) -> None:
        text, counts = scrub_text(f"Dosen: Dr. A, NIP {NIP}\nKaprodi")
        self.assertNotIn(NIP, text)
        self.assertIn(NIP_TOKEN, text)
        self.assertEqual(counts["nip"], 1)

    def test_spaced_nip_is_redacted(self) -> None:
        text, counts = scrub_text("NIP. 19910202 201601 2 003")
        self.assertIn(NIP_TOKEN, text)
        self.assertNotIn("19910202", text)
        self.assertEqual(counts["nip"], 1)

    def test_non_nip_numbers_are_untouched(self) -> None:
        samples = [
            "Kode MK 08063243009",  # kode MK 11 digit
            "ISBN 9780262033848",  # 13 digit
            "angka 999999999999999999",  # 18 digit tanpa struktur tanggal
            "tahun 2024 semester 5 bobot 3 SKS",
            "199001012015011",  # 15 digit
            f"{NIP}9",  # 19 digit (bukan NIP)
        ]
        for sample in samples:
            with self.subTest(sample=sample):
                text, counts = scrub_text(sample)
                self.assertEqual(text, sample)
                self.assertEqual(counts["nip"], 0)

    def test_invalid_birth_month_is_not_nip(self) -> None:
        text, counts = scrub_text("199013012015011001")  # bulan 13
        self.assertEqual(counts["nip"], 0)
        self.assertEqual(text, "199013012015011001")


class EmailAndPhoneTest(unittest.TestCase):
    def test_email_is_redacted(self) -> None:
        text, counts = scrub_text("Hubungi dosen.contoh@staff.uns.ac.id atau budi.contoh@uns.ac.id.")
        self.assertNotIn("@", text)
        self.assertEqual(text.count(EMAIL_TOKEN), 2)
        self.assertEqual(counts["email"], 2)

    def test_phone_with_keyword_is_redacted(self) -> None:
        text, counts = scrub_text("Medan 20131 Telp: 081200000001 Email")
        self.assertIn(PHONE_TOKEN, text)
        self.assertNotIn("081200000001", text)
        self.assertEqual(counts["phone"], 1)
        self.assertTrue(text.startswith("Medan 20131 Telp: "))

    def test_landline_with_keyword_is_redacted(self) -> None:
        text, counts = scrub_text("Surakarta 57126\nTelp. 0271- 000000 Psw. 123")
        self.assertIn(PHONE_TOKEN, text)
        self.assertEqual(counts["phone"], 1)

    def test_bare_number_without_keyword_is_kept(self) -> None:
        # perilaku terdokumentasi: tanpa kata kunci, tidak disamarkan (hindari kode MK/ISBN)
        sample = "Kode Mata Kuliah : 081200000001 dosen"
        text, counts = scrub_text(sample)
        self.assertEqual(text, sample)
        self.assertEqual(counts["phone"], 0)

    def test_isbn_with_08_prefix_is_kept(self) -> None:
        sample = "dp/0898628733 : Principles of Teaching"
        text, counts = scrub_text(sample)
        self.assertEqual(text, sample)
        self.assertEqual(counts["phone"], 0)


class ScrubGeneralTest(unittest.TestCase):
    def test_idempotent(self) -> None:
        raw = f"NIP {NIP} email a@b.co Telp: 081234567890"
        once, _ = scrub_text(raw)
        twice, counts = scrub_text(once)
        self.assertEqual(once, twice)
        self.assertEqual(merge_counts([counts]), {"nip": 0, "email": 0, "phone": 0})

    def test_scan_matches_scrub_counts(self) -> None:
        raw = f"NIP {NIP} email a@b.co"
        scanned = scan_text(raw)
        _, scrubbed = scrub_text(raw)
        self.assertEqual(scanned["nip"], scrubbed["nip"])
        self.assertEqual(scanned["email"], scrubbed["email"])

    def test_empty_and_none(self) -> None:
        self.assertEqual(scrub_text("")[0], "")
        self.assertEqual(scrub_text(None)[0], "")  # type: ignore[arg-type]


class Base64PathTest(unittest.TestCase):
    def test_decode_positive_and_negative(self) -> None:
        self.assertEqual(decode_base64_nip(NIP_B64), NIP)
        self.assertEqual(decode_base64_nip("kalkulus"), "")
        other = base64.b64encode(b"123456789012345678").decode()  # digit, tapi bukan NIP valid
        self.assertEqual(decode_base64_nip(other), "")
        text = base64.b64encode(b"bukan angka sama sekali!").decode()
        self.assertEqual(decode_base64_nip(text), "")

    def test_redact_path_replaces_only_nip_token(self) -> None:
        path = f"dataset/FH/Ilmu Hukum/03313230203_A_{NIP_B64}.pdf"
        clean, mapping = redact_path(path)
        self.assertNotIn(NIP_B64, clean)
        self.assertTrue(clean.startswith("dataset/FH/Ilmu Hukum/03313230203_A_redacted-"))
        self.assertTrue(clean.endswith(".pdf"))
        self.assertEqual(list(mapping.values()), [NIP_B64])

    def test_redact_path_is_deterministic_and_unique(self) -> None:
        other_nip = "199505052020122002"
        other_b64 = base64.b64encode(other_nip.encode()).decode()
        a1, _ = redact_path(f"x/{NIP_B64}.pdf")
        a2, _ = redact_path(f"x/{NIP_B64}.pdf")
        b1, _ = redact_path(f"x/{other_b64}.pdf")
        self.assertEqual(a1, a2)
        self.assertNotEqual(a1, b1)

    def test_redact_path_leaves_normal_paths(self) -> None:
        for path in [
            "dataset/FAPERTA/s1-agribisnis/07043120312_pengantar-agribisnis_2025_all.pdf",
            "",
            "tanpa_ekstensi_dan_garis",
        ]:
            with self.subTest(path=path):
                clean, mapping = redact_path(path)
                self.assertEqual(clean, path)
                self.assertEqual(mapping, {})


def _rps_text(extra: str) -> str:
    return (
        "RENCANA PEMBELAJARAN SEMESTER Kode Mata Kuliah : ABC123 Dosen Pengembang RPS : "
        "Dr. Ani Nama Mata Kuliah : Statistika Dasar Jenis Mata Kuliah : Wajib Semester : 3 "
        "Bobot Mata Kuliah (SKS) : 3 Tanggal Dibuat : 2026-01-10 Perbaikan Ke- : 1 "
        + extra
        + " Capaian Pembelajaran Lulusan mahasiswa memahami statistika dasar dan penerapannya "
        "dalam analisis data sederhana pada berbagai bidang ilmu dan kehidupan sehari-hari. "
        "Deskripsi Mata Kuliah membahas distribusi, estimasi, dan pengujian hipotesis dasar."
    )


def _frame(path: str) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "resolved_pdf_path": "/tmp/x.pdf",
                "local_pdf_path": path,
                "file_name": path.rsplit("/", 1)[-1],
                "kode_fakultas": "FH",
                "fakultas": "Fakultas Hukum",
                "prodi": "Ilmu Hukum",
                "jenjang": "S1",
                "url_detail_mk": "",
                "s3_key": "",
            }
        ]
    )


class CorpusIntegrationTest(unittest.TestCase):
    def _build(self, scrub: bool, path_map=None):
        text = _rps_text(f"NIP {NIP} email dosen@staff.uns.ac.id Telp: 081234567890")
        frame = _frame(f"dataset/FH/Ilmu Hukum/ABC123_A_{NIP_B64}.pdf")
        with mock.patch.object(corpus_module, "extract_text_from_pdf", return_value=(text, 2)):
            return build_structured_corpus(frame, show_progress=False, scrub_pii=scrub, path_map=path_map)

    def test_scrub_removes_pii_from_every_text_field_and_path(self) -> None:
        path_map: dict = {}
        docs, stats = self._build(scrub=True, path_map=path_map)
        self.assertEqual(len(docs), 1)
        doc = docs[0]
        for field in ("core_text", "full_normalized_text"):
            self.assertNotIn(NIP, doc[field])
            self.assertNotIn("@staff.uns.ac.id", doc[field])
            self.assertNotIn("081234567890", doc[field])
        for section_text in doc["sections"].values():
            self.assertNotIn(NIP, section_text)
        for field in ("source_local_path", "source_url", "source_s3_key"):
            self.assertNotIn(NIP_B64, doc[field])
        self.assertEqual(stats["pii_docs_nip"], 1)
        self.assertEqual(stats["pii_docs_email"], 1)
        self.assertEqual(stats["pii_docs_phone"], 1)
        self.assertEqual(stats["pii_paths_redacted"], 1)
        self.assertEqual(list(path_map.values()), [f"dataset/FH/Ilmu Hukum/ABC123_A_{NIP_B64}.pdf"])

    def test_doc_id_and_metadata_do_not_change_when_scrubbing(self) -> None:
        scrubbed, _ = self._build(scrub=True)
        raw, _ = self._build(scrub=False)
        self.assertEqual(scrubbed[0]["doc_id"], raw[0]["doc_id"])
        self.assertEqual(scrubbed[0]["kode_mk"], raw[0]["kode_mk"])
        self.assertEqual(scrubbed[0]["version"], raw[0]["version"])
        self.assertEqual(scrubbed[0]["effective_date"], raw[0]["effective_date"])
        self.assertNotEqual(scrubbed[0]["content_hash"], raw[0]["content_hash"])

    def test_scrub_disabled_keeps_text(self) -> None:
        docs, stats = self._build(scrub=False)
        self.assertIn(NIP, docs[0]["core_text"])
        self.assertEqual(stats["pii_docs_nip"], 0)

    def test_effective_date_source_is_recorded(self) -> None:
        docs, _ = self._build(scrub=True)
        self.assertEqual(docs[0]["effective_date_source"], "created")
        self.assertEqual(docs[0]["effective_date"], "2026-02-01")


if __name__ == "__main__":
    unittest.main()
