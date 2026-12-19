"""Uji perbaikan `derive_effective_date` (Fase 1.2)."""

from __future__ import annotations

import unittest

from siram.ingestion.extractor import (
    derive_effective_date,
    derive_effective_date_with_source,
    is_plausible_iso_date,
    is_plausible_year,
    sanitize_tahun_rps,
)


class PlausibleValueTest(unittest.TestCase):
    def test_year_range(self) -> None:
        self.assertTrue(is_plausible_year("2015"))
        self.assertTrue(is_plausible_year(2026))
        self.assertFalse(is_plausible_year("2014"))
        self.assertFalse(is_plausible_year("2027"))
        self.assertFalse(is_plausible_year("0000"))
        self.assertFalse(is_plausible_year(""))
        self.assertFalse(is_plausible_year(None))

    def test_iso_date(self) -> None:
        self.assertTrue(is_plausible_iso_date("2026-08-17"))
        self.assertFalse(is_plausible_iso_date("0000-00-00"))
        self.assertFalse(is_plausible_iso_date("2001-08-25"))
        self.assertFalse(is_plausible_iso_date("2026-13-01"))
        self.assertFalse(is_plausible_iso_date("2026-08-32"))
        self.assertFalse(is_plausible_iso_date("2/1/2024"))


class DeriveEffectiveDateTest(unittest.TestCase):
    def test_valid_created_date_is_unchanged(self) -> None:
        # perilaku lama dipertahankan untuk dokumen yang sudah valid
        self.assertEqual(
            derive_effective_date_with_source("2026", "", "2025-08-25", "2026-01-01"),
            ("2025-08-01", "created"),
        )
        self.assertEqual(
            derive_effective_date_with_source("2026", "", "2026-02-10", "2026-08-01"),
            ("2026-02-01", "created"),
        )

    def test_zero_created_date_does_not_produce_year_zero(self) -> None:
        value, source = derive_effective_date_with_source("2026", "", "0000-00-00", "2026-01-27")
        self.assertEqual((value, source), ("2026-02-01", "published"))
        self.assertFalse(value.startswith("0-"))

    def test_old_created_date_falls_back_to_published(self) -> None:
        self.assertEqual(
            derive_effective_date_with_source("2026", "", "2001-08-25", "2026-08-17"),
            ("2026-08-01", "published"),
        )
        self.assertEqual(
            derive_effective_date_with_source("2026", "", "2014-12-31", "2025-02-22"),
            ("2025-02-01", "published"),
        )

    def test_future_created_date_falls_back(self) -> None:
        self.assertEqual(
            derive_effective_date_with_source("2026", "", "2028-01-01", "2026-03-03"),
            ("2026-02-01", "published"),
        )

    def test_fall_back_to_tahun_then_unverified(self) -> None:
        self.assertEqual(
            derive_effective_date_with_source("2025", "", "", ""),
            ("2025-08-01", "tahun"),
        )
        self.assertEqual(
            derive_effective_date_with_source("2006", "", "", ""),
            ("2026-08-01", "unverified"),
        )

    def test_s3_key_period_still_wins(self) -> None:
        self.assertEqual(
            derive_effective_date_with_source("2026", "2025B/K015/x.pdf", "2020-01-01", "2026-01-01"),
            ("2026-02-01", "s3_key"),
        )

    def test_string_wrapper_returns_only_date(self) -> None:
        self.assertEqual(derive_effective_date("2026", "", "0000-00-00", "2026-01-27"), "2026-02-01")


class SanitizeTahunTest(unittest.TestCase):
    def test_plausible_year_unchanged(self) -> None:
        self.assertEqual(sanitize_tahun_rps("2026", "x_2025_all.pdf"), "2026")

    def test_implausible_year_uses_filename_year(self) -> None:
        self.assertEqual(
            sanitize_tahun_rps("2006", "08063243009_tata-guna-dan-pengembangan-lahan_2025_all.pdf"),
            "2025",
        )

    def test_no_replacement_available_keeps_value(self) -> None:
        self.assertEqual(sanitize_tahun_rps("2006", "tanpa_tahun.pdf"), "2006")


if __name__ == "__main__":
    unittest.main()
