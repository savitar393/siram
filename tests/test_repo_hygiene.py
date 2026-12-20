"""Pagar pengaman: repo tidak boleh memuat PII asli (NIP, email) pada berkas yang bisa di-commit.

Hanya nilai sintetis pada daftar putih di bawah yang diizinkan. Tes dilewati bila
`git` atau repo tidak tersedia (mis. di Colab tanpa folder `.git`).
"""

from __future__ import annotations

import re
import shutil
import subprocess
import unittest
from pathlib import Path

from siram.ingestion.pii import decode_base64_nip

REPO = Path(__file__).resolve().parents[1]

_NIP = re.compile(
    r"(?<!\d)(?:19[4-9]\d|20[0-2]\d)(?:0[1-9]|1[0-2])(?:0[1-9]|[12]\d|3[01])"
    r"[ .]?(?:19[6-9]\d|20[0-2]\d)(?:0[1-9]|1[0-2])[ .]?[12][ .]?\d{3}(?!\d)"
)
_EMAIL = re.compile(r"[A-Za-z0-9._%+\-]+@[A-Za-z0-9\-]+(?:\.[A-Za-z0-9\-]+)*\.[A-Za-z]{2,}")
_B64 = re.compile(r"(?<![A-Za-z0-9+/])[A-Za-z0-9+/]{24}(?![A-Za-z0-9+/=])")

ALLOWED_NIP = {"199001012015011001", "199505052020122002", "19910202 201601 2 003"}
ALLOWED_EMAIL = {
    "a@b.co",
    "dosen@staff.uns.ac.id",
    "dosen.contoh@staff.uns.ac.id",
    "budi.contoh@uns.ac.id",
    "user@example.com",
}
MAX_BYTES = 5_000_000


def _candidate_files() -> list[Path]:
    result = subprocess.run(
        ["git", "ls-files", "-co", "--exclude-standard"],
        cwd=REPO,
        capture_output=True,
        text=True,
        check=True,
    )
    return [REPO / name for name in result.stdout.splitlines() if name]


class RepoHygieneTest(unittest.TestCase):
    def test_no_real_pii_in_committable_files(self) -> None:
        if shutil.which("git") is None or not (REPO / ".git").exists():
            self.skipTest("git atau folder .git tidak tersedia")
        findings: list[str] = []
        for path in _candidate_files():
            if not path.is_file() or path.stat().st_size > MAX_BYTES:
                continue
            try:
                text = path.read_text(encoding="utf-8")
            except (UnicodeDecodeError, OSError):
                continue
            rel = path.relative_to(REPO).as_posix()
            for match in _NIP.finditer(text):
                if match.group(0) not in ALLOWED_NIP:
                    findings.append(f"{rel}: NIP tidak ada di daftar putih")
            for match in _EMAIL.finditer(text):
                if match.group(0).rstrip(".") not in ALLOWED_EMAIL:
                    findings.append(f"{rel}: email tidak ada di daftar putih")
            for match in _B64.finditer(text):
                if decode_base64_nip(match.group(0)):
                    findings.append(f"{rel}: token Base64-NIP")
        # nilai PII sengaja tidak dicetak
        self.assertEqual(findings, [], "PII asli terdeteksi:\n" + "\n".join(findings))


if __name__ == "__main__":
    unittest.main()
