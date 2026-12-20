"""Penyamaran PII pada teks RPS dan path file (Fase 1.3).

Cakupan:
- NIP 18 digit (divalidasi struktur tanggal lahir, TMT, jenis kelamin).
- NIP yang disandikan Base64 pada nama file.
- Alamat email.
- Nomor telepon yang didahului kata kunci (telp, hp, wa, ...).

Yang sengaja tidak disamarkan:
- Nama dosen pengembang (informasi publik di OCW; keputusan dicatat di data card).
- Angka telanjang seperti kode MK (banyak diawali `08`), tahun, dan bobot SKS.
- NIDN (10 digit) dan NIM.

Modul ini murni (tanpa I/O), sehingga dapat diuji dan dipakai ulang oleh
`ingestion.corpus`, skrip pemindaian, dan Index Gate.
"""

from __future__ import annotations

import base64
import binascii
import hashlib
import re
from typing import Dict, Iterable, List, Tuple

NIP_TOKEN = "[NIP_DIREDAKSI]"
EMAIL_TOKEN = "[EMAIL_DIREDAKSI]"
PHONE_TOKEN = "[TELEPON_DIREDAKSI]"

PII_KINDS: Tuple[str, ...] = ("nip", "email", "phone")

# NIP PNS: 8 digit tanggal lahir (YYYYMMDD), 6 digit TMT (YYYYMM),
# 1 digit jenis kelamin (1 pria, 2 wanita), 3 digit nomor urut.
# Pemisah opsional (spasi atau titik) diizinkan antar kelompok.
_NIP_RE = re.compile(
    r"(?<!\d)"
    r"(?:19[4-9]\d|20[0-2]\d)(?:0[1-9]|1[0-2])(?:0[1-9]|[12]\d|3[01])"
    r"[ .]?"
    r"(?:19[6-9]\d|20[0-2]\d)(?:0[1-9]|1[0-2])"
    r"[ .]?"
    r"[12]"
    r"[ .]?"
    r"\d{3}"
    r"(?!\d)"
)

_EMAIL_RE = re.compile(r"[A-Za-z0-9._%+\-]+@[A-Za-z0-9\-]+(?:\.[A-Za-z0-9\-]+)*\.[A-Za-z]{2,}")

# Telepon hanya dikenali bila ada kata kunci di depannya, agar kode MK tidak ikut.
_PHONE_RE = re.compile(
    r"(?i)\b(?:telp(?:on)?|tel|hp|h\.p|wa|whatsapp|phone|mobile|kontak|contact)\b"
    r"[\s:.\-/]{0,6}"
    r"(?P<number>(?:\+?62|0)[\d\s().\-]{7,16}\d)"
)

_B64_PART_RE = re.compile(r"^[A-Za-z0-9+/]{16,}={0,2}$")


def _is_nip_digits(value: str) -> bool:
    return bool(re.fullmatch(r"\d{18}", value)) and bool(_NIP_RE.fullmatch(value))


def decode_base64_nip(token: str) -> str:
    """Kembalikan 18 digit NIP bila `token` adalah Base64 dari NIP valid, selain itu string kosong."""
    if not _B64_PART_RE.match(token):
        return ""
    padded = token + "=" * (-len(token) % 4)
    try:
        decoded = base64.b64decode(padded, validate=True).decode("ascii")
    except (binascii.Error, UnicodeDecodeError, ValueError):
        return ""
    return decoded if _is_nip_digits(decoded) else ""


def scan_text(text: str) -> Dict[str, int]:
    """Hitung kemunculan PII tanpa mengubah teks."""
    text = text or ""
    return {
        "nip": len(_NIP_RE.findall(text)),
        "email": len(_EMAIL_RE.findall(text)),
        "phone": len(_PHONE_RE.findall(text)),
    }


def scrub_text(text: str) -> Tuple[str, Dict[str, int]]:
    """Samarkan PII pada `text`. Mengembalikan (teks_bersih, jumlah_per_jenis)."""
    text = text or ""
    counts = {"nip": 0, "email": 0, "phone": 0}

    text, counts["nip"] = _NIP_RE.subn(NIP_TOKEN, text)
    text, counts["email"] = _EMAIL_RE.subn(EMAIL_TOKEN, text)

    def _phone_sub(match: "re.Match[str]") -> str:
        counts["phone"] += 1
        return match.group(0).replace(match.group("number"), PHONE_TOKEN)

    text = _PHONE_RE.sub(_phone_sub, text)
    return text, counts


def redact_path(path: str) -> Tuple[str, Dict[str, str]]:
    """Samarkan NIP-Base64 pada nama file.

    Mengembalikan (path_bersih, peta_token) dengan `peta_token` berisi
    `{token_pengganti: token_asli}`. Token pengganti berupa `redacted-<sha8>`
    (deterministik, unik per NIP) sehingga dua file berbeda tidak bertabrakan.
    Path tanpa NIP-Base64 dikembalikan apa adanya.
    """
    path = str(path or "")
    if not path:
        return path, {}
    directory, sep, filename = path.rpartition("/")
    stem, dot, ext = filename.rpartition(".")
    if not dot:
        stem, ext = filename, ""
    replaced: Dict[str, str] = {}
    parts: List[str] = []
    for part in stem.split("_"):
        if decode_base64_nip(part):
            replacement = "redacted-" + hashlib.sha256(part.encode("utf-8")).hexdigest()[:8]
            replaced[replacement] = part
            parts.append(replacement)
        else:
            parts.append(part)
    if not replaced:
        return path, {}
    new_filename = "_".join(parts) + (dot + ext if dot else "")
    return f"{directory}{sep}{new_filename}", replaced


def merge_counts(items: Iterable[Dict[str, int]]) -> Dict[str, int]:
    """Jumlahkan beberapa dict hitungan PII."""
    total = {kind: 0 for kind in PII_KINDS}
    for item in items:
        for kind in PII_KINDS:
            total[kind] += int(item.get(kind, 0))
    return total
