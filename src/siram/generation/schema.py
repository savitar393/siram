"""Kontrak output generasi (schema) + validasi dan perbaikan terbatas.

Kontrak ini mengikuti output minimum use case A pada spec:
``answer``, ``claims`` (klaim atomik), ``citations`` (sitasi passage),
``valid_time``, ``verdict`` (supported/unknown), dan ``abstain_reason``.

Untuk konfigurasi tanpa retrieval (B0/B1) sitasi tidak boleh dikarang:
``citations`` dipaksa kosong dan ``verdict='supported'`` diturunkan menjadi
``unknown`` (dicatat sebagai warning), karena tidak ada bukti passage.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

VALID_VERDICTS = ("supported", "unknown")
MAX_CLAIMS = 8


class OutputSchemaError(ValueError):
    """Output model tidak dapat dipetakan ke kontrak."""


@dataclass
class GenerationOutput:
    answer: str = ""
    claims: List[str] = field(default_factory=list)
    citations: List[Dict[str, str]] = field(default_factory=list)
    valid_time: str = ""
    verdict: str = "unknown"
    abstain_reason: str = ""

    def as_dict(self) -> Dict[str, Any]:
        return {
            "answer": self.answer,
            "claims": list(self.claims),
            "citations": [dict(c) for c in self.citations],
            "valid_time": self.valid_time,
            "verdict": self.verdict,
            "abstain_reason": self.abstain_reason,
        }

    @property
    def is_abstain(self) -> bool:
        return not self.answer.strip() and bool(self.abstain_reason.strip())


def extract_json_object(text: str) -> Optional[Dict[str, Any]]:
    """Ambil objek JSON **top-level** dari teks model (tahan terhadap code fence).

    Sengaja tidak memindai objek bersarang: output yang terpotong (mis. kena
    ``num_predict``) tidak boleh "diselamatkan" sebagian, karena hasilnya akan
    kehilangan field wajib dan tampak valid padahal bukan.
    """
    if not text:
        return None
    cleaned = text.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```[a-zA-Z0-9]*\s*", "", cleaned)
        cleaned = re.sub(r"\s*```$", "", cleaned).strip()
    try:
        parsed = json.loads(cleaned)
        return parsed if isinstance(parsed, dict) else None
    except json.JSONDecodeError:
        return None


def _as_text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return value.strip()
    if isinstance(value, (int, float, bool)):
        return str(value)
    if isinstance(value, (list, tuple)):
        return "; ".join(_as_text(v) for v in value if _as_text(v))
    return ""


def _as_claims(value: Any) -> List[str]:
    if value is None:
        return []
    if isinstance(value, str):
        parts = [p.strip(" -•\t") for p in re.split(r"[\n;]+", value)]
        return [p for p in parts if p][:MAX_CLAIMS]
    if isinstance(value, (list, tuple)):
        claims = [_as_text(v) for v in value]
        return [c for c in claims if c][:MAX_CLAIMS]
    return []


def _as_citations(value: Any) -> Tuple[List[Dict[str, str]], List[str]]:
    """Normalisasi sitasi; entri tanpa doc_id/section/quote dianggap tidak valid."""
    citations: List[Dict[str, str]] = []
    problems: List[str] = []
    if value is None:
        return citations, problems
    if isinstance(value, dict):
        value = [value]
    if not isinstance(value, (list, tuple)):
        return citations, ["field 'citations' harus berupa array objek"]
    for idx, entry in enumerate(value):
        if not isinstance(entry, dict):
            problems.append(f"citations[{idx}] bukan objek")
            continue
        doc_id = _as_text(entry.get("doc_id"))
        section = _as_text(entry.get("section"))
        quote = _as_text(entry.get("quote"))
        if not doc_id or not section:
            problems.append(f"citations[{idx}] tanpa doc_id/section")
            continue
        citations.append({"doc_id": doc_id, "section": section, "quote": quote})
    return citations, problems


def coerce_output(
    obj: Any,
    allow_citations: bool = False,
) -> Tuple[GenerationOutput, List[str], List[str]]:
    """Petakan objek JSON mentah ke :class:`GenerationOutput`.

    Return: ``(output, errors, warnings)``. ``errors`` menandakan output tidak
    memenuhi kontrak; ``warnings`` menandakan koreksi yang dilakukan otomatis.
    """
    errors: List[str] = []
    warnings: List[str] = []
    if not isinstance(obj, dict):
        raise OutputSchemaError("Output model bukan objek JSON.")

    answer = _as_text(obj.get("answer"))
    claims = _as_claims(obj.get("claims"))
    citations, citation_problems = _as_citations(obj.get("citations"))
    valid_time = _as_text(obj.get("valid_time"))
    verdict = _as_text(obj.get("verdict")).lower()
    abstain_reason = _as_text(obj.get("abstain_reason"))

    if verdict not in VALID_VERDICTS:
        if verdict:
            errors.append(f"verdict '{verdict}' tidak valid (harus supported/unknown).")
        warnings.append("verdict kosong/tidak valid -> 'unknown'.")
        verdict = "unknown"

    if citation_problems:
        errors.extend(citation_problems)

    if not allow_citations:
        if citations:
            warnings.append(
                f"{len(citations)} sitasi dibuang karena konfigurasi ini tidak memakai retrieval."
            )
        citations = []
        if verdict == "supported":
            warnings.append("verdict 'supported' tanpa bukti passage -> diturunkan ke 'unknown'.")
            verdict = "unknown"

    if verdict == "supported" and not citations:
        warnings.append("verdict 'supported' tanpa sitasi -> diturunkan ke 'unknown'.")
        verdict = "unknown"

    if not answer and not abstain_reason:
        errors.append("answer dan abstain_reason kosong; output tidak dapat dipakai.")

    output = GenerationOutput(
        answer=answer,
        claims=claims,
        citations=citations,
        valid_time=valid_time,
        verdict=verdict,
        abstain_reason=abstain_reason,
    )
    return output, errors, warnings


def parse_model_output(
    raw_text: str,
    allow_citations: bool = False,
) -> Tuple[Optional[GenerationOutput], List[str], Dict[str, Any]]:
    """Parse + validasi satu output mentah model.

    Return ``(output, errors, meta)``; ``output`` bernilai ``None`` bila JSON
    tidak dapat diekstrak sama sekali.
    """
    obj = extract_json_object(raw_text)
    if obj is None:
        return None, ["output bukan JSON objek yang valid"], {"json_found": False}
    output, errors, warnings = coerce_output(obj, allow_citations=allow_citations)
    return output, errors, {"json_found": True, "warnings": warnings, "raw_object": obj}


def repair_instruction(errors: Sequence[str]) -> str:
    """Pesan perbaikan yang dikirim ke model sekali bila output tidak valid."""
    detail = "; ".join(errors) if errors else "format JSON tidak sesuai"
    return (
        "Output sebelumnya tidak memenuhi kontrak. "
        f"Masalah: {detail}. "
        "Kirim ulang HANYA satu objek JSON dengan field: "
        "answer (string), claims (array string), citations (array objek {doc_id, section, quote}), "
        "valid_time (string), verdict ('supported' atau 'unknown'), abstain_reason (string). "
        "Jika tidak dapat menjawab dengan bukti, isi answer dengan string kosong dan jelaskan di abstain_reason."
    )


CONTRACT_FIELDS: Dict[str, str] = {
    "answer": "string, 1-2 kalimat Bahasa Indonesia (string kosong bila abstain)",
    "claims": "array string berisi klaim atomik yang mendukung answer",
    "citations": "array objek {doc_id, section, quote}; kosongkan bila tidak ada bukti passage",
    "valid_time": "string berisi versi/tanggal efektif yang relevan, selain itu string kosong",
    "verdict": "'supported' bila ada sitasi bukti, selain itu 'unknown'",
    "abstain_reason": "string alasan tidak menjawab (wajib bila answer kosong)",
}


def contract_text() -> str:
    """Deskripsi kontrak output yang disisipkan ke prompt (dipakai B0 dan B1)."""
    lines = ["Kembalikan SATU objek JSON dengan field berikut:"]
    for field_name, description in CONTRACT_FIELDS.items():
        lines.append(f"- {field_name}: {description}")
    return "\n".join(lines)
