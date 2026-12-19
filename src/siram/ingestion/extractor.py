"""Ekstraksi teks PDF, normalisasi teks, dan parsing metadata serta seksi RPS UNS."""

from __future__ import annotations

import json
import re
import unicodedata
from pathlib import Path
from typing import Any, Dict, Optional, Tuple, Union

try:
    import pymupdf as fitz  # PyMuPDF (>=1.24 / 2.x)

    PDF_BACKEND: Optional[str] = "pymupdf"
    PdfReader = None
except ImportError:
    try:
        import fitz  # PyMuPDF legacy fallback

        PDF_BACKEND = "pymupdf"
        PdfReader = None
    except ImportError:
        fitz = None
        try:
            from pypdf import PdfReader

            PDF_BACKEND = "pypdf"
        except ImportError:
            try:
                from PyPDF2 import PdfReader

                PDF_BACKEND = "pypdf2"
            except ImportError:
                PdfReader = None
                PDF_BACKEND = None


def extract_text_from_pdf(pdf_path: Union[str, Path]) -> Tuple[str, int]:
    """Ekstraksi teks dari dokumen RPS (.pdf, .txt, .md, atau .json)."""
    path_obj = Path(pdf_path)
    ext = path_obj.suffix.lower()
    if ext in (".txt", ".md"):
        content = path_obj.read_text(encoding="utf-8", errors="ignore")
        return content, 1
    if ext == ".json":
        data = json.loads(path_obj.read_text(encoding="utf-8", errors="ignore"))
        if isinstance(data, dict):
            content = data.get("text") or data.get("content") or json.dumps(data, ensure_ascii=False)
        else:
            content = json.dumps(data, ensure_ascii=False)
        return content, 1

    pages_text = []
    if PDF_BACKEND == "pymupdf" and fitz is not None:
        with fitz.open(path_obj) as doc:
            num_pages = len(doc)
            for page in doc:
                pages_text.append(page.get_text("text"))
    elif PdfReader is not None:
        reader = PdfReader(str(path_obj))
        num_pages = len(reader.pages)
        for page in reader.pages:
            pages_text.append(page.extract_text() or "")
    else:
        raise ImportError(
            "Backend ekstraksi PDF tidak tersedia. Instal 'pymupdf' atau 'pypdf' terlebih dahulu."
        )

    return "\n\n--- [PAGE_BREAK] ---\n\n".join(pages_text), num_pages


def normalize_rps_text(raw_text: str) -> str:
    """Normalisasi Unicode, pembersihan karakter rusak OCR/PDF, dan perapihan baris."""
    if not raw_text:
        return ""
    text = unicodedata.normalize("NFKC", raw_text)
    text = text.replace("\ufffd", " ").replace("\x00", " ")
    text = re.sub(r"[\x01-\x08\x0b\x0c\x0e-\x1f\x7f]", " ", text)
    text = re.sub(r"--- \[PAGE_BREAK\] ---", "\n", text)
    text = re.sub(
        r"^\s*1\s+2\s+3\s+4\s+5\s+6\s+7\s+8\s+9\s+10\s+11\s+12\s*$",
        "",
        text,
        flags=re.M,
    )

    lines = []
    for line in text.splitlines():
        cleaned_line = re.sub(r"[ \t]+", " ", line).strip()
        if cleaned_line:
            lines.append(cleaned_line)
    normalized = "\n".join(lines)
    normalized = re.sub(r"\n{3,}", "\n\n", normalized)
    return normalized.strip()


def parse_filename_fallback(file_name: str) -> Dict[str, str]:
    """Fallback parser untuk mengekstrak kode_mk, nama_mk, dan tahun dari nama file PDF."""
    stem = Path(file_name).stem
    m1 = re.match(r"^([A-Za-z0-9]{5,15})_(.+?)_(20\d{2}|NA)$", stem)
    if m1:
        return {
            "kode_mk": m1.group(1),
            "nama_mk": m1.group(2).replace("_", " ").replace("-", " ").strip(),
            "tahun": m1.group(3) if m1.group(3) != "NA" else "",
        }
    m2 = re.match(r"^([0-9]{6,15})[_\-\s]+(.+)$", stem)
    if m2:
        return {
            "kode_mk": m2.group(1),
            "nama_mk": m2.group(2).replace("_", " ").replace("-", " ").strip(),
            "tahun": "",
        }
    return {
        "kode_mk": "",
        "nama_mk": stem.replace("_", " ").replace("-", " ").strip(),
        "tahun": "",
    }


EFFECTIVE_YEAR_MIN = 2015
EFFECTIVE_YEAR_MAX = 2026
DEFAULT_EFFECTIVE_DATE = "2026-08-01"


def is_plausible_year(value: Any) -> bool:
    """True bila `value` adalah tahun 4 digit dalam rentang RPS OCW UNS (2015-2026)."""
    text = str(value or "").strip()
    return text.isdigit() and len(text) == 4 and EFFECTIVE_YEAR_MIN <= int(text) <= EFFECTIVE_YEAR_MAX


def is_plausible_iso_date(value: Any) -> bool:
    """True bila `value` berformat YYYY-MM-DD dengan tahun, bulan, dan hari yang masuk akal."""
    match = re.match(r"^(\d{4})-(\d{2})-(\d{2})$", str(value or "").strip())
    if not match:
        return False
    year, month, day = match.group(1), int(match.group(2)), int(match.group(3))
    return is_plausible_year(year) and 1 <= month <= 12 and 1 <= day <= 31


def _semester_start(ref_date: str) -> str:
    """Awal semester akademik (08-01 untuk bulan >= 5, selain itu 02-01)."""
    year, month = int(ref_date[:4]), int(ref_date[5:7])
    return f"{year}-08-01" if month >= 5 else f"{year}-02-01"


def derive_effective_date_with_source(
    tahun_rps: str,
    s3_key: str,
    tanggal_dibuat: str,
    published_date: str,
) -> Tuple[str, str]:
    """Tentukan (tanggal_efektif, sumber) dari periode akademik atau tanggal dokumen.

    Urutan prioritas sama dengan versi sebelumnya, tetapi setiap kandidat harus
    masuk akal (tahun 2015-2026, bulan dan hari valid). Tanpa penjaga ini,
    `Tanggal Dibuat` seperti `0000-00-00` atau `2001-08-25` menghasilkan
    `0-02-01` atau `2001-08-01`. Dokumen yang kandidat pertamanya sudah valid
    tidak berubah.

    Sumber: `s3_key`, `created`, `published`, `tahun`, atau `unverified`.
    """
    m_period = re.search(r"(20\d{2})\s*_?([AB])", str(s3_key or ""), flags=re.I)
    if m_period and is_plausible_year(m_period.group(1)):
        year = int(m_period.group(1))
        sem_code = m_period.group(2).upper()
        return (f"{year}-08-01" if sem_code == "A" else f"{year + 1}-02-01"), "s3_key"

    if is_plausible_iso_date(tanggal_dibuat):
        return _semester_start(str(tanggal_dibuat).strip()), "created"

    if is_plausible_iso_date(published_date):
        return _semester_start(str(published_date).strip()), "published"

    if is_plausible_year(tahun_rps):
        return f"{str(tahun_rps).strip()}-08-01", "tahun"

    return DEFAULT_EFFECTIVE_DATE, "unverified"


def derive_effective_date(
    tahun_rps: str,
    s3_key: str,
    tanggal_dibuat: str,
    published_date: str,
) -> str:
    """Menentukan tanggal efektif RPS (lihat `derive_effective_date_with_source`)."""
    return derive_effective_date_with_source(tahun_rps, s3_key, tanggal_dibuat, published_date)[0]


def sanitize_tahun_rps(tahun_rps: Any, file_name: str) -> str:
    """Pastikan tahun RPS masuk akal; bila tidak, coba tahun pada nama file.

    Dua dokumen FT-PWK tanpa petunjuk tahun mengambil tahun dari tanggal
    dibuat (2006 dan 2008) sehingga versi menjadi `2006-v15`. Nama filenya
    memuat 2025. Dokumen dengan tahun yang sudah masuk akal tidak berubah.
    """
    if is_plausible_year(tahun_rps):
        return str(tahun_rps).strip()
    match = re.search(r"_(20\d{2})_", str(file_name or ""))
    if match and is_plausible_year(match.group(1)):
        return match.group(1)
    return str(tahun_rps)


def extract_rps_metadata_and_sections(norm_text: str, file_row: Dict[str, Any]) -> Dict[str, Any]:
    """Mengekstrak identitas mata kuliah, versi, tanggal publikasi/efektif, dan seksi RPS UNS."""
    fn_info = parse_filename_fallback(file_row["file_name"])
    head_text = norm_text[:4500]

    m_kode = re.search(
        r"Kode\s+Mata\s+Kuliah\s*:?\s*([A-Za-z0-9\._\-]+?)(?=\s+Dosen\s+Pengembang|\n|$)",
        head_text,
        flags=re.I,
    )
    kode_mk = (
        (m_kode.group(1).strip() if m_kode else "")
        or file_row.get("kode_mk_hint", "")
        or fn_info["kode_mk"]
        or "NOKODE"
    )

    m_nama = re.search(
        r"Nama\s+Mata\s+Kuliah\s*:?\s*([^\n]+?)(?=\s+Jenis\s+Mata\s+Kuliah|\s+Koord\.|\n|$)",
        head_text,
        flags=re.I,
    )
    nama_mk = (
        (m_nama.group(1).strip(" :") if m_nama else "")
        or file_row.get("nama_mk_hint", "")
        or fn_info["nama_mk"]
    )

    m_sem = re.search(r"Semester\s*:?\s*(\d+)", head_text, flags=re.I)
    semester_val = m_sem.group(1) if m_sem else (file_row.get("semester_hint") or "0")
    semester_int = int(semester_val) if str(semester_val).isdigit() else 0

    m_sks = re.search(r"Bobot\s+Mata\s+Kuliah\s*\(SKS\)\s*:?\s*(\d+)", head_text, flags=re.I)
    sks_val = m_sks.group(1) if m_sks else (file_row.get("sks_hint") or "0")
    sks_int = int(sks_val) if str(sks_val).isdigit() else 0

    m_jenis = re.search(
        r"Jenis\s+Mata\s+Kuliah.*?:\s*(Wajib|Pilihan)",
        head_text,
        flags=re.I | re.S,
    )
    jenis_mk = m_jenis.group(1).capitalize() if m_jenis else "Wajib"

    m_dosen = re.search(
        r"Dosen\s+Pengembang\s+RPS\s*:?\s*(.+?)(?=Nama\s+Mata\s+Kuliah|Jenis\s+Mata\s+Kuliah|Koord\.\s+Kelompok)",
        head_text,
        flags=re.I | re.S,
    )
    dosen_pengembang = re.sub(r"\s+", " ", m_dosen.group(1)).strip(" :")[:300] if m_dosen else ""

    m_kaprodi = re.search(r"Ketua\s+Program\s+Studi\s*:?\s*([^\n]+)", head_text, flags=re.I)
    kaprodi = m_kaprodi.group(1).strip(" :") if m_kaprodi else ""

    m_dibuat = re.search(r"Tanggal\s+Dibuat\s*:?\s*(\d{4}-\d{2}-\d{2})", head_text, flags=re.I)
    m_revisi = re.search(r"Perbaikan\s+Ke-?\s*:?\s*(\d+)", head_text, flags=re.I)
    m_edit = re.search(r"Tanggal\s+Edit\s*:?\s*(\d{4}-\d{2}-\d{2})", head_text, flags=re.I)

    tanggal_dibuat = m_dibuat.group(1) if m_dibuat else ""
    revision_num = int(m_revisi.group(1)) if m_revisi else 0
    tanggal_edit = m_edit.group(1) if m_edit else ""

    ocw_modified = str(file_row.get("terakhir_diubah_hint") or "").strip()
    ocw_date = ocw_modified.split(" ")[0] if re.match(r"^\d{4}-\d{2}-\d{2}", ocw_modified) else ""

    published_date = (
        tanggal_edit
        or ocw_date
        or tanggal_dibuat
        or file_row.get("file_mtime", "2026-08-01")
    )
    tahun_rps = sanitize_tahun_rps(
        file_row.get("tahun_hint")
        or fn_info["tahun"]
        or (published_date[:4] if len(published_date) >= 4 else "2026"),
        file_row.get("file_name", ""),
    )
    effective_date, effective_date_source = derive_effective_date_with_source(
        tahun_rps,
        file_row.get("s3_key", ""),
        tanggal_dibuat,
        published_date,
    )
    version_tag = f"{tahun_rps}-v{revision_num}"

    pos_cpl = re.search(r"Capaian\s+Pembelajaran\s+Lulusan|Kode\s+CPL/LO", norm_text, flags=re.I)
    pos_bahan = re.search(
        r"Bahan\s+kajian\s*\(Subject|Deskripsi\s+Mata\s+Kuliah",
        norm_text,
        flags=re.I,
    )
    pos_penilaian = re.search(r"Basis\s+Penilaian|Daftar\s+Referensi", norm_text, flags=re.I)
    pos_tahap = re.search(
        r"Tahap\s+Kemampuan\s+akhir|Kemampuan\s+akhir/\s*Sub",
        norm_text,
        flags=re.I,
    )
    pos_rubrik = re.search(
        r"Tabel\s+\d+\.\s*(Rubrik|Panduan\s+Pengisian\s+Instrumen)",
        norm_text,
        flags=re.I,
    )

    cuts = [
        ("identitas", 0),
        ("cpl_cpmk", pos_cpl.start() if pos_cpl else None),
        ("deskripsi_bahan_kajian", pos_bahan.start() if pos_bahan else None),
        ("penilaian_referensi", pos_penilaian.start() if pos_penilaian else None),
        ("rencana_pembelajaran", pos_tahap.start() if pos_tahap else None),
        ("rubrik_lampiran", pos_rubrik.start() if pos_rubrik else None),
    ]
    valid_cuts = [(name, idx) for name, idx in cuts if idx is not None]
    valid_cuts.sort(key=lambda x: x[1])

    sections: Dict[str, str] = {}
    for i, (sec_name, start_idx) in enumerate(valid_cuts):
        end_idx = valid_cuts[i + 1][1] if i + 1 < len(valid_cuts) else len(norm_text)
        sec_text = norm_text[start_idx:end_idx].strip()
        if sec_text:
            sections[sec_name] = sec_text

    core_sections = [
        sections.get("identitas", ""),
        sections.get("cpl_cpmk", ""),
        sections.get("deskripsi_bahan_kajian", ""),
        sections.get("penilaian_referensi", ""),
        sections.get("rencana_pembelajaran", ""),
    ]
    core_text = "\n\n".join(s for s in core_sections if s).strip() or norm_text

    return {
        "kode_mk": kode_mk,
        "nama_mk": nama_mk,
        "semester": semester_int,
        "sks": sks_int,
        "jenis_mk": jenis_mk,
        "dosen_pengembang": dosen_pengembang,
        "kaprodi": kaprodi,
        "tahun_rps": str(tahun_rps),
        "version": version_tag,
        "revision_number": revision_num,
        "created_date": tanggal_dibuat or published_date,
        "published_date": published_date,
        "effective_date": effective_date,
        "effective_date_source": effective_date_source,
        "sections": sections,
        "core_text": core_text,
    }
