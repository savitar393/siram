"""Pemindaian direktori dataset RPS dan normalisasi nama fakultas/prodi UNS."""

from __future__ import annotations

import json
import re
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Dict, Tuple

import pandas as pd

FAKULTAS_CANONICAL_MAP: Dict[str, Tuple[str, str]] = {
    "FAPERTA": ("FAPERTA", "FAKULTAS PERTANIAN"),
    "FP": ("FAPERTA", "FAKULTAS PERTANIAN"),
    "FAKULTAS_PERTANIAN": ("FAPERTA", "FAKULTAS PERTANIAN"),
    "FAKULTAS PERTANIAN": ("FAPERTA", "FAKULTAS PERTANIAN"),
    "FATISDA": ("FATISDA", "FAKULTAS TEKNOLOGI INFORMASI DAN SAINS DATA"),
    "FAKULTAS_TEKNOLOGI_INFORMASI_DAN_SAINS_DATA": (
        "FATISDA",
        "FAKULTAS TEKNOLOGI INFORMASI DAN SAINS DATA",
    ),
    "FEB": ("FEB", "FAKULTAS EKONOMI DAN BISNIS"),
    "FAKULTAS_EKONOMI_DAN_BISNIS": ("FEB", "FAKULTAS EKONOMI DAN BISNIS"),
    "FH": ("FH", "FAKULTAS HUKUM"),
    "FAKULTAS_HUKUM": ("FH", "FAKULTAS HUKUM"),
    "FIB": ("FIB", "FAKULTAS ILMU BUDAYA"),
    "FAKULTAS_ILMU_BUDAYA": ("FIB", "FAKULTAS ILMU BUDAYA"),
    "FK": ("FK", "FAKULTAS KEDOKTERAN"),
    "FAKULTAS_KEDOKTERAN": ("FK", "FAKULTAS KEDOKTERAN"),
    "FAKULTAS KEDOKTERAN": ("FK", "FAKULTAS KEDOKTERAN"),
    "FKIP": ("FKIP", "FAKULTAS KEGURUAN DAN ILMU PENDIDIKAN"),
    "FAKULTAS_KEGURUAN_DAN_ILMU_PENDIDIKAN": (
        "FKIP",
        "FAKULTAS KEGURUAN DAN ILMU PENDIDIKAN",
    ),
    "FMIPA": ("FMIPA", "FAKULTAS MATEMATIKA DAN ILMU PENGETAHUAN ALAM"),
    "FAKULTAS_MATEMATIKA_DAN_ILMU_PENGETAHUAN_ALAM": (
        "FMIPA",
        "FAKULTAS MATEMATIKA DAN ILMU PENGETAHUAN ALAM",
    ),
    "FAKULTAS MATEMATIKA DAN ILMU PENGETAHUAN ALAM": (
        "FMIPA",
        "FAKULTAS MATEMATIKA DAN ILMU PENGETAHUAN ALAM",
    ),
    "FSRD": ("FSRD", "FAKULTAS SENI RUPA DAN DESAIN"),
    "FAKULTAS_SENI_RUPA_DAN_DESAIN": ("FSRD", "FAKULTAS SENI RUPA DAN DESAIN"),
    "FT": ("FT", "FAKULTAS TEKNIK"),
    "FAKULTAS_TEKNIK": ("FT", "FAKULTAS TEKNIK"),
    "FAKULTAS TEKNIK": ("FT", "FAKULTAS TEKNIK"),
    "SV": ("SV", "SEKOLAH VOKASI"),
    "SEKOLAH_VOKASI": ("SV", "SEKOLAH VOKASI"),
    "FAKULTAS_SEKOLAH_VOKASI": ("SV", "SEKOLAH VOKASI"),
    "FISIP": ("FISIP", "FAKULTAS ILMU SOSIAL DAN POLITIK"),
    "FKOR": ("FKOR", "FAKULTAS KEOLAHRAGAAN"),
    "FPSI": ("FPSI", "FAKULTAS PSIKOLOGI"),
    "FAPET": ("FAPET", "FAKULTAS PETERNAKAN"),
    "SPS": ("SPS", "SEKOLAH PASCASARJANA"),
}

SCAN_COLUMNS = [
    "kode_fakultas",
    "fakultas",
    "prodi_folder",
    "prodi",
    "jenjang",
    "kode_mk_hint",
    "nama_mk_hint",
    "sks_hint",
    "semester_hint",
    "tahun_hint",
    "terakhir_diubah_hint",
    "s3_key",
    "url_detail_mk",
    "file_name",
    "local_pdf_path",
    "resolved_pdf_path",
    "file_size_kb",
    "file_mtime",
]

SUPPORTED_DOC_EXTENSIONS = {".pdf", ".txt", ".md", ".json"}
_JENJANG_PATTERN = r"s1|s2|s3|d1|d2|d3|d4|profesi|sp1|sp2"


def _normalize_jenjang_token(raw_jenjang: str) -> str:
    upper = raw_jenjang.upper()
    if upper == "PROFESI":
        return "Profesi"
    if upper in ("SP1", "SP2"):
        return upper.capitalize()
    return upper


def normalize_fakultas_folder(folder_name: str) -> Tuple[str, str]:
    """Petakan nama folder fakultas menjadi (kode_fakultas, nama_resmi_fakultas)."""
    key = folder_name.strip().upper()
    if key in FAKULTAS_CANONICAL_MAP:
        return FAKULTAS_CANONICAL_MAP[key]
    key_underscore = re.sub(r"[\s\-]+", "_", key)
    if key_underscore in FAKULTAS_CANONICAL_MAP:
        return FAKULTAS_CANONICAL_MAP[key_underscore]
    return key, folder_name.replace("_", " ").replace("-", " ").upper()


def parse_prodi_folder(folder_name: str, kode_fakultas: str) -> Tuple[str, str]:
    """Ekstrak (jenjang, nama_prodi) dari beragam format nama folder prodi UNS."""
    raw = folder_name.strip()
    m_prefix = re.match(rf"^({_JENJANG_PATTERN})[\-_\s]+(.+)$", raw, flags=re.I)
    m_suffix = re.match(rf"^(.+?)[\-_\s]+({_JENJANG_PATTERN})$", raw, flags=re.I)

    if m_prefix:
        jenjang = _normalize_jenjang_token(m_prefix.group(1))
        rest = m_prefix.group(2)
    elif m_suffix:
        jenjang = _normalize_jenjang_token(m_suffix.group(2))
        rest = m_suffix.group(1)
    else:
        jenjang = "D3/D4" if kode_fakultas == "SV" else "S1"
        rest = raw

    if ("-" in rest or "_" in rest) and " " not in rest:
        words = re.split(r"[\-_]+", rest)
        lowercase_conj = {"dan", "di", "ke", "dari", "untuk", "pada"}
        acronyms = {"PSDKU", "TI", "SD", "K3"}
        formatted_words = [
            w.lower()
            if (idx > 0 and w.lower() in lowercase_conj)
            else (w.upper() if w.upper() in acronyms else w.capitalize())
            for idx, w in enumerate(words)
            if w
        ]
        prodi_clean = " ".join(formatted_words)
    elif rest.islower():
        prodi_clean = rest.title()
    else:
        prodi_clean = rest.strip()

    return jenjang, prodi_clean


def scan_dataset_directory(dataset_dir: Path, verbose: bool = True) -> pd.DataFrame:
    """Memindai semua file dokumen RPS (.pdf, .txt, .md, .json) di dalam struktur dataset/<FAKULTAS>/<PRODI>/."""
    dataset_path = Path(dataset_dir)
    if not dataset_path.exists():
        if verbose:
            print(f"[PERINGATAN] Direktori '{dataset_path.resolve()}' tidak ditemukan.")
            print(f"Working directory saat ini: {Path.cwd()}")
        return pd.DataFrame(columns=SCAN_COLUMNS)

    manifest_lookup: Dict[str, dict] = {}
    manifest_jsonl = dataset_path / "manifest.jsonl"
    if manifest_jsonl.exists():
        with manifest_jsonl.open("r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    rec = json.loads(line)
                    lp = rec.get("local_pdf_path", "")
                    if lp:
                        manifest_lookup[Path(lp).name] = rec

    all_files_in_dir = [p for p in dataset_path.rglob("*") if p.is_file()]
    ext_counts = Counter(p.suffix.lower() for p in all_files_in_dir)
    if verbose and ext_counts:
        print(f"Ekstensi file yang ditemukan di '{dataset_path}': {dict(ext_counts)}")

    doc_files = sorted(
        p
        for p in all_files_in_dir
        if p.suffix.lower() in SUPPORTED_DOC_EXTENSIONS
        and p.name.lower() not in ("manifest.json", "manifest.jsonl")
    )

    records = []
    for doc_path in doc_files:
        stat = doc_path.stat()
        if stat.st_size <= 100:
            continue
        rel_parts = doc_path.relative_to(dataset_path).parts
        if len(rel_parts) >= 3:
            fak_folder = rel_parts[0]
            prodi_folder = rel_parts[1]
        elif len(rel_parts) == 2:
            fak_folder = rel_parts[0]
            prodi_folder = "Umum"
        else:
            fak_folder = "UNS"
            prodi_folder = "Umum"

        kode_fak, nama_fak = normalize_fakultas_folder(fak_folder)
        jenjang, prodi_name = parse_prodi_folder(prodi_folder, kode_fak)
        m_info = manifest_lookup.get(doc_path.name, {})

        # Simpan path relatif terhadap dataset root agar hash corpus/chunk stabil
        # lintas mesin. Path absolut tetap tersedia di resolved_pdf_path untuk I/O.
        try:
            local_pdf_path = doc_path.relative_to(dataset_path).as_posix()
        except ValueError:
            local_pdf_path = doc_path.as_posix()

        records.append(
            {
                "kode_fakultas": kode_fak,
                "fakultas": m_info.get("fakultas") or nama_fak,
                "prodi_folder": prodi_folder,
                "prodi": m_info.get("prodi") or prodi_name,
                "jenjang": m_info.get("jenjang") or jenjang,
                "kode_mk_hint": str(m_info.get("kode_mk") or ""),
                "nama_mk_hint": str(m_info.get("nama_mk") or ""),
                "sks_hint": str(m_info.get("sks") or ""),
                "semester_hint": str(m_info.get("semester") or ""),
                "tahun_hint": str(m_info.get("tahun_rps") or ""),
                "terakhir_diubah_hint": str(m_info.get("terakhir_diubah") or ""),
                "s3_key": str(m_info.get("s3_key") or ""),
                "url_detail_mk": str(m_info.get("url_detail_mk") or ""),
                "file_name": doc_path.name,
                "local_pdf_path": local_pdf_path,
                "resolved_pdf_path": str(doc_path.resolve()),
                "file_size_kb": round(stat.st_size / 1024.0, 1),
                "file_mtime": datetime.fromtimestamp(stat.st_mtime).strftime("%Y-%m-%d"),
            }
        )

    if not records:
        return pd.DataFrame(columns=SCAN_COLUMNS)
    return pd.DataFrame(records)


def select_stratified_sample(
    df: pd.DataFrame,
    use_sample: bool = True,
    sample_size: int = 50,
    seed: int = 42,
) -> pd.DataFrame:
    """Ambil sampel berstrata proporsional lintas kode_fakultas dan prodi tanpa duplikasi."""
    if df.empty or not use_sample or sample_size >= len(df):
        return df.copy().reset_index(drop=True)

    sampled_parts = []
    for _, grp in df.groupby(["kode_fakultas", "prodi"], sort=True):
        n_take = max(1, int(round(len(grp) / len(df) * sample_size)))
        sampled_parts.append(grp.sample(n=min(len(grp), n_take), random_state=seed))

    df_sampled = pd.concat(sampled_parts, ignore_index=False)
    if len(df_sampled) > sample_size:
        df_sampled = df_sampled.sample(n=sample_size, random_state=seed)
    elif len(df_sampled) < sample_size:
        rem = df.drop(index=df_sampled.index, errors="ignore")
        if not rem.empty:
            extra = rem.sample(n=min(len(rem), sample_size - len(df_sampled)), random_state=seed)
            df_sampled = pd.concat([df_sampled, extra], ignore_index=False)

    return df_sampled.reset_index(drop=True)
