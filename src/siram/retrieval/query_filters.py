"""Ekstraksi filter metadata murni dari teks query (patch P2).

Sebelumnya retrieval memakai `record["filters"]` dari benchmark. Nilai itu
diturunkan dari metadata dokumen gold, jadi memakainya membocorkan kunci jawaban
(mis. prodi yang benar) ke retriever. Modul ini menggantikannya: filter hanya
boleh berasal dari kata-kata yang ditulis user di query.

Prinsip: **presisi di atas cakupan**. Filter yang salah membuang dokumen gold
dari kandidat dan tidak bisa dipulihkan oleh reranker, sedangkan filter yang
tidak dipasang hanya membuat kandidat lebih ramai. Karena itu:

* prodi hanya dikenali bila ada isyarat (``prodi``, ``program studi``,
  ``jurusan``, token jenjang seperti ``S1``, kode fakultas dalam kurung, atau
  ``di <prodi>`` di akhir kalimat). Nama prodi yang kebetulan menjadi bagian
  nama mata kuliah ("Manajemen Perubahan", "Matematika Diskrit") diabaikan;
* lebih dari satu prodi atau fakultas, atau kata pembanding ("bandingkan",
  "perbedaan"), menghasilkan ``{}`` agar query lintas-prodi tidak terkunci;
* bila ragu hasilnya ``{}``.
"""

from __future__ import annotations

import json
import re
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Set, Tuple

TAXONOMY_VERSION = 1
DEFAULT_TAXONOMY_PATH = Path(__file__).resolve().parent / "taxonomy_v1_1.json"

# Kata yang menandakan query membandingkan beberapa entitas.
COMPARATIVE_RE = re.compile(
    r"(?<!\w)(?:bandingkan|dibandingkan|membandingkan|perbandingan|perbedaan|"
    r"persamaan|versus|vs)(?!\w)"
)
# Isyarat eksplisit bahwa kata sesudahnya adalah prodi.
PRODI_CUE_RE = re.compile(r"(?:prodi|program\s+studi|jurusan|studi)\s*[:\-]?\s*$")
# Isyarat lemah: hanya sah bila nama prodi menutup klausa ("... di Manajemen?").
WEAK_CUE_RE = re.compile(r"(?<!\w)(?:di|pada|untuk|dalam)\s*$")
CLAUSE_END_RE = re.compile(r"^\s*(?:[?.!,;:)]|$)")


def _squash(text: str) -> str:
    return " ".join(str(text).split())


def build_taxonomy(rows: Iterable[Mapping[str, Any]]) -> Dict[str, Any]:
    """Bangun taksonomi {fakultas, prodi, jenjang} dari baris korpus."""
    fakultas: Dict[str, str] = {}
    prodi: Dict[Tuple[str, str], Set[str]] = {}
    jenjang: Set[str] = set()
    for row in rows:
        kode = _squash(row.get("kode_fakultas") or "")
        nama_prodi = _squash(row.get("prodi") or "")
        level = _squash(row.get("jenjang") or "")
        if not kode or not nama_prodi:
            continue
        fakultas.setdefault(kode, _squash(row.get("fakultas") or ""))
        prodi.setdefault((kode, nama_prodi), set())
        if level:
            prodi[(kode, nama_prodi)].add(level)
            jenjang.add(level)
    return {
        "version": TAXONOMY_VERSION,
        "fakultas": [{"kode": k, "nama": fakultas[k]} for k in sorted(fakultas)],
        "prodi": [
            {"kode_fakultas": k, "prodi": p, "jenjang": sorted(levels)}
            for (k, p), levels in sorted(prodi.items())
        ],
        "jenjang": sorted(jenjang),
    }


def load_taxonomy(path: Optional[Path] = None) -> Dict[str, Any]:
    target = Path(path) if path else DEFAULT_TAXONOMY_PATH
    with target.open("r", encoding="utf-8") as fh:
        data = json.load(fh)
    if data.get("version") != TAXONOMY_VERSION:
        raise ValueError(f"Versi taksonomi tidak dikenali: {data.get('version')!r}")
    return data


class QueryFilterExtractor:
    """Ekstraktor filter berbasis taksonomi. Tidak membaca benchmark sama sekali."""

    def __init__(self, taxonomy: Mapping[str, Any], *, blank_on_comparative: bool = True) -> None:
        self.blank_on_comparative = blank_on_comparative
        self.fak_names: Dict[str, str] = {
            f["kode"]: f.get("nama", "") for f in taxonomy.get("fakultas", [])
        }
        # nama prodi (lower) -> {"name": nama asli, "entries": [(kode_fak, {jenjang})]}
        self.prodi: Dict[str, Dict[str, Any]] = {}
        for entry in taxonomy.get("prodi", []):
            key = entry["prodi"].lower()
            slot = self.prodi.setdefault(key, {"name": entry["prodi"], "entries": []})
            slot["entries"].append((entry["kode_fakultas"], set(entry.get("jenjang", []))))
        self.prodi_order: List[str] = sorted(self.prodi, key=lambda s: (-len(s), s))
        levels = sorted({lv for lv in taxonomy.get("jenjang", [])}, key=lambda s: (-len(s), s))
        self.levels = {lv.lower(): lv for lv in levels}
        level_alt = "|".join(re.escape(lv.lower()) for lv in levels) or r"(?!x)x"
        self.level_cue_re = re.compile(rf"(?<!\w)({level_alt})\s*$")
        self.fak_code_res = {
            code: re.compile(rf"(?<![A-Za-z0-9]){re.escape(code)}(?![A-Za-z0-9])")
            for code in self.fak_names
        }
        self.fak_name_to_code = {
            nama.lower(): code for code, nama in self.fak_names.items() if nama
        }

    # -- deteksi fakultas ---------------------------------------------------
    def _faculties(self, original: str, lowered: str) -> Set[str]:
        found: Set[str] = set()
        for code, pattern in self.fak_code_res.items():
            if pattern.search(original):
                found.add(code)
        for nama, code in self.fak_name_to_code.items():
            if re.search(rf"(?<!\w){re.escape(nama)}(?!\w)", lowered):
                found.add(code)
        return found

    # -- deteksi prodi ------------------------------------------------------
    def _prodi_mentions(self, lowered: str) -> List[Dict[str, Any]]:
        consumed: List[Tuple[int, int]] = []
        mentions: List[Dict[str, Any]] = []
        for key in self.prodi_order:
            for match in re.finditer(rf"(?<!\w){re.escape(key)}(?!\w)", lowered):
                start, end = match.span()
                if any(start < ce and end > cs for cs, ce in consumed):
                    continue
                consumed.append((start, end))
                cue = self._cue(lowered, start, end, key)
                if cue is not None:
                    mentions.append({"key": key, "start": start, "end": end, **cue})
        mentions.sort(key=lambda m: m["start"])
        return mentions

    def _cue(self, lowered: str, start: int, end: int, key: str) -> Optional[Dict[str, Any]]:
        """Kembalikan {"jenjang": str|None} bila ada isyarat, selain itu None."""
        prefix = lowered[max(0, start - 40) : start]
        suffix = lowered[end : end + 40]

        level_match = self.level_cue_re.search(prefix)
        if level_match:
            return {"jenjang": self.levels.get(level_match.group(1))}
        if PRODI_CUE_RE.search(prefix):
            return {"jenjang": None}
        codes = {code for code, _ in self.prodi[key]["entries"]}
        for code in codes:
            if re.match(rf"^\s*\(\s*{re.escape(code.lower())}\s*\)", suffix):
                return {"jenjang": None}
        if WEAK_CUE_RE.search(prefix) and CLAUSE_END_RE.match(suffix):
            return {"jenjang": None}
        return None

    # -- API utama ----------------------------------------------------------
    def extract(self, query: str) -> Dict[str, Any]:
        original = _squash(query)
        lowered = original.lower()
        if not lowered:
            return {}
        if self.blank_on_comparative and COMPARATIVE_RE.search(lowered):
            return {}

        faculties = self._faculties(original, lowered)
        mentions = self._prodi_mentions(lowered)
        names = {m["key"] for m in mentions}

        if len(faculties) > 1 or len(names) > 1:
            return {}

        if not names:
            return {"kode_fakultas": next(iter(faculties))} if faculties else {}

        key = next(iter(names))
        slot = self.prodi[key]
        candidates = [(code, levels) for code, levels in slot["entries"]]
        if faculties:
            wanted = next(iter(faculties))
            candidates = [c for c in candidates if c[0] == wanted]
            if not candidates:  # prodi tidak ada di fakultas yang disebut
                return {}

        result: Dict[str, Any] = {}
        codes = {code for code, _ in candidates}
        if len(codes) == 1:
            result["kode_fakultas"] = next(iter(codes))
        result["prodi"] = slot["name"]

        level = next((m["jenjang"] for m in mentions if m["jenjang"]), None)
        if level and any(level in levels for _, levels in candidates):
            result["jenjang"] = level
        return result


@lru_cache(maxsize=1)
def _default_extractor() -> QueryFilterExtractor:
    return QueryFilterExtractor(load_taxonomy())


def extract_query_filters(
    query: str,
    taxonomy: Optional[Mapping[str, Any]] = None,
    *,
    blank_on_comparative: bool = True,
) -> Dict[str, Any]:
    """Filter metadata ({kode_fakultas, prodi, jenjang}) dari teks query saja.

    Mengembalikan ``{}`` bila tidak ada isyarat yang jelas, bila ada lebih dari
    satu prodi/fakultas, atau bila query berupa perbandingan.
    """
    if taxonomy is None and blank_on_comparative:
        return _default_extractor().extract(query)
    extractor = QueryFilterExtractor(
        taxonomy if taxonomy is not None else load_taxonomy(),
        blank_on_comparative=blank_on_comparative,
    )
    return extractor.extract(query)


def resolve_query_filters(query: str, *, enabled: bool = True) -> Optional[Dict[str, Any]]:
    """Filter siap pakai untuk retriever: ``None`` bila mati atau tidak ada isyarat.

    Satu-satunya pintu masuk filter metadata di jalur retrieval/generation. Tidak
    menerima record benchmark, sehingga `record["filters"]` tidak bisa bocor.
    """
    if not enabled:
        return None
    return extract_query_filters(query) or None
