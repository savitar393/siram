"""Leksikon entitas korpus dan perencana query berbasis entitas (B4, Fase 5.2).

Masalah yang diselesaikan: pemecah klausa lama memecah query pada kata "dan" sehingga nama mata
kuliah seperti "Akuntansi Pengantar dan Pajak ..." ikut terpotong. Di sini query dipecah menurut
ENTITAS yang dikenali dari korpus (nama MK, prodi, kode MK), bukan menurut kata sambung.

Leksikon hanya membaca kolom identitas (``nama_mk``, ``prodi``, ``kode_mk``) dari
``corpus_structured.jsonl``; kolom lain (mis. dosen) tidak dimuat. Tidak membaca benchmark.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any, FrozenSet, List, Optional, Sequence, Set, Tuple

from siram.retrieval.query_filters import _default_extractor

MIN_COURSE_NAME_CHARS = 5
_SPACE = re.compile(r"\s+")
_CODE = re.compile(r"(?<![0-9])(\d{8,}(?:-\d+)?)(?![0-9])")
_LEVEL_BEFORE = re.compile(r"(?<!\w)(s1|s2|s3|d3|d4|sp1|sp2|profesi)\s+$", re.IGNORECASE)


def normalize_name(text: str) -> str:
    return _SPACE.sub(" ", str(text or "").casefold()).strip()


@dataclass(frozen=True)
class QueryEntity:
    kind: str  # "course" | "prodi" | "kode"
    value: str  # bentuk ternormalisasi
    surface: str  # teks asli di query (dipakai membentuk subquery)
    start: int
    end: int


@dataclass
class EntityLexicon:
    """Daftar nama MK dan kode MK korpus; nama prodi diambil dari taksonomi."""

    course_names: FrozenSet[str] = frozenset()
    codes: FrozenSet[str] = frozenset()

    @classmethod
    def from_corpus(cls, path: Path) -> "EntityLexicon":
        names: Set[str] = set()
        codes: Set[str] = set()
        with Path(path).open("r", encoding="utf-8") as handle:
            for line in handle:
                if not line.strip():
                    continue
                row = json.loads(line)
                name = normalize_name(row.get("nama_mk") or "")
                if len(name) >= MIN_COURSE_NAME_CHARS:
                    names.add(name)
                code = str(row.get("kode_mk") or "").strip()
                if code:
                    codes.add(code)
        return cls(frozenset(names), frozenset(codes))

    @property
    def empty(self) -> bool:
        return not self.course_names and not self.codes


@lru_cache(maxsize=4)
def load_lexicon(path: str) -> EntityLexicon:
    target = Path(path)
    if not target.exists():
        return EntityLexicon()
    return EntityLexicon.from_corpus(target)


def _word_boundary(text: str, start: int, end: int) -> bool:
    before = text[start - 1] if start > 0 else " "
    after = text[end] if end < len(text) else " "
    return not (before.isalnum() or before == "_") and not (after.isalnum() or after == "_")


def extract_entities(query: str, lexicon: Optional[EntityLexicon]) -> List[QueryEntity]:
    """Entitas yang disebut di query. Nama terpanjang didahulukan; satu teks hanya dihitung sekali."""
    text = _SPACE.sub(" ", str(query or "")).strip()
    lowered = text.casefold()
    if not lowered:
        return []
    extractor = _default_extractor()
    consumed: List[Tuple[int, int]] = []
    found: List[QueryEntity] = []
    # 1) Prodi lebih dulu: hanya sebutan yang punya isyarat jelas ("prodi X", "S1 X", "(FKIP)"), seperti
    #    filter query. Dengan begitu nama prodi yang kebetulan juga nama MK ("Fisika", "Kimia") tidak
    #    salah dikenali sebagai mata kuliah.
    for mention in extractor._prodi_mentions(lowered):
        start, end = mention["start"], mention["end"]
        if any(start < ce and end > cs for cs, ce in consumed):
            continue
        consumed.append((start, end))
        prefix = text[max(0, start - 8) : start]
        level = _LEVEL_BEFORE.search(prefix)
        surface_start = start - (len(prefix) - level.start()) if level else start
        found.append(QueryEntity("prodi", mention["key"], text[surface_start:end], start, end))
    # 2) Nama MK dari leksikon (nama yang identik dengan nama prodi sudah dibuang saat leksikon dibangun).
    if lexicon is not None:
        prodi_names = set(extractor.prodi_order)
        names = sorted(
            (n for n in lexicon.course_names if n in lowered and n not in prodi_names),
            key=lambda n: (-len(n), n),
        )
        for name in names:
            for match in re.finditer(re.escape(name), lowered):
                start, end = match.span()
                if not _word_boundary(lowered, start, end):
                    continue
                if any(start < ce and end > cs for cs, ce in consumed):
                    continue
                consumed.append((start, end))
                found.append(QueryEntity("course", name, text[start:end], start, end))
    for match in _CODE.finditer(text):
        code = match.group(1)
        if lexicon is not None and lexicon.codes and code not in lexicon.codes:
            continue
        found.append(QueryEntity("kode", code, code, match.start(), match.end()))
    found.sort(key=lambda e: e.start)
    return found


def entity_subqueries(query: str, entities: Sequence[QueryEntity], max_subqueries: int = 3) -> List[str]:
    """Query asli + satu subquery per entitas yang dibandingkan. Selalu mempertahankan query asli."""
    base = _SPACE.sub(" ", str(query or "")).strip()
    if not base:
        return []
    courses = [e for e in entities if e.kind == "course"]
    prodis = [e for e in entities if e.kind == "prodi"]
    subs: List[str] = [base]
    if len(courses) >= 2:
        suffix = f" prodi {prodis[0].surface}" if len(prodis) == 1 else ""
        for course in courses:
            subs.append(f"mata kuliah {course.surface}{suffix}")
    elif len(courses) == 1 and len(prodis) >= 2:
        for prodi in prodis:
            subs.append(f"mata kuliah {courses[0].surface} prodi {prodi.surface}")
    out: List[str] = []
    seen: Set[str] = set()
    for sub in subs:
        key = sub.casefold()
        if key not in seen:
            seen.add(key)
            out.append(sub)
    return out[: max(1, int(max_subqueries))]


def entity_coverage(entities: Sequence[QueryEntity], passages: Sequence[Any]) -> Tuple[float, int, int]:
    """Cakupan entitas query oleh passage: ``(rasio, n_tercakup, n_entitas)``. Tanpa entitas -> 1.0."""
    total = len(entities)
    if total == 0:
        return 1.0, 0, 0
    covered = 0
    for entity in entities:
        if entity.kind == "course":
            hit = any(normalize_name(getattr(p, "nama_mk", "")) == entity.value for p in passages)
        elif entity.kind == "prodi":
            hit = any(entity.value in normalize_name(getattr(p, "prodi", "")) for p in passages)
        else:
            hit = any(str(getattr(p, "kode_mk", "")) == entity.value for p in passages)
        covered += 1 if hit else 0
    return round(covered / total, 4), covered, total


# ------------------------------------------------------------------------ atribusi


@dataclass
class AttributionResult:
    ok: bool
    reason: str = ""
    mentioned_courses: List[str] = field(default_factory=list)
    mentioned_prodi: List[str] = field(default_factory=list)


def _acronym(name: str) -> str:
    words = [w for w in re.split(r"[^A-Za-z0-9]+", name) if w]
    if len(words) < 3:
        return ""
    return "".join(w[0] for w in words).upper()


def check_attribution(text: str, passage: Any, context_passages: Sequence[Any]) -> AttributionResult:
    """Apakah ``passage`` (sumber pendukung) milik mata kuliah/prodi yang disebut dalam ``text``?

    - Bila ``text`` menyebut nama MK (nama lengkap, atau singkatan huruf awal seperti PBO) dari salah
      satu passage konteks, passage pendukung harus MK yang disebut.
    - Bila ``text`` menyebut nama prodi (taksonomi), prodi passage pendukung harus memuat salah satunya.
    Tanpa sebutan entitas -> lolos. Ini murni pemeriksaan metadata (tanpa model).
    """
    source_name = normalize_name(getattr(passage, "nama_mk", ""))
    source_prodi = normalize_name(getattr(passage, "prodi", ""))
    lowered = normalize_name(text)
    original = str(text or "")

    mentioned: List[str] = []
    consumed: List[Tuple[int, int]] = []  # rentang nama MK; sebutan prodi di dalamnya diabaikan
    for ctx in context_passages:
        name = normalize_name(getattr(ctx, "nama_mk", ""))
        if not name or name in mentioned:
            continue
        found = (
            re.search(rf"(?<!\w){re.escape(name)}(?!\w)", lowered) if len(name) >= MIN_COURSE_NAME_CHARS else None
        )
        hit = bool(found)
        if found:
            consumed.append(found.span())
        if not hit:
            acro = _acronym(str(getattr(ctx, "nama_mk", "")))
            hit = bool(acro) and len(acro) >= 3 and re.search(rf"(?<![A-Za-z0-9]){acro}(?![A-Za-z0-9])", original)
        if hit:
            mentioned.append(name)
    if mentioned and source_name and source_name not in mentioned:
        return AttributionResult(False, "mata_kuliah", mentioned_courses=mentioned)

    extractor = _default_extractor()
    prodi_hits: List[str] = []
    for key in extractor.prodi_order:
        for match in re.finditer(rf"(?<!\w){re.escape(key)}(?!\w)", lowered):
            span = match.span()
            if any(span[0] < ce and span[1] > cs for cs, ce in consumed):
                continue
            consumed.append(span)
            prodi_hits.append(key)
    if prodi_hits and source_prodi and not any(k in source_prodi for k in prodi_hits):
        return AttributionResult(False, "prodi", mentioned_courses=mentioned, mentioned_prodi=prodi_hits)
    return AttributionResult(True, "", mentioned_courses=mentioned, mentioned_prodi=prodi_hits)
