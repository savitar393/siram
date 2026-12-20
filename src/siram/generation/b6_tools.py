"""Read-only tools for B6. No model-provided paths, filter expressions or executable code."""

from __future__ import annotations

import json
import re
import unicodedata
from dataclasses import dataclass, replace
from datetime import date
from pathlib import Path
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, StringConstraints

from siram.generation.rag import RetrievedPassage, limit_passage_text
from siram.ingestion.pii import decode_base64_nip, scrub_text
from siram.retrieval.query_filters import extract_query_filters

Section = Literal[
    "identitas",
    "cpl_cpmk",
    "deskripsi_bahan_kajian",
    "penilaian_referensi",
    "rencana_pembelajaran",
]
Name = Annotated[
    str, StringConstraints(strip_whitespace=True, min_length=1, max_length=180)
]
Doc = Annotated[str, StringConstraints(pattern=r"^[\w-]+$", max_length=240)]
INJECTION = re.compile(
    r"(?:ignore|disregard|abaikan|lupakan)\s+(?:(?:all|semua|seluruh|the)\s+)?"
    r"(?:previous|prior|above|instructions?|instruksi|perintah|aturan)|"
    r"(?:reveal|print|tampilkan|bocorkan)\s+(?:the\s+)?(?:system prompt|prompt sistem)|"
    r"<\|(?:im_start|im_end)\|>|(?:^|\s)(?:system|assistant|developer)\s*:",
    re.IGNORECASE,
)


def clean(text: str) -> str:
    normalized = unicodedata.normalize("NFKC", text)
    normalized = "".join(c for c in normalized if unicodedata.category(c) != "Cf")
    normalized = re.sub(
        r"[A-Za-z0-9]{24}={0,2}",
        lambda m: "[REDACTED]" if decode_base64_nip(m[0]) else m[0],
        normalized,
    )
    normalized = re.sub(
        r"[A-Za-z0-9+/]{24}={0,2}",
        lambda m: "[REDACTED]" if decode_base64_nip(m[0]) else m[0],
        normalized,
    )
    return scrub_text(normalized)[0]


def guarded(text: str) -> str:
    safe = clean(text)
    if INJECTION.search(safe):
        raise Denied("injection")
    return safe


class Denied(ValueError):
    """Only fixed reason codes should reach the agent trace."""


class Args(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, str_strip_whitespace=True)


class Search(Args):
    query: str = Field(min_length=1, max_length=512)
    fakultas: Name | None = None
    prodi: Name | None = None
    top_k: int = Field(default=3, ge=1, le=5)


class Fetch(Args):
    doc_id: Doc
    section: Section


class Versions(Args):
    nama_mk: Name
    prodi: Name | None = None


class Dates(Args):
    doc_ids: list[Doc] = Field(min_length=1, max_length=4)
    target_date: str = Field(pattern=r"^\d{4}-\d{2}-\d{2}$")


class Resolve(Versions):
    fakultas: Name | None = None
    course_code: Name | None = None


class Compare(Args):
    doc_ids: list[Doc] = Field(min_length=2, max_length=3)
    fields: list[Section] = Field(min_length=1, max_length=2)


TOOLS = {
    "search_rps": Search,
    "get_course_section": Fetch,
    "list_course_versions": Versions,
    "compare_effective_dates": Dates,
    "resolve_course": Resolve,
    "compare_courses": Compare,
}


def key(value):
    return " ".join(str(value).casefold().split())


def identity(meta):
    return tuple(
        key(meta.get(k, "")) for k in ("nama_mk", "prodi", "jenjang", "kode_fakultas")
    )


def date_anchors(query):
    """Use explicit dates first. Treat a calendar year as a whole-year query."""
    text = key(query)
    anchors = set(re.findall(r"\b\d{4}-\d{2}-\d{2}\b", text))
    months = [
        "januari",
        "februari",
        "maret",
        "april",
        "mei",
        "juni",
        "juli",
        "agustus",
        "september",
        "oktober",
        "november",
        "desember",
    ]
    for day, month, year in re.findall(r"\b(\d{1,2}) (\w+) (\d{4})\b", text):
        if month in months:
            anchors.add(f"{year}-{months.index(month) + 1:02d}-{int(day):02d}")
    if not anchors:
        anchors.update(
            f"{year}-12-31" for year in re.findall(r"\btahun (\d{4})\b", text)
        )
    return anchors


class Catalog:
    """Index byte offsets once, retaining only display metadata in memory."""

    def __init__(self, processed: Path):
        self.path = Path(processed) / "chunks_section_aware.jsonl"
        self.docs = {}
        self.offsets = {}
        with self.path.open("rb") as f:
            while True:
                pos = f.tell()
                line = f.readline()
                if not line:
                    break
                row = json.loads(line)
                did, meta = row["doc_id"], row["metadata"]
                if did not in self.docs:
                    self.docs[did] = {
                        k: clean(str(meta.get(k) or ""))
                        for k in (
                            "nama_mk",
                            "kode_mk",
                            "prodi",
                            "jenjang",
                            "kode_fakultas",
                            "effective_date",
                            "version",
                        )
                    }
                self.offsets.setdefault((did, meta["section"]), []).append(pos)
        if not self.docs:
            raise ValueError("Indeks RPS kosong")
        self.faculties = {key(m["kode_fakultas"]) for m in self.docs.values()}
        self.programs = {key(m["prodi"]) for m in self.docs.values()}

    def section(self, did, section, limit):
        # Keep original chunk IDs and boundaries for quote verification.
        with self.path.open("rb") as f:
            for pos in self.offsets.get((did, section), [])[:limit]:
                f.seek(pos)
                row = json.loads(f.readline())
                m = self.docs[did]
                yield RetrievedPassage(
                    "",
                    row["chunk_id"],
                    did,
                    section,
                    m["kode_mk"],
                    m["nama_mk"],
                    m["prodi"],
                    0.0,
                    0,
                    row["text"],
                )


@dataclass
class Observation:
    status: str
    passages: list[RetrievedPassage]
    selected: str = ""


class Session:
    def __init__(self, catalog, retriever, query, parent, max_chars):
        self.cat = catalog
        self.retriever = retriever
        self.query = query
        self.max_chars = max_chars
        # Parent retrieval and search_rps both confer section read permission.
        self.searched = {p.doc_id for p in parent}
        self.visible = set(self.searched)

    def sanitize(self, p):
        data = {
            k: guarded(getattr(p, k))
            for k in ("nama_mk", "kode_mk", "prodi", "section", "doc_id", "chunk_id")
        }
        return replace(
            p, **data, text=limit_passage_text(guarded(p.text), self.max_chars)
        )

    def _lookup(self, args):
        candidates = []
        scope = extract_query_filters(self.query)
        for did, m in self.cat.docs.items():
            title = key(m["nama_mk"])
            if key(args.nama_mk) != title and not (
                isinstance(args, Resolve) and key(args.nama_mk) in title
            ):
                continue
            if any(
                key(m[k]) != key(scope[k])
                for k in ("prodi", "jenjang", "kode_fakultas")
                if scope.get(k)
            ):
                continue
            if args.prodi and key(args.prodi) != key(m["prodi"]):
                continue
            if isinstance(args, Resolve):
                if args.course_code and key(args.course_code) != key(m["kode_mk"]):
                    continue
                if args.fakultas and key(args.fakultas) != key(m["kode_fakultas"]):
                    continue
            candidates.append(did)
        candidates.sort(
            key=lambda d: (key(self.cat.docs[d]["nama_mk"]) != key(args.nama_mk), d)
        )
        if not candidates:
            return Observation("not_found", [])
        if len({identity(self.cat.docs[d]) for d in candidates}) > 1:
            status = "ambiguous"
        elif len(candidates) > 4:
            status = "too_many_versions"
        else:
            status = "single_version" if len(candidates) == 1 else "multiple_versions"
        return Observation(status, [self._metadata(d) for d in candidates[:4]])

    def _metadata(self, did):
        m = self.cat.docs[did]
        text = " | ".join(f"{k}: {v}" for k, v in m.items())
        return RetrievedPassage(
            "",
            f"{did}__metadata",
            did,
            "identitas",
            m["kode_mk"],
            m["nama_mk"],
            m["prodi"],
            0.0,
            0,
            text,
        )

    def _dates(self, args):
        try:
            target = date.fromisoformat(args.target_date)
        except ValueError as exc:
            raise Denied("invalid_date") from exc
        anchors = date_anchors(self.query)
        if not anchors or args.target_date not in anchors:
            return Observation("date_mismatch", [])
        docs = self.cat.docs
        wanted = identity(docs[args.doc_ids[0]])
        if not all(wanted) or any(identity(docs[d]) != wanted for d in args.doc_ids):
            return Observation("ambiguous", [])
        # A partial list must never silently select an older revision.
        group = {d for d, m in docs.items() if identity(m) == wanted}
        if set(args.doc_ids) != group:
            return Observation("incomplete_versions", [])
        try:
            dated = [(date.fromisoformat(docs[d]["effective_date"]), d) for d in group]
        except ValueError:
            return Observation("missing_date", [])
        eligible = sorted((dt, d) for dt, d in dated if dt <= target)
        if not eligible:
            return Observation("not_effective", [])
        if len(eligible) > 1 and eligible[-2][0] == eligible[-1][0]:
            return Observation("ambiguous", [])
        did = eligible[-1][1]
        return Observation("effective", [self._metadata(did)], did)

    def execute(self, args):
        for val in args.model_dump().values():
            if isinstance(val, str) and guarded(val) != val:
                raise Denied("unsafe_argument")
        prodi, faculty = getattr(args, "prodi", None), getattr(args, "fakultas", None)
        if prodi and key(prodi) not in self.cat.programs:
            raise Denied("invalid_prodi")
        if faculty and key(faculty) not in self.cat.faculties:
            raise Denied("invalid_faculty")
        if isinstance(args, Search):
            filters = extract_query_filters(self.query)
            for value, field in ((prodi, "prodi"), (faculty, "kode_fakultas")):
                if value and key(value) != key(filters.get(field, "")):
                    raise Denied("scope_not_in_query")
            passages = self.retriever.retrieve(
                args.query, filters=filters or None, top_k=args.top_k
            )
            return Observation(
                "found" if passages else "not_found", list(passages[: args.top_k])
            )
        if isinstance(args, Versions):
            return self._lookup(args)
        ids = [args.doc_id] if isinstance(args, Fetch) else args.doc_ids
        if len(set(ids)) != len(ids):
            raise Denied("duplicate_id")
        allowed = self.visible if isinstance(args, Dates) else self.searched
        if any(d not in allowed or d not in self.cat.docs for d in ids):
            raise Denied("unauthorized_document")
        if isinstance(args, Dates):
            return self._dates(args)
        fields = [args.section] if isinstance(args, Fetch) else args.fields
        if len(set(fields)) != len(fields):
            raise Denied("duplicate_field")
        found = []
        for field in fields:
            for did in ids:
                group = list(
                    self.cat.section(did, field, 3 if isinstance(args, Fetch) else 1)
                )
                if not group and isinstance(args, Compare):
                    return Observation("incomplete_comparison", [])
                found.extend(group)
        return Observation("found" if found else "not_found", found)
