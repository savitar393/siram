"""Few-shot untuk B1-B5 (spec: few-shot hanya dari split train/dev).

Dua jalur:

* **Set tetap ``fewshot_v1`` (patch P5, dipakai prompt B1 v2 dan B2-B5 v3).** Empat contoh
  dari split ``train`` saja, satu per slice (easy, multi_hop, temporal_conflict,
  unanswerable), disimpan sebagai berkas JSON berversi. B2-B5 memakai query yang sama dengan
  passage asli berheader dan sitasi; B1 memakai query yang sama tanpa konteks. Set divalidasi
  oleh :func:`validate_fewshot_set` (train saja, tanpa irisan dokumen dengan dev/test, kutipan
  verbatim, ``valid_time`` konsisten, tanpa PII).
* **Jalur lama (pool acak per run)** untuk prompt ``b1_structured@v1`` agar hasil lama tetap
  bisa dirujuk. Pool kini hanya ``train``: ``dev`` dipakai memilih konfigurasi sehingga tidak
  boleh menjadi sumber contoh.

Kedua jalur menegakkan: contoh tidak berasal dari split yang dievaluasi maupun ``test``, dan
query/gold item held-out tidak boleh muncul di prompt.
"""

from __future__ import annotations

import hashlib
import json
import random
import re
from collections import Counter
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Set, Tuple

from siram.generation.config import DEFAULT_MAX_CHARS_PER_PASSAGE, split_path
from siram.generation.rag import RetrievedPassage, build_context, rewrite_citations
from siram.generation.schema import coerce_output
from siram.io_utils import read_jsonl

# P5: dev dipakai memilih konfigurasi, jadi tidak boleh menjadi sumber contoh.
ALLOWED_FEWSHOT_SPLITS = ("train",)
FEWSHOT_V1_PATH = Path(__file__).resolve().parent / "fewshot_v1.json"
FEWSHOT_SETS: Dict[str, Path] = {"fewshot_v1": FEWSHOT_V1_PATH}
REQUIRED_SLICES = ("easy", "multi_hop", "temporal_conflict", "unanswerable")
CONTRACT_KEY_ORDER = ("answer", "claims", "citations", "valid_time", "verdict", "abstain_reason")
VALID_TIME_FORMAT = re.compile(r"^(\d{4}-v\d+), efektif (\d{4}-\d{2}-\d{2})$")


def normalize_ws(text: Any) -> str:
    return " ".join(str(text or "").split())


class FewShotLeakageError(ValueError):
    """Prompt few-shot memuat item/gold dari split yang dievaluasi."""


class FewShotSetError(FewShotLeakageError):
    """Set few-shot tetap melanggar aturan (kebocoran, kutipan tak verbatim, dsb.)."""


def load_split_records(benchmark_dir: Path, split: str) -> List[Dict[str, Any]]:
    path = split_path(Path(benchmark_dir), split)
    if not path.exists():
        raise FileNotFoundError(
            f"Split '{split}' tidak ditemukan di '{path}'. Jalankan `siram benchmark lock` lebih dulu."
        )
    return read_jsonl(path)


def load_fewshot_pool(
    benchmark_dir: Path,
    heldout_split: str = "test",
    allowed_splits: Sequence[str] = ALLOWED_FEWSHOT_SPLITS,
) -> List[Dict[str, Any]]:
    """Kumpulkan record dari split yang boleh dipakai sebagai few-shot.

    ``heldout_split`` selalu dikeluarkan, dan ``test`` tidak pernah dipakai.
    """
    pool: List[Dict[str, Any]] = []
    for split in allowed_splits:
        if split == heldout_split or split == "test":
            continue
        pool.extend(load_split_records(Path(benchmark_dir), split))
    return pool


def _to_example(record: Dict[str, Any]) -> Dict[str, Any]:
    """Ubah record benchmark menjadi contoh (query, output kontrak)."""
    answerability = str(record.get("answerability", "")).strip().lower()
    gold = str(record.get("gold_answer", "")).strip()
    query = str(record.get("query", "")).strip()

    if answerability == "unanswerable":
        reason = gold or "tidak ada bukti pada korpus RPS yang tersedia"
        # buang prefiks "Abstain." agar contoh tidak meniru kata kunci tertentu
        reason = reason.replace("Abstain.", "").strip() or "tidak ada bukti pada korpus RPS"
        output = {
            "answer": "",
            "claims": [],
            "citations": [],
            "valid_time": "",
            "verdict": "unknown",
            "abstain_reason": reason[:400],
        }
    else:
        output = {
            "answer": gold[:600],
            "claims": [],
            "citations": [],
            "valid_time": "",
            "verdict": "unknown",  # tanpa passage, jawaban tidak boleh diklaim supported
            "abstain_reason": "",
        }
    return {
        "query_id": record.get("query_id", ""),
        "slice": record.get("slice", ""),
        "answerability": answerability,
        "query": query,
        "output": output,
    }


def select_examples(
    pool: Sequence[Dict[str, Any]],
    k: int = 6,
    seed: int = 42,
    min_unanswerable: int = 2,
) -> List[Dict[str, Any]]:
    """Pilih ``k`` contoh berstrata per slice, dengan jaminan ada kasus abstain."""
    if k <= 0:
        return []
    usable = [r for r in pool if str(r.get("query", "")).strip()]
    if not usable:
        return []

    rng = random.Random(seed)
    by_slice: Dict[str, List[Dict[str, Any]]] = {}
    for record in usable:
        by_slice.setdefault(str(record.get("slice", "")), []).append(record)
    for records in by_slice.values():
        rng.shuffle(records)

    selected: List[Dict[str, Any]] = []
    seen: Set[str] = set()

    def take(record: Dict[str, Any]) -> None:
        key = str(record.get("query_id", ""))
        if key in seen:
            return
        seen.add(key)
        selected.append(record)

    # 1) pastikan ada contoh abstain (unanswerable)
    unanswerable = [r for r in usable if str(r.get("answerability", "")).lower() == "unanswerable"]
    rng.shuffle(unanswerable)
    for record in unanswerable[:max(0, min(min_unanswerable, k))]:
        take(record)

    # 2) putaran round-robin per slice
    slices = sorted(by_slice)
    while len(selected) < k and slices:
        for slice_name in list(slices):
            bucket = by_slice[slice_name]
            while bucket and str(bucket[0].get("query_id", "")) in seen:
                bucket.pop(0)
            if not bucket:
                slices.remove(slice_name)
                continue
            take(bucket.pop(0))
            if len(selected) >= k:
                break

    return [_to_example(record) for record in selected[:k]]


def _normalized_text(value: str) -> str:
    return " ".join(str(value or "").lower().split())


def assert_no_leakage(
    examples: Sequence[Dict[str, Any]],
    heldout_records: Sequence[Dict[str, Any]],
) -> None:
    """Pastikan contoh few-shot tidak memuat query/gold item held-out."""
    heldout_ids = {str(r.get("query_id", "")) for r in heldout_records if r.get("query_id")}
    heldout_queries = {_normalized_text(r.get("query", "")) for r in heldout_records if r.get("query")}
    heldout_gold = {
        _normalized_text(r.get("gold_answer", ""))
        for r in heldout_records
        if _normalized_text(r.get("gold_answer", ""))
    }

    problems: List[str] = []
    for example in examples:
        qid = str(example.get("query_id", ""))
        if qid and qid in heldout_ids:
            problems.append(f"contoh memakai query_id held-out: {qid}")
        query_norm = _normalized_text(example.get("query", ""))
        if query_norm and query_norm in heldout_queries:
            problems.append(f"contoh memakai teks query held-out: {qid or query_norm[:40]}")
        output = example.get("output") or {}
        for field_name in ("answer", "abstain_reason"):
            text = _normalized_text(output.get(field_name, ""))
            if text and len(text) >= 40 and text in heldout_gold:
                problems.append(
                    f"output contoh memuat gold held-out pada field '{field_name}' ({qid or 'tanpa qid'})"
                )
    if problems:
        raise FewShotLeakageError("Kebocoran few-shot terdeteksi:\n- " + "\n- ".join(problems))


def build_fewshot_examples(
    benchmark_dir: Path,
    heldout_split: str = "test",
    k: int = 6,
    seed: int = 42,
    min_unanswerable: int = 2,
) -> List[Dict[str, Any]]:
    """Pipeline lengkap: muat pool -> pilih contoh -> verifikasi anti-bocor."""
    pool = load_fewshot_pool(benchmark_dir, heldout_split=heldout_split)
    examples = select_examples(pool, k=k, seed=seed, min_unanswerable=min_unanswerable)
    heldout = load_split_records(Path(benchmark_dir), heldout_split)
    assert_no_leakage(examples, heldout)
    return examples


def describe_examples(examples: Sequence[Dict[str, Any]]) -> List[Dict[str, str]]:
    """Ringkasan contoh untuk manifest (tanpa isi jawaban penuh)."""
    return [
        {
            "query_id": str(ex.get("query_id", "")),
            "slice": str(ex.get("slice", "")),
            "answerability": str(ex.get("answerability", "")),
            "query": str(ex.get("query", ""))[:120],
        }
        for ex in examples
    ]


# ---------------------------------------------------------------------------
# Set tetap (fewshot_v1)
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class FewShotSet:
    name: str
    sha256: str
    examples: Tuple[Dict[str, Any], ...]

    def describe(self) -> List[Dict[str, str]]:
        return [
            {
                "query_id": str(ex["source_query_id"]),
                "slice": str(ex["slice"]),
                "answerability": str(ex["answerability"]),
                "query": str(ex["query"])[:120],
            }
            for ex in self.examples
        ]


@lru_cache(maxsize=None)
def load_fewshot_set(name: str = "fewshot_v1") -> FewShotSet:
    try:
        path = FEWSHOT_SETS[name]
    except KeyError as exc:
        raise KeyError(f"Set few-shot '{name}' tidak dikenal. Pilihan: {sorted(FEWSHOT_SETS)}") from exc
    raw = path.read_bytes()
    data = json.loads(raw.decode("utf-8"))
    return FewShotSet(
        name=str(data.get("name", name)),
        sha256=hashlib.sha256(raw).hexdigest(),
        examples=tuple(data["examples"]),
    )


def example_passages(example: Mapping[str, Any]) -> List[RetrievedPassage]:
    passages: List[RetrievedPassage] = []
    for rank, item in enumerate(example.get("passages", []), start=1):
        passages.append(
            RetrievedPassage(
                marker=str(item["marker"]),
                chunk_id=str(item["chunk_id"]),
                doc_id=str(item["doc_id"]),
                section=str(item.get("section", "")),
                kode_mk=str(item.get("kode_mk", "")),
                nama_mk=str(item.get("nama_mk", "")),
                prodi=str(item.get("prodi", "")),
                score=float(item.get("score", 0.0)),
                rank=rank,
                text=str(item["text"]),
            )
        )
    return passages


def example_context(example: Mapping[str, Any], max_chars_per_passage: int = DEFAULT_MAX_CHARS_PER_PASSAGE) -> str:
    """Blok konteks contoh, dirender oleh ``build_context`` yang sama dengan runtime."""
    return build_context(example_passages(example), max_chars_per_passage=max_chars_per_passage)


def example_output(example: Mapping[str, Any], with_context: bool) -> Dict[str, Any]:
    return dict(example["output_rag" if with_context else "output_no_context"])


def _record_docs(records: Iterable[Mapping[str, Any]]) -> Set[str]:
    docs: Set[str] = set()
    for record in records:
        docs |= {str(d) for d in (record.get("relevant_doc_ids") or [])}
    return docs


def _qrels_docs(benchmark_dir: Path) -> Set[str]:
    path = Path(benchmark_dir) / "qrels.jsonl"
    if not path.exists():
        return set()
    return {str(row.get("doc_id", "")) for row in read_jsonl(path) if row.get("doc_id")}


def validate_fewshot_set(
    fewshot: FewShotSet,
    benchmark_dir: Path,
    evaluated_records: Optional[Sequence[Mapping[str, Any]]] = None,
) -> List[str]:
    """Kembalikan daftar pelanggaran (kosong = valid). Tidak melempar."""
    from siram.ingestion.pii import scan_text

    problems: List[str] = []
    bdir = Path(benchmark_dir)
    train = {str(r.get("query_id")): r for r in load_split_records(bdir, "train")}
    dev = load_split_records(bdir, "dev")
    test = load_split_records(bdir, "test")
    heldout_docs = _record_docs(dev) | _record_docs(test)
    qrels_docs = _qrels_docs(bdir)
    evaluated = list(evaluated_records or [])
    evaluated_ids = {str(r.get("query_id")) for r in evaluated}
    evaluated_docs = _record_docs(evaluated)

    slice_counts = Counter(str(ex.get("slice", "")) for ex in fewshot.examples)
    if set(slice_counts) != set(REQUIRED_SLICES) or any(v != 1 for v in slice_counts.values()):
        problems.append(f"slice contoh harus tepat satu per {REQUIRED_SLICES}; ditemukan {dict(slice_counts)}")

    for ex in fewshot.examples:
        eid = str(ex.get("example_id", "?"))
        qid = str(ex.get("source_query_id", ""))
        record = train.get(qid)
        if record is None:
            problems.append(f"{eid}: source_query_id {qid} bukan item split train")
            continue
        if normalize_ws(ex.get("query")) != normalize_ws(record.get("query")):
            problems.append(f"{eid}: teks query berbeda dari benchmark train {qid}")
        if str(ex.get("slice")) != str(record.get("slice")):
            problems.append(f"{eid}: slice tidak sama dengan benchmark ({record.get('slice')})")
        if qid in evaluated_ids:
            problems.append(f"{eid}: query contoh {qid} ikut split yang dievaluasi")

        passages = example_passages(ex)
        passage_text = {p.marker: normalize_ws(p.text) for p in passages}
        relevant_docs = {str(p["doc_id"]) for p in ex["passages"] if p.get("role") == "relevant"}
        gold_docs = {str(d) for d in (record.get("relevant_doc_ids") or [])}
        used_docs = relevant_docs | gold_docs
        if used_docs & heldout_docs:
            problems.append(f"{eid}: dokumen contoh beririsan dengan dokumen relevan dev/test: {sorted(used_docs & heldout_docs)}")
        if used_docs & evaluated_docs:
            problems.append(f"{eid}: dokumen contoh beririsan dengan split yang dievaluasi: {sorted(used_docs & evaluated_docs)}")
        for p in ex["passages"]:
            doc_id = str(p["doc_id"])
            if p.get("role") == "distractor" and doc_id in qrels_docs:
                problems.append(f"{eid}: distraktor {doc_id} ada di qrels")
            if p.get("role") == "relevant" and doc_id not in gold_docs:
                problems.append(f"{eid}: passage relevan {doc_id} bukan dokumen gold {qid}")
            if any(scan_text(str(p.get("text", ""))).values()):
                problems.append(f"{eid}: passage {p.get('marker')} memuat PII")
        answerable = str(ex.get("answerability")) == "answerable"
        if answerable and not relevant_docs:
            problems.append(f"{eid}: contoh answerable tanpa passage relevan")
        if not answerable and relevant_docs:
            problems.append(f"{eid}: contoh unanswerable tidak boleh punya passage relevan")

        is_temporal = str(ex.get("slice")) == "temporal_conflict"
        for mode in ("output_rag", "output_no_context"):
            out = ex.get(mode)
            where = f"{eid}/{mode}"
            if not isinstance(out, dict):
                problems.append(f"{where}: output bukan objek")
                continue
            if tuple(out.keys()) != CONTRACT_KEY_ORDER:
                problems.append(f"{where}: urutan field {tuple(out.keys())} bukan urutan kontrak")
            rag = mode == "output_rag"
            checked: Dict[str, Any] = out
            if rag:
                # urutan yang sama dengan runtime: penanda sitasi diganti dulu (section terisi
                # dari passage), baru output dikoersi ke kontrak.
                checked, accepted, citation_problems = rewrite_citations(out, passages)
                for message in citation_problems:
                    problems.append(f"{where}: {message}")
                if len(accepted) != len(out.get("citations") or []):
                    problems.append(f"{where}: tidak semua sitasi lolos rewrite_citations")
            _, errors, warnings = coerce_output(checked, allow_citations=rag)
            for message in list(errors) + list(warnings):
                problems.append(f"{where}: {message}")
            answer = str(out.get("answer", "")).strip()
            if answerable and answer:
                if not out.get("claims"):
                    problems.append(f"{where}: jawaban tanpa claims")
            if not answer:
                if not str(out.get("abstain_reason", "")).strip():
                    problems.append(f"{where}: abstain tanpa abstain_reason")
                if out.get("claims") or out.get("citations") or out.get("valid_time"):
                    problems.append(f"{where}: abstain harus tanpa claims/citations/valid_time")
            valid_time = str(out.get("valid_time", ""))
            if not rag:
                if out.get("citations") or valid_time or out.get("verdict") != "unknown":
                    problems.append(f"{where}: tanpa konteks harus citations [], valid_time '' dan verdict unknown")
                continue
            # --- mode dengan konteks ---
            citations = out.get("citations") or []
            if out.get("verdict") != ("supported" if citations else "unknown"):
                problems.append(f"{where}: verdict tidak konsisten dengan sitasi")
            for citation in citations:
                marker = str(citation.get("doc_id", ""))
                quote = normalize_ws(citation.get("quote", ""))
                if marker not in passage_text:
                    problems.append(f"{where}: sitasi ke penanda tak dikenal {marker!r}")
                elif not quote or len(quote) > 300 or quote not in passage_text[marker]:
                    problems.append(f"{where}: kutipan tidak verbatim/terlalu panjang pada {marker}: {quote[:60]!r}")
            if is_temporal and answer:
                match = VALID_TIME_FORMAT.match(valid_time)
                if not match:
                    problems.append(f"{where}: valid_time {valid_time!r} tidak berformat 'YYYY-vN, efektif YYYY-MM-DD'")
                else:
                    version, date = match.groups()
                    cited = " ".join(passage_text[str(c.get("doc_id"))] for c in citations if str(c.get("doc_id")) in passage_text)
                    if f"Versi: {version} | Efektif: {date}" not in cited:
                        problems.append(f"{where}: valid_time tidak sama dengan header passage yang dikutip")
            elif valid_time:
                problems.append(f"{where}: valid_time hanya boleh terisi pada contoh temporal yang dijawab")

    heldout_for_text = dev + test + evaluated
    try:
        assert_no_leakage(
            [
                {"query_id": ex.get("source_query_id"), "query": ex.get("query"), "output": ex.get("output_no_context")}
                for ex in fewshot.examples
            ],
            heldout_for_text,
        )
    except FewShotLeakageError as exc:
        problems.append(str(exc))
    return problems


def assert_fewshot_set_valid(
    fewshot: FewShotSet,
    benchmark_dir: Path,
    evaluated_records: Optional[Sequence[Mapping[str, Any]]] = None,
) -> None:
    problems = validate_fewshot_set(fewshot, benchmark_dir, evaluated_records)
    if problems:
        raise FewShotSetError(
            f"Set few-shot '{fewshot.name}' tidak valid:\n- " + "\n- ".join(problems)
        )
