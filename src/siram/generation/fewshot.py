"""Pembentukan few-shot untuk B1 dari split train/dev saja (spec: few-shot hanya train/dev).

Modul ini menegakkan tiga hal:
1. Contoh hanya diambil dari split yang diizinkan (``train`` dan/atau ``dev``),
   tidak pernah dari split yang sedang dievaluasi maupun dari ``test``.
2. Tidak ada kebocoran: query/gold/evidence item held-out tidak boleh muncul
   di prompt few-shot.
3. Contoh seimbang per slice dan mencakup kasus answerable + unanswerable,
   supaya model melihat format abstain.
"""

from __future__ import annotations

import random
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set

from siram.generation.config import split_path
from siram.io_utils import read_jsonl

ALLOWED_FEWSHOT_SPLITS = ("train", "dev")


class FewShotLeakageError(ValueError):
    """Prompt few-shot memuat item/gold dari split yang dievaluasi."""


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
