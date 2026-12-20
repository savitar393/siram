"""Probe retrieval B4 untuk kalibrasi ambang kecukupan (Fase 5.2). Tanpa generasi, tanpa penilaian jawaban.

Untuk tiap query: (a) retrieval tetap ala B3, (b) retrieval adaptif dengan SEMUA percobaan dipaksa
berjalan. Fitur skor kecukupan percobaan-1 dan hasil sebelum/sesudah retry disimpan sehingga ambang
bisa dipilih secara offline tanpa mengulang retrieval. Split ``test`` DITOLAK (kalibrasi hanya train/dev).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from siram.generation.adaptive import run_adaptive_retrieval
from siram.generation.config import GenerationConfig
from siram.generation.fewshot import load_split_records
from siram.generation.rag import RagRetriever
from siram.retrieval.query_filters import resolve_query_filters

ALLOWED_PROBE_SPLITS = ("train", "dev")


def doc_recall(relevant: Sequence[str], retrieved: Sequence[str]) -> Optional[float]:
    """Recall tingkat dokumen; ``None`` bila query tidak punya dokumen relevan (unanswerable)."""
    rel = {str(d) for d in relevant}
    if not rel:
        return None
    return round(len(rel & {str(d) for d in retrieved}) / len(rel), 4)


def probe_record(record: Dict[str, Any], retriever: Any, config: GenerationConfig, client: Optional[Any] = None) -> Dict[str, Any]:
    query = str(record.get("query", ""))
    top_k = int(config.retrieval.top_k)
    filters = resolve_query_filters(query, enabled=config.retrieval.use_query_filters)
    fixed = retriever.retrieve(query, filters=filters, top_k=top_k)
    fixed_ids = [p.doc_id for p in fixed][:top_k]
    result = run_adaptive_retrieval(retriever, config, query, client=client, force_max_attempts=True)
    relevant = list(record.get("relevant_doc_ids") or [])
    attempts = result.attempt_doc_ids
    return {
        "query_id": str(record.get("query_id", "")),
        "slice": str(record.get("slice", "")),
        "answerability": str(record.get("answerability", "")),
        "relevant_doc_ids": relevant,
        "planner": result.plan.planner,
        "subqueries": result.plan.subqueries,
        "entities": [{"kind": e.kind, "value": e.value} for e in result.plan.entities],
        "fixed_doc_ids": fixed_ids,
        "attempt_doc_ids": attempts,
        "attempt_features": result.attempt_features,
        "sufficiency_scores": result.sufficiency_scores,
        "recall_fixed": doc_recall(relevant, fixed_ids),
        "recall_attempt1": doc_recall(relevant, attempts[0]) if attempts else None,
        "recall_final": doc_recall(relevant, attempts[-1]) if attempts else None,
    }


def run_retrieval_probe(
    config: GenerationConfig,
    split: str,
    output_path: Path,
    *,
    limit: Optional[int] = None,
    client: Optional[Any] = None,
    retriever: Optional[Any] = None,
) -> List[Dict[str, Any]]:
    if split not in ALLOWED_PROBE_SPLITS:
        raise ValueError(f"Probe kalibrasi hanya untuk split {ALLOWED_PROBE_SPLITS}; split '{split}' ditolak.")
    records = load_split_records(Path(config.benchmark_dir), split)
    if limit:
        records = records[: int(limit)]
    own_retriever = retriever is None
    active = retriever or RagRetriever(config, show_progress=False)
    rows: List[Dict[str, Any]] = []
    try:
        for record in records:
            rows.append(probe_record(record, active, config, client=client))
    finally:
        if own_retriever and hasattr(active, "close"):
            active.close()
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    return rows


# --------------------------------------------------------------------- pemilihan ambang


def _mean(values: Sequence[Optional[float]]) -> Optional[float]:
    clean = [float(v) for v in values if v is not None]
    return round(sum(clean) / len(clean), 4) if clean else None


def evaluate_threshold(rows: Sequence[Dict[str, Any]], threshold: float) -> Dict[str, Any]:
    """Terapkan aturan ``retry iff skor percobaan-1 < threshold`` secara offline; ringkas per slice."""
    by_slice: Dict[str, List[Dict[str, Any]]] = {}
    for row in rows:
        by_slice.setdefault(row["slice"], []).append(row)
    out: Dict[str, Any] = {"threshold": threshold, "slices": {}}
    all_retry = 0
    for name, group in sorted(by_slice.items()):
        retried = [r for r in group if float((r.get("sufficiency_scores") or [1.0])[0]) < threshold]
        recall = [
            (r["recall_final"] if r in retried else r["recall_attempt1"]) for r in group
        ]
        out["slices"][name] = {
            "n": len(group),
            "retry_rate": round(len(retried) / len(group), 4),
            "recall_with_policy": _mean(recall),
            "recall_no_retry": _mean([r["recall_attempt1"] for r in group]),
        }
        all_retry += len(retried)
    out["retry_rate_all"] = round(all_retry / len(rows), 4) if rows else 0.0
    return out


def select_threshold(
    rows: Sequence[Dict[str, Any]],
    candidates: Sequence[float],
    *,
    easy_slice: str = "easy",
    max_easy_retry_rate: float = 0.25,
) -> Dict[str, Any]:
    """Aturan ditetapkan SEBELUM melihat angka (lihat docs/masalah_dan_solusi.md, bagian I).

    Pilih ambang TERBESAR (retry paling sensitif) yang menjaga ``retry_rate`` pada slice ``easy`` <=
    ``max_easy_retry_rate``. Slice lain hanya dilaporkan, tidak dipakai memilih.
    """
    table = [evaluate_threshold(rows, t) for t in sorted(candidates)]
    eligible = [
        item for item in table
        if (item["slices"].get(easy_slice, {}).get("retry_rate", 0.0)) <= max_easy_retry_rate
    ]
    chosen = eligible[-1]["threshold"] if eligible else None
    return {"chosen": chosen, "rule": f"max threshold with {easy_slice} retry_rate <= {max_easy_retry_rate}", "table": table}
