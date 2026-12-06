"""Metrik evaluasi jawaban untuk harness generasi B0-B6.

Metrik yang dihitung (spec use case A + repeatability):
- correctness  : normalized exact match, token-F1, ROUGE-L F1
- abstain      : abstain recall (slice unanswerable), over-abstain (slice answerable),
                 false-confident rate (menjawab padahal unanswerable)
- temporal     : akurasi penyebutan versi + tanggal efektif pada slice temporal_conflict
- sitasi       : jumlah sitasi (untuk B0/B1 selalu 0; precision/recall baru relevan di B2+)
- biaya        : token prompt/completion dan latency p50/p95

Semua fungsi murni (tidak melakukan I/O kecuali helper ``load_*``).
"""

from __future__ import annotations

import re
import statistics
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

from siram.generation.client import summarize_latency
from siram.io_utils import read_jsonl

PUNCTUATION_PATTERN = re.compile(r"[^\w\s]", re.UNICODE)
WHITESPACE_PATTERN = re.compile(r"\s+")
STOPWORD_MIN_LEN = 1

VERSION_PATTERN = re.compile(r"\b\d{4}-v\d+\b", re.IGNORECASE)
DATE_PATTERN = re.compile(r"\b\d{4}-\d{2}-\d{2}\b")


def normalize_answer(text: str) -> str:
    """Normalisasi ringan yang aman untuk Bahasa Indonesia (tanpa stemming)."""
    lowered = (text or "").lower()
    cleaned = PUNCTUATION_PATTERN.sub(" ", lowered)
    return WHITESPACE_PATTERN.sub(" ", cleaned).strip()


def tokens(text: str) -> List[str]:
    return [token for token in normalize_answer(text).split(" ") if len(token) >= STOPWORD_MIN_LEN]


def exact_match(prediction: str, gold: str) -> float:
    return 1.0 if normalize_answer(prediction) == normalize_answer(gold) and normalize_answer(gold) else 0.0


def token_f1(prediction: str, gold: str) -> float:
    pred_tokens = tokens(prediction)
    gold_tokens = tokens(gold)
    if not pred_tokens or not gold_tokens:
        return 0.0
    from collections import Counter

    common = Counter(pred_tokens) & Counter(gold_tokens)
    overlap = sum(common.values())
    if overlap == 0:
        return 0.0
    precision = overlap / len(pred_tokens)
    recall = overlap / len(gold_tokens)
    return 2 * precision * recall / (precision + recall)


def _lcs_length(a: Sequence[str], b: Sequence[str]) -> int:
    if not a or not b:
        return 0
    previous = [0] * (len(b) + 1)
    for token_a in a:
        current = [0]
        for idx_b, token_b in enumerate(b, start=1):
            if token_a == token_b:
                current.append(previous[idx_b - 1] + 1)
            else:
                current.append(max(previous[idx_b], current[idx_b - 1]))
        previous = current
    return previous[-1]


def rouge_l(prediction: str, gold: str) -> float:
    pred_tokens = tokens(prediction)
    gold_tokens = tokens(gold)
    if not pred_tokens or not gold_tokens:
        return 0.0
    lcs = _lcs_length(pred_tokens, gold_tokens)
    if lcs == 0:
        return 0.0
    precision = lcs / len(pred_tokens)
    recall = lcs / len(gold_tokens)
    return 2 * precision * recall / (precision + recall)


def is_abstain(parsed: Optional[Dict[str, Any]]) -> bool:
    if not isinstance(parsed, dict):
        return False
    answer = str(parsed.get("answer", "")).strip()
    reason = str(parsed.get("abstain_reason", "")).strip()
    return not answer and bool(reason)


def extract_version_and_date(text: str) -> Tuple[Optional[str], Optional[str]]:
    version = VERSION_PATTERN.search(text or "")
    date = DATE_PATTERN.search(text or "")
    return (version.group(0) if version else None, date.group(0) if date else None)


def temporal_accuracy(parsed: Optional[Dict[str, Any]], gold_answer: str) -> Optional[float]:
    """1.0 bila versi DAN tanggal efektif gold disebut pada jawaban/valid_time."""
    gold_version, gold_date = extract_version_and_date(gold_answer)
    if not gold_version and not gold_date:
        return None
    if not isinstance(parsed, dict):
        return 0.0
    haystack = " ".join(
        str(parsed.get(field_name, "")) for field_name in ("answer", "valid_time", "abstain_reason")
    )
    checks: List[bool] = []
    if gold_version:
        checks.append(gold_version.lower() in haystack.lower())
    if gold_date:
        checks.append(gold_date in haystack)
    return 1.0 if checks and all(checks) else 0.0


def load_gold_map(benchmark_file: Path) -> Dict[str, Dict[str, Any]]:
    """Peta query_id -> record benchmark (untuk gold_answer, slice, answerability)."""
    records = read_jsonl(Path(benchmark_file))
    return {str(record.get("query_id", "")): record for record in records}


def load_qrels_map(qrels_file: Path) -> Dict[str, Dict[tuple, int]]:
    """Peta query_id -> {(doc_id, section): relevance_level} untuk qrel relevance >= 1."""
    qrels: Dict[str, Dict[tuple, int]] = {}
    if not Path(qrels_file).exists():
        return qrels
    for row in read_jsonl(Path(qrels_file)):
        level = int(row.get("relevance_level") or 0)
        if level <= 0:
            continue
        key = (str(row.get("doc_id", "")), str(row.get("section", "")))
        bucket = qrels.setdefault(str(row.get("query_id", "")), {})
        bucket[key] = max(level, bucket.get(key, 0))
    return qrels


def evaluate_items(
    items: Sequence[Dict[str, Any]],
    gold_map: Dict[str, Dict[str, Any]],
    qrels_map: Optional[Dict[str, Dict[tuple, int]]] = None,
) -> Dict[str, Any]:
    """Hitung metrik untuk satu run (list baris items.jsonl).

    ``qrels_map`` (opsional) mengaktifkan metrik retrieval/sitasi untuk konfigurasi RAG:
    evidence recall@k, citation precision/recall.
    """
    per_item: List[Dict[str, Any]] = []
    skipped_missing_gold = 0

    for item in items:
        query_id = str(item.get("query_id", ""))
        gold_record = gold_map.get(query_id)
        if gold_record is None:
            skipped_missing_gold += 1
            continue
        parsed = item.get("parsed") if isinstance(item.get("parsed"), dict) else None
        gold_answer = str(gold_record.get("gold_answer", ""))
        answerability = str(gold_record.get("answerability", item.get("answerability", ""))).lower()
        slice_name = str(gold_record.get("slice", item.get("slice", "")))
        prediction = str(parsed.get("answer", "")) if parsed else ""
        abstained = is_abstain(parsed)
        valid = bool(item.get("valid"))

        citations = parsed.get("citations", []) if parsed else []
        cited_keys = {
            (str(c.get("doc_id", "")), str(c.get("section", "")))
            for c in citations
            if isinstance(c, dict)
        }
        row: Dict[str, Any] = {
            "query_id": query_id,
            "slice": slice_name,
            "answerability": answerability,
            "valid": valid,
            "abstained": abstained,
            "has_answer": bool(prediction.strip()),
            "em": exact_match(prediction, gold_answer) if not abstained else 0.0,
            "f1": token_f1(prediction, gold_answer) if not abstained else 0.0,
            "rouge_l": rouge_l(prediction, gold_answer) if not abstained else 0.0,
            "n_citations": len(citations),
            # Cap pada jumlah sitasi aktual agar artefak lama yang ter-abstain
            # verifier tidak membuat quote_support_rate > 1.0.
            "n_citations_verified": min(
                int(item.get("n_citations_verified") or 0), len(citations)
            ),
            "verdict": str(parsed.get("verdict", "")) if parsed else "",
            "prompt_tokens": int(item.get("prompt_tokens") or 0),
            "completion_tokens": int(item.get("completion_tokens") or 0),
            "latency_s": float(item.get("total_s") or 0.0),
            "retrieval_s": float(item.get("retrieval_s") or 0.0),
            "n_retrieved": int(item.get("n_retrieved") or len(item.get("retrieved") or [])),
        }
        if slice_name == "temporal_conflict":
            row["temporal_accuracy"] = temporal_accuracy(parsed, gold_answer)

        relevant = (qrels_map or {}).get(query_id)
        if relevant and answerability == "answerable":
            retrieved_keys = [
                (str(p.get("doc_id", "")), str(p.get("section", "")))
                for p in (item.get("retrieved") or [])
                if isinstance(p, dict)
            ]
            row["evidence_recall"] = (
                len({key for key in retrieved_keys if key in relevant}) / len(relevant)
            )
            row["citation_recall"] = len(cited_keys & set(relevant)) / len(relevant)
            row["citation_precision"] = (
                len(cited_keys & set(relevant)) / len(cited_keys) if cited_keys else 0.0
            )
            relevant_docs = {doc_id for (doc_id, _sec) in relevant if doc_id}
            retrieved_docs = {
                str(p.get("doc_id", ""))
                for p in (item.get("retrieved") or [])
                if isinstance(p, dict) and str(p.get("doc_id", "")).strip()
            }
            cited_docs = {
                str(c.get("doc_id", ""))
                for c in citations
                if isinstance(c, dict) and str(c.get("doc_id", "")).strip()
            }
            if relevant_docs:
                row["doc_evidence_recall"] = len(retrieved_docs & relevant_docs) / len(relevant_docs)
                row["doc_citation_recall"] = len(cited_docs & relevant_docs) / len(relevant_docs)
                row["doc_citation_precision"] = (
                    len(cited_docs & relevant_docs) / len(cited_docs) if cited_docs else 0.0
                )
        per_item.append(row)

    answerable = [r for r in per_item if r["answerability"] == "answerable"]
    unanswerable = [r for r in per_item if r["answerability"] == "unanswerable"]
    temporal = [r for r in per_item if r.get("temporal_accuracy") is not None]
    answered = [r for r in per_item if r.get("has_answer")]
    retrieval_rows = [r for r in per_item if r.get("evidence_recall") is not None]

    def mean(values: Iterable[float]) -> float:
        values = [float(v) for v in values]
        return round(statistics.fmean(values), 4) if values else 0.0

    false_confident = [
        r for r in unanswerable if not r["abstained"] and r["has_answer"]
    ]

    by_slice: Dict[str, Dict[str, Any]] = {}
    for slice_name in sorted({r["slice"] for r in per_item}):
        rows_slice = [r for r in per_item if r["slice"] == slice_name]
        rows_ans = [r for r in rows_slice if r["answerability"] == "answerable"]
        rows_unans = [r for r in rows_slice if r["answerability"] == "unanswerable"]
        by_slice[slice_name] = {
            "n_items": len(rows_slice),
            "n_answerable": len(rows_ans),
            "n_unanswerable": len(rows_unans),
            "over_abstain_answerable": round(
                sum(1 for r in rows_ans if r["abstained"]) / len(rows_ans), 4
            ) if rows_ans else 0.0,
            "abstain_recall_unanswerable": round(
                sum(1 for r in rows_unans if r["abstained"]) / len(rows_unans), 4
            ) if rows_unans else 0.0,
            "mean_f1": mean(r["f1"] for r in rows_slice),
        }

    aggregate = {
        "n_items": len(per_item),
        "n_skipped_missing_gold": skipped_missing_gold,
        "n_answerable": len(answerable),
        "n_unanswerable": len(unanswerable),
        "valid_rate": round(sum(1 for r in per_item if r["valid"]) / len(per_item), 4) if per_item else 0.0,
        "correctness": {
            "exact_match": mean(r["em"] for r in per_item),
            "token_f1": mean(r["f1"] for r in per_item),
            "rouge_l": mean(r["rouge_l"] for r in per_item),
            "exact_match_answerable_only": mean(r["em"] for r in answerable),
            "token_f1_answerable_only": mean(r["f1"] for r in answerable),
        },
        "answered_only": {
            "n_answered": len(answered),
            "coverage": round(len(answered) / len(per_item), 4) if per_item else 0.0,
            "exact_match": mean(r["em"] for r in answered),
            "token_f1": mean(r["f1"] for r in answered),
            "rouge_l": mean(r["rouge_l"] for r in answered),
        },
        "abstain": {
            "abstain_recall_unanswerable": round(
                sum(1 for r in unanswerable if r["abstained"]) / len(unanswerable), 4
            ) if unanswerable else 0.0,
            "over_abstain_answerable": round(
                sum(1 for r in answerable if r["abstained"]) / len(answerable), 4
            ) if answerable else 0.0,
            "false_confident_rate": round(len(false_confident) / len(unanswerable), 4)
            if unanswerable
            else 0.0,
            "by_slice": by_slice,
        },
        "temporal": {
            "accuracy_where_gold_has_version_date": round(
                statistics.fmean([float(r["temporal_accuracy"]) for r in temporal]), 4
            )
            if temporal
            else None,
            "n_temporal_items": len(temporal),
        },
        "citations": {
            "mean_citations_per_item": round(mean(r["n_citations"] for r in per_item), 4),
            "n_items_with_citations": sum(1 for r in per_item if r["n_citations"] > 0),
            "verdict_supported_count": sum(1 for r in per_item if r["verdict"] == "supported"),
            "quote_support_rate": (
                round(
                    sum(r["n_citations_verified"] for r in per_item)
                    / sum(r["n_citations"] for r in per_item),
                    4,
                )
                if sum(r["n_citations"] for r in per_item) > 0
                else None
            ),
        },
        "retrieval": {
            "n_items_with_retrieval": len(retrieval_rows),
            "mean_retrieved": round(mean(r["n_retrieved"] for r in retrieval_rows), 2)
            if retrieval_rows
            else None,
            "evidence_recall": mean(r["evidence_recall"] for r in retrieval_rows)
            if retrieval_rows
            else None,
            "citation_precision": mean(r["citation_precision"] for r in retrieval_rows)
            if retrieval_rows
            else None,
            "citation_recall": mean(r["citation_recall"] for r in retrieval_rows)
            if retrieval_rows
            else None,
            "doc_evidence_recall": mean(
                r["doc_evidence_recall"]
                for r in retrieval_rows
                if r.get("doc_evidence_recall") is not None
            )
            if any(r.get("doc_evidence_recall") is not None for r in retrieval_rows)
            else None,
            "doc_citation_precision": mean(
                r["doc_citation_precision"]
                for r in retrieval_rows
                if r.get("doc_citation_precision") is not None
            )
            if any(r.get("doc_citation_precision") is not None for r in retrieval_rows)
            else None,
            "doc_citation_recall": mean(
                r["doc_citation_recall"]
                for r in retrieval_rows
                if r.get("doc_citation_recall") is not None
            )
            if any(r.get("doc_citation_recall") is not None for r in retrieval_rows)
            else None,
        },
        "cost": {
            "prompt_tokens_total": sum(r["prompt_tokens"] for r in per_item),
            "completion_tokens_total": sum(r["completion_tokens"] for r in per_item),
            "prompt_tokens_mean": round(mean(r["prompt_tokens"] for r in per_item), 2),
            "completion_tokens_mean": round(mean(r["completion_tokens"] for r in per_item), 2),
            "latency_s": summarize_latency([r["latency_s"] for r in per_item]),
            "retrieval_s": summarize_latency(
                [r["retrieval_s"] for r in per_item if r["retrieval_s"] > 0]
            )
            if any(r["retrieval_s"] > 0 for r in per_item)
            else None,
        },
    }
    return {"aggregate": aggregate, "per_item": per_item}


def evaluate_run_dir(
    run_dir: Path,
    gold_map: Optional[Dict[str, Dict[str, Any]]] = None,
    benchmark_file: Optional[Path] = None,
    qrels_map: Optional[Dict[str, Dict[tuple, int]]] = None,
    qrels_file: Optional[Path] = None,
) -> Dict[str, Any]:
    """Evaluasi satu direktori run (``items.jsonl`` + ``manifest.json``)."""
    import json

    run_dir = Path(run_dir)
    items_path = run_dir / "items.jsonl"
    manifest_path = run_dir / "manifest.json"
    if not items_path.exists():
        raise FileNotFoundError(f"items.jsonl tidak ditemukan di '{run_dir}'.")
    items = read_jsonl(items_path)

    if gold_map is None:
        if benchmark_file is None:
            if not manifest_path.exists():
                raise FileNotFoundError(
                    f"manifest.json tidak ditemukan di '{run_dir}'; tentukan `benchmark_file` eksplisit."
                )
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            benchmark_file = Path(manifest["benchmark"]["file"])
        gold_map = load_gold_map(benchmark_file)
        if qrels_file is None:
            qrels_file = Path(benchmark_file).parent / "qrels.jsonl"

    if qrels_map is None and qrels_file is not None and Path(qrels_file).exists():
        qrels_map = load_qrels_map(qrels_file)

    result = evaluate_items(items, gold_map, qrels_map=qrels_map)
    metrics = {"run_dir": str(run_dir), **result["aggregate"]}
    if manifest_path.exists():
        metrics["manifest"] = json.loads(manifest_path.read_text(encoding="utf-8"))
    return {"metrics": metrics, "per_item": result["per_item"]}


def aggregate_across_runs(run_metrics: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """Rata-rata dan simpangan baku antar-run (spec: laporkan variance, bukan run terbaik)."""
    if not run_metrics:
        return {}

    def collect(path: Tuple[str, ...]) -> List[float]:
        values: List[float] = []
        for metrics in run_metrics:
            cursor: Any = metrics
            for key in path:
                if not isinstance(cursor, dict):
                    cursor = None
                    break
                cursor = cursor.get(key)
            if isinstance(cursor, (int, float)):
                values.append(float(cursor))
        return values

    metric_paths = [
        ("valid_rate",),
        ("correctness", "exact_match"),
        ("correctness", "token_f1"),
        ("correctness", "rouge_l"),
        ("correctness", "exact_match_answerable_only"),
        ("answered_only", "coverage"),
        ("answered_only", "token_f1"),
        ("answered_only", "rouge_l"),
        ("abstain", "abstain_recall_unanswerable"),
        ("abstain", "over_abstain_answerable"),
        ("abstain", "false_confident_rate"),
        ("temporal", "accuracy_where_gold_has_version_date"),
        ("citations", "mean_citations_per_item"),
        ("citations", "quote_support_rate"),
        ("retrieval", "evidence_recall"),
        ("retrieval", "citation_precision"),
        ("retrieval", "citation_recall"),
        ("retrieval", "doc_evidence_recall"),
        ("retrieval", "doc_citation_precision"),
        ("retrieval", "doc_citation_recall"),
        ("cost", "completion_tokens_mean"),
        ("cost", "latency_s", "p50"),
        ("cost", "latency_s", "p95"),
        ("cost", "retrieval_s", "p50"),
        ("cost", "retrieval_s", "p95"),
    ]

    summary: Dict[str, Any] = {"n_runs": len(run_metrics), "metrics": {}}
    for path in metric_paths:
        values = collect(path)
        key = ".".join(path)
        if not values:
            summary["metrics"][key] = {"mean": None, "sd": None, "n": 0}
            continue
        summary["metrics"][key] = {
            "mean": round(statistics.fmean(values), 4),
            "sd": round(statistics.stdev(values), 4) if len(values) > 1 else 0.0,
            "n": len(values),
        }
    return summary
