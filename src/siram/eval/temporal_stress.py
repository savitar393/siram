"""Evaluasi Temporal Stress Set (20 kasus konflik antarversi sintetis bertanda, terpisah dari benchmark utama)."""

from __future__ import annotations

from collections import Counter
from datetime import date
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional

from siram.io_utils import read_jsonl, write_json

EXPECTED_SUBTYPES = (
    "before_revision",
    "after_revision",
    "before_earliest",
    "same_date_conflict",
)


def load_temporal_stress_set(path: Path) -> List[Dict[str, Any]]:
    rows = read_jsonl(Path(path))
    if len(rows) < 20:
        raise ValueError(f"Temporal Stress Set wajib >= 20 kasus, ditemukan {len(rows)}.")
    for r in rows:
        if not r.get("synthetic_revision_experiment"):
            raise ValueError(f"Kasus {r.get('case_id')} wajib ditandai synthetic_revision_experiment=true.")
    return rows


def resolve_effective_version(
    versions: List[Mapping[str, Any]],
    target_date_str: str,
) -> Dict[str, Any]:
    """Resolusi versi deterministik (logika identik dengan compare_effective_dates B6)."""
    target = date.fromisoformat(target_date_str)
    eligible = []
    for v in versions:
        eff_str = str(v.get("effective_date") or "")
        if not eff_str:
            continue
        eff = date.fromisoformat(eff_str)
        if eff <= target:
            eligible.append((eff, v))
    if not eligible:
        return {
            "status": "not_effective_yet",
            "selected_doc_id": "",
            "selected_version": "",
            "selected_effective_date": "",
            "selected_sks": None,
        }
    max_date = max(eff for eff, _ in eligible)
    winners = [v for eff, v in eligible if eff == max_date]
    if len(winners) > 1:
        return {
            "status": "conflict",
            "selected_doc_id": "",
            "selected_version": "",
            "selected_effective_date": "",
            "selected_sks": None,
            "conflicting_doc_ids": [str(w.get("doc_id")) for w in winners],
        }
    chosen = winners[0]
    return {
        "status": "found",
        "selected_doc_id": str(chosen.get("doc_id") or ""),
        "selected_version": str(chosen.get("version") or ""),
        "selected_effective_date": str(chosen.get("effective_date") or ""),
        "selected_sks": chosen.get("sks"),
    }


def evaluate_temporal_stress_offline(
    path: Path,
    *,
    output_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """Evaluasi deterministik perbandingan baseline tanpa pengecek tanggal (latest-only) vs B6 compare_effective_dates."""
    cases = load_temporal_stress_set(path)
    results: List[Dict[str, Any]] = []
    by_subtype: Dict[str, Dict[str, int]] = {
        st: {"total": 0, "baseline_latest_ok": 0, "b6_temporal_tool_ok": 0}
        for st in EXPECTED_SUBTYPES
    }

    for case in cases:
        subtype = str(case["subtype"])
        versions = list(case["versions"])
        target_date = str(case["target_date"])

        # Baseline naif (tanpa tool tanggal): selalu mengambil versi dengan effective_date terbaru
        latest = sorted(
            versions,
            key=lambda v: (str(v.get("effective_date") or ""), str(v.get("version") or "")),
            reverse=True,
        )[0]
        baseline_ok = (
            case["expected_status"] == "found"
            and str(latest.get("doc_id")) == str(case["expected_doc_id"])
            and str(latest.get("version")) == str(case["expected_version"])
        )

        # B6 deterministic temporal checker (compare_effective_dates)
        resolved = resolve_effective_version(versions, target_date)
        b6_ok = (
            resolved["status"] == case["expected_status"]
            and resolved["selected_doc_id"] == str(case["expected_doc_id"])
            and resolved["selected_version"] == str(case["expected_version"])
            and resolved["selected_sks"] == case["expected_sks"]
        )

        by_subtype[subtype]["total"] += 1
        by_subtype[subtype]["baseline_latest_ok"] += int(baseline_ok)
        by_subtype[subtype]["b6_temporal_tool_ok"] += int(b6_ok)

        results.append(
            {
                "case_id": case["case_id"],
                "subtype": subtype,
                "parent_doc_id": case["parent_doc_id"],
                "target_date": target_date,
                "expected_status": case["expected_status"],
                "expected_version": case["expected_version"],
                "baseline_latest_version": latest.get("version"),
                "baseline_latest_ok": baseline_ok,
                "b6_resolved": resolved,
                "b6_temporal_tool_ok": b6_ok,
            }
        )

    total = len(results)
    base_acc = sum(1 for r in results if r["baseline_latest_ok"]) / total
    b6_acc = sum(1 for r in results if r["b6_temporal_tool_ok"]) / total
    summary = {
        "note": "Analisis suplemen konflik antarversi dengan revisi sintetis bertanda (synthetic_revision=true); terpisah dari benchmark utama.",
        "total_cases": total,
        "subtype_counts": dict(Counter(r["subtype"] for r in results)),
        "baseline_latest_only_accuracy": round(base_acc, 4),
        "b6_temporal_tool_accuracy": round(b6_acc, 4),
        "delta_accuracy": round(b6_acc - base_acc, 4),
        "by_subtype": {
            st: {
                **vals,
                "baseline_acc": round(vals["baseline_latest_ok"] / vals["total"], 4) if vals["total"] else 0.0,
                "b6_acc": round(vals["b6_temporal_tool_ok"] / vals["total"], 4) if vals["total"] else 0.0,
            }
            for st, vals in by_subtype.items()
        },
        "cases": results,
    }
    if output_path is not None:
        write_json(summary, output_path)
    return summary
