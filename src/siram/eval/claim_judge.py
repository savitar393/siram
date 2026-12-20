"""Penilai klaim independen (Fase 5.1): menghitung ``Unsupported_Claim_Rate`` dari artefak run.

Berjalan SETELAH generasi dan tidak mengubah ``items.jsonl``; hasilnya ditulis ke
``run_*/judgements.jsonl`` dan digabung oleh :func:`siram.eval.answer_metrics.apply_judgements`.

Penilai ini sengaja memakai model NLI yang berbeda dari verifier B4 (lihat
``siram.config.DEFAULT_NLI_JUDGE_MODEL``) dan premis = SELURUH passage yang dilihat generator
(``retrieved[].text``), bukan hanya yang disitasi: klaim dinilai terhadap konteks yang tersedia.
"""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from siram.generation.nli import (
    DEFAULT_THRESHOLD,
    DEFAULT_TOP_WINDOWS,
    DEFAULT_WINDOW_SENTENCES,
    NLIScorer,
    answer_sentences,
    judge_units,
)
from siram.io_utils import read_jsonl, write_jsonl


class JudgementError(RuntimeError):
    """Run tidak dapat dinilai (mis. teks passage tidak tersimpan di items.jsonl)."""


def judge_item(
    item: Dict[str, Any],
    scorer: NLIScorer,
    *,
    threshold: float = DEFAULT_THRESHOLD,
    top_windows: int = DEFAULT_TOP_WINDOWS,
    window_sentences: int = DEFAULT_WINDOW_SENTENCES,
) -> Optional[Dict[str, Any]]:
    """Nilai satu item; ``None`` bila item abstain/tanpa jawaban (tidak ada klaim untuk dinilai)."""
    parsed = item.get("parsed") if isinstance(item.get("parsed"), dict) else None
    if not parsed or not str(parsed.get("answer") or "").strip():
        return None
    retrieved = [p for p in (item.get("retrieved") or []) if isinstance(p, dict)]
    if retrieved and not any(str(p.get("text") or "").strip() for p in retrieved):
        raise JudgementError(
            "items.jsonl tidak menyimpan teks passage (run lama sebelum Fase 5.1); jalankan ulang generate."
        )
    premises = [str(p.get("text") or "") for p in retrieved if str(p.get("text") or "").strip()]
    claims = [str(c).strip() for c in (parsed.get("claims") or []) if str(c).strip()]
    sentences = answer_sentences(str(parsed.get("answer") or ""))
    judged = judge_units(
        claims + sentences,
        premises,
        scorer,
        threshold=threshold,
        top_windows=top_windows,
        window_sentences=window_sentences,
    )
    claim_j, sent_j = judged[: len(claims)], judged[len(claims) :]
    return {
        "query_id": str(item.get("query_id", "")),
        "faithfulness": {
            "n_claims": len(claim_j),
            "n_supported": sum(1 for j in claim_j if j.supported),
        },
        "faithfulness_sentences": {
            "n_claims": len(sent_j),
            "n_supported": sum(1 for j in sent_j if j.supported),
        },
        "units": {
            "claims": [j.as_dict() for j in claim_j],
            "sentences": [j.as_dict() for j in sent_j],
        },
    }


def judge_run_dir(
    run_dir: Path,
    scorer: NLIScorer,
    *,
    judge_meta: Optional[Dict[str, Any]] = None,
    threshold: float = DEFAULT_THRESHOLD,
    top_windows: int = DEFAULT_TOP_WINDOWS,
    window_sentences: int = DEFAULT_WINDOW_SENTENCES,
) -> Dict[str, Any]:
    run_dir = Path(run_dir)
    items = read_jsonl(run_dir / "items.jsonl")
    rows: List[Dict[str, Any]] = []
    for item in items:
        judged = judge_item(
            item, scorer, threshold=threshold, top_windows=top_windows, window_sentences=window_sentences
        )
        if judged is not None:
            judged["judge"] = dict(judge_meta or {})
            judged["judge"]["threshold"] = threshold
            rows.append(judged)
    write_jsonl(rows, run_dir / "judgements.jsonl")
    total = sum(r["faithfulness"]["n_claims"] for r in rows)
    supported = sum(r["faithfulness"]["n_supported"] for r in rows)
    return {
        "run_dir": str(run_dir),
        "n_items": len(items),
        "n_judged_items": len(rows),
        "n_claims": total,
        "n_supported": supported,
        "unsupported_claim_rate": round(1.0 - supported / total, 4) if total else None,
        "created_at": datetime.now().isoformat(),
    }


def judge_results(
    results_dir: Path,
    configs: Sequence[str],
    scorer: NLIScorer,
    *,
    judge_meta: Optional[Dict[str, Any]] = None,
    threshold: float = DEFAULT_THRESHOLD,
    top_windows: int = DEFAULT_TOP_WINDOWS,
    window_sentences: int = DEFAULT_WINDOW_SENTENCES,
) -> Dict[str, Any]:
    summary: Dict[str, Any] = {"configs": {}}
    for config in configs:
        runs = [p for p in sorted((Path(results_dir) / config).glob("run_*")) if (p / "items.jsonl").exists()]
        summary["configs"][config] = [
            judge_run_dir(
                run,
                scorer,
                judge_meta=judge_meta,
                threshold=threshold,
                top_windows=top_windows,
                window_sentences=window_sentences,
            )
            for run in runs
        ]
    return summary


def dumps(summary: Dict[str, Any]) -> str:
    return json.dumps(summary, indent=2, ensure_ascii=False)
