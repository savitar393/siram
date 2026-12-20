"""Laporan perbandingan B0 vs B1 (dan konfigurasi B lain) dari artefak results/.

Output:
- ``results/b0_b1/metrics.json``      : metrik per run + agregat + variance
- ``results/b0_b1/report_b0_b1.md``   : tabel siap tempel ke laporan
- ``results/b0_b1/plots/*.png``       : grafik perbandingan (bila matplotlib tersedia)
"""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from siram.eval.answer_metrics import (
    aggregate_across_runs,
    evaluate_run_dir,
    load_gold_map,
)
from siram.generation.config import split_path
from siram.io_utils import write_json

DEFAULT_CONFIGS: Sequence[str] = ("b0", "b1")


def discover_runs(results_dir: Path, config: str) -> List[Path]:
    """Kembalikan direktori ``run_*`` yang memiliki items.jsonl, terurut."""
    base = Path(results_dir) / config
    if not base.exists():
        return []
    runs = [p for p in sorted(base.glob("run_*")) if (p / "items.jsonl").exists()]
    return runs


def build_report(
    results_dir: Path = Path("results"),
    benchmark_dir: Path = Path("data/benchmark"),
    configs: Sequence[str] = DEFAULT_CONFIGS,
    output_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    """Kumpulkan metrik semua run untuk tiap konfigurasi lalu agregasi variance."""
    results_dir = Path(results_dir)
    benchmark_dir = Path(benchmark_dir)
    report: Dict[str, Any] = {
        "generated_at": datetime.now().isoformat(),
        "results_dir": str(results_dir),
        "benchmark_dir": str(benchmark_dir),
        "configs": {},
    }

    for config in configs:
        runs = discover_runs(results_dir, config)
        if not runs:
            report["configs"][config] = {"status": "no_runs", "runs": []}
            continue

        split = "test"
        manifest_path = runs[0] / "manifest.json"
        if manifest_path.exists():
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            split = str(manifest.get("benchmark", {}).get("split", "test"))

        gold_map = load_gold_map(split_path(benchmark_dir, split))
        qrels_path = benchmark_dir / "qrels.jsonl"
        run_metrics: List[Dict[str, Any]] = []
        run_details: List[Dict[str, Any]] = []
        for run_dir in runs:
            evaluated = evaluate_run_dir(
                run_dir,
                gold_map=gold_map,
                qrels_file=qrels_path if qrels_path.exists() else None,
            )
            metrics = evaluated["metrics"]
            metrics["run_index"] = _run_index(run_dir)
            run_metrics.append(metrics)
            run_details.append(
                {
                    "run_dir": str(run_dir),
                    "run_index": metrics["run_index"],
                    "metrics": metrics,
                }
            )

        report["configs"][config] = {
            "status": "ok",
            "split": split,
            "n_runs": len(runs),
            "runs": run_details,
            "variance": aggregate_across_runs(run_metrics),
        }

    out_dir = Path(output_dir) if output_dir else results_dir / "b0_b1"
    out_dir.mkdir(parents=True, exist_ok=True)
    report["output_dir"] = str(out_dir)
    write_json(report, out_dir / "metrics.json")
    _write_markdown(report, out_dir / "report_b0_b1.md")
    _plot(report, out_dir / "plots")
    return report


def _run_index(run_dir: Path) -> int:
    try:
        return int(run_dir.name.split("_")[-1])
    except Exception:
        return 0


def _metric_value(variance: Dict[str, Any], key: str) -> Optional[float]:
    entry = (variance or {}).get("metrics", {}).get(key, {})
    value = entry.get("mean")
    return float(value) if isinstance(value, (int, float)) else None


def _fmt(value: Optional[float], digits: int = 3) -> str:
    if value is None:
        return "—"
    return f"{value:.{digits}f}"


def _write_markdown(report: Dict[str, Any], path: Path) -> Path:
    lines: List[str] = []
    lines.append("# Laporan Perbandingan Konfigurasi B")
    lines.append("")
    lines.append(f"Dibuat: {report['generated_at']}")
    lines.append("")
    lines.append(
        "Konfigurasi B0/B1 tidak memakai retrieval: `citations` dipaksa `[]` dan `verdict` "
        "`unknown`. Metrik correctness mengukur jawaban parametrik terhadap `gold_answer`, "
        "bukan groundedness terhadap passage."
    )
    lines.append("")

    configs = list(report.get("configs", {}).keys())
    metric_keys = [
        # Headline P12: hanya query answerable untuk F1; perilaku abstain terpisah.
        ("headline.Answerable_Token_F1", "Answerable Token F1 (headline)"),
        ("headline.Answerable_ROUGE_L", "Answerable ROUGE-L (headline)"),
        ("headline.Answerable_EM", "Answerable Exact Match"),
        ("headline.Abstain_Recall", "Abstain recall (unanswerable)"),
        ("headline.False_Confident_Rate", "False-confident rate"),
        ("headline.Over_Abstain_Rate", "Over-abstain (answerable)"),
        ("headline.Unanswerable_Abstain_F1", "Unanswerable abstain F1"),
        ("headline.Composite_Task_Score", "Composite task score"),
        ("headline.Temporal_Accuracy", "Temporal accuracy (ketat)"),
        ("headline.Temporal_Accuracy_Lenient", "Temporal accuracy (lenient)"),
        ("headline.Temporal_ValidTime_Accuracy", "Temporal: field valid_time"),
        ("headline.Unsupported_Claim_Rate", "Unsupported claim rate (penilai independen)"),
        ("headline.Unsupported_Answer_Sentence_Rate", "Unsupported answer-sentence rate (penilai independen)"),
        ("id_vs_ood.id.Answerable_Token_F1", "Answerable F1 - ID"),
        ("id_vs_ood.ood.Answerable_Token_F1", "Answerable F1 - OOD (FEB/FH/FMIPA)"),
        # Diagnostik lama: token_f1 semua item memberi nilai pada halusinasi unanswerable.
        ("correctness.exact_match", "[diagnostik] Exact Match semua item"),
        ("correctness.token_f1", "[diagnostik] Token F1 semua item (jangan jadi headline)"),
        ("correctness.rouge_l", "[diagnostik] ROUGE-L semua item"),
        ("answered_only.coverage", "Coverage (dijawab)"),
        ("answered_only.token_f1", "Token F1 (hanya yang dijawab)"),
        ("citations.mean_citations_per_item", "Rerata sitasi/item"),
        ("citations.quote_support_rate", "Quote support rate"),
        ("retrieval.evidence_recall", "Evidence recall@k (exact section)"),
        ("retrieval.citation_precision", "Citation precision (exact section)"),
        ("retrieval.citation_recall", "Citation recall (exact section)"),
        ("retrieval.doc_evidence_recall", "Doc evidence recall@k"),
        ("retrieval.doc_citation_precision", "Doc citation precision"),
        ("retrieval.doc_citation_recall", "Doc citation recall"),
        ("cost.completion_tokens_mean", "Completion token (mean)"),
        ("cost.latency_s.p50", "Latency generasi p50 (s)"),
        ("cost.latency_s.p95", "Latency generasi p95 (s)"),
        ("cost.retrieval_s.p50", "Latency retrieval p50 (s)"),
        ("cost.retrieval_s.p95", "Latency retrieval p95 (s)"),
    ]

    header = "| Metrik | " + " | ".join(f"{cfg.upper()} (mean ± sd)" for cfg in configs) + " |"
    separator = "|---|" + "|".join(["---"] * len(configs)) + "|"
    lines.extend([header, separator])

    for key, label in metric_keys:
        cells = []
        for config in configs:
            variance = report["configs"][config].get("variance") or {}
            entry = (variance.get("metrics") or {}).get(key, {})
            mean = entry.get("mean")
            sd = entry.get("sd")
            if mean is None:
                cells.append("—")
            else:
                cells.append(f"{_fmt(mean)} ± {_fmt(sd)}")
        lines.append(f"| {label} | " + " | ".join(cells) + " |")

    lines.append("")
    lines.append("## Over-abstain per slice (mean antar-run)")
    lines.append("")
    slices = sorted(
        {
            slice_name
            for config in configs
            for run in (report["configs"][config].get("runs") or [])
            for slice_name in (
                ((run.get("metrics") or {}).get("abstain") or {}).get("by_slice") or {}
            )
        }
    )
    if slices:
        header = "| Slice | " + " | ".join(f"{cfg.upper()} (ans / unans)" for cfg in configs) + " |"
        lines.extend([header, "|---|" + "|".join(["---"] * len(configs)) + "|"])
        for slice_name in slices:
            cells = []
            for config in configs:
                over_vals, recall_vals = [], []
                for run in report["configs"][config].get("runs") or []:
                    info = (((run.get("metrics") or {}).get("abstain") or {}).get("by_slice") or {}).get(
                        slice_name
                    )
                    if not info:
                        continue
                    over_vals.append(float(info.get("over_abstain_answerable") or 0.0))
                    recall_vals.append(float(info.get("abstain_recall_unanswerable") or 0.0))
                if not over_vals and not recall_vals:
                    cells.append("—")
                else:
                    over = sum(over_vals) / len(over_vals) if over_vals else 0.0
                    recall = sum(recall_vals) / len(recall_vals) if recall_vals else 0.0
                    cells.append(f"{over:.2f} / {recall:.2f}")
            lines.append(f"| {slice_name} | " + " | ".join(cells) + " |")
    else:
        lines.append("_Tidak ada data per-slice._")

    lines.append("")
    lines.append("## Detail run")
    lines.append("")
    for config in configs:
        info = report["configs"][config]
        if info.get("status") != "ok":
            lines.append(f"- **{config.upper()}**: belum ada run (`{info.get('status')}`).")
            continue
        lines.append(f"- **{config.upper()}** — split `{info['split']}`, {info['n_runs']} run:")
        for run in info["runs"]:
            stats = run["metrics"].get("correctness", {})
            abstain = run["metrics"].get("abstain", {})
            lines.append(
                f"  - run {run['run_index']}: EM={_fmt(stats.get('exact_match'))}, "
                f"F1={_fmt(stats.get('token_f1'))}, "
                f"abstain_recall={_fmt(abstain.get('abstain_recall_unanswerable'))}, "
                f"false_confident={_fmt(abstain.get('false_confident_rate'))}"
            )

    text = "\n".join(lines) + "\n"
    path.write_text(text, encoding="utf-8")
    return path


def _plot(report: Dict[str, Any], out_dir: Path) -> List[str]:
    """Buat grafik batang perbandingan; dilewati bila matplotlib tidak tersedia."""
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        return []

    configs = [c for c in report.get("configs", {}) if report["configs"][c].get("status") == "ok"]
    if not configs:
        return []

    out_dir.mkdir(parents=True, exist_ok=True)
    produced: List[str] = []
    groups = {
        "correctness": [
            ("headline.Answerable_EM", "EM (answerable)"),
            ("headline.Answerable_Token_F1", "F1 (answerable)"),
            ("headline.Answerable_ROUGE_L", "ROUGE-L (answerable)"),
            ("headline.Composite_Task_Score", "Composite"),
        ],
        "abstain": [
            ("headline.Abstain_Recall", "Abstain recall"),
            ("headline.Over_Abstain_Rate", "Over-abstain"),
            ("headline.False_Confident_Rate", "False confident"),
        ],
    }
    for group_name, keys in groups.items():
        fig, axis = plt.subplots(figsize=(7, 4))
        width = 0.8 / max(1, len(configs))
        for idx, config in enumerate(configs):
            variance = report["configs"][config].get("variance") or {}
            values = [_metric_value(variance, key) or 0.0 for key, _ in keys]
            positions = [i + idx * width for i in range(len(keys))]
            axis.bar(positions, values, width=width, label=config.upper())
        axis.set_xticks([i + width * (len(configs) - 1) / 2 for i in range(len(keys))])
        axis.set_xticklabels([label for _, label in keys])
        axis.set_ylim(0, 1.05)
        axis.set_title(f"Perbandingan {group_name.title()}")
        axis.legend()
        fig.tight_layout()
        out_path = out_dir / f"{group_name}.png"
        fig.savefig(out_path, dpi=150)
        plt.close(fig)
        produced.append(str(out_path))
    return produced


def main() -> int:  # pragma: no cover - jalur CLI tipis
    report = build_report()
    print(json.dumps({c: report["configs"][c].get("status") for c in report["configs"]}, indent=2))
    print(f"Laporan tersimpan di: {report.get('output_dir')}")
    return 0
