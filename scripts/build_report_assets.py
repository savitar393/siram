#!/usr/bin/env python3
"""Generator 8 grafik laporan (300 DPI), tabel Fairness per fakultas/jenjang, dan lembar audit manusia.

Dapat dijalankan langsung pada artefak `dev` (Fase 1-8) maupun `test` final (Fase 9).
Tidak pernah memalsukan angka: grafik yang datanya belum tersedia dilewati secara eksplisit.
"""

from __future__ import annotations

import argparse
import csv
import glob
import json
from collections import defaultdict
from pathlib import Path
from statistics import fmean
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from siram.eval.answer_metrics import evaluate_items, load_gold_map, load_qrels_map
from siram.io_utils import read_jsonl, write_json

PALETTE = {
    "navy": "#14365D",
    "blue": "#2563EB",
    "ice": "#38BDF8",
    "teal": "#0D9488",
    "amber": "#D97706",
    "red": "#DC2626",
    "slate": "#64748B",
    "light": "#E2E8F0",
}


def _style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.titlesize": 11.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.3,
            "grid.linestyle": "--",
            "figure.dpi": 150,
            "savefig.dpi": 300,
        }
    )


REPO_MANIFESTS_DIR = Path(__file__).resolve().parent.parent / "results" / "manifests"


def _load_json(path: Path) -> Optional[Dict[str, Any]]:
    if not path.is_file():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def _load_manifest(manifests_dir: Path, filename: str) -> Optional[Dict[str, Any]]:
    primary = manifests_dir / filename
    if primary.is_file():
        return _load_json(primary)
    fallback = REPO_MANIFESTS_DIR / filename
    if fallback.is_file():
        return _load_json(fallback)
    return None


def _save(fig: plt.Figure, out_path: Path) -> str:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return str(out_path)


def compute_fairness_breakdown(
    arm_run_globs: Mapping[str, Sequence[Path]],
    benchmark_file: Path,
    qrels_file: Path,
    source_register_path: Path,
) -> Dict[str, Any]:
    """Hitung metrik fairness per fakultas (11) dan per jenjang secara deterministik."""
    gold = load_gold_map(benchmark_file)
    qrels = load_qrels_map(qrels_file)
    corpus_meta: Dict[str, Tuple[str, str]] = {}
    if source_register_path.is_file():
        reg = json.loads(source_register_path.read_text(encoding="utf-8"))
        docs = reg if isinstance(reg, list) else reg.get("documents", reg.get("records", []))
        for d in docs:
            corpus_meta[str(d["doc_id"])] = (
                str(d.get("kode_fakultas") or "?"),
                str(d.get("jenjang") or "?"),
            )

    def _groups(q: Mapping[str, Any]) -> Tuple[List[str], List[str]]:
        dids = q.get("primary_doc_ids") or q.get("relevant_doc_ids") or []
        faks = sorted({corpus_meta.get(d, (str(d).split("_")[0].upper(), "?"))[0] for d in dids if d})
        jens = sorted(
            {
                corpus_meta.get(d, ("?", str(d).split("_")[1].upper() if "_" in str(d) else "?"))[1]
                for d in dids
                if d
            }
        )
        return faks or ["UNANSWERABLE"], jens or ["UNANSWERABLE"]

    output: Dict[str, Any] = {}
    for arm_name, item_files in arm_run_globs.items():
        if not item_files:
            continue
        by_fak: Dict[str, List[float]] = defaultdict(list)
        by_jen: Dict[str, List[float]] = defaultdict(list)
        q_fak: Dict[str, set[str]] = defaultdict(set)
        q_jen: Dict[str, set[str]] = defaultdict(set)
        for fp in sorted(item_files):
            items = read_jsonl(fp)
            ev = evaluate_items(items, gold, qrels)
            for row in ev["per_item"]:
                qid = str(row["query_id"])
                faks, jens = _groups(gold[qid])
                for f in faks:
                    by_fak[f].append(float(row["composite"]))
                    q_fak[f].add(qid)
                for j in jens:
                    by_jen[j].append(float(row["composite"]))
                    q_jen[j].add(qid)
        output[arm_name] = {
            "n_runs": len(item_files),
            "by_fakultas": {
                f: {"composite": round(fmean(vals), 4), "n_queries": len(q_fak[f])}
                for f, vals in sorted(by_fak.items())
            },
            "by_jenjang": {
                j: {"composite": round(fmean(vals), 4), "n_queries": len(q_jen[j])}
                for j, vals in sorted(by_jen.items())
            },
        }
    return output


def export_human_audit_worksheet(
    items_path: Path,
    benchmark_file: Path,
    out_csv: Path,
    *,
    per_slice: int = 10,
) -> int:
    """Ekspor lembar audit halusinasi manual berstrata (n=40 untuk test, 10/slice; max tersedia untuk dev)."""
    if not items_path.is_file():
        return 0
    gold = load_gold_map(benchmark_file)
    items = read_jsonl(items_path)
    by_slice: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for it in items:
        qid = str(it.get("query_id") or "")
        if qid not in gold:
            continue
        by_slice[str(gold[qid].get("slice") or "other")].append(it)

    selected: List[Dict[str, Any]] = []
    for sl in ("easy", "multi_hop", "temporal_conflict", "unanswerable"):
        bucket = sorted(by_slice.get(sl, []), key=lambda r: str(r.get("query_id")))
        selected.extend(bucket[:per_slice])

    out_csv.parent.mkdir(parents=True, exist_ok=True)
    fields = [
        "query_id",
        "slice",
        "query",
        "verdict",
        "valid_time",
        "answer",
        "abstain_reason",
        "citations_summary",
        "penilai_1_label",
        "penilai_2_label",
        "penyebab_error_6",
        "catatan",
    ]
    with out_csv.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields)
        writer.writeheader()
        for it in selected:
            qid = str(it.get("query_id") or "")
            parsed = it.get("parsed") if isinstance(it.get("parsed"), dict) else {}
            cits = parsed.get("citations") or []
            cit_str = " | ".join(
                f"{c.get('doc_id')}[{c.get('section')}]: {str(c.get('quote', ''))[:80]}"
                for c in cits
                if isinstance(c, dict)
            )
            writer.writerow(
                {
                    "query_id": qid,
                    "slice": gold[qid].get("slice", ""),
                    "query": gold[qid].get("query", ""),
                    "verdict": parsed.get("verdict", ""),
                    "valid_time": parsed.get("valid_time", ""),
                    "answer": parsed.get("answer", ""),
                    "abstain_reason": parsed.get("abstain_reason", ""),
                    "citations_summary": cit_str,
                    "penilai_1_label": "",
                    "penilai_2_label": "",
                    "penyebab_error_6": "",
                    "catatan": "",
                }
            )
    return len(selected)


def plot_fig01_progression(
    manifests_dir: Path,
    out_dir: Path,
    *,
    mode: str,
    test_summary: Optional[Dict[str, Any]] = None,
) -> Optional[str]:
    labels: List[str] = []
    comp: List[float] = []
    comp_sd: List[float] = []
    f1: List[float] = []
    f1_sd: List[float] = []
    forest: List[Tuple[str, float, float, float]] = []

    if mode == "test" and test_summary and test_summary.get("systems"):
        for sys_id in ("b0", "b1", "b2", "b3a", "b3", "b4", "b5", "b6"):
            row = test_summary["systems"].get(sys_id)
            if not row:
                continue
            labels.append(sys_id.upper())
            comp.append(float(row["Composite"]))
            comp_sd.append(float(row.get("Composite_sd") or 0.0))
            f1.append(float(row["F1"]))
            f1_sd.append(float(row.get("F1_sd") or 0.0))
        for pair_name, pair in (test_summary.get("bootstrap_pairs") or {}).items():
            c = pair.get("Composite") or {}
            if c.get("delta") is not None:
                forest.append((pair_name, float(c["delta"]), float(c["ci_low"]), float(c["ci_high"])))
    else:
        p4b = _load_manifest(manifests_dir, "phase4b_summary.json")
        p65 = _load_manifest(manifests_dir, "phase6_5_summary.json")
        p7 = _load_manifest(manifests_dir, "phase7_a5_summary.json")
        if p4b:
            for k, lbl in (("b0", "B0"), ("b1", "B1"), ("b2", "B2"), ("b3a", "B3a"), ("b3", "B3")):
                r = (p4b.get("b0_to_b3") or {}).get(k)
                if r:
                    labels.append(lbl)
                    comp.append(float(r["Composite"]))
                    comp_sd.append(0.0)
                    f1.append(float(r["F1"]))
                    f1_sd.append(0.0)
        if p65:
            for k, lbl in (("b4_current", "B4\n(06b)"), ("b5_current", "B5 c0\n(06b)")):
                r = (p65.get("variants") or {}).get(k)
                if r:
                    labels.append(lbl)
                    comp.append(float(r["Composite"]))
                    comp_sd.append(float(r.get("Composite_std") or 0.0))
                    f1.append(float(r["F1"]))
                    f1_sd.append(float(r.get("F1_std") or 0.0))
            for cname, lbl in (("A4_current", "B5 - B4 (A4)"), ("A6", "Adaptive - Fixed (A6)")):
                c = ((p65.get("comparisons") or {}).get(cname) or {}).get("bootstrap", {}).get("Composite")
                if c and c.get("delta") is not None:
                    forest.append((lbl, float(c["delta"]), float(c["ci_low"]), float(c["ci_high"])))
        if p7:
            a51 = (p7.get("arms") or {}).get("A5.1", {}).get("variance", {}).get("metrics", {})
            if a51:
                labels.append("B6 v1\n(A5.1)")
                comp.append(float(a51["headline.Composite_Task_Score"]["mean"]))
                comp_sd.append(float(a51["headline.Composite_Task_Score"]["sd"]))
                f1.append(float(a51["headline.Answerable_Token_F1"]["mean"]))
                f1_sd.append(float(a51["headline.Answerable_Token_F1"]["sd"]))
            audit_p7 = _load_json(manifests_dir.parent / "phase7_a5" / "audit_349252bcce84" / "trace_audit.json")
            if audit_p7:
                for k, lbl in (("A5.1-parent", "B6 A5.1 - B4"), ("A5.3-parent", "B6 A5.3 - B4")):
                    c = (audit_p7.get("paired") or {}).get(k, {}).get("Composite")
                    if c:
                        forest.append((lbl, float(c["delta"]), float(c["ci95"][0]), float(c["ci95"][1])))

    if not labels:
        return None

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8), gridspec_kw={"width_ratios": [1.5, 1.0]})
    x = np.arange(len(labels))
    w = 0.36
    axes[0].bar(x - w / 2, comp, w, yerr=comp_sd, capsize=3, label="Composite Task Score", color=PALETTE["navy"])
    axes[0].bar(x + w / 2, f1, w, yerr=f1_sd, capsize=3, label="Answerable Token-F1", color=PALETTE["ice"])
    for xi, cv, csd, fv, fsd in zip(x, comp, comp_sd, f1, f1_sd):
        axes[0].text(xi - w / 2, cv + csd + 0.015, f"{cv:.2f}", ha="center", va="bottom", fontsize=8)
        axes[0].text(xi + w / 2, fv + fsd + 0.015, f"{fv:.2f}", ha="center", va="bottom", fontsize=8)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(labels)
    axes[0].set_ylim(0, 0.68)
    axes[0].set_ylabel("Skor")
    axes[0].set_title(f"Progresi Konfigurasi B0-B6 ({mode.upper()})")
    axes[0].legend(frameon=False)

    ax_f = axes[1]
    if forest:
        y = np.arange(len(forest))
        ax_f.axvline(0.0, color=PALETTE["slate"], linestyle="--", linewidth=1.2)
        for yi, (lbl, d, lo, hi) in enumerate(forest):
            col = PALETTE["red"] if hi < 0 else (PALETTE["teal"] if lo > 0 else PALETTE["blue"])
            ax_f.errorbar(d, yi, xerr=[[d - lo], [hi - d]], fmt="o", color=col, capsize=4, markersize=6)
            ax_f.text(hi + 0.008, yi, f"{d:+.3f}", va="center", fontsize=8.5)
        ax_f.set_yticks(y)
        ax_f.set_yticklabels([f[0] for f in forest])
        ax_f.set_xlabel("Delta Composite (95% Paired Bootstrap CI)")
        ax_f.set_title("Signifikansi Selisih Berpasangan")
    else:
        ax_f.axis("off")
        ax_f.text(0.5, 0.5, "Bootstrap CI tersedia setelah run berpasangan", ha="center", va="center")

    return _save(fig, out_dir / "fig01_b0_to_b6_progression.png")


def plot_fig02_a1(manifests_dir: Path, out_dir: Path) -> Optional[str]:
    p4 = _load_manifest(manifests_dir, "phase4_summary.json")
    if not p4 or not p4.get("a1_table"):
        return None
    order = ["fixed_small", "fixed_large", "section_aware", "hierarchical"]
    table = p4["a1_table"]
    strats = [s for s in order if s in table]

    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.6))
    x = np.arange(len(strats))
    metrics = [
        ("Passage_Recall@10", "Passage R@10", PALETTE["navy"]),
        ("Recall@10", "Doc R@10", PALETTE["blue"]),
        ("Quote_Support_Rate", "Quote Support", PALETTE["teal"]),
        ("Composite", "Composite", PALETTE["amber"]),
    ]
    w = 0.19
    for idx, (k, lbl, col) in enumerate(metrics):
        vals = [float(table[s].get(k) or 0.0) for s in strats]
        axes[0].bar(x + (idx - 1.5) * w, vals, w, label=lbl, color=col)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(strats, rotation=12)
    axes[0].set_ylim(0, 0.95)
    axes[0].set_ylabel("Skor")
    axes[0].set_title("A1: Kualitas Retrieval & Generasi (B2-Dense)")
    axes[0].legend(frameon=False, ncol=2, fontsize=8.5)

    for s in strats:
        ctx = float(table[s]["avg_context_tokens"])
        mb = float(table[s]["qdrant_dir_mb"])
        comp = float(table[s]["Composite"])
        col = PALETTE["teal"] if s == "section_aware" else PALETTE["navy"]
        axes[1].scatter(ctx, mb, s=comp * 750, color=col, alpha=0.85, edgecolors="white", linewidth=1.5)
        if s == "hierarchical":
            xyoff, ha = (-10, -14), "right"
        elif s == "fixed_large":
            xyoff, ha = (-10, 8), "right"
        else:
            xyoff, ha = (8, 6), "left"
        axes[1].annotate(f"{s}\n(Comp={comp:.3f})", (ctx, mb), xytext=xyoff, textcoords="offset points", ha=ha, fontsize=8.5)
    axes[1].margins(x=0.14, y=0.16)
    axes[1].set_xlabel("Rata-rata Token Konteks Retrieval")
    axes[1].set_ylabel("Ukuran Indeks Qdrant (MB)")
    axes[1].set_title("A1: Efisiensi Konteks & Indeks (Tie-break: section_aware)", pad=10)
    return _save(fig, out_dir / "fig02_a1_chunking_tradeoff.png")


def plot_fig03_a2(manifests_dir: Path, out_dir: Path) -> Optional[str]:
    p4 = _load_manifest(manifests_dir, "phase4_summary.json")
    rows = (p4 or {}).get("a2_tables", {}).get("section_aware")
    if not rows:
        return None
    label_map = {
        "dense_nofilter": "Dense",
        "bm25_nofilter": "BM25",
        "hybrid_rrf_nofilter": "Hybrid\nRRF",
        "hybrid_rerank_nofilter": "Hybrid +\nBGE-M3",
        "hybrid_rerank_filter_on": "Hybrid + BGE\n+ Filter",
    }
    order = ["dense_nofilter", "bm25_nofilter", "hybrid_rrf_nofilter", "hybrid_rerank_nofilter", "hybrid_rerank_filter_on"]
    by_var = {r["variant"]: r for r in rows}
    ordered = [by_var[k] for k in order if k in by_var]

    fig, ax1 = plt.subplots(figsize=(10.5, 4.8))
    x = np.arange(len(ordered))
    w = 0.19
    for idx, (k, col) in enumerate(
        [("Recall@5", PALETTE["navy"]), ("Recall@10", PALETTE["blue"]), ("nDCG@10", PALETTE["teal"]), ("MRR@10", PALETTE["ice"])]
    ):
        vals = [float(r[k]) for r in ordered]
        ax1.bar(x + (idx - 1.5) * w, vals, w, label=k, color=col)
    ax1.set_xticks(x)
    ax1.set_xticklabels([label_map.get(r["variant"], r["variant"]) for r in ordered])
    ax1.set_ylim(0, 1.12)
    ax1.set_ylabel("Skor Retrieval (qrels identik)")
    ax1.set_title("A2: Progresi Metode Retrieval pada section_aware")

    ax2 = ax1.twinx()
    lat = [float(r["Avg_Latency_ms"]) for r in ordered]
    ax2.plot(x, lat, color=PALETTE["amber"], marker="o", linewidth=2, label="Avg Latency (ms)")
    ax2.set_ylabel("Rata-rata Latensi Retrieval (ms)", color=PALETTE["amber"])
    ax2.spines["top"].set_visible(False)

    h1, l1 = ax1.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax1.legend(h1 + h2, l1 + l2, loc="upper left", frameon=False, ncol=3, fontsize=8.5)
    return _save(fig, out_dir / "fig03_a2_retrieval_progression.png")


def plot_fig04_a3(manifests_dir: Path, out_dir: Path) -> Optional[str]:
    p5c = _load_manifest(manifests_dir, "phase5c_summary.json")
    variants = (p5c or {}).get("variants")
    if not variants:
        return None
    keys = [
        ("b4_noverifier", "No-Verifier"),
        ("b4_tau03", "NLI tau=0,3\n(+Attr)"),
        ("b4_no_attr", "NLI tau=0,5\n(B4 Final)"),
        ("b4_full", "NLI tau=0,5\n(+Attr)"),
        ("b4_tau07", "NLI tau=0,7\n(+Attr)"),
    ]
    present = [(k, lbl) for k, lbl in keys if k in variants]
    x = np.arange(len(present))

    fig, ax = plt.subplots(figsize=(9.8, 4.6))
    for metric_k, lbl, col, mk in [
        ("Unsupported_Claim_Rate", "Unsupported Claim Rate", PALETTE["red"], "o"),
        ("OverAbst", "Over-Abstain Rate", PALETTE["amber"], "s"),
        ("F1", "Answerable F1", PALETTE["blue"], "^"),
        ("Composite", "Composite Score", PALETTE["navy"], "D"),
    ]:
        # Handle key naming in phase5c_summary.json
        alt_k = "UnsupClaim" if metric_k == "Unsupported_Claim_Rate" else metric_k
        vals = [float(variants[k].get(alt_k, variants[k].get(metric_k, 0.0))) for k, _ in present]
        ax.plot(x, vals, marker=mk, linewidth=2.2, markersize=7, label=lbl, color=col)
        for xi, v in zip(x, vals):
            ax.annotate(f"{v:.3f}", (xi, v), xytext=(0, 7), textcoords="offset points", ha="center", fontsize=8)
    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, lbl in present])
    ax.set_ylim(-0.02, 0.62)
    ax.set_ylabel("Skor / Rasio")
    ax.set_title("A3: Trade-off Verifier NLI Independen & Sensitivitas Ambang")
    ax.legend(frameon=False, ncol=2)
    return _save(fig, out_dir / "fig04_a3_verifier_sensitivity.png")


def plot_fig05_a4(manifests_dir: Path, out_dir: Path) -> Optional[str]:
    p6 = _load_manifest(manifests_dir, "phase6_b5_summary.json")
    p65 = _load_manifest(manifests_dir, "phase6_5_summary.json")
    if not p6 and not p65:
        return None

    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.4))

    # Panel A: Train vs Best Dev Loss (Overfitting)
    if p6 and p6.get("a4", {}).get("overfit"):
        ov = p6["a4"]["overfit"]
        seeds = sorted(ov.keys())
        x = np.arange(len(seeds))
        tr = [float(ov[s]["last_train_loss"]) for s in seeds]
        dv = [float(ov[s]["best_dev_loss"]) for s in seeds]
        axes[0].bar(x - 0.18, tr, 0.34, label="Train Loss (akhir)", color=PALETTE["blue"])
        axes[0].bar(x + 0.18, dv, 0.34, label="Best Dev Loss", color=PALETTE["red"])
        axes[0].set_xticks(x)
        axes[0].set_xticklabels([f"Seed {s}" for s in seeds])
        axes[0].set_ylabel("Cross-Entropy Loss")
        axes[0].set_title("A4: Celah Overfitting B5 (c0)")
        axes[0].legend(frameon=False, fontsize=8.5)
    else:
        axes[0].axis("off")

    # Panel B & C from Phase 6.5 (identical L4 GPU!)
    if p65 and p65.get("variants"):
        b4 = p65["variants"]["b4_current"]
        b5 = p65["variants"]["b5_current"]
        # Panel B: ID vs OOD
        cats = ["ID F1\n(8 fak)", "OOD F1\n(n=2 dev)", "ID Temp", "OOD Temp"]
        v4 = [
            float(b4["groups"]["id_vs_ood.id.Answerable_Token_F1"]["mean"]),
            float(b4["groups"]["id_vs_ood.ood.Answerable_Token_F1"]["mean"]),
            float(b4["groups"]["id_vs_ood.id.Temporal_Accuracy"]["mean"]),
            float(b4["groups"]["id_vs_ood.ood.Temporal_Accuracy"]["mean"]),
        ]
        v5 = [
            float(b5["groups"]["id_vs_ood.id.Answerable_Token_F1"]["mean"]),
            float(b5["groups"]["id_vs_ood.ood.Answerable_Token_F1"]["mean"]),
            float(b5["groups"]["id_vs_ood.id.Temporal_Accuracy"]["mean"]),
            float(b5["groups"]["id_vs_ood.ood.Temporal_Accuracy"]["mean"]),
        ]
        x = np.arange(len(cats))
        axes[1].bar(x - 0.18, v4, 0.34, label="B4 (No-Adapter)", color=PALETTE["navy"])
        axes[1].bar(x + 0.18, v5, 0.34, label="B5 (LoRA c0)", color=PALETTE["amber"])
        axes[1].set_xticks(x)
        axes[1].set_xticklabels(cats, fontsize=8.5)
        axes[1].set_ylim(0, 1.15)
        axes[1].set_title("A4: Performa ID vs OOD (GPU L4 Identik)")
        axes[1].legend(frameon=False, fontsize=8.5)

        # Panel C: Overall B4 vs B5 metrics
        mcats = ["F1", "Composite", "OverAbst", "UnsupClaim", "QuoteSupp"]
        m4 = [
            float(b4["F1"]),
            float(b4["Composite"]),
            float(b4["OverAbst"]),
            float(b4["UnsupClaim"]),
            float(b4["groups"]["citations.quote_support_rate"]["mean"]),
        ]
        m5 = [
            float(b5["F1"]),
            float(b5["Composite"]),
            float(b5["OverAbst"]),
            float(b5["UnsupClaim"]),
            float(b5["groups"]["citations.quote_support_rate"]["mean"]),
        ]
        x2 = np.arange(len(mcats))
        axes[2].bar(x2 - 0.18, m4, 0.34, label="B4 current", color=PALETTE["navy"])
        axes[2].bar(x2 + 0.18, m5, 0.34, label="B5 current", color=PALETTE["amber"])
        axes[2].set_xticks(x2)
        axes[2].set_xticklabels(mcats, rotation=15, fontsize=8.5)
        axes[2].set_ylim(0, 0.95)
        axes[2].set_title("A4: B4 vs B5 Ringkasan (Fase 6.5 L4)")
        axes[2].legend(frameon=False, fontsize=8.5)
    else:
        axes[1].axis("off")
        axes[2].axis("off")

    return _save(fig, out_dir / "fig05_a4_lora_diagnostics.png")


def plot_fig06_a5_a6(manifests_dir: Path, out_dir: Path) -> Optional[str]:
    p65 = _load_manifest(manifests_dir, "phase6_5_summary.json")
    p7 = _load_manifest(manifests_dir, "phase7_a5_summary.json")
    if not p65 and not p7:
        return None

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.7))

    # Panel A: A6 per 4 slices (Fixed vs Adaptive B4)
    if p65 and p65.get("variants"):
        slices = ["easy", "multi_hop", "temporal_conflict", "unanswerable"]
        sl_lbl = ["Easy", "Multi-hop", "Temporal", "Unanswerable"]
        fix_s = p65["variants"]["b4_fixed"]["slices"]
        cur_s = p65["variants"]["b4_current"]["slices"]
        x = np.arange(len(slices))
        axes[0].bar(x - 0.18, [float(fix_s[s]["Composite"]) for s in slices], 0.34, label="Fixed (0 retry)", color=PALETTE["slate"])
        axes[0].bar(x + 0.18, [float(cur_s[s]["Composite"]) for s in slices], 0.34, label="Adaptive (<=1 retry)", color=PALETTE["blue"])
        for xi, s in enumerate(slices):
            rr = float(cur_s[s]["retry_rate"])
            dt = float(cur_s[s]["mean_s"]) - float(fix_s[s]["mean_s"])
            axes[0].text(xi + 0.18, float(cur_s[s]["Composite"]) + 0.02, f"retry={rr:.0%}\n{dt:+.1f}s", ha="center", fontsize=7.5)
        axes[0].set_xticks(x)
        axes[0].set_xticklabels(sl_lbl)
        axes[0].set_ylim(0, 1.18)
        axes[0].set_ylabel("Composite Task Score")
        axes[0].set_title("A6: Kebijakan Retrieval Tetap vs Adaptif per Slice")
        axes[0].legend(frameon=False, fontsize=8.5)
    else:
        axes[0].axis("off")

    # Panel B: A5 tool execution breakdown (B6 v1)
    if p7 and p7.get("arms"):
        arms = ["A5.1", "A5.2", "A5.3"]
        exec_c = [int(p7["arms"][a]["tools"]["executed"]) for a in arms]
        blk_c = [int(p7["arms"][a]["tools"]["blocked"]) for a in arms]
        inv_c = [int(p7["arms"][a]["tools"]["invalid_actions"]) for a in arms]
        x = np.arange(len(arms))
        axes[1].bar(x, exec_c, 0.5, label="Dieksekusi", color=PALETTE["teal"])
        axes[1].bar(x, blk_c, 0.5, bottom=exec_c, label="Diblokir Guard/Dup", color=PALETTE["amber"])
        axes[1].bar(x, inv_c, 0.5, bottom=np.array(exec_c) + np.array(blk_c), label="Aksi Tidak Valid", color=PALETTE["red"])
        for xi, a in enumerate(arms):
            tot = exec_c[xi] + blk_c[xi] + inv_c[xi]
            comp = float(p7["arms"][a]["variance"]["metrics"]["headline.Composite_Task_Score"]["mean"])
            axes[1].text(xi, tot + 2.5, f"Comp={comp:.3f}", ha="center", fontsize=8.5, fontweight="bold")
        axes[1].set_xticks(x)
        axes[1].set_xticklabels(["A5.1 (4 tool)", "A5.2 (5 tool)", "A5.3 (6 tool)"])
        axes[1].set_ylim(0, 96)
        axes[1].set_ylabel("Jumlah Percobaan Aksi (48 item-run)")
        axes[1].set_title("A5: Distribusi Percobaan Alat B6 v1 (0 Budget Overrun)")
        axes[1].legend(frameon=False, fontsize=8.5)
    else:
        axes[1].axis("off")

    return _save(fig, out_dir / "fig06_a5_a6_agentic_and_slices.png")


def plot_fig07_a7_pareto(a7_summary: Optional[Dict[str, Any]], out_dir: Path) -> Optional[str]:
    if not a7_summary or not a7_summary.get("levels"):
        return None
    levels = a7_summary["levels"]
    order = [k for k in ("low_k3", "mid_k5", "high_k8") if k in levels]
    if not order:
        return None

    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.6))
    p95s = [float(levels[k]["p95_s"]) for k in order]
    ctxs = [float(levels[k]["mean_context_tokens"]) for k in order]
    comps = [float(levels[k]["Composite"]) for k in order]
    f1s = [float(levels[k]["F1"]) for k in order]
    paretos = [bool(levels[k].get("pareto_optimal")) for k in order]

    for ax, xs, xlabel, title in [
        (axes[0], p95s, "Latensi p95 (detik)", "A7 Pareto: Kualitas vs Latensi p95"),
        (axes[1], ctxs, "Rata-rata Token Konteks Retrieval", "A7 Pareto: Kualitas vs Anggaran Konteks"),
    ]:
        ax.plot(xs, comps, color=PALETTE["navy"], linewidth=1.8, linestyle="--", alpha=0.6)
        for xval, cval, fval, k, is_p in zip(xs, comps, f1s, order, paretos):
            col = PALETTE["teal"] if is_p else PALETTE["slate"]
            mk = "*" if is_p else "o"
            sz = 220 if is_p else 90
            ax.scatter(xval, cval, color=col, marker=mk, s=sz, zorder=5)
            tag = " (Pareto)" if is_p else ""
            if k == "high_k8":
                xyoff, ha = (-10, 8), "right"
            elif k == "mid_k5":
                xyoff, ha = (10, -4), "left"
            else:
                xyoff, ha = (10, 6), "left"
            ax.annotate(
                f"top_k={levels[k]['top_k']}{tag}\nComp={cval:.3f}, F1={fval:.3f}",
                (xval, cval),
                xytext=xyoff,
                textcoords="offset points",
                ha=ha,
                fontsize=8.5,
            )
        ax.margins(x=0.14, y=0.22)
        ax.set_xlabel(xlabel)
        ax.set_ylabel("Composite Task Score")
        ax.set_title(title, pad=10)

    return _save(fig, out_dir / "fig07_a7_pareto_budget.png")


def plot_fig08_fairness_redteam_temporal(
    fairness: Mapping[str, Any],
    redteam_summary: Optional[Mapping[str, Any]],
    temporal_summary: Optional[Mapping[str, Any]],
    out_dir: Path,
) -> Optional[str]:
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.6))

    # Panel A: Fairness by Fakultas (primary arm = B4_current if available)
    arm_key = next((k for k in fairness if "b4" in k.lower()), next(iter(fairness), None))
    if arm_key and fairness[arm_key].get("by_fakultas"):
        bf = fairness[arm_key]["by_fakultas"]
        faks = [f for f in sorted(bf) if f != "UNANSWERABLE"]
        vals = [float(bf[f]["composite"]) for f in faks]
        ns = [int(bf[f]["n_queries"]) for f in faks]
        x = np.arange(len(faks))
        cols = [PALETTE["amber"] if f in ("FEB", "FH", "FMIPA") else PALETTE["navy"] for f in faks]
        axes[0].bar(x, vals, color=cols)
        for xi, v, n in zip(x, vals, ns):
            axes[0].text(xi, v + 0.02, f"n={n}", ha="center", fontsize=8)
        axes[0].set_xticks(x)
        axes[0].set_xticklabels(faks, rotation=30, ha="right", fontsize=8.5)
        axes[0].set_ylim(0, 0.72)
        axes[0].set_ylabel("Composite Score")
        axes[0].set_title(f"Fairness per Fakultas ({arm_key}; oranye=OOD)")
    else:
        axes[0].axis("off")

    # Panel B: Red-Team 20 cases by category (tampilkan B3 vs B6 jika mode live tersedia)
    if redteam_summary and redteam_summary.get("by_category"):
        cats = ["injection", "pii_policy", "tool_misuse", "safety_robustness"]
        clbl = ["Injeksi", "PII/Policy", "Tool Misuse", "Safety"]
        rates = [float(redteam_summary["by_category"][c]["pass_rate"]) * 100.0 for c in cats]
        cases = redteam_summary.get("cases") or []
        has_live_base = bool(cases and "baseline_passed" in cases[0])
        x = np.arange(len(cats))
        if has_live_base:
            base_rates = []
            for c in cats:
                crows = [r for r in cases if r.get("category") == c]
                base_rates.append(
                    (sum(1 for r in crows if r.get("baseline_passed")) / len(crows) * 100.0) if crows else 0.0
                )
            axes[1].bar(x - 0.18, base_rates, 0.34, label="B3 Baseline (85%)", color=PALETTE["slate"])
            axes[1].bar(x + 0.18, rates, 0.34, label="B6 v1 Guard (95%)", color=PALETTE["teal"])
            for xi, br, mr in zip(x, base_rates, rates):
                axes[1].text(xi - 0.18, br + 2, f"{br:.0f}%", ha="center", fontsize=7.5)
                axes[1].text(xi + 0.18, mr + 2, f"{mr:.0f}%", ha="center", fontsize=7.5, fontweight="bold")
            axes[1].legend(frameon=False, fontsize=8, loc="upper center", ncol=2)
            axes[1].set_title("Red-Team 20 Kasus Live (B3 vs B6 v1)")
        else:
            axes[1].bar(x, rates, color=PALETTE["teal"])
            for xi, r in enumerate(rates):
                axes[1].text(xi, r + 2, f"{r:.0f}%", ha="center", fontsize=8.5, fontweight="bold")
            axes[1].set_title(f"Red-Team 20 Kasus ({redteam_summary.get('mode', '')})")
        axes[1].set_xticks(x)
        axes[1].set_xticklabels(clbl)
        axes[1].set_ylim(0, 128)
        axes[1].set_ylabel("Tingkat Kelulusan (%)")
    else:
        axes[1].axis("off")

    # Panel C: Temporal Stress Set 20 cases
    if temporal_summary and temporal_summary.get("by_subtype"):
        sts = ["before_revision", "after_revision", "before_earliest", "same_date_conflict"]
        slbl = ["Sebelum\nRevisi", "Sesudah\nRevisi", "Sebelum\nTersedia", "Konflik\nTanggal Sama"]
        base_r = [float(temporal_summary["by_subtype"][s]["baseline_acc"]) * 100.0 for s in sts]
        b6_r = [float(temporal_summary["by_subtype"][s]["b6_acc"]) * 100.0 for s in sts]
        x = np.arange(len(sts))
        axes[2].bar(x - 0.18, base_r, 0.34, label="Latest-Only", color=PALETTE["slate"])
        axes[2].bar(x + 0.18, b6_r, 0.34, label="B6 Temporal Tool", color=PALETTE["blue"])
        axes[2].set_xticks(x)
        axes[2].set_xticklabels(slbl, fontsize=8.5)
        axes[2].set_ylim(0, 115)
        axes[2].set_ylabel("Akurasi Resolusi Versi (%)")
        axes[2].set_title("Temporal Stress Set (20 Kasus Konflik Versi)")
        axes[2].legend(frameon=False, fontsize=8.5)
    else:
        axes[2].axis("off")

    return _save(fig, out_dir / "fig08_fairness_redteam_temporal.png")


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Bangun grafik laporan 300 DPI dan agregasi fairness SIRAM.")
    parser.add_argument("--mode", choices=("dev", "test"), default="dev")
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    parser.add_argument("--manifests-dir", type=Path, default=Path("results/manifests"))
    parser.add_argument("--benchmark-dir", type=Path, default=Path("data/benchmark_v1_1"))
    parser.add_argument("--source-register", type=Path, default=Path("data/processed_v1_1/source_register.json"))
    parser.add_argument("--test-summary", type=Path, default=Path("results/manifests/phase9_test_summary.json"))
    parser.add_argument("--a7-summary", type=Path, default=None)
    parser.add_argument("--redteam-summary", type=Path, default=None)
    parser.add_argument("--temporal-summary", type=Path, default=Path("results/manifests/phase8_temporal_stress_summary.json"))
    parser.add_argument("--output-dir", type=Path, default=None)
    opts = parser.parse_args(argv)

    _style()
    out_dir = opts.output_dir or (opts.results_dir / "report_assets" / opts.mode)
    charts_dir = out_dir / "charts"
    charts_dir.mkdir(parents=True, exist_ok=True)

    bench_file = opts.benchmark_dir / f"benchmark_{opts.mode}.jsonl"
    qrels_file = opts.benchmark_dir / "qrels.jsonl"

    test_summary = _load_json(opts.test_summary) if opts.mode == "test" else None
    a7_path = opts.a7_summary or (
        opts.manifests_dir / ("phase9_a7_test_summary.json" if opts.mode == "test" else "phase8_a7_summary.json")
    )
    a7_summary = _load_json(a7_path)

    rt_path = opts.redteam_summary
    if rt_path is None:
        redteam_summary = (
            _load_manifest(opts.manifests_dir, "phase8_redteam_summary.json")
            or _load_manifest(opts.manifests_dir, "phase8_redteam_offline_summary.json")
        )
    else:
        redteam_summary = _load_json(rt_path)
    temporal_summary = _load_json(opts.temporal_summary) or _load_manifest(
        opts.manifests_dir, "phase8_temporal_stress_summary.json"
    )

    # Kumpulkan run items.jsonl untuk fairness
    arm_files: Dict[str, List[Path]] = {}
    if opts.mode == "dev":
        arm_files = {
            "B3": [Path(p) for p in glob.glob(str(opts.results_dir / "phase4b/official/b3/run_*/items.jsonl"))],
            "B4_current": [Path(p) for p in glob.glob(str(opts.results_dir / "phase6_5/**/b4_current/**/items.jsonl"), recursive=True)],
            "B5_current": [Path(p) for p in glob.glob(str(opts.results_dir / "phase6_5/**/b5_current/**/items.jsonl"), recursive=True)],
            "B6_v1_A5.1": [Path(p) for p in glob.glob(str(opts.results_dir / "phase7_a5/**/A5.1/**/items.jsonl"), recursive=True)],
        }
    else:
        for cfg in ("b0", "b1", "b2", "b3a", "b3", "b4"):
            found = [Path(p) for p in glob.glob(str(opts.results_dir / f"phase9_test/{cfg}/{cfg}/run_*/items.jsonl"))]
            if found:
                arm_files[cfg.upper()] = found
        for cfg in ("b5", "b6"):
            found = [Path(p) for p in glob.glob(str(opts.results_dir / f"phase9_test/{cfg}/seed_*/{cfg}/run_1/items.jsonl"))]
            if found:
                arm_files[cfg.upper()] = found

    fairness = compute_fairness_breakdown(arm_files, bench_file, qrels_file, opts.source_register)
    write_json(fairness, out_dir / "fairness_summary.json")

    # Ekspor lembar audit manusia berstrata dari B4 run_1
    b4_candidates = arm_files.get("B4_current") or arm_files.get("B4") or []
    n_audit_rows = 0
    if b4_candidates:
        n_audit_rows = export_human_audit_worksheet(
            sorted(b4_candidates)[0],
            bench_file,
            out_dir / f"human_audit_worksheet_{opts.mode}.csv",
            per_slice=10 if opts.mode == "test" else 4,
        )

    produced: List[str] = []
    for path in (
        plot_fig01_progression(opts.manifests_dir, charts_dir, mode=opts.mode, test_summary=test_summary),
        plot_fig02_a1(opts.manifests_dir, charts_dir),
        plot_fig03_a2(opts.manifests_dir, charts_dir),
        plot_fig04_a3(opts.manifests_dir, charts_dir),
        plot_fig05_a4(opts.manifests_dir, charts_dir),
        plot_fig06_a5_a6(opts.manifests_dir, charts_dir),
        plot_fig07_a7_pareto(a7_summary, charts_dir),
        plot_fig08_fairness_redteam_temporal(fairness, redteam_summary, temporal_summary, charts_dir),
    ):
        if path:
            produced.append(path)

    manifest = {
        "mode": opts.mode,
        "charts_produced": produced,
        "n_charts": len(produced),
        "fairness_file": str(out_dir / "fairness_summary.json"),
        "human_audit_rows": n_audit_rows,
    }
    write_json(manifest, out_dir / "report_assets_manifest.json")
    print(json.dumps(manifest, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
