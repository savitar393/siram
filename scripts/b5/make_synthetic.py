#!/usr/bin/env python3
"""Buat data sintetis B5 v4 (retrieval-matched + bebas dev/test + bebas OOD + NLI gate).

    .venv/bin/python scripts/b5/make_synthetic.py --config configs/b5/data_v4.yaml

Output:
    <output_dir>/train_synthetic.jsonl
    <output_dir>/synthetic_manifest.json

Data ini bersifat *extractive*, bebas dokumen dev/test maupun fakultas OOD
(FEB, FH, FMIPA), dan dapat dipasangkan dengan top-5 chunk nyata dari retriever
``section_aware`` serta disaring gerbang NLI entailment >= 0,7.
"""

# ruff: noqa: E402

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from siram.config import DEFAULT_NLI_VERIFIER_MODEL
from siram.generation.b5.config import load_b5_data_config
from siram.generation.b5.data import (
    DEFAULT_OOD_FACULTIES,
    assert_no_leakage,
    assert_no_ood_faculties,
    corpus_by_doc_id,
    excluded_doc_and_course_ids,
    load_corpus_docs,
    validate_messages,
)
from siram.generation.b5.synthetic import (
    generate_synthetic_examples,
    summarize_synthetic,
)
from siram.generation.config import (
    DEFAULT_MAX_CHARS_PER_PARENT,
    DEFAULT_MAX_CHARS_PER_PASSAGE,
    GenerationConfig,
    RetrievalConfig,
)
from siram.io_utils import compute_file_sha256, write_json, write_jsonl


def _build_retriever(
    raw: Dict[str, Any],
    *,
    processed_dir: Path,
    benchmark_dir: Path,
    qdrant_url: Optional[str] = None,
) -> Any:
    from siram.generation.rag import RagRetriever

    retrieval = RetrievalConfig(
        mode=str(raw.get("mode", "hybrid_rerank")),
        strategy=str(raw.get("strategy", "section_aware")),
        collection=raw.get("collection") or None,
        qdrant_url=str(qdrant_url or raw.get("qdrant_url", "http://localhost:6333")),
        top_k=int(raw.get("top_k", 5)),
        candidate_k=int(raw.get("candidate_k", 30)),
        max_chars_per_passage=int(raw.get("max_chars_per_passage", DEFAULT_MAX_CHARS_PER_PASSAGE)),
        max_chars_per_parent=int(raw.get("max_chars_per_parent", DEFAULT_MAX_CHARS_PER_PARENT)),
        dedup_by_doc=bool(raw.get("dedup_by_doc", False)),
        use_query_filters=bool(raw.get("use_query_filters", True)),
        rrf_k=int(raw.get("rrf_k", 60)),
    )
    gen_cfg = GenerationConfig(
        retrieval=retrieval,
        processed_dir=processed_dir,
        benchmark_dir=benchmark_dir,
    )
    return RagRetriever(gen_cfg, show_progress=False)


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/b5/data_v4.yaml"))
    parser.add_argument("--benchmark-dir", type=Path, default=None, help="Override benchmark_dir")
    parser.add_argument("--processed-dir", type=Path, default=None, help="Override processed_dir")
    parser.add_argument("--output-dir", type=Path, default=None, help="Override output_dir")
    parser.add_argument("--qdrant-url", type=str, default=None, help="Override qdrant_url")
    parser.add_argument(
        "--use-retriever",
        action="store_true",
        default=None,
        help="Ambil top-5 chunk nyata (+ distraktor) dari Qdrant untuk setiap contoh sintetis",
    )
    parser.add_argument(
        "--no-retriever",
        action="store_true",
        help="Matikan retriever (hanya untuk smoke test offline tanpa Qdrant)",
    )
    parser.add_argument(
        "--nli-gate",
        action="store_true",
        default=None,
        help="Aktifkan gerbang NLI entailment per klaim (default mengikuti config YAML)",
    )
    parser.add_argument(
        "--no-nli-gate",
        action="store_true",
        help="Matikan gerbang NLI (hanya untuk smoke test CPU)",
    )
    parser.add_argument(
        "--nli-threshold",
        type=float,
        default=None,
        help="Ambang entailment NLI (default 0.7 sesuai §4.3)",
    )
    parser.add_argument(
        "--nli-model",
        type=str,
        default=DEFAULT_NLI_VERIFIER_MODEL,
        help="Model NLI untuk menyaring klaim sintetis",
    )
    parser.add_argument(
        "--nli-device",
        type=str,
        default=None,
        help="Perangkat NLI (mis. cuda / cpu; None = otomatis)",
    )
    args = parser.parse_args(argv)

    data_cfg = load_b5_data_config(args.config)
    benchmark_dir = args.benchmark_dir or data_cfg.benchmark_dir
    processed_dir = args.processed_dir or data_cfg.processed_dir
    output_dir = args.output_dir or data_cfg.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    corpus_path = processed_dir / "corpus_structured.jsonl"
    if not corpus_path.exists():
        print(f"[ERROR] Corpus tidak ditemukan: {corpus_path}")
        return 1

    syn_cfg = dict(data_cfg.synthetic)
    if args.nli_threshold is not None:
        syn_cfg["nli_threshold"] = float(args.nli_threshold)
    use_retriever = bool(syn_cfg.get("use_retriever", False))
    if args.use_retriever:
        use_retriever = True
    if args.no_retriever:
        use_retriever = False
    use_nli_gate = bool(syn_cfg.get("use_nli_gate", False))
    if args.nli_gate:
        use_nli_gate = True
    if args.no_nli_gate:
        use_nli_gate = False

    ood_faculties = [
        str(f).strip().upper()
        for f in (syn_cfg.get("excluded_faculties") or DEFAULT_OOD_FACULTIES)
    ]

    corpus_docs = load_corpus_docs(corpus_path)
    corpus = corpus_by_doc_id(corpus_docs)
    excluded = excluded_doc_and_course_ids(benchmark_dir, corpus)
    print(
        f"Dokumen dikecualikan: {len(excluded['doc_ids'])} doc dev/test, "
        f"{len(excluded['kode_mk'])} kode_mk, OOD={ood_faculties}"
    )

    retriever = None
    nli_scorer = None
    if use_retriever:
        print("Mengaktifkan retriever nyata untuk konteks sintetis (retrieval-matched)...")
        retriever = _build_retriever(
            dict(data_cfg.retrieval),
            processed_dir=processed_dir,
            benchmark_dir=benchmark_dir,
            qdrant_url=args.qdrant_url,
        )
    if use_nli_gate:
        from siram.generation.nli import HFNLIScorer

        print(
            f"Mengaktifkan gerbang NLI ({args.nli_model}, "
            f"threshold={syn_cfg.get('nli_threshold', 0.7)}, device={args.nli_device or 'auto'})..."
        )
        nli_scorer = HFNLIScorer(args.nli_model, device=args.nli_device)

    try:
        rows = generate_synthetic_examples(
            corpus_docs,
            excluded["doc_ids"],
            excluded["kode_mk"],
            syn_cfg,
            retriever=retriever,
            nli_scorer=nli_scorer,
        )
    finally:
        if retriever is not None:
            retriever.close()

    valid_rows: List[Dict[str, Any]] = []
    rejected: List[Dict[str, Any]] = []
    for row in rows:
        target = row.get("target") or {}
        errors = validate_messages(row.get("messages") or [], target)
        if errors:
            rejected.append({"id": row.get("id"), "errors": errors[:8]})
            continue
        valid_rows.append(row)

    if not valid_rows:
        print("[ERROR] Tidak ada data sintetis valid.")
        return 1

    try:
        assert_no_leakage(valid_rows, excluded["doc_ids"], source="synthetic")
        assert_no_ood_faculties(valid_rows, corpus, ood_faculties=ood_faculties, source="synthetic")
    except ValueError as exc:
        print(f"[ERROR] {exc}")
        return 1

    out_path = write_jsonl(valid_rows, output_dir / "train_synthetic.jsonl")
    summary = summarize_synthetic(valid_rows)
    manifest = {
        "schema_version": "1.1",
        "config": data_cfg.as_dict(),
        "file": {
            "path": str(out_path),
            "sha256": compute_file_sha256(out_path),
            "n": len(valid_rows),
        },
        "summary": summary,
        "retrieval_matched": use_retriever,
        "nli_gate": {
            "enabled": use_nli_gate,
            "model": args.nli_model if use_nli_gate else "",
            "threshold": float(syn_cfg.get("nli_threshold", 0.7)) if use_nli_gate else None,
        },
        "rejected": rejected,
        "excluded": {
            "n_docs_dev_test": len(excluded["doc_ids"]),
            "n_kode_mk_dev_test": len(excluded["kode_mk"]),
            "ood_faculties": ood_faculties,
        },
        "note": (
            "Semua row bebas dokumen dev/test dan bebas fakultas OOD (FEB/FH/FMIPA). "
            "review_status=auto_verified berarti kutipan verbatim (+ gerbang NLI bila aktif) lolos."
        ),
    }
    write_json(manifest, output_dir / "synthetic_manifest.json")

    print("\n=== Ringkasan sintetis B5 v4 ===")
    print(f"  valid    : {len(valid_rows)} -> {out_path}")
    print(f"  rejected : {len(rejected)}")
    print(f"  by slice : {summary['by_slice']}")
    print(f"  by kind  : {summary['by_kind']}")
    print(f"  ret_match: {summary['n_retrieval_matched']}/{len(valid_rows)}")
    print(f"  nli_gated: {summary['n_nli_gated']}/{len(valid_rows)}")
    print(f"  manifest : {output_dir / 'synthetic_manifest.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
