#!/usr/bin/env python3
"""Bangun data training/validasi B5 dari split train + dev.

Jalankan setelah Qdrant siap:
    .venv/bin/python scripts/b5/prepare_data.py --config configs/b5/data.yaml

Output:
    data/b5/train_core.jsonl   # 16 query train (target dari gold train)
    data/b5/dev_core.jsonl     # 16 query dev (hanya untuk eval loss)
    data/b5/data_manifest.json # hash, jumlah, audit leakage

Script ini TIDAK memakai test dan TIDAK mengubah retrieval/index/prompt B4.
"""

# ruff: noqa: E402

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

# Agar script bisa dijalankan tanpa `pip install -e .`.
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from siram.generation.adaptive import run_adaptive_retrieval
from siram.generation.b5.config import load_b5_data_config
from siram.generation.b5.data import (
    DEFAULT_OOD_FACULTIES,
    assert_no_ood_faculties,
    attach_oracle_evidence,
    build_target_from_record,
    build_training_example,
    corpus_by_doc_id,
    excluded_doc_and_course_ids,
    load_corpus_docs,
    validate_messages,
    validate_target,
)
from siram.generation.config import (
    DEFAULT_MAX_CHARS_PER_PARENT,
    DEFAULT_MAX_CHARS_PER_PASSAGE,
    AdaptiveConfig,
    GenerationConfig,
    RetrievalConfig,
)
from siram.generation.rag import RagRetriever
from siram.io_utils import compute_file_sha256, read_jsonl, write_json, write_jsonl


def _retrieval_config(raw: Dict[str, Any]) -> RetrievalConfig:
    return RetrievalConfig(
        mode=str(raw.get("mode", "hybrid_rerank")),
        strategy=str(raw.get("strategy", "section_aware")),
        collection=raw.get("collection") or None,
        qdrant_url=str(raw.get("qdrant_url", "http://localhost:6333")),
        top_k=int(raw.get("top_k", 5)),
        candidate_k=int(raw.get("candidate_k", 30)),
        max_chars_per_passage=int(raw.get("max_chars_per_passage", DEFAULT_MAX_CHARS_PER_PASSAGE)),
        max_chars_per_parent=int(raw.get("max_chars_per_parent", DEFAULT_MAX_CHARS_PER_PARENT)),
        dedup_by_doc=bool(raw.get("dedup_by_doc", False)),
        use_query_filters=bool(raw.get("use_query_filters", True)),
        rrf_k=int(raw.get("rrf_k", 60)),
    )


def _build_rows(
    split: str,
    records: List[Dict[str, Any]],
    retriever: RagRetriever,
    generation_config: GenerationConfig,
    corpus: Dict[str, Dict[str, Any]],
    *,
    use_oracle_fallback: bool,
    max_chars: int,
    limit: Optional[int],
    strict_excluded_doc_ids: Optional[Set[str]] = None,
    strict_excluded_faculties: Optional[Set[str]] = None,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    rows: List[Dict[str, Any]] = []
    skipped: List[Dict[str, Any]] = []
    selected = records[: int(limit)] if limit is not None and limit >= 0 else records

    for index, record in enumerate(selected, start=1):
        query = str(record.get("query", "")).strip()
        relevant = {
            str(doc_id)
            for doc_id in (record.get("relevant_doc_ids") or record.get("primary_doc_ids") or [])
            if str(doc_id).strip()
        }
        if strict_excluded_doc_ids and relevant & strict_excluded_doc_ids:
            skipped.append(
                {
                    "query_id": record.get("query_id"),
                    "reason": "strict_context: dokumen relevan train muncul di qrels dev/test",
                    "overlap_docs": sorted(relevant & strict_excluded_doc_ids),
                }
            )
            continue
        if strict_excluded_faculties:
            rel_faks = {
                str((corpus.get(d) or {}).get("kode_fakultas") or "").strip().upper()
                for d in relevant
            }
            if rel_faks & strict_excluded_faculties:
                skipped.append(
                    {
                        "query_id": record.get("query_id"),
                        "reason": "strict_context: dokumen relevan train berasal dari fakultas OOD",
                        "ood_faculties": sorted(rel_faks & strict_excluded_faculties),
                    }
                )
                continue
        try:
            adaptive_result = run_adaptive_retrieval(
                retriever,
                generation_config,
                query,
                client=None,
            )
            passages = adaptive_result.passages
        except Exception as exc:  # noqa: BLE001
            skipped.append(
                {"query_id": record.get("query_id"), "reason": f"retrieval_error: {exc}"}
            )
            continue

        if strict_excluded_doc_ids:
            passages = [p for p in passages if p.doc_id not in strict_excluded_doc_ids]
        if strict_excluded_faculties:
            passages = [
                p
                for p in passages
                if str((corpus.get(p.doc_id) or {}).get("kode_fakultas") or "").strip().upper()
                not in strict_excluded_faculties
            ]

        used_oracle = False
        if use_oracle_fallback:
            before = {(p.doc_id, p.section) for p in passages}
            passages = attach_oracle_evidence(
                passages,
                record,
                corpus,
                max_passages=generation_config.retrieval.top_k,
            )
            used_oracle = any((p.doc_id, p.section) not in before for p in passages)
        else:
            for idx_p, passage in enumerate(passages, start=1):
                passage.marker = f"S{idx_p}"
                passage.rank = idx_p

        target = build_target_from_record(record, passages)

        if target is None:
            skipped.append(
                {
                    "query_id": record.get("query_id"),
                    "reason": "tidak ada sitasi target yang bisa diverifikasi dari passage",
                }
            )
            continue

        errors = validate_target(target, passages, max_chars_per_passage=max_chars)
        if errors:
            skipped.append(
                {
                    "query_id": record.get("query_id"),
                    "reason": "target_invalid: " + "; ".join(errors[:5]),
                }
            )
            continue

        row = build_training_example(
            record,
            passages,
            target,
            source=f"benchmark_{split}",
            max_chars_per_passage=max_chars,
            extra_metadata={
                "oracle_evidence_used": used_oracle,
                "n_passages": len(passages),
                "retrieval_attempts": adaptive_result.attempts,
            },
        )
        msg_errors = validate_messages(row["messages"], target)
        if msg_errors:
            skipped.append(
                {
                    "query_id": record.get("query_id"),
                    "reason": "messages_invalid: " + "; ".join(msg_errors[:5]),
                }
            )
            continue
        print(
            f"[{split} {index:>2}/{len(selected)}] {record.get('query_id')} "
            f"passages={len(passages)} citations={len(target.get('citations', []))} "
            f"oracle={used_oracle}"
        )
        rows.append(row)
    return rows, skipped


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/b5/data_v4.yaml"))
    parser.add_argument("--benchmark-dir", type=Path, default=None, help="Override benchmark_dir")
    parser.add_argument("--processed-dir", type=Path, default=None, help="Override processed_dir")
    parser.add_argument("--output-dir", type=Path, default=None, help="Override output_dir")
    parser.add_argument("--qdrant-url", type=str, default=None, help="Override qdrant_url")
    parser.add_argument("--limit", type=int, default=None, help="Batasi jumlah query per split")
    parser.add_argument("--train-only", action="store_true", help="Lewati pembuatan dev_core")
    parser.add_argument(
        "--strict-context",
        action="store_true",
        help=(
            "Keluarkan semua passage/dokumen yang muncul di qrels dev/test (dan fakultas OOD "
            "FEB/FH/FMIPA) dari konteks training; query train yang dokumen relevannya overlap dilewati."
        ),
    )
    args = parser.parse_args(argv)

    data_cfg = load_b5_data_config(args.config)
    benchmark_dir = args.benchmark_dir or data_cfg.benchmark_dir
    processed_dir = args.processed_dir or data_cfg.processed_dir
    output_dir = args.output_dir or data_cfg.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    corpus_path = processed_dir / "corpus_structured.jsonl"
    train_records = read_jsonl(benchmark_dir / "benchmark_train.jsonl")
    dev_records = read_jsonl(benchmark_dir / "benchmark_dev.jsonl")

    if not corpus_path.exists():
        print(f"[ERROR] Corpus tidak ditemukan: {corpus_path}")
        return 1
    corpus_docs = load_corpus_docs(corpus_path)
    corpus = corpus_by_doc_id(corpus_docs)
    excluded = excluded_doc_and_course_ids(benchmark_dir, corpus)
    strict_excluded = excluded["doc_ids"] if args.strict_context else None
    ood_faculties = {
        str(f).strip().upper()
        for f in (data_cfg.synthetic.get("excluded_faculties") or DEFAULT_OOD_FACULTIES)
    }
    strict_ood = ood_faculties if args.strict_context else None

    raw_ret = dict(data_cfg.retrieval)
    if args.qdrant_url:
        raw_ret["qdrant_url"] = args.qdrant_url
    retrieval = _retrieval_config(raw_ret)
    generation_config = GenerationConfig(
        retrieval=retrieval,
        adaptive=AdaptiveConfig(
            planner=str(raw_ret.get("planner", "none")),  # type: ignore[arg-type]
            max_subqueries=int(raw_ret.get("max_subqueries", 3)),
            sufficiency=str(raw_ret.get("sufficiency", "calibrated")),  # type: ignore[arg-type]
            sufficiency_threshold=float(raw_ret.get("sufficiency_threshold", 0.95)),
            max_retrieval_retries=int(raw_ret.get("max_retrieval_retries", 1)),
            use_verifier=bool(raw_ret.get("use_verifier", True)),
            check_attribution=bool(raw_ret.get("check_attribution", False)),
        ),
        processed_dir=processed_dir,
        benchmark_dir=benchmark_dir,
    )

    print(
        f"Retrieval: mode={retrieval.mode} strategy={retrieval.strategy} "
        f"top_k={retrieval.top_k} max_chars={retrieval.max_chars_per_passage}"
    )
    retriever = RagRetriever(generation_config, show_progress=False)
    try:
        train_rows, train_skipped = _build_rows(
            "train",
            train_records,
            retriever,
            generation_config,
            corpus,
            use_oracle_fallback=True,
            max_chars=retrieval.max_chars_per_passage,
            limit=args.limit,
            strict_excluded_doc_ids=strict_excluded,
            strict_excluded_faculties=strict_ood,
        )
        dev_rows: List[Dict[str, Any]] = []
        dev_skipped: List[Dict[str, Any]] = []
        if not args.train_only:
            dev_rows, dev_skipped = _build_rows(
                "dev",
                dev_records,
                retriever,
                generation_config,
                corpus,
                use_oracle_fallback=False,
                max_chars=retrieval.max_chars_per_passage,
                limit=args.limit,
            )
    finally:
        retriever.close()

    if not train_rows:
        print("[ERROR] Tidak ada row train yang valid. Cek Qdrant/retrieval.")
        return 1

    if args.strict_context:
        assert_no_ood_faculties(train_rows, corpus, ood_faculties=ood_faculties, source="train_core_strict")

    suffix = "_strict" if args.strict_context else ""
    train_path = write_jsonl(train_rows, output_dir / f"train_core{suffix}.jsonl")
    dev_path = write_jsonl(dev_rows, output_dir / "dev_core.jsonl")
    manifest_path = output_dir / f"data_manifest{suffix}.json"

    train_doc_ids = {
        str(p.get("doc_id"))
        for row in train_rows
        for p in ((row.get("metadata") or {}).get("passages") or [])
    }
    overlap = sorted(train_doc_ids & excluded["doc_ids"])

    manifest = {
        "schema_version": "1.0",
        "config": data_cfg.as_dict(),
        "files": {
            "train_core": {
                "path": str(train_path),
                "sha256": compute_file_sha256(train_path),
                "n": len(train_rows),
            },
            "dev_core": {
                "path": str(dev_path),
                "sha256": compute_file_sha256(dev_path),
                "n": len(dev_rows),
            },
        },
        "counts": {
            "train": len(train_rows),
            "dev": len(dev_rows),
            "train_skipped": len(train_skipped),
            "dev_skipped": len(dev_skipped),
            "train_oracle_evidence_used": sum(
                1 for row in train_rows if (row.get("metadata") or {}).get("oracle_evidence_used")
            ),
        },
        "skipped": {"train": train_skipped, "dev": dev_skipped},
        "strict_context": bool(args.strict_context),
        "leakage_audit": {
            "excluded_docs_dev_test": len(excluded["doc_ids"]),
            "excluded_kode_mk_dev_test": len(excluded["kode_mk"]),
            "train_docs_overlapping_dev_test": overlap,
            "note": (
                "Default query-level: dokumen train yang juga muncul di dev/test boleh dipakai "
                "untuk query train-nya sendiri. Mode --strict-context membuang semua passage "
                "dev/test dan melewati query train yang dokumen relevannya overlap."
            ),
        },
        "retrieval": retrieval.as_dict(),
    }
    write_json(manifest, manifest_path)

    print("\n=== Ringkasan data B5 ===")
    print(f"  train core : {len(train_rows)} -> {train_path}")
    print(f"  dev core   : {len(dev_rows)} -> {dev_path}")
    print(f"  skipped    : train={len(train_skipped)} dev={len(dev_skipped)}")
    print(f"  oracle     : {manifest['counts']['train_oracle_evidence_used']} row train")
    if overlap:
        print(f"  overlap    : {len(overlap)} dokumen train juga ada di dev/test (lihat manifest)")
    print(f"  strict     : {bool(args.strict_context)}")
    print(f"  manifest   : {manifest_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
