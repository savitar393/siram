#!/usr/bin/env python3
"""Audit leakage B5 pada level query, qrels, dokumen, dan konteks training.

    python scripts/b5/audit_leakage.py
    python scripts/b5/audit_leakage.py --strict   # exit 1 bila ada overlap konteks

Default tidak mengubah apa pun; hanya melaporkan.
"""

from __future__ import annotations

# ruff: noqa: E402

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Set

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from siram.generation.b5.data import (
    DEFAULT_OOD_FACULTIES,
    corpus_by_doc_id,
    excluded_doc_and_course_ids,
    find_ood_faculty_hits,
    load_corpus_docs,
    normalize_ws,
    validate_messages,
)
from siram.io_utils import read_jsonl


def _rows(path: Path) -> List[Dict[str, Any]]:
    return read_jsonl(path) if path.exists() else []


def _doc_ids(rows: List[Dict[str, Any]]) -> Set[str]:
    out: Set[str] = set()
    for row in rows:
        out.update(str(d) for d in (row.get("relevant_doc_ids") or []))
        out.update(str(d) for d in (row.get("primary_doc_ids") or []))
    return out


def _contexts(rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    out = []
    for row in rows:
        docs = {
            str(p.get("doc_id"))
            for p in ((row.get("metadata") or {}).get("passages") or [])
            if p.get("doc_id")
        }
        out.append({"id": row.get("id"), "docs": docs})
    return out


def _evidence_in_train(train_rows: List[Dict[str, Any]], test_rows: List[Dict[str, Any]]) -> List[Dict[str, str]]:
    blob = normalize_ws(
        " ".join(
            str(message.get("content", ""))
            for row in train_rows
            for message in (row.get("messages") or [])
        )
    )
    hits = []
    for row in test_rows:
        for span in row.get("evidence_spans") or []:
            normalized = normalize_ws(span)
            if normalized and normalized in blob:
                hits.append(
                    {
                        "query_id": str(row.get("query_id")),
                        "evidence": normalized[:160],
                    }
                )
    return hits


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark-dir", type=Path, default=Path("data/benchmark_v1_1"))
    parser.add_argument("--data-dir", type=Path, default=Path("data/b5_v4"))
    parser.add_argument("--processed-dir", type=Path, default=Path("data/processed_v1_1"))
    parser.add_argument(
        "--ood-faculties",
        nargs="*",
        default=list(DEFAULT_OOD_FACULTIES),
        help="Daftar kode fakultas OOD yang wajib absen dari data training (A4)",
    )
    parser.add_argument("--strict", action="store_true", help="Exit 1 bila ada overlap atau pelanggaran OOD/format")
    args = parser.parse_args(argv)

    benchmark = args.benchmark_dir
    train = _rows(benchmark / "benchmark_train.jsonl")
    dev = _rows(benchmark / "benchmark_dev.jsonl")
    test = _rows(benchmark / "benchmark_test.jsonl")
    qrels = _rows(benchmark / "qrels.jsonl")

    split_ids = {
        "train": {str(r.get("query_id")) for r in train},
        "dev": {str(r.get("query_id")) for r in dev},
        "test": {str(r.get("query_id")) for r in test},
    }
    qrels_ids = {str(row.get("query_id")) for row in qrels}

    corpus = corpus_by_doc_id(load_corpus_docs(args.processed_dir / "corpus_structured.jsonl"))
    excluded = excluded_doc_and_course_ids(benchmark, corpus)
    excluded_docs = excluded["doc_ids"]
    excluded_kode = excluded["kode_mk"]

    train_docs, dev_docs, test_docs = _doc_ids(train), _doc_ids(dev), _doc_ids(test)
    core_rows = _rows(args.data_dir / "train_core.jsonl")
    strict_rows = _rows(args.data_dir / "train_core_strict.jsonl")
    context_core = _contexts(core_rows)
    context_strict = _contexts(strict_rows)
    synthetic = _rows(args.data_dir / "train_synthetic.jsonl")
    strict_present = (args.data_dir / "train_core_strict.jsonl").exists()

    def context_hits(rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        return [
            {"id": row["id"], "doc_ids": sorted(row["docs"] & excluded_docs)}
            for row in rows
            if row["docs"] & excluded_docs
        ]

    synthetic_docs = {
        str(d)
        for row in synthetic
        for d in (
            list((row.get("metadata") or {}).get("doc_ids") or [])
            + [
                str(p.get("doc_id"))
                for p in ((row.get("metadata") or {}).get("passages") or [])
                if p.get("doc_id")
            ]
        )
        if d
    }
    synthetic_kode = {
        str(corpus[d].get("kode_mk"))
        for d in synthetic_docs
        if d in corpus and corpus[d].get("kode_mk")
    }
    synthetic_hits = sorted(synthetic_docs & excluded_docs)
    synthetic_kode_hits = sorted(synthetic_kode & excluded_kode)

    ood_list = [str(f).strip().upper() for f in args.ood_faculties if str(f).strip()]
    strict_ood_hits = find_ood_faculty_hits(strict_rows, corpus, ood_faculties=ood_list)
    synthetic_ood_hits = find_ood_faculty_hits(synthetic, corpus, ood_faculties=ood_list)

    format_errors = [
        {"id": row.get("id"), "errors": errs[:4]}
        for row in [*strict_rows, *synthetic]
        for errs in [validate_messages(row.get("messages") or [], row.get("target"))]
        if errs
    ]

    out = {
        "query_ids": {
            "counts": {name: len(ids) for name, ids in split_ids.items()},
            "qrels_query_ids": len(qrels_ids),
            "qrels_ids_covered_by_splits": len(qrels_ids & set().union(*split_ids.values())),
            "overlap": {
                "train_dev": sorted(split_ids["train"] & split_ids["dev"]),
                "train_test": sorted(split_ids["train"] & split_ids["test"]),
                "dev_test": sorted(split_ids["dev"] & split_ids["test"]),
            },
        },
        "benchmark_docs": {
            "counts": {
                "train": len(train_docs),
                "dev": len(dev_docs),
                "test": len(test_docs),
            },
            "overlap": {
                "train_dev": sorted(train_docs & dev_docs),
                "train_test": sorted(train_docs & test_docs),
                "dev_test": sorted(dev_docs & test_docs),
            },
        },
        "contexts": {
            "train_core_rows": len(context_core),
            "train_core_rows_with_dev_test_docs": context_hits(context_core),
            "train_core_strict_rows": len(context_strict),
            "train_core_strict_rows_with_dev_test_docs": context_hits(context_strict),
        },
        "synthetic": {
            "rows": len(synthetic),
            "docs": len(synthetic_docs),
            "overlap_docs_dev_test": synthetic_hits,
            "overlap_kode_mk_dev_test": synthetic_kode_hits,
        },
        "ood_purity": {
            "ood_faculties": ood_list,
            "train_core_strict_ood_hits": strict_ood_hits,
            "train_synthetic_ood_hits": synthetic_ood_hits,
        },
        "format_errors": format_errors[:20],
        "n_format_errors": len(format_errors),
        "test_evidence_in_train_core": _evidence_in_train(strict_rows or core_rows, test),
        "strict_context_expected": {
            "train_core_strict_present": strict_present,
            "train_core_strict_clean": strict_present and not context_hits(context_strict),
            "synthetic_clean": not synthetic_hits and not synthetic_kode_hits,
            "ood_clean": not strict_ood_hits and not synthetic_ood_hits,
            "format_clean": not format_errors,
        },
    }

    print(json.dumps(out, indent=2, ensure_ascii=False))
    strict_context = context_strict if context_strict else context_core
    violations = (
        not strict_present
        or bool(context_hits(strict_context))
        or bool(synthetic_hits)
        or bool(synthetic_kode_hits)
        or bool(strict_ood_hits)
        or bool(synthetic_ood_hits)
        or bool(format_errors)
    )
    if args.strict and violations:
        print(
            "\n[STRICT] Gagal audit B5: ditemukan overlap dev/test, kebocoran OOD, atau format pesan tidak valid.",
            file=sys.stderr,
        )
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
