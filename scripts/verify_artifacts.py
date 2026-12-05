#!/usr/bin/env python3
"""Verifikasi artefak pipeline SIRAM terhadap manifest dan benchmark terkunci.

Contoh:
    .venv/bin/python scripts/verify_artifacts.py
    .venv/bin/python scripts/verify_artifacts.py --deep
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

from siram.ingestion.corpus import compute_corpus_content_sha256
from siram.io_utils import compute_file_sha256, read_jsonl
from siram.retrieval.chunking import compute_chunk_texts_sha256


def _load_json(path: Path) -> Dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--processed-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--embeddings-dir", type=Path, default=Path("data/embeddings"))
    parser.add_argument("--benchmark-dir", type=Path, default=Path("data/benchmark"))
    parser.add_argument("--strategy", default="fixed_large")
    parser.add_argument("--expected-pdfs", type=int, default=6313)
    parser.add_argument("--expected-docs", type=int, default=6291)
    parser.add_argument("--expected-chunks", type=int, default=70327)
    parser.add_argument("--expected-qrels", type=int, default=304)
    parser.add_argument("--expected-test", type=int, default=68)
    parser.add_argument("--expected-test-answerable", type=int, default=51)
    parser.add_argument("--deep", action="store_true", help="Hitung ulang hash teks chunk")
    args = parser.parse_args()

    failures: List[str] = []
    warnings: List[str] = []

    def check(name: str, condition: bool, detail: str = "") -> None:
        if condition:
            print(f"PASS  {name}" + (f"  ({detail})" if detail else ""))
        else:
            print(f"FAIL  {name}" + (f"  ({detail})" if detail else ""))
            failures.append(name)

    ingestion = _load_json(args.processed_dir / "ingestion_stats.json")
    source_register = _load_json(args.processed_dir / "source_register.json")
    chunk_stats = _load_json(args.processed_dir / "chunk_stats.json")
    embedding_manifest = _load_json(
        args.embeddings_dir / f"{args.strategy}_embedding_manifest.json"
    )
    split_manifest = _load_json(args.benchmark_dir / "split_manifest.json")

    check("ingestion_stats.json ada", bool(ingestion))
    check("source_register.json ada", bool(source_register))
    check("chunk_stats.json ada", isinstance(chunk_stats, list) and bool(chunk_stats))
    check("embedding manifest ada", bool(embedding_manifest))
    check("split_manifest.json ada", bool(split_manifest))

    dedup = ingestion.get("deduplication_stats", {}) if ingestion else {}
    check(
        "jumlah PDF input",
        int(dedup.get("total_input", -1)) == args.expected_pdfs,
        f"{dedup.get('total_input')} vs {args.expected_pdfs}",
    )
    check(
        "jumlah dokumen korpus",
        int(dedup.get("final_corpus_count", -1)) == args.expected_docs,
        f"{dedup.get('final_corpus_count')} vs {args.expected_docs}",
    )
    corpus_path = args.processed_dir / "corpus_structured.jsonl"
    corpus_docs = read_jsonl(corpus_path) if corpus_path.exists() else []
    corpus_content_sha = source_register.get("corpus_content_sha256") or (
        compute_corpus_content_sha256(corpus_docs) if corpus_docs else ""
    )
    check(
        "corpus content hash tercatat/terhitung",
        bool(corpus_content_sha),
        corpus_content_sha,
    )
    corpus_file_sha = source_register.get("corpus_file_sha256") or source_register.get(
        "corpus_sha256", ""
    )
    check(
        "corpus file hash tercatat",
        bool(corpus_file_sha),
        corpus_file_sha,
    )

    rows = {str(row.get("strategy")): row for row in chunk_stats} if isinstance(chunk_stats, list) else {}
    row = rows.get(args.strategy, {})
    check(f"statistik {args.strategy} ada", bool(row))
    check(
        f"jumlah chunk {args.strategy}",
        int(row.get("total_chunks", -1)) == args.expected_chunks,
        f"{row.get('total_chunks')} vs {args.expected_chunks}",
    )
    chunk_path = args.processed_dir / f"chunks_{args.strategy}.jsonl"
    chunks_for_hash = None
    if chunk_path.exists() and not row.get("chunk_texts_sha256"):
        chunks_for_hash = read_jsonl(chunk_path)
        row["chunk_texts_sha256"] = compute_chunk_texts_sha256(chunks_for_hash)
    check(
        f"chunk_texts_sha256 {args.strategy} tercatat/terhitung",
        bool(row.get("chunk_texts_sha256")),
        row.get("chunk_texts_sha256", ""),
    )

    check(
        "jumlah chunk di embedding manifest",
        int(embedding_manifest.get("chunks", -1)) == args.expected_chunks,
        f"{embedding_manifest.get('chunks')} vs {args.expected_chunks}",
    )
    check(
        "dimensi embedding",
        int(embedding_manifest.get("dim", -1)) == 384,
        str(embedding_manifest.get("dim")),
    )
    npz_path = args.embeddings_dir / f"{args.strategy}_e5small.npz"
    if npz_path.exists():
        data = np.load(npz_path, allow_pickle=True)
        vectors = np.asarray(data["vectors"])
        chunk_ids = data["chunk_ids"]
        meta = dict(data["meta"][0]) if "meta" in data else {}
        fingerprint = embedding_manifest.get("texts_fingerprint") or meta.get(
            "texts_fingerprint", ""
        )
        check("embedding texts_fingerprint tercatat", bool(fingerprint), fingerprint)
        check("bentuk vektor", vectors.shape == (args.expected_chunks, 384), str(vectors.shape))
        check("jumlah chunk_ids", len(chunk_ids) == args.expected_chunks, str(len(chunk_ids)))
    else:
        check(f"{npz_path.name} ada", False)

    if args.deep:
        chunk_path = args.processed_dir / f"chunks_{args.strategy}.jsonl"
        if chunk_path.exists():
            chunks = read_jsonl(chunk_path)
            actual_text_hash = compute_chunk_texts_sha256(chunks)
            check(
                "chunk_texts_sha256 cocok dengan file chunk",
                actual_text_hash == row.get("chunk_texts_sha256"),
                actual_text_hash,
            )
        else:
            check(f"{chunk_path.name} ada", False)

    test_path = args.benchmark_dir / "benchmark_test.jsonl"
    qrels_path = args.benchmark_dir / "qrels.jsonl"
    test = read_jsonl(test_path) if test_path.exists() else []
    qrels = read_jsonl(qrels_path) if qrels_path.exists() else []
    check("jumlah query test", len(test) == args.expected_test, f"{len(test)} vs {args.expected_test}")
    check("jumlah qrels", len(qrels) == args.expected_qrels, f"{len(qrels)} vs {args.expected_qrels}")
    answerable = [q for q in test if str(q.get("answerability")) == "answerable"]
    check(
        "jumlah query test answerable",
        len(answerable) == args.expected_test_answerable,
        f"{len(answerable)} vs {args.expected_test_answerable}",
    )
    positive = {
        str(row["query_id"])
        for row in qrels
        if int(row.get("relevance_level") or 0) >= 1
    }
    missing = [q["query_id"] for q in answerable if str(q["query_id"]) not in positive]
    check("semua query answerable punya qrel positif", not missing, ",".join(missing[:5]))

    for key in ("train", "dev", "test", "all"):
        info = (split_manifest.get("files") or {}).get(key, {})
        path = args.benchmark_dir / info.get("file", "")
        if path.exists() and info.get("sha256"):
            check(
                f"hash split {key}",
                compute_file_sha256(path) == info["sha256"],
            )

    if warnings:
        print("\nWarnings:")
        for warning in warnings:
            print(f"- {warning}")
    print(f"\nRingkasan: {len(failures)} failure, {len(warnings)} warning")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
