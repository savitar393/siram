#!/usr/bin/env python3
"""Buat data sintetis B5 dari dokumen RPS yang tidak dipakai dev/test.

    .venv/bin/python scripts/b5/make_synthetic.py --config configs/b5/data.yaml

Output:
    data/b5/train_synthetic.jsonl
    data/b5/synthetic_manifest.json

Data ini *extractive* dan sudah lolos cek kutipan verbatim. Tetap lakukan
spot-check manusia; field ``review_status`` disediakan untuk audit.
"""

# ruff: noqa: E402

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from siram.generation.b5.config import load_b5_data_config
from siram.generation.b5.data import (
    assert_no_leakage,
    corpus_by_doc_id,
    excluded_doc_and_course_ids,
    load_corpus_docs,
    validate_target,
)
from siram.generation.b5.synthetic import (
    generate_synthetic_examples,
    summarize_synthetic,
)
from siram.generation.rag import RetrievedPassage
from siram.io_utils import compute_file_sha256, write_json, write_jsonl


def _passages_from_row(row: Dict[str, Any], corpus: Dict[str, Dict[str, Any]]) -> List[RetrievedPassage]:
    passages: List[RetrievedPassage] = []
    for index, meta in enumerate(((row.get("metadata") or {}).get("passages") or []), start=1):
        doc = corpus.get(str(meta.get("doc_id")))
        if not doc:
            continue
        section = str(meta.get("section", ""))
        text = str((doc.get("sections") or {}).get(section) or "")
        if not text:
            continue
        version = str(doc.get("version") or "").strip()
        effective = str(doc.get("effective_date") or "").strip()
        if version or effective:
            text = f"[Versi: {version or '-'} | Efektif: {effective or '-'}]\n{text}"
        passages.append(
            RetrievedPassage(
                marker=str(meta.get("marker", f"S{index}")),
                chunk_id=str(meta.get("chunk_id", f"{doc.get('doc_id')}__{section}")),
                doc_id=str(doc.get("doc_id", "")),
                section=section,
                kode_mk=str(doc.get("kode_mk", "")),
                nama_mk=str(doc.get("nama_mk", "")),
                prodi=str(doc.get("prodi", "")),
                score=float(meta.get("score", 1.0)),
                rank=int(meta.get("rank", index)),
                text=text,
            )
        )
    return passages


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/b5/data.yaml"))
    args = parser.parse_args(argv)

    data_cfg = load_b5_data_config(args.config)
    data_cfg.output_dir.mkdir(parents=True, exist_ok=True)
    if not data_cfg.corpus_path.exists():
        print(f"[ERROR] Corpus tidak ditemukan: {data_cfg.corpus_path}")
        return 1

    corpus_docs = load_corpus_docs(data_cfg.corpus_path)
    corpus = corpus_by_doc_id(corpus_docs)
    excluded = excluded_doc_and_course_ids(data_cfg.benchmark_dir, corpus)
    print(
        f"Dokumen dev/test yang dikecualikan: {len(excluded['doc_ids'])} doc, "
        f"{len(excluded['kode_mk'])} kode_mk"
    )

    rows = generate_synthetic_examples(
        corpus_docs,
        excluded["doc_ids"],
        excluded["kode_mk"],
        data_cfg.synthetic,
    )

    valid_rows: List[Dict[str, Any]] = []
    rejected: List[Dict[str, Any]] = []
    for row in rows:
        passages = _passages_from_row(row, corpus)
        target = row.get("target") or {}
        errors = validate_target(target, passages)
        if errors:
            rejected.append({"id": row.get("id"), "errors": errors[:8]})
            continue
        valid_rows.append(row)

    if not valid_rows:
        print("[ERROR] Tidak ada data sintetis valid.")
        return 1

    try:
        assert_no_leakage(valid_rows, excluded["doc_ids"], source="synthetic")
    except ValueError as exc:
        print(f"[ERROR] {exc}")
        return 1

    out_path = write_jsonl(valid_rows, data_cfg.output_dir / "train_synthetic.jsonl")
    summary = summarize_synthetic(valid_rows)
    manifest = {
        "schema_version": "1.0",
        "config": data_cfg.as_dict(),
        "file": {
            "path": str(out_path),
            "sha256": compute_file_sha256(out_path),
            "n": len(valid_rows),
        },
        "summary": summary,
        "rejected": rejected,
        "excluded": {
            "n_docs_dev_test": len(excluded["doc_ids"]),
            "n_kode_mk_dev_test": len(excluded["kode_mk"]),
        },
        "note": (
            "Semua row memakai dokumen yang tidak muncul di qrels dev/test. "
            "review_status=auto_verified berarti kutipan sudah dicek, bukan jaminan kualitas isi."
        ),
    }
    write_json(manifest, data_cfg.output_dir / "synthetic_manifest.json")

    print("\n=== Ringkasan sintetis ===")
    print(f"  valid    : {len(valid_rows)} -> {out_path}")
    print(f"  rejected : {len(rejected)}")
    print(f"  by slice : {summary['by_slice']}")
    print(f"  by kind  : {summary['by_kind']}")
    print(f"  manifest : {data_cfg.output_dir / 'synthetic_manifest.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
