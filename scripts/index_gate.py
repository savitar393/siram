#!/usr/bin/env python3
"""Index Gate (patch P15, gerbang G1): koleksi Qdrant harus cocok dengan korpus dan qrels.

Pemeriksaan per strategi:
  1. `points_count` sama dengan jumlah baris `chunks_<strategi>.jsonl`.
  2. Himpunan `chunk_id` pada payload sama persis dengan himpunan pada file chunk.
  3. Semua `doc_id` payload ada di korpus, dan tidak ada `doc_id` bergaya lama (jenjang ganda).
  4. Semua `doc_id` pada `qrels.jsonl` ada di payload.
  5. Tidak ada PII (NIP, email, telepon) pada `text` payload.
  6. Fungsional: filter `prodi` berfungsi untuk nama prodi korpus dan kosong untuk nama bergaya lama.
Informasional (tidak menggagalkan): proporsi query dev answerable yang dokumen relevannya muncul di top-10 dense
(split dev saja; split test tidak disentuh).

Exit code 1 bila ada pemeriksaan yang gagal. Nilai PII tidak pernah dicetak.

Contoh (Colab, Qdrant jalan di localhost:6333):
    python scripts/index_gate.py --processed-dir data/processed_v1_1 \
        --benchmark-dir data/benchmark_v1_1 --output manifests/index_gate.json
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Set

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from siram.ingestion.pii import scan_text  # noqa: E402

STRATEGIES = ("fixed_small", "fixed_large", "section_aware", "hierarchical")
LEGACY_DOC_ID = re.compile(r"_(s1|s2|s3|d3|d4|sp1|sp2)_.*_\1_")


def iter_jsonl(path: Path) -> Iterable[Dict[str, Any]]:
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                yield json.loads(line)


def check_payloads(
    payloads: Iterable[Dict[str, Any]],
    points_count: int,
    chunk_ids: Set[str],
    corpus_doc_ids: Set[str],
    qrel_doc_ids: Set[str],
) -> List[Dict[str, Any]]:
    """Pemeriksaan 1-5 (murni, tanpa jaringan). Mengembalikan daftar hasil."""
    payload_chunk_ids: Set[str] = set()
    payload_doc_ids: Set[str] = set()
    pii_points = 0
    total = 0
    for payload in payloads:
        total += 1
        payload_chunk_ids.add(str(payload.get("chunk_id", "")))
        payload_doc_ids.add(str(payload.get("doc_id", "")))
        if any(scan_text(str(payload.get("text", ""))).values()):
            pii_points += 1

    unknown_docs = payload_doc_ids - corpus_doc_ids
    legacy_docs = {d for d in payload_doc_ids if LEGACY_DOC_ID.search(d)}
    missing_chunks = chunk_ids - payload_chunk_ids
    extra_chunks = payload_chunk_ids - chunk_ids
    qrels_missing = qrel_doc_ids - payload_doc_ids

    def item(name: str, ok: bool, detail: str) -> Dict[str, Any]:
        return {"check": name, "ok": bool(ok), "detail": detail}

    return [
        item("1 jumlah titik == jumlah chunk", points_count == len(chunk_ids) == total, f"qdrant={points_count} scroll={total} file={len(chunk_ids)}"),
        item("2 chunk_id payload == chunk_id file", not missing_chunks and not extra_chunks, f"hilang={len(missing_chunks)} kelebihan={len(extra_chunks)}"),
        item("3a doc_id payload ada di korpus", not unknown_docs, f"tidak dikenal={len(unknown_docs)} contoh={sorted(unknown_docs)[:3]}"),
        item("3b tidak ada doc_id bergaya lama", not legacy_docs, f"jumlah={len(legacy_docs)} contoh={sorted(legacy_docs)[:3]}"),
        item("4 semua doc_id qrels ada di payload", not qrels_missing, f"hilang={len(qrels_missing)} contoh={sorted(qrels_missing)[:3]}"),
        item("5 tanpa PII di text payload", pii_points == 0, f"titik ber-PII={pii_points}"),
    ]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--processed-dir", type=Path, default=Path("data/processed_v1_1"))
    parser.add_argument("--benchmark-dir", type=Path, default=Path("data/benchmark_v1_1"))
    parser.add_argument("--strategies", nargs="*", default=list(STRATEGIES))
    parser.add_argument("--collection-pattern", default="siram_{strategy}_e5small_384")
    parser.add_argument("--qdrant-url", default="http://localhost:6333")
    parser.add_argument("--no-model", action="store_true", help="Lewati kueri fungsional yang memuat model embedding")
    parser.add_argument("--device", default=None)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()

    from siram.retrieval.qdrant_store import QdrantConfig, QdrantVectorStore

    corpus = {d["doc_id"]: d for d in iter_jsonl(args.processed_dir / "corpus_structured.jsonl")}
    corpus_ids = set(corpus)
    qrels = list(iter_jsonl(args.benchmark_dir / "qrels.jsonl"))
    qrel_doc_ids = {str(r["doc_id"]) for r in qrels}
    store = QdrantVectorStore(QdrantConfig(url=args.qdrant_url))
    store.ping()

    embedder: Optional[Any] = None
    if not args.no_model:
        from siram.retrieval.embedder import Embedder

        embedder = Embedder(device=args.device, show_progress=False)

    dev_queries = [q for q in iter_jsonl(args.benchmark_dir / "benchmark_dev.jsonl") if q.get("answerability") == "answerable"]
    dev_relevant = {str(q["query_id"]): set(q.get("relevant_doc_ids") or []) for q in dev_queries}

    results: Dict[str, Any] = {"generated_at": datetime.now().isoformat(timespec="seconds"), "strategies": {}}
    all_ok = True
    sample = corpus[sorted(corpus)[0]]
    prodi_ok = str(sample["prodi"])
    prodi_legacy_style = f"{prodi_ok} {sample['jenjang']}"

    for strategy in args.strategies:
        name = args.collection_pattern.format(strategy=strategy)
        chunk_path = args.processed_dir / f"chunks_{strategy}.jsonl"
        info: Dict[str, Any] = {}
        if not chunk_path.exists() or not store.collection_exists(name):
            checks = [{"check": "koleksi dan file chunk ada", "ok": False, "detail": f"{name} / {chunk_path.name}"}]
        else:
            chunk_ids = {str(c["chunk_id"]) for c in iter_jsonl(chunk_path)}
            checks = check_payloads(
                store.iter_payloads(name, fields=["chunk_id", "doc_id", "text"]),
                store.count(name),
                chunk_ids,
                corpus_ids,
                qrel_doc_ids,
            )
            n_ok = store.count_filtered(name, {"prodi": prodi_ok})
            n_legacy = store.count_filtered(name, {"prodi": prodi_legacy_style})
            checks.append(
                {
                    "check": "6 filter prodi bekerja",
                    "ok": n_ok > 0 and n_legacy == 0,
                    "detail": f"'{prodi_ok}'={n_ok} '{prodi_legacy_style}'={n_legacy}",
                }
            )
            if embedder is not None and dev_queries:
                hits = 0
                for query in dev_queries:
                    vector = embedder.encode_query(str(query["query"]))
                    found = {str(p.payload.get("doc_id")) for p in store.search(name, vector, limit=10)}
                    hits += bool(found & dev_relevant[str(query["query_id"])])
                info["dev_doc_hit@10"] = f"{hits}/{len(dev_queries)}"
        ok = all(c["ok"] for c in checks)
        all_ok = all_ok and ok
        results["strategies"][strategy] = {"collection": name, "ok": ok, "checks": checks, "informational": info}
        print(f"\n[{strategy}] {name}: {'LULUS' if ok else 'GAGAL'}")
        for c in checks:
            print(f"  {'PASS' if c['ok'] else 'FAIL'}  {c['check']}  ({c['detail']})")
        if info:
            print(f"  INFO  {info}")

    results["ok"] = all_ok
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nIndex Gate: {'LULUS (G1 hijau)' if all_ok else 'GAGAL'}")
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
