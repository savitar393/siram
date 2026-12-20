#!/usr/bin/env python3
"""Bangun benchmark v1.1 dari v1.0 tanpa mengubah label anotator (Fase 1.6).

Yang diubah hanya field turunan dan format pada `qrels.jsonl`:
  1. `effective_date` bergaya Excel `M/D/YYYY` -> ISO `YYYY-MM-DD`.
  2. `effective_date` dan `version` disinkronkan ke korpus v1.1 (sumber kebenaran).
`relevance_level`, `answerability`, `evidence_span`, teks query, gold answer, dan split
16/16/68 TIDAK diubah. Setiap perubahan dicatat di `qrels_v1_1_changes.jsonl`.

Contoh:
    python scripts/build_benchmark_v1_1.py \
        --source data/benchmark --output data/benchmark_v1_1 \
        --corpus data/processed_v1_1/corpus_structured.jsonl \
        --source-register data/processed_v1_1/source_register.json \
        --old-corpus ../archive_v1/corpus_structured.jsonl
"""

from __future__ import annotations

import argparse
import re
import shutil
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from siram.io_utils import compute_file_sha256, read_json, read_jsonl, write_json, write_jsonl  # noqa: E402

ISO = re.compile(r"^\d{4}-\d{2}-\d{2}$")
MDY = re.compile(r"^(\d{1,2})/(\d{1,2})/(\d{4})$")
SPLIT_KEYS = ("train", "dev", "test", "all")


def parse_mdy(value: str) -> Optional[str]:
    """`2/1/2024` -> `2024-02-01` (format M/D/YYYY dari Excel); None bila tidak cocok."""
    match = MDY.match(str(value).strip())
    if not match:
        return None
    month, day, year = int(match.group(1)), int(match.group(2)), int(match.group(3))
    try:
        return datetime(year, month, day).strftime("%Y-%m-%d")
    except ValueError:
        return None


def fix_qrels(qrels: List[Dict[str, Any]], corpus: Dict[str, Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Kembalikan daftar perubahan; `qrels` diubah di tempat."""
    changes: List[Dict[str, Any]] = []
    for row in qrels:
        doc = corpus.get(row["doc_id"])
        if doc is None:
            raise SystemExit(f"doc_id {row['doc_id']} ({row['qrel_id']}) tidak ada di korpus v1.1")
        for field in ("effective_date", "version"):
            old = str(row.get(field, ""))
            reasons: List[str] = []
            new = old
            if field == "effective_date" and not ISO.match(new):
                parsed = parse_mdy(new)
                if parsed is None:
                    raise SystemExit(f"{row['qrel_id']}: format tanggal tidak dikenali ({old!r})")
                new = parsed
                reasons.append("format_mdy_ke_iso")
            if new != str(doc[field]):
                new = str(doc[field])
                reasons.append("sinkron_korpus_v1_1")
            if new != old:
                row[field] = new
                changes.append(
                    {
                        "qrel_id": row["qrel_id"],
                        "query_id": row["query_id"],
                        "doc_id": row["doc_id"],
                        "field": field,
                        "old": old,
                        "new": new,
                        "reasons": reasons,
                    }
                )
    return changes


def _norm(text: str) -> str:
    return re.sub(r"\s+", " ", text or "").strip().lower()


def evidence_span_report(qrels: List[Dict[str, Any]], corpus: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
    """Pastikan setiap `evidence_span` masih ditemukan pada teks dokumen korpus v1.1."""
    checked, missing = 0, []
    for row in qrels:
        span = _norm(row.get("evidence_span", ""))
        if not span:
            continue
        checked += 1
        doc = corpus[row["doc_id"]]
        if span not in _norm(doc["sections"].get(row["section"], "")) and span not in _norm(doc["core_text"]):
            missing.append(row["qrel_id"])
    return {"checked": checked, "missing": missing}


def corpus_changed_docs(old: Dict[str, Dict[str, Any]], new: Dict[str, Dict[str, Any]]) -> Dict[str, List[str]]:
    changed: Dict[str, List[str]] = {}
    for doc_id, doc in new.items():
        before = old.get(doc_id)
        if before is None:
            continue
        fields = [f for f in ("effective_date", "version", "tahun_rps", "content_hash") if before.get(f) != doc.get(f)]
        if fields:
            changed[doc_id] = fields
    return changed


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--source", type=Path, default=Path("data/benchmark"))
    parser.add_argument("--output", type=Path, default=Path("data/benchmark_v1_1"))
    parser.add_argument("--corpus", type=Path, default=Path("data/processed_v1_1/corpus_structured.jsonl"))
    parser.add_argument("--source-register", type=Path, default=Path("data/processed_v1_1/source_register.json"))
    parser.add_argument("--old-corpus", type=Path, default=Path("data/processed/corpus_structured.jsonl"))
    parser.add_argument("--force", action="store_true", help="Timpa folder output bila sudah ada")
    args = parser.parse_args()

    if args.output.exists():
        if not args.force:
            raise SystemExit(f"{args.output} sudah ada; gunakan --force untuk menimpa")
        shutil.rmtree(args.output)
    shutil.copytree(args.source, args.output)

    new_corpus = {d["doc_id"]: d for d in read_jsonl(args.corpus)}
    old_corpus = {d["doc_id"]: d for d in read_jsonl(args.old_corpus)}
    register = read_json(args.source_register)

    qrels_path = args.output / "qrels.jsonl"
    qrels = read_jsonl(qrels_path)
    before_labels = [(r["qrel_id"], r["relevance_level"], r["answerability"], r["evidence_span"]) for r in qrels]
    changes = fix_qrels(qrels, new_corpus)
    write_jsonl(qrels, qrels_path)
    assert before_labels == [
        (r["qrel_id"], r["relevance_level"], r["answerability"], r["evidence_span"]) for r in qrels
    ], "label anotator tidak boleh berubah"
    write_jsonl(changes, args.output / "qrels_v1_1_changes.jsonl")

    span_report = evidence_span_report(qrels, new_corpus)

    # Keamanan: query yang dokumen relevannya ikut berubah pada korpus v1.1
    changed_docs = corpus_changed_docs(old_corpus, new_corpus)
    affected_queries: List[str] = []
    for split in SPLIT_KEYS:
        for record in read_jsonl(args.output / f"benchmark_{split}.jsonl"):
            if split != "all" and set(record.get("relevant_doc_ids") or []) & set(changed_docs):
                affected_queries.append(record["query_id"])
    qrel_hits = sorted(
        {(r["query_id"], r["relevance_level"]) for r in qrels if r["doc_id"] in changed_docs and
         {"effective_date", "version"} & set(changed_docs[r["doc_id"]])}
    )

    # Manifest v1.1
    old_manifest_path = args.source / "split_manifest.json"
    manifest = read_json(args.output / "split_manifest.json")
    parent = {
        "benchmark_version": "1.0",
        "split_manifest_sha256": compute_file_sha256(old_manifest_path),
        "corpus_sha256": manifest.get("corpus_sha256", ""),
    }
    unchanged_hashes: Dict[str, bool] = {}
    for key in (*SPLIT_KEYS, "qrels", "adjudication_log"):
        info = manifest["files"][key]
        path = args.output / info["file"]
        new_hash = compute_file_sha256(path)
        unchanged_hashes[key] = new_hash == info["sha256"]
        info["sha256"] = new_hash
    manifest["benchmark_version"] = "1.1"
    manifest["parent"] = parent
    manifest["generated_at"] = datetime.now().isoformat()
    manifest["corpus_sha256"] = str(register.get("corpus_sha256", ""))
    manifest["corpus_content_sha256"] = str(register.get("corpus_content_sha256", ""))
    manifest["v1_1_changes"] = {
        "qrels_rows_changed": len({c["qrel_id"] for c in changes}),
        "qrels_field_changes": len(changes),
        "by_reason": {
            reason: sum(reason in c["reasons"] for c in changes)
            for reason in ("format_mdy_ke_iso", "sinkron_korpus_v1_1")
        },
        "relevance_labels_changed": 0,
        "split_or_query_text_changed": False,
    }
    write_json(manifest, args.output / "split_manifest.json")

    # Dokumen pendamping
    reasons = manifest["v1_1_changes"]["by_reason"]
    changelog = f"""# Changelog benchmark v1.1

Dibuat: {manifest['generated_at']}
Induk: v1.0 (`split_manifest.json` SHA-256 `{parent['split_manifest_sha256']}`)
Korpus acuan: v1.1 (`corpus_sha256` `{manifest['corpus_sha256']}`)

## Yang berubah

| Perubahan | Jumlah |
|---|---:|
| Baris `qrels.jsonl` yang diubah | {manifest['v1_1_changes']['qrels_rows_changed']} |
| `effective_date` format `M/D/YYYY` menjadi ISO | {reasons['format_mdy_ke_iso']} |
| `effective_date` atau `version` disinkronkan ke korpus v1.1 | {reasons['sinkron_korpus_v1_1']} |

Rincian per baris: `qrels_v1_1_changes.jsonl`.

## Yang tidak berubah

- Teks query, `gold_answer`, `filters`, split train/dev/test (16/16/68), dan seluruh berkas `benchmark_*.jsonl`
  (hash sama persis dengan v1.0: {', '.join(k for k, same in unchanged_hashes.items() if same)}).
- `relevance_level`, `answerability`, dan `evidence_span` seluruh {len(qrels)} qrels. Label anotator tidak diubah.
- `agreed_annotations.jsonl`, `disagreement_log.csv`, dan lembar anotator. Karena `qrels.jsonl` v1.1 ditambal setelah
  penguncian, menjalankan ulang `siram benchmark lock` akan menghasilkan qrels v1.0; gunakan skrip ini sebagai sumber.

## Keputusan yang sengaja ditunda (butuh anotator atau keputusan tim)

1. **7 qrels `rel=1` pada 5 query unanswerable** (Q078, Q080, Q084, Q087, Q092). Pedoman anotasi mendefinisikan
   `rel=1` sebagai "relevan sebagian (konteks pendukung)", jadi baris itu bisa berarti dokumen pengecoh yang berkaitan
   topik, bukan kesalahan pasti. Label tidak diubah; evaluator retrieval harus mengecualikan query unanswerable
   (atau melaporkannya sebagai near-miss) dan perlu dicatat di Limitations.
2. **13 query dengan celah pooling** (Q001 dan 12 multi-hop) dan **10 gold answer ter-concat** memerlukan dua anotator.
3. **Field `filters`** pada `benchmark_*.jsonl` berisi metadata dokumen gold (`gold_scope`). Pipeline tidak boleh
   membacanya untuk retrieval; larangan ditegakkan oleh patch P2 dan gerbang G2.

## Pemeriksaan keselamatan

- Dokumen yang `effective_date`/`version`/`content_hash`-nya berubah antara korpus v1.0 dan v1.1: {len(changed_docs)}.
- Query yang `relevant_doc_ids`-nya menyentuh dokumen itu: {sorted(set(affected_queries)) or 'tidak ada'}.
- Qrels pada dokumen yang tanggal atau versinya berubah: {qrel_hits or 'tidak ada'}.
- Query yang dokumen relevannya berubah hanya karena penyamaran PII (teks di luar `evidence_span`): lihat daftar query terdampak di atas.
- `evidence_span` yang masih ditemukan pada teks korpus v1.1: {span_report['checked'] - len(span_report['missing'])} dari {span_report['checked']}; hilang: {span_report['missing'] or 'tidak ada'}.
"""
    (args.output / "CHANGELOG_v1.1.md").write_text(changelog, encoding="utf-8")

    locked = (args.source / "LOCKED.md").read_text(encoding="utf-8")
    locked = locked.replace("# Benchmark terkunci", "# Benchmark terkunci (v1.1)", 1)
    locked = re.sub(r"Tanggal lock: [0-9-]+", f"Tanggal lock: {datetime.now().date().isoformat()} (v1.1; v1.0: 2026-12-05)", locked, count=1)
    locked += (
        "\n## Versi 1.1\n\n"
        "Lihat `CHANGELOG_v1.1.md`. Hanya format dan sinkronisasi tanggal/versi pada `qrels.jsonl` yang berubah; "
        "label anotator, query, gold answer, dan split sama dengan v1.0.\n"
    )
    (args.output / "LOCKED.md").write_text(locked, encoding="utf-8")

    # Validasi akhir
    problems: List[str] = []
    for row in qrels:
        if not ISO.match(str(row["effective_date"])):
            problems.append(f"{row['qrel_id']}: tanggal bukan ISO")
        doc = new_corpus.get(row["doc_id"])
        if doc is None or row["version"] != doc["version"] or row["effective_date"] != doc["effective_date"]:
            problems.append(f"{row['qrel_id']}: tidak sinkron dengan korpus v1.1")
    print(f"qrels: {len(qrels)} baris, {len({c['qrel_id'] for c in changes})} diubah ({len(changes)} perubahan field)")
    print(f"alasan: {reasons}")
    print(f"hash tidak berubah: {unchanged_hashes}")
    print(f"dokumen korpus berubah (tanggal/versi/hash): {len(changed_docs)}; query terdampak: {sorted(set(affected_queries)) or '-'}")
    if span_report["missing"]:
        problems.append(f"evidence_span hilang: {span_report['missing'][:10]}")
    print(f"evidence_span: {span_report['checked'] - len(span_report['missing'])}/{span_report['checked']} masih ditemukan")
    if problems:
        print("MASALAH:", *problems[:10], sep="\n  ")
        return 1
    print(f"OK -> {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
