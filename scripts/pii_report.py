#!/usr/bin/env python3
"""Pindai PII pada korpus, chunk, dan benchmark; tulis laporan (Fase 1.3, gerbang G4).

Tidak pernah mencetak nilai PII, hanya jumlah dan `doc_id`/`chunk_id`.

Contoh:
    python scripts/pii_report.py --processed-dir data/processed \
        --strategies fixed_small fixed_large section_aware hierarchical \
        --benchmark-dir data/benchmark \
        --output-json data/processed/pii_report.json --output-md docs/pii_report.md

Gunakan `--fail-on-found` agar exit code 1 bila masih ada PII (untuk Index Gate dan CI).
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterable, Iterator, List

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from siram.ingestion.pii import PII_KINDS, redact_path, scan_text  # noqa: E402

CORPUS_TEXT_FIELDS = ("core_text", "full_normalized_text", "dosen_pengembang", "kaprodi")
CORPUS_PATH_FIELDS = ("source_local_path", "source_url", "source_s3_key")
CHUNK_TEXT_FIELDS = ("text", "raw_body")
CHUNK_PATH_FIELDS = ("source_local_path", "source_url")


def iter_jsonl(path: Path) -> Iterator[Dict[str, Any]]:
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                yield json.loads(line)


def new_bucket() -> Dict[str, Any]:
    return {"records": 0, "with_pii": {kind: 0 for kind in PII_KINDS}, "path_b64": 0, "examples": defaultdict(list)}


def note(bucket: Dict[str, Any], record_id: str, text_counts: Dict[str, int], path_hit: bool) -> None:
    bucket["records"] += 1
    for kind in PII_KINDS:
        if text_counts.get(kind, 0) > 0:
            bucket["with_pii"][kind] += 1
            if len(bucket["examples"][kind]) < 20:
                bucket["examples"][kind].append(record_id)
    if path_hit:
        bucket["path_b64"] += 1
        if len(bucket["examples"]["path_b64"]) < 20:
            bucket["examples"]["path_b64"].append(record_id)


def merge(counts: Iterable[Dict[str, int]]) -> Dict[str, int]:
    total = {kind: 0 for kind in PII_KINDS}
    for item in counts:
        for kind in PII_KINDS:
            total[kind] += item[kind]
    return total


def scan_corpus(path: Path) -> Dict[str, Any]:
    bucket = new_bucket()
    for doc in iter_jsonl(path):
        counts = [scan_text(str(doc.get(field) or "")) for field in CORPUS_TEXT_FIELDS]
        counts += [scan_text(str(text)) for text in (doc.get("sections") or {}).values()]
        path_hit = any(redact_path(str(doc.get(field) or ""))[1] for field in CORPUS_PATH_FIELDS)
        note(bucket, str(doc.get("doc_id")), merge(counts), path_hit)
    return bucket


def scan_chunks(path: Path) -> Dict[str, Any]:
    bucket = new_bucket()
    for chunk in iter_jsonl(path):
        counts = [scan_text(str(chunk.get(field) or "")) for field in CHUNK_TEXT_FIELDS]
        metadata = chunk.get("metadata") or {}
        path_hit = any(redact_path(str(metadata.get(field) or ""))[1] for field in CHUNK_PATH_FIELDS)
        note(bucket, str(chunk.get("chunk_id")), merge(counts), path_hit)
    return bucket


def scan_benchmark(directory: Path) -> Dict[str, Any]:
    bucket = new_bucket()
    for file in sorted(directory.glob("*")):
        if file.suffix not in {".csv", ".jsonl", ".json", ".md"}:
            continue
        text = file.read_text(encoding="utf-8", errors="ignore")
        note(bucket, file.name, scan_text(text), False)
    return bucket


def has_pii(bucket: Dict[str, Any]) -> bool:
    return any(bucket["with_pii"].values()) or bucket["path_b64"] > 0


def render_markdown(report: Dict[str, Any]) -> str:
    lines: List[str] = [
        "# Laporan PII",
        "",
        f"Dibuat: {report['generated_at']}  ",
        "Nilai PII tidak pernah dicetak; hanya jumlah dan ID rekaman.",
        "",
        "| Sumber | Rekaman | NIP | Email | Telepon | Path Base64-NIP | Status |",
        "|---|---:|---:|---:|---:|---:|---|",
    ]
    for name, bucket in report["sources"].items():
        status = "PII ditemukan" if has_pii(bucket) else "bersih"
        w = bucket["with_pii"]
        lines.append(
            f"| {name} | {bucket['records']} | {w['nip']} | {w['email']} | {w['phone']} | {bucket['path_b64']} | {status} |"
        )
    lines += [
        "",
        "Kolom NIP, Email, dan Telepon menghitung **rekaman** (dokumen, chunk, atau berkas) yang mengandung jenis itu.",
        "",
        "## Aturan deteksi",
        "",
        "- NIP: 18 digit dengan struktur tanggal lahir, TMT, dan jenis kelamin valid; pemisah spasi atau titik diizinkan.",
        "- Email: pola alamat email standar.",
        "- Telepon: hanya bila didahului kata kunci (telp, hp, wa, whatsapp, phone, kontak, mobile).",
        "- NIP dalam Base64 pada nama file: token yang hasil dekodenya 18 digit NIP valid.",
        "- Tidak disamarkan: nama dosen pengembang (informasi publik OCW), kode MK, tahun, SKS, NIDN, NIM.",
        "",
    ]
    for name, bucket in report["sources"].items():
        for kind, ids in bucket["examples"].items():
            if ids:
                lines.append(f"- `{name}` / {kind}: {', '.join(f'`{i}`' for i in ids[:10])}")
    return "\n".join(lines) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--processed-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--strategies", nargs="*", default=[], help="Strategi chunk yang dipindai")
    parser.add_argument("--benchmark-dir", type=Path, default=None)
    parser.add_argument("--output-json", type=Path, default=None)
    parser.add_argument("--output-md", type=Path, default=None)
    parser.add_argument("--fail-on-found", action="store_true", help="Exit code 1 bila masih ada PII")
    args = parser.parse_args()

    sources: Dict[str, Dict[str, Any]] = {}
    corpus_path = args.processed_dir / "corpus_structured.jsonl"
    if corpus_path.exists():
        print(f"Memindai {corpus_path} ...", flush=True)
        sources["corpus_structured"] = scan_corpus(corpus_path)
    else:
        print(f"[PERINGATAN] {corpus_path} tidak ada", file=sys.stderr)

    for strategy in args.strategies:
        chunk_path = args.processed_dir / f"chunks_{strategy}.jsonl"
        if not chunk_path.exists():
            print(f"[PERINGATAN] {chunk_path} tidak ada", file=sys.stderr)
            continue
        print(f"Memindai {chunk_path} ...", flush=True)
        sources[f"chunks_{strategy}"] = scan_chunks(chunk_path)

    if args.benchmark_dir and args.benchmark_dir.exists():
        print(f"Memindai {args.benchmark_dir} ...", flush=True)
        sources["benchmark"] = scan_benchmark(args.benchmark_dir)

    for bucket in sources.values():
        bucket["examples"] = dict(bucket["examples"])
    report = {"generated_at": datetime.now().isoformat(timespec="seconds"), "sources": sources}

    if args.output_json:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    if args.output_md:
        args.output_md.parent.mkdir(parents=True, exist_ok=True)
        args.output_md.write_text(render_markdown(report), encoding="utf-8")

    found = False
    for name, bucket in sources.items():
        w = bucket["with_pii"]
        flag = "PII" if has_pii(bucket) else "bersih"
        found = found or has_pii(bucket)
        print(f"  {name:<28} rekaman={bucket['records']:<8} nip={w['nip']:<4} email={w['email']:<4} telp={w['phone']:<4} path_b64={bucket['path_b64']:<3} [{flag}]")
    if args.fail_on_found and found:
        print("GAGAL: masih ada PII.", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
