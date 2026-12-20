#!/usr/bin/env python3
"""Bandingkan chunk v1.0 dan v1.1 per `chunk_id` (Fase 1.5).

Chunk dokumen yang tidak berubah harus identik (teks dan metadata inti). Selisih hanya
boleh berasal dari dokumen yang tanggal, versi, atau teksnya memang berubah di korpus v1.1.

Contoh:
    python scripts/compare_chunks.py --old-dir data/processed --new-dir data/processed_v1_1 \
        --old-corpus ../archive_v1/corpus_structured.jsonl \
        --new-corpus data/processed_v1_1/corpus_structured.jsonl
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Dict, Iterator, Set, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

CHANGE_FIELDS = ("effective_date", "version", "tahun_rps", "content_hash")
STRATEGIES = ("fixed_small", "fixed_large", "section_aware", "hierarchical")


def iter_jsonl(path: Path) -> Iterator[dict]:
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                yield json.loads(line)


def expected_changed_docs(old_corpus: Path, new_corpus: Path) -> Set[str]:
    old = {d["doc_id"]: d for d in iter_jsonl(old_corpus)}
    changed: Set[str] = set()
    for doc in iter_jsonl(new_corpus):
        before = old.get(doc["doc_id"])
        if before is None or any(before.get(f) != doc.get(f) for f in CHANGE_FIELDS):
            changed.add(doc["doc_id"])
    return changed


def load_chunks(path: Path) -> Dict[str, Tuple[str, str, str]]:
    """chunk_id -> (doc_id, sha256(text), section)."""
    result: Dict[str, Tuple[str, str, str]] = {}
    for chunk in iter_jsonl(path):
        text_hash = hashlib.sha256(str(chunk.get("text", "")).encode("utf-8")).hexdigest()
        result[str(chunk["chunk_id"])] = (
            str(chunk["doc_id"]),
            text_hash,
            str((chunk.get("metadata") or {}).get("section", "")),
        )
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--old-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--new-dir", type=Path, default=Path("data/processed_v1_1"))
    parser.add_argument("--old-corpus", type=Path, default=Path("data/processed/corpus_structured.jsonl"))
    parser.add_argument("--new-corpus", type=Path, default=Path("data/processed_v1_1/corpus_structured.jsonl"))
    parser.add_argument("--strategies", nargs="*", default=list(STRATEGIES))
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()

    expected = expected_changed_docs(args.old_corpus, args.new_corpus)
    print(f"Dokumen yang diharapkan berubah (tanggal/versi/teks): {len(expected)}")
    report: Dict[str, dict] = {"expected_changed_docs": len(expected), "strategies": {}}
    failed = False

    for strategy in args.strategies:
        old_path = args.old_dir / f"chunks_{strategy}.jsonl"
        new_path = args.new_dir / f"chunks_{strategy}.jsonl"
        if not old_path.exists() or not new_path.exists():
            print(f"[LEWATI] {strategy}: berkas tidak lengkap")
            continue
        old, new = load_chunks(old_path), load_chunks(new_path)
        only_old, only_new = set(old) - set(new), set(new) - set(old)
        common = set(old) & set(new)
        text_changed = {cid for cid in common if old[cid][1] != new[cid][1]}
        diff_docs = {old[c][0] for c in only_old} | {new[c][0] for c in only_new} | {new[c][0] for c in text_changed}
        unexpected = diff_docs - expected
        identical = len(common) - len(text_changed)
        row = {
            "chunks_old": len(old),
            "chunks_new": len(new),
            "identical_chunks": identical,
            "text_changed_chunks": len(text_changed),
            "only_in_old": len(only_old),
            "only_in_new": len(only_new),
            "docs_with_differences": len(diff_docs),
            "unexpected_docs": sorted(unexpected)[:20],
            "unexpected_doc_count": len(unexpected),
        }
        report["strategies"][strategy] = row
        status = "OK" if not unexpected else "TIDAK TERDUGA"
        failed = failed or bool(unexpected)
        print(
            f"{strategy:<14} lama={len(old):<7} baru={len(new):<7} identik={identical:<7} "
            f"teks_berubah={len(text_changed):<5} hanya_lama={len(only_old):<4} hanya_baru={len(only_new):<4} "
            f"dok_beda={len(diff_docs):<4} dok_tak_terduga={len(unexpected):<3} [{status}]"
        )

    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
