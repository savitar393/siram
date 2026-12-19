#!/usr/bin/env python
"""Bangun `src/siram/retrieval/taxonomy_v1_1.json` dari corpus_structured.jsonl.

Taksonomi hanya memuat nama fakultas/prodi/jenjang (tanpa isi dokumen dan tanpa
PII). Dipakai `extract_query_filters` agar filter metadata diturunkan dari teks
query, bukan dari `record["filters"]` benchmark.

Pemakaian:
    python scripts/build_taxonomy.py --corpus data/processed_v1_1/corpus_structured.jsonl
    python scripts/build_taxonomy.py --check   # bandingkan berkas yang ada dengan korpus
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from siram.retrieval.query_filters import (  # noqa: E402
    DEFAULT_TAXONOMY_PATH,
    build_taxonomy,
)


def iter_corpus(path: Path):
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                yield json.loads(line)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", default="data/processed_v1_1/corpus_structured.jsonl")
    parser.add_argument("--out", default=str(DEFAULT_TAXONOMY_PATH))
    parser.add_argument("--check", action="store_true", help="Hanya bandingkan, jangan menulis.")
    args = parser.parse_args()

    corpus = Path(args.corpus)
    if not corpus.is_absolute():
        corpus = ROOT / corpus
    taxonomy = build_taxonomy(iter_corpus(corpus))
    out = Path(args.out)
    text = json.dumps(taxonomy, ensure_ascii=False, indent=2, sort_keys=True) + "\n"

    if args.check:
        current = out.read_text(encoding="utf-8") if out.exists() else ""
        if current == text:
            print(f"OK: {out} sama dengan hasil dari {corpus.name}")
            return 0
        print(f"BEDA: {out} tidak sama dengan hasil dari {corpus.name}")
        return 1

    out.write_text(text, encoding="utf-8", newline="\n")
    print(
        f"Ditulis {out}: {len(taxonomy['fakultas'])} fakultas, "
        f"{len(taxonomy['prodi'])} entri prodi"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
