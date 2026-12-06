# SIRAM — Pipeline RPS UNS

SIRAM membangun korpus RPS UNS, indeks retrieval, benchmark human-reviewed, dan
harness generasi B0–B4. Fokus saat ini adalah reproducibility: hash konten
dipisahkan dari hash file, path sumber disimpan relatif, statistik/manifest
ditulis per strategi, dan setiap run punya `run_manifest.json`.

## Status singkat

| Komponen | Status |
|---|---|
| Ingest, chunking, embedding, Qdrant | tersedia |
| Benchmark 100 query, 304 qrels | terkunci |
| B0–B4 | harness tersedia |
| B5 (LoRA/QLoRA) | data/training/server tersedia; smoke lolos, adapter final belum dilatih |
| B6 (agentic) | belum diimplementasikan |
| Red-team, serving API/UI | belum diimplementasikan |

## Prasyarat

- Python 3.12
- `uv` (disarankan) atau virtualenv yang sudah terpasang
- Docker + NVIDIA Container Toolkit untuk profil GPU
- Dataset RPS di `../data/dataset` (6.313 PDF)

```bash
uv sync --frozen
docker compose up -d qdrant ollama
```

Jika tidak ada GPU:

```bash
docker compose -f compose.cpu.yaml up -d qdrant ollama
# atau untuk Makefile/script:
COMPOSE_FILE=compose.cpu.yaml make services
COMPOSE_FILE=compose.cpu.yaml ./scripts/reproduce.sh
```

## Quickstart

Dari folder `siram/`:

```bash
# 1. Ingest PDF -> corpus + source register
make ingest

# 2. Chunking; statistik ditulis per strategi
make chunk STRATEGIES="fixed_large"

# 3. Embedding
make embed STRATEGY=fixed_large

# 4. Index ke Qdrant (collection baru, recreate)
make index STRATEGY=fixed_large COLLECTION=siram_fixed_large_e5small_384

# 5. Verifikasi artefak
make verify STRATEGY=fixed_large

# 6. Evaluasi retrieval
make eval STRATEGY=fixed_large COLLECTION=siram_fixed_large_e5small_384 SPLIT=dev
```

Reproduksi penuh:

```bash
make reproduce
```

Atau gunakan script:

```bash
./scripts/reproduce.sh
```

## Artefak utama

```text
data/processed/
├── corpus_structured.jsonl
├── source_register.json
├── ingestion_stats.json
├── chunks_<strategi>.jsonl
├── chunk_stats.json                 # gabungan semua strategi
├── chunk_stats/<strategi>.json      # statistik per strategi
└── index_manifest/
    ├── fixed_large.json             # manifest Qdrant per strategi
    └── ...

data/embeddings/
├── fixed_large_e5small.npz
└── fixed_large_embedding_manifest.json

data/benchmark/                      # benchmark terkunci
├── qrels.jsonl
├── benchmark_{train,dev,test}.jsonl
└── split_manifest.json

results/<config>/run_<n>/
├── items.jsonl
├── manifest.json
└── run_manifest.json                # provenance lengkap per run
```

## Hash: file vs konten

- `corpus_file_sha256`: hash byte file `corpus_structured.jsonl`.
- `corpus_content_sha256`: hash `(doc_id, content_hash, metadata inti)`; tidak
  berubah hanya karena path absolut/relatif.
- `chunk_file_sha256`: hash byte file chunk.
- `chunk_texts_sha256`: hash `(chunk_id, text)`; tidak terpengaruh metadata path.

Gunakan content hash untuk membandingkan isi antar mesin; gunakan file hash untuk
integritas byte.

## B5 — LoRA/QLoRA

Script B5 tersedia di `scripts/b5/` dan konfigurasi di `configs/b5/`:

```bash
bash scripts/b5/00_setup.sh
.venv/bin/python scripts/b5/prepare_data.py --config configs/b5/data.yaml
.venv/bin/python scripts/b5/make_synthetic.py --config configs/b5/data.yaml
.venv/bin/python scripts/b5/train.py --config configs/b5/train.yaml --smoke
```

Untuk data yang benar-benar bebas dokumen dev/test:

```bash
make b5-data-strict
make b5-audit-strict
make b5-train-strict SEED=42
```

Panduan lengkap, cara mengubah hyperparameter, dan evaluasi B4 vs B5 ada di
[`docs/b5.md`](docs/b5.md). Status eksperimen dev ada di
[`docs/b5_dev_results.md`](docs/b5_dev_results.md).

## Reproducibility

Lihat [`docs/reproducibility.md`](docs/reproducibility.md), serta:

- `environment.lock.json` — versi paket, model, image, dan hash file kunci.
- `scripts/lock_environment.py` — membuat lock tersebut.
- `scripts/verify_artifacts.py` — memeriksa jumlah/hash artefak dan qrels.
- `data/benchmark/LOCKED.md` — aturan benchmark terkunci.

## Catatan etika

- Jangan memasukkan `gold_answer`, qrels, atau label test ke prompt.
- Jangan mengubah `benchmark_test.jsonl` setelah melihat hasil model.
- Jangan mengirim PII/dokumen nonpublik ke penyedia model eksternal.
- Data RPS adalah dokumen akademik publik; tetap pertahankan atribusi sumber.
