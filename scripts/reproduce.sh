#!/usr/bin/env bash
# Reproduksi pipeline SIRAM dari PDF sampai evaluasi.
# Jalankan dari mana saja; script akan pindah ke root proyek siram.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

PY="${PY:-.venv/bin/python}"
DATASET_DIR="${DATASET_DIR:-../data/dataset}"
PROCESSED_DIR="${PROCESSED_DIR:-data/processed}"
EMBEDDINGS_DIR="${EMBEDDINGS_DIR:-data/embeddings}"
BENCHMARK_DIR="${BENCHMARK_DIR:-data/benchmark}"
STRATEGY="${STRATEGY:-fixed_large}"
COLLECTION="${COLLECTION:-siram_${STRATEGY}_e5small_384}"
SPLIT="${SPLIT:-dev}"
COMPOSE_FILE="${COMPOSE_FILE:-compose.yaml}"

echo "== 1. Environment =="
"$PY" scripts/lock_environment.py

echo "== 2. Services =="
docker compose -f "$COMPOSE_FILE" up -d qdrant ollama

echo "== 3. Ingest =="
"$PY" -m siram ingest \
  --dataset-dir "$DATASET_DIR" \
  --processed-dir "$PROCESSED_DIR" \
  --seed 42 \
  --near-dup-threshold 0.92

echo "== 4. Chunk =="
"$PY" -m siram chunk \
  --processed-dir "$PROCESSED_DIR" \
  --strategies "$STRATEGY"

echo "== 5. Embed =="
"$PY" -m siram embed \
  --processed-dir "$PROCESSED_DIR" \
  --embeddings-dir "$EMBEDDINGS_DIR" \
  --strategy "$STRATEGY" \
  --model intfloat/multilingual-e5-small \
  --device "${DEVICE:-cuda}" \
  --batch-size "${BATCH_SIZE:-64}" \
  --force

echo "== 6. Index =="
"$PY" -m siram index \
  --processed-dir "$PROCESSED_DIR" \
  --embeddings-dir "$EMBEDDINGS_DIR" \
  --strategy "$STRATEGY" \
  --embedding-model intfloat/multilingual-e5-small \
  --collection "$COLLECTION" \
  --recreate \
  --manifest "$PROCESSED_DIR/index_manifest_qdrant.json"

echo "== 7. Evaluasi retrieval =="
"$PY" -m siram eval-retrieval \
  --strategy "$STRATEGY" \
  --collection "$COLLECTION" \
  --processed-dir "$PROCESSED_DIR" \
  --benchmark-dir "$BENCHMARK_DIR" \
  --split "$SPLIT" \
  --mode dense \
  --output "results/retrieval_${STRATEGY}_${SPLIT}_dense.json"

echo "== 8. Verifikasi =="
"$PY" scripts/verify_artifacts.py \
  --processed-dir "$PROCESSED_DIR" \
  --embeddings-dir "$EMBEDDINGS_DIR" \
  --benchmark-dir "$BENCHMARK_DIR" \
  --strategy "$STRATEGY"

echo "Selesai. Artefak ada di $PROCESSED_DIR, $EMBEDDINGS_DIR, dan results/."
