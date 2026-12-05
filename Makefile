PY ?= .venv/bin/python
DATASET_DIR ?= ../data/dataset
PROCESSED_DIR ?= data/processed
EMBEDDINGS_DIR ?= data/embeddings
BENCHMARK_DIR ?= data/benchmark
STRATEGY ?= fixed_large
STRATEGIES ?= fixed_small fixed_large section_aware hierarchical
COLLECTION ?= siram_$(STRATEGY)_e5small_384
SPLIT ?= dev
CONFIG ?= b0
RUNS ?= 3
COMPOSE_FILE ?= compose.yaml

.PHONY: help setup services ingest chunk embed index generate eval verify lock-env reproduce

help:
	@echo "Targets:"
	@echo "  setup      uv sync --frozen"
	@echo "  services   docker compose -f $(COMPOSE_FILE) up -d qdrant ollama"
	@echo "  ingest     PDF -> corpus_structured.jsonl + source_register.json"
	@echo "  chunk      corpus -> chunks_<strategi>.jsonl + statistik per strategi"
	@echo "  embed      chunks -> <strategi>_e5small.npz + manifest"
	@echo "  index      embedding -> Qdrant + manifest per strategi"
	@echo "  generate   jalankan B<CONFIG> pada split SPLIT"
	@echo "  eval       evaluasi retrieval + jawaban"
	@echo "  verify     cek jumlah/hash artefak"
	@echo "  lock-env   tulis environment.lock.json"
	@echo "  reproduce  ingest -> chunk -> embed -> index -> eval -> verify"

setup:
	uv sync --frozen

services:
	docker compose -f "$(COMPOSE_FILE)" up -d qdrant ollama

ingest:
	$(PY) -m siram ingest --dataset-dir "$(DATASET_DIR)" --processed-dir "$(PROCESSED_DIR)" --seed 42

chunk:
	$(PY) -m siram chunk --processed-dir "$(PROCESSED_DIR)" --strategies $(STRATEGIES)

embed:
	$(PY) -m siram embed --processed-dir "$(PROCESSED_DIR)" --embeddings-dir "$(EMBEDDINGS_DIR)" --strategy "$(STRATEGY)" --model intfloat/multilingual-e5-small --force

index:
	$(PY) -m siram index --processed-dir "$(PROCESSED_DIR)" --embeddings-dir "$(EMBEDDINGS_DIR)" --strategy "$(STRATEGY)" --embedding-model intfloat/multilingual-e5-small --collection "$(COLLECTION)" --recreate --manifest "$(PROCESSED_DIR)/index_manifest_qdrant.json"

generate:
	$(PY) -m siram generate --config "$(CONFIG)" --split "$(SPLIT)" --runs $(RUNS)

eval:
	$(PY) -m siram eval-retrieval --strategy "$(STRATEGY)" --collection "$(COLLECTION)" --processed-dir "$(PROCESSED_DIR)" --benchmark-dir "$(BENCHMARK_DIR)" --split "$(SPLIT)" --mode dense
	$(PY) -m siram eval-answer --results-dir results --benchmark-dir "$(BENCHMARK_DIR)" --configs b0 b1 b2 b3 b4

verify:
	$(PY) scripts/verify_artifacts.py --processed-dir "$(PROCESSED_DIR)" --embeddings-dir "$(EMBEDDINGS_DIR)" --benchmark-dir "$(BENCHMARK_DIR)" --strategy "$(STRATEGY)"

lock-env:
	$(PY) scripts/lock_environment.py

reproduce: ingest chunk embed index eval verify
	@echo "Reproduksi selesai."
