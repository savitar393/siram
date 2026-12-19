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

.PHONY: help setup services ingest chunk embed index generate eval verify pii-report lock-env reproduce b5-setup b5-data b5-data-strict b5-synth b5-audit b5-audit-strict b5-train b5-train-strict b5-smoke b5-serve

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
	@echo "  pii-report pindai PII pada korpus, chunk, dan benchmark (FAIL=1 gagal bila ada)"
	@echo "  lock-env   tulis environment.lock.json"
	@echo "  reproduce  ingest -> chunk -> embed -> index -> eval -> verify"
	@echo "  b5-setup   instal dependensi PEFT/QLoRA + cek GPU"
	@echo "  b5-data    bentuk train_core/dev_core dari split train/dev"
	@echo "  b5-data-strict  bentuk train_core_strict (tanpa dokumen dev/test)"
	@echo "  b5-synth   bentuk data sintetis dari dokumen non-dev/test"
	@echo "  b5-audit   audit leakage query/qrels/dokumen/konteks"
	@echo "  b5-audit-strict  audit dengan exit code gagal bila ada overlap"
	@echo "  b5-train   latih satu seed (SEED=42)"
	@echo "  b5-smoke   smoke test 5 step ke adapters/b5_smoke"
	@echo "  b5-serve   jalankan server PEFT kompatibel Ollama (butuh ADAPTER=...)"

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

pii-report:
	$(PY) scripts/pii_report.py --processed-dir "$(PROCESSED_DIR)" --strategies $(STRATEGIES) --benchmark-dir "$(BENCHMARK_DIR)" --output-json "$(PROCESSED_DIR)/pii_report.json" --output-md docs/pii_report.md $(if $(FAIL),--fail-on-found,)

lock-env:
	$(PY) scripts/lock_environment.py

reproduce: ingest chunk embed index eval verify
	@echo "Reproduksi selesai."

# ------------------------------------------------------------------ B5 opsional
SEED ?= 42
ADAPTER ?=
B5_DATA_CONFIG ?= configs/b5/data.yaml
B5_TRAIN_CONFIG ?= configs/b5/train.yaml
B5_SERVE_CONFIG ?= configs/b5/serve.yaml

b5-setup:
	bash scripts/b5/00_setup.sh

b5-data:
	$(PY) scripts/b5/prepare_data.py --config "$(B5_DATA_CONFIG)"

b5-data-strict:
	$(PY) scripts/b5/prepare_data.py --config "$(B5_DATA_CONFIG)" --strict-context

b5-synth:
	$(PY) scripts/b5/make_synthetic.py --config "$(B5_DATA_CONFIG)"

b5-audit:
	$(PY) scripts/b5/audit_leakage.py

b5-audit-strict:
	$(PY) scripts/b5/audit_leakage.py --strict

b5-train:
	$(PY) scripts/b5/train.py --config "$(B5_TRAIN_CONFIG)" --seed "$(SEED)"

b5-train-strict:
	$(PY) scripts/b5/train.py --config "$(B5_TRAIN_CONFIG)" --strict-data --seed "$(SEED)"

b5-smoke:
	$(PY) scripts/b5/train.py --config "$(B5_TRAIN_CONFIG)" --smoke

b5-serve:
	@if [ -z "$(ADAPTER)" ]; then echo "Isi ADAPTER=adapters/b5/seed_42/best"; exit 1; fi
	$(PY) scripts/b5/serve.py --config "$(B5_SERVE_CONFIG)" --adapter "$(ADAPTER)"
