# Model Card — SIRAM

## Model yang dipakai

| Komponen | Model | Catatan |
|---|---|---|
| Embedding passage/query | `intfloat/multilingual-e5-small` | 384 dim, 512 token, prefix `passage: ` / `query: ` |
| Revisi embedding | `614241f622f53c4eeff9890bdc4f31cfecc418b3` | dipin di `config.py` dan `environment.lock.json` |
| Reranker | `cross-encoder/ms-marco-MiniLM-L-6-v2` | cross-encoder untuk B3 |
| Generator | `qwen3:1.7B` | Ollama, `think=false`, JSON mode |
| Generator cadangan | model Ollama lain | harus dicatat di manifest jika diganti |

## Prompt

Prompt registry ada di `src/siram/generation/prompts.py`:

- `b0_zero_shot@v1` — direct LLM tanpa retrieval.
- `b1_structured@v1` — structured prompt + few-shot train/dev.
- `b2_naive_rag@v2` — RAG dengan sitasi penanda `S1`, `S2`, ...
- B3 memakai prompt B2; yang berubah hanya retrieval.
- B4 memakai prompt B2 + planner/sufficiency/verifier.
- B5 memakai pipeline B4 + adapter LoRA/QLoRA pada generator; prompt/retrieval
  tidak berubah.

Setiap prompt memiliki fingerprint yang dicatat di manifest run.

## B5 adapter

| Aspek | Nilai |
|---|---|
| Base | `Qwen/Qwen3-1.7B` |
| Metode | QLoRA 4-bit NF4 |
| LoRA rank / alpha / dropout | 8 / 16 / 0.05 |
| Target modules | `q_proj, k_proj, v_proj, o_proj` |
| Data | 16 query train + data sintetis dari dokumen non-dev/test |
| Adapter | disimpan terpisah di `adapters/b5/seed_<n>/best` |

Adapter bukan model baru dan tidak boleh dievaluasi tanpa base yang sama.
Manifest training mencatat hash data, hyperparameter, revisi snapshot HF,
peak VRAM, dan hash adapter.

## Output contract

```json
{
  "answer": "...",
  "claims": ["..."],
  "citations": [{"doc_id": "...", "section": "...", "quote": "..."}],
  "valid_time": "...",
  "verdict": "supported",
  "abstain_reason": ""
}
```

B0/B1 memaksa `citations=[]` dan `verdict=unknown` karena tidak ada passage bukti.

## Batasan

- B0/B1 tidak dapat dinilai groundedness-nya karena tidak memakai retrieval.
- B2/B3 dapat mengutip passage, tetapi `verdict=supported` masih bersifat
  sintaktis; belum ada entailment/claim verifier penuh.
- B4 menambahkan verifier heuristik; hasilnya perlu divalidasi di dev.
- B5 menyediakan pipeline data/training/serving; adapter final belum dilatih
  dan belum dievaluasi pada test.
- B6 (agentic/tool) belum diimplementasikan.
- Jawaban model dapat berubah jika revisi model, prompt, chunk, index, atau
  sampling berubah. Gunakan `run_manifest.json` dan `environment.lock.json`.

## Evaluasi

Metrik yang tersedia:

- correctness: exact match, token F1, ROUGE-L;
- abstain: recall unanswerable, over-abstain, false-confident;
- temporal accuracy;
- evidence recall, citation precision/recall, quote support;
- token/latency p50/p95.

Belum tersedia: claim-level entailment/unsupported-claim rate, tool correctness,
unsafe-call rate, OOD/Pareto metrics untuk B5/B6/A3–A7.

## Etika

- Jangan menaruh `gold_answer`, qrels, atau label test di prompt.
- Jangan memilih konfigurasi berdasarkan test; gunakan dev.
- Jangan mengklaim “grounded”, “aman”, atau “lebih baik” tanpa metrik dan
  definisi yang eksplisit.
