# Harness B0/B1 + Indexing Qdrant

Dokumen ini menjelaskan kode yang baru ditambahkan: pipeline **embedding → Qdrant** dan
harness **generasi B0/B1**. Semua perintah di bawah dijalankan oleh pemilik repo
(kode tidak dijalankan otomatis saat dibuat).

## 1. Keputusan yang dikunci

| Hal | Nilai | Alasan |
|---|---|---|
| Model embedding | `intfloat/multilingual-e5-small` (384 dim, 512 token) | Model lama (MiniLM) hanya 128 token sehingga memotong isi chunk |
| Prefix embedding | `passage: ` saat index, `query: ` saat search | Wajib untuk keluarga e5; inkonsisten = recall turun tanpa error |
| Vector DB | Qdrant `http://localhost:6333`, cosine | ChromaDB dicabut |
| Koleksi | `siram_{strategi}_{model}_{dim}` | Anti-tabrakan antar model/strategi |
| Point id | UUID5 dari `chunk_id` | Qdrant hanya menerima UUID/uint64; idempoten |
| Payload index | doc_id, kode_fakultas, prodi, jenjang, kode_mk, section, chunk_strategy, version | Mempercepat metadata filtering (B3) |
| Generator | `qwen3:1.7B` (`think=false`, `format=json`, `num_ctx=8192`) | Model 2B, 100% GPU, JSON mode terverifikasi |
| Sampling | temp 0.2, top_p 0.95, top_k 20, repeat_penalty 1.0, num_predict 768, seed per run | Spec: sampling tetap antar konfigurasi B; 768 agar JSON bersitasi tidak terpotong |
| Output B0/B1 | `citations=[]`, `verdict=unknown` | Tanpa retrieval tidak ada bukti passage |

## 2. Perintah

```bash
# 1) Hitung embedding (sekali per strategi; simpan .npz agar re-index tidak perlu embed ulang)
.venv/bin/python -m siram embed --strategy section_aware --model intfloat/multilingual-e5-small

# 2) Upsert ke Qdrant (+ payload index)
.venv/bin/python -m siram index --strategy section_aware

# 3) Verifikasi koleksi
.venv/bin/python -m siram index-status --collection siram_section_aware_e5small_384 --sample 3

# 4) Sanity check retrieval terhadap qrels (opsional tapi disarankan)
.venv/bin/python -m siram eval-retrieval --strategy section_aware --split dev --mode dense

# 5) Jalankan B0 lalu B1 (3 run independen di test split)
.venv/bin/python -m siram generate --config b0 --split test --runs 3
.venv/bin/python -m siram generate --config b1 --split test --runs 3

# 6) Metrik + laporan
.venv/bin/python -m siram eval-answer --results-dir results
```

Artefak:

```
data/embeddings/section_aware_e5small.npz        # vektor + urutan chunk_id + spec
data/embeddings/section_aware_embedding_manifest.json
data/processed/index_manifest_qdrant.json         # model, dim, hash chunk, jumlah poin
results/b0/run_{1,2,3}/items.jsonl + manifest.json
results/b1/run_{1,2,3}/items.jsonl + manifest.json
results/b0_b1/metrics.json + report_b0_b1.md + plots/
```

## 3. Yang dijamin oleh kode

- **Tanpa kebocoran**: `fewshot.py` menolak contoh dari split yang dievaluasi dan dari `test`;
  `assert_no_leakage` memeriksa query_id, teks query, dan potongan gold.
- **Adil antar konfigurasi**: B0 dan B1 memakai model, sampling, `num_ctx`, dan kontrak output
  yang sama; hanya prompt/few-shot berbeda. Semua tercatat di `manifest.json`.
- **Reproducible**: manifest memuat digest model, hash prompt, hash benchmark, seed, commit git,
  token, dan latency. `--resume` melanjutkan run tanpa mengulang item valid.
- **Tidak mengarang sitasi**: untuk B0/B1, `citations` dipaksa `[]` dan `verdict=supported`
  diturunkan menjadi `unknown` (dicatat di `warnings`).
- **Metrik jujur**: correctness dihitung terhadap `gold_answer`; `false_confident_rate` mengukur
  menjawab pada query unanswerable; variance antar-run dilaporkan (bukan run terbaik).

## 4. Cakupan tes yang perlu disiapkan (belum dijalankan)

1. `schema.py`: JSON valid/invalid, `verdict=supported` tanpa sitasi → turun ke `unknown`,
   repair 1× berhasil/gagal.
2. `fewshot.py`: contoh dari train/dev saja; memasukkan item test → `FewShotLeakageError`.
3. `prompts.py`: hash prompt berubah bila few-shot berubah; B0 tanpa few-shot.
4. `client.py`: `MockOllamaClient` merekam `options/think/json_mode`; token/latency terisi.
5. `runner.py`: 2 item × 2 run dengan Mock → 2 `items.jsonl` + manifest lengkap; `--resume` tidak
   menggandakan item.
6. `answer_metrics.py`: abstain benar/salah, over-abstain, temporal accuracy pada data sintetis.
7. Integrasi Qdrant (opsional, butuh server): embed 3 chunk dummy → upsert → retrieve → hapus koleksi.

## 5. B2 naive RAG (retrieval + sitasi)

B2 = dense retrieval → blok konteks passage → jawaban bersitasi.

```bash
# prasyarat: collection sudah terisi (siram embed + siram index)
.venv/bin/python -m siram generate --config b2 --split dev --limit 5 --runs 1        # smoke
.venv/bin/python -m siram generate --config b2 --split test --runs 3
.venv/bin/python -m siram eval-answer --results-dir results --configs b0 b1 b2
```

Parameter retrieval (semua punya default):

| Flag | Default | Arti |
|---|---|---|
| `--retrieval-mode` | `dense` | `dense`, `bm25`, `hybrid_rrf`, `hybrid_rerank` |
| `--strategy` | `section_aware` | strategi chunking yang dipakai |
| `--collection` | otomatis | `siram_{strategi}_{model}_{dim}` |
| `--context-top-k` | 5 | jumlah passage masuk prompt |
| `--candidate-k` | 30 | kandidat sebelum fusion/rerank |
| `--max-chars-per-passage` | 1200 | pemotongan teks per passage |

Perilaku penting:

- Model mengutip dengan **penanda** `S1`, `S2`, …; sistem memetakan ke `doc_id`/`section`
  sehingga sitasi bisa diverifikasi. `doc_id` boleh diisi penanda (`S1`) atau doc_id asli.
- `quote` diverifikasi harus muncul (≥80% kata pertama) di passage yang dikutip; sitasi yang
  tidak lolos dibuang dan dicatat di `citation_problems`.
- Setiap item menyimpan `retrieved[]` (marker, doc_id, section, skor, rank) → metrik
  `evidence_recall`, `citation_precision`, `citation_recall` dihitung terhadap `qrels.jsonl`.
- **Parser ketat**: output yang terpotong (kena `num_predict`) dianggap invalid, bukan
  "diselamatkan" sebagian — agar tidak ada jawaban yang tampak valid padahal field-nya hilang.
- **Sitasi tidak dibuang karena parafrase**: sitasi dengan penanda valid tetap disimpan dan
  diberi `quote_verified`; `quote_support_rate` mengukur kesetiaan kutipan secara terpisah dari
  `citation_precision` (yang dihitung terhadap qrels).
- **B2 tidak memakai few-shot**: contoh train/dev tidak memiliki passage, sehingga few-shot
  bersitasi kosong justru mengajari model untuk tidak mengutip. Konsekuensi: delta B1→B2
  mencampur efek retrieval dan hilangnya few-shot — catat sebagai batasan, atau tambahkan
  RAG-fewshot (retrieve passage untuk query train) sebagai varian berikutnya.

## 6. Metrik tambahan di laporan

`report_b0_b1.md` kini memuat: `answered_only` (coverage + F1/ROUGE hanya item yang dijawab),
over-abstain per slice, serta (bila ada retrieval) `evidence_recall`, `citation_precision`,
`citation_recall`. Untuk konfigurasi tanpa retrieval, metrik sitasi tampil `—` (bukan 0).

## 7. Catatan operasional

- Embedding `section_aware` (93.565 chunk) memakan ±20–40 menit di RTX 5050; `.npz` ±143 MB.
- Upsert ±3–8 menit; storage Qdrant ±0,5–1 GB untuk satu koleksi 384 dim.
- `qdrant_data/` dan `results/` sudah masuk `.gitignore`; artefak besar jangan di-commit.
- B0/B1 **tidak** memakai Qdrant. Jalur embedding/indexing disiapkan untuk B2 (naive RAG) dan
  B3 (hybrid + reranker) yang memakai `benchmark_dev` untuk memilih konfigurasi.

## 8. B3 hybrid RAG (BM25 + dense + RRF + reranker + metadata filter)

B3 memakai prompt yang sama dengan B2; yang berubah hanya retrieval, sehingga delta B2→B3
murni berasal dari hybrid/rerank/filter.

```bash
# Pilih konfigurasi retrieval di dev (jangan tuning di test)
for m in bm25 dense hybrid_rrf hybrid_rerank; do
  .venv/bin/python -m siram eval-retrieval --split dev --mode "$m" \
    --top-k 10 --candidate-k 30 --rrf-k 60 \
    --output "results/retrieval/dev_${m}.json"
done

# Ablation filter: hybrid+rerank tanpa vs dengan metadata filter
.venv/bin/python -m siram eval-retrieval --split dev --mode hybrid_rerank --no-query-filters \
  --output results/retrieval/dev_hybrid_rerank_nofilter.json
.venv/bin/python -m siram eval-retrieval --split dev --mode hybrid_rerank \
  --output results/retrieval/dev_hybrid_rerank_filter.json

# B2 pembanding: dense tanpa filter
.venv/bin/python -m siram generate --config b2 --split test --runs 3 \
  --retrieval-mode dense --no-query-filters

# B3: default --retrieval-mode otomatis hybrid_rerank
.venv/bin/python -m siram generate --config b3 --split test --runs 3

# Metrik jawaban + sitasi + latency (qrels dimuat otomatis)
.venv/bin/python -m siram eval-answer --configs b0 b1 b2 b3
```

Ketentuan yang dijaga kode:

- `eval-retrieval` memakai satu modul metrik (`siram.eval.ir_metrics`): peringkat per
  dokumen unik, nDCG bergradasi `2^rel - 1` dari `qrels.jsonl` (selalu <= 1,0), dan
  `Passage_Recall` berbasis tumpang tindih `evidence_span` (adil untuk `fixed_*`).
  Query **unanswerable tidak dinilai** (tujuh baris qrels `rel=1` pada lima query itu
  adalah konteks pengecoh; lihat `data/benchmark_v1_1/CHANGELOG_v1.1.md`). Flag
  `--include-unanswerable` sudah dihapus; kedalaman chunk diatur `--depth` (default 50).
- Metadata filter **tidak** pernah dibaca dari benchmark. `extract_query_filters`
  (`siram.retrieval.query_filters`) menurunkan `kode_fakultas`/`prodi`/`jenjang` hanya
  dari teks query memakai taksonomi korpus; query perbandingan atau yang menyebut lebih
  dari satu prodi/fakultas menghasilkan `{}`. Field `filters` pada benchmark hanya
  berstatus `gold_scope` (kunci jawaban) dan tidak boleh dipakai di jalur retrieval.
- `rrf_k`, `use_query_filters`, model reranker, dan `resolved_collection` tercatat di
  `manifest.json`; laporan memuat latency generasi dan retrieval p50/p95.
- Query tanpa filter yang disebut user tetap dijalankan tanpa filter, jadi klaim B3 harus
  menyebut cakupan filter (berapa query yang benar-benar terfilter).

## 9. B4 self-corrective/adaptive RAG

B4 memakai prompt generator dan retrieval parent yang sama dengan B3
(`b2_naive_rag@v2`, `hybrid_rerank`), sehingga delta B3→B4 murni berasal dari
kebijakan adaptif: query planner, skor kecukupan bukti, retry terbatas, dan
claim verifier.

```bash
# Kalibrasi ambang di dev (jangan di test)
.venv/bin/python -m siram generate --config b4 --split dev --runs 3

# Evaluasi test
.venv/bin/python -m siram generate --config b4 --split test --runs 3
.venv/bin/python -m siram eval-answer --configs b0 b1 b2 b3 b4

# Ablation A3: tanpa claim verifier
.venv/bin/python -m siram generate --config b4 --split test --runs 3 \
  --no-verifier --results-dir results/a3_noverifier
```

Flag B4:

| Flag | Default | Arti |
|---|---|---|
| `--planner` | `deterministic` | `deterministic` (tanpa panggilan model) atau `llm` |
| `--adaptive-max-retries` | `2` | Batas retry retrieval saat bukti belum cukup |
| `--adaptive-sufficiency-threshold` | `0.5` | Ambang skor kecukupan (kalibrasi di dev) |
| `--no-verifier` | mati | Matikan claim verifier (ablation A3) |

Bukti yang dicatat per item: `retrieval_attempts`, `sufficiency_scores`,
`n_subqueries`, `planner`, `n_claims`, `n_claims_verified`, `unsupported_claims`,
`verifier_passed`, `verifier_abstained`, `adaptive_repairs`. Manifest memuat blok
`adaptive` dengan `retry_rate`, `mean_sufficiency_gain`, `retry_benefit_rate`,
`unsupported_claim_rate`, `verifier_pass_rate`, dan `adaptive_repairs_total`.

Catatan metodologis:

- `evidence_sufficiency` adalah proxy heuristik (cakupan term query + keragaman
  dokumen), bukan skor terkalibrasi; jangan klaim "terkalibrasi" tanpa kalibrasi.
- Repair verifier menambah satu panggilan model pada item yang gagal, jadi biaya
  B4 memang lebih tinggi dari B3 — laporkan sebagai bagian hasil.
- Ambang `sufficiency_threshold` dan `claim_overlap_threshold` wajib dipilih di
  dev, bukan test.
