# Audit Forensik & Dokumentasi Lengkap Proyek TBP NLP — SIRAM

> **Proyek:** SIRAM (*Sistem Informasi Rencana Akademik Mahasiswa*) — Chatbot RAG Berbasis Data RPS Universitas Sebelas Maret (UNS)  
> **Kelompok 4 — FATISDA UNS (2026):** Satria Manggala Putra P (`L0224024`), Dien Akmalin Rizqi A (`L0224028`), Fatih Dzaki Nabhani (`L0224042`), Rafah Taqy Arrahman (`L0224047`)  
> **Sumber yang Diaudit:** Folder lokal [`/media/fatih/Data1/KULIAH/KULIAH/sains-data/smt5/nlp/projek`](file:///media/fatih/Data1/KULIAH/KULIAH/sains-data/smt5/nlp/projek), repositori Git/GitHub [`savitar393/siram`](https://github.com/savitar393/siram) (branch `main`, `feat/b3`, `feat/b5-b6`, PR #1 & #2), Google Drive (`1C6hO6k6vRKArpPhtRO_qidKk6patIzFb`, **tidak termasuk** folder `siram_part2` sesuai arahan), seluruh log chat OpenCode/OpenChamber proyek `projek-nlp` (17 sesi), dan spesifikasi dosen [`NLP_IR.pdf`](file:///media/fatih/Data1/KULIAH/KULIAH/sains-data/smt5/nlp/projek/NLP_IR.pdf).  
> **Dokumen Pendamping:** Desain eksperimen perbaikan siap jalan untuk Google Colab Pro tersedia di [`DESAIN_EKSPERIMEN_COLAB_PRO.md`](file:///media/fatih/Data1/KULIAH/KULIAH/sains-data/smt5/nlp/projek/DESAIN_EKSPERIMEN_COLAB_PRO.md).

---

## Ringkasan Eksekutif

Proyek **SIRAM** sudah memiliki fondasi rekayasa yang kuat pada tahap pengumpulan korpus (6.313 PDF RPS dari 11 fakultas UNS → 6.291 dokumen terstruktur), pembuatan 4 strategi chunking dan embedding (`intfloat/multilingual-e5-small`), serta benchmark 100 pertanyaan yang terkunci dengan 304 qrels dan 2 anotator manusia. **Namun, secara ilmiah dan eksperimental, proyek ini masih jauh dari siap untuk pelaporan maupun pengujian final terhadap [`NLP_IR.pdf`](file:///media/fatih/Data1/KULIAH/KULIAH/sains-data/smt5/nlp/projek/NLP_IR.pdf).**

### 13 Temuan Kritis (*Showstoppers*; #11–#13 ditambahkan pada Putaran 2)

1. **B0, B1, B2, B3, B6, dan seluruh evaluasi `test` BELUM PERNAH DIJALANKAN.** Di lokal maupun Google Drive, folder `results/` hanya berisi eksperimen **B4 dan B5 pada split `dev` (16 query)**. Tidak ada satu pun run `B0`, `B1`, `B2`, `B3`, `B6`, `A5`, `A6`, `A7`, Red-Team, maupun Serving UI+API. *(Catatan: nama subdirektori `b0_b1/` di dalam `results/*/` hanyalah nama default output command `eval-answer`, bukan hasil B0/B1.)*
2. **Hasil A1 dan A2 yang ada di `SIRAM.ipynb` TIDAK VALID sebagai hasil resmi.** Keduanya dijalankan pada sistem lama (60 query sintetis, ChromaDB, embedding `MiniLM-L12-v2` 128 token), tanpa `hierarchical`, tanpa metrik `groundedness`/`index_size`/`context_length`, dan dengan kebocoran metadata filter pada `A2.5`. A1/A2 belum pernah dijalankan pada Qdrant + `e5-small` + locked `qrels.jsonl`.
3. **Adaptive Retrieval Retry di B4 100% MATI (`retry_rate = 0.0%`).** Di seluruh 15 folder eksperimen `results/`, skor `evidence_sufficiency` selalu `0.65–0.92 >= 0.50` (termasuk pada semua query `unanswerable` seperti login SSO), sehingga mekanisme adaptive retry tidak pernah aktif satu kali pun (`mean_attempts = 1.0`).
4. **Verifier B4 bukanlah verifier independen dan justru menghancurkan slice `easy` (`0.000` F1, `100%` over-abstain).** Gabungan 4 bug — (a) `_quote_supported` berbasis prefix 80% gagal total hanya karena 1 huruf typo `"Bebot"` vs `"Bobot"` atau 2 kata terlewat (`Q006`, `Q007`, `Q011`, `Q019`), (b) `_terms()` menghapus semua token `< 4` huruf termasuk `"sks"`, `"cpl"`, `"3"`, (c) Prompt Rule 5 menyuruh menulis aspek yang tidak ditemukan ke `claims` sementara `verify_claims()` memaksa abstain jika 1 klaim saja gagal, dan (d) `max_chars_per_passage=1200` memotong 40–45% chunk — menyebabkan 50–67% jawaban benar dibuang paksa.
5. **B5 (QLoRA) kalah jauh dari B4 bahkan saat verifier dimatikan (`0.161` vs `0.272` F1) akibat 7 cacat data & training.** Data sintetis (92–93% data training) melatih halusinasi (meminta `version`, `effective_date`, `sks`, `semester` yang tidak ada di teks passage), mengalami *distribution shift* 3× lebih pendek (1–2 passage bersih tanpa distraktor vs 5 chunk `fixed_large` noisy saat inferensi), menaruh `abstain_reason` di token pertama (`sort_keys=True`), dan pada v3 terkena bug *colon-split* yang merusak 37,7% jawaban dan 100% sitasi.
6. **Bug Evaluasi Kritis: `token_f1` Memberi Bonus pada Halusinasi di `unanswerable`.** Di `eval/answer_metrics.py`, abstain benar mendapat `F1 = 0.0`, sedangkan halusinasi dibandingkan dengan `gold_abstain_reason` dan mencetak skor `+0.33` sampai `+0.43` (`Q090`, `Q095`), menggelembungkan F1 `B4 no-verifier` secara artifisial sebesar `+0.0476` (+17,5%) dan membatasi skor maksimum oracle sempurna di `0.750`.
7. **Bug Evaluasi IR: `fixed_large` menghasilkan `0.000` di `eval-retrieval` dan `nDCG@10` bisa melebihi `1.0`.** Strategi `fixed_large`/`fixed_small` memberi label `section="full_core"` yang tidak pernah cocok dengan nama seksi `qrels.jsonl`, sementara `cmd_eval_retrieval` menjumlahkan DCG tanpa deduplikasi `(doc_id, section)` sehingga `DCG > IDCG`.
8. **Reranker B3–B5 memakai model khusus Bahasa Inggris (`ms-marco-MiniLM-L-6-v2`) pada korpus Bahasa Indonesia** (vocab WordPiece Inggris 30.522 token), memecah kata Indonesia hingga melebihi batas 512 token (silent truncation) dan dicampur dengan prior RRF yang tidak ternormalisasi (`rrf_prior * 60.0` hingga `1.967`).
9. **Cacat Struktural Korpus & Benchmark:**
   - **0 / 25** query `temporal_conflict` memiliki >1 versi RPS di korpus karena scraper & deduplikasi menghapus versi lama; ditambah bug `derive_effective_date` yang memakai `Tanggal Dibuat` sehingga menghasilkan tanggal tahun `0-02-01`, `1990-02-01`, `2028-02-01`, dan jawaban gold yang saling berkontradiksi.
   - **Sabotase Multi-Hop:** Pada 7 query `multi_hop` lintas prodi (`Q027, Q030, Q031, Q034, Q046, Q047, Q048`), karena pooling BM25 meleset di Hop #2, metadata `filters` terkunci ke prodi Hop #1 saja — secara matematis memblokir B3–B5 menemukan dokumen Hop #2!
   - **Cacat Anotasi:** Kolom `slice` bocor di worksheet anotator (membuat `answerability κ = 1.0` artifisial), 15 query mengalami kegagalan pooling (hanya `Q004`/`Q026` yang ditambal, 13 masih rusak), 5 query `unanswerable` punya qrel `rel=1`, 10 `gold_answer` digabung ganda hingga 1.632 karakter, dan 57 tanggal qrel rusak ke format Excel `M/D/YYYY`.
10. **PII Tidak Disamarkan di Korpus & Indeks Vektor:** Terdapat 11 dokumen mengandung 18-digit NIP PNS mentah di `core_text`, 10 nama file mengandung Base64-encoded NIP yang tersimpan ke payload Qdrant, serta 96 dokumen berisi email (termasuk email staf pribadi).
11. **[Putaran 2] Indeks Qdrant lokal yang dipakai SEMUA hasil dev memuat `doc_id` format lama (legacy), tidak cocok dengan korpus & `qrels.jsonl` saat ini.** Bukti: `feb_s1_akuntansi_s1_04033140343` (prodi `"Akuntansi S1"`) terambil 26× di 15 folder `results/` (Q077), padahal korpus sekarang hanya punya `feb_s1_akuntansi_04033140343`. Sumbernya diduga artefak lama dari arsip unduhan Drive (`artifacts/processed/…`; 474 `doc_id` & 6.563 `chunk_id` berbeda). Folder `data/` di Drive saat ini (dicek 2026-12-19) byte-identik dengan artefak lokal yang benar, jadi yang tercemar adalah indeks Qdrant lokal, bukan isi Drive. Dampak: **13 query ber-qrels positif (11 di `test`, 2 di `train`, 0 di `dev`)** akan salah-hitung secara sistematis di recall/sitasi/filter prodi. Rincian di §7.
12. **[Putaran 2] `filters` benchmark = metadata dokumen gold** (`benchmark.py:49-52, 69-72` mengisi `kode_fakultas` + `prodi` langsung dari `relevant_doc_ids`). Ini bukan sekadar bug multi-hop, tetapi **kebocoran answer key ke retrieval** yang melanggar `NLP_IR.pdf` §1.2 ("answer key / label dari evaluasi tidak boleh bocor") dan menggelembungkan seluruh hasil B3–B5 dev (10/16 query terfilter).
13. **[Putaran 2] Rencana "ambil 10–15 pasang RPS versi lama vs baru dari `rps_versions.csv`" (di desain versi pertama) TIDAK feasible:** dari 3.445 mata kuliah hanya **1** yang punya >1 versi. Slice `temporal_conflict` harus diposisikan jujur sebagai *temporal validity* + disokong *stress set* terpisah (lihat desain §10).

---

## 1. Peta Lengkap Seluruh Sumber Proyek

### 1.1 Identitas Proyek & Pembagian Peran Tim

Berdasarkan dokumen Google Drive [`A_ProjectFinal_Kelompok4_Laporan`](https://drive.google.com/drive/u/1/folders/1C6hO6k6vRKArpPhtRO_qidKk6patIzFb) dan `TOPIK RAG`:

- **Judul Laporan:** *Pengembangan Chatbot Rekomendasi Persiapan Mata Kuliah di UNS Berbasis Retrieval-Augmented Generation (RAG) Menggunakan Data RPS UNS*
- **Use Case `NLP_IR.pdf` yang Dituju:** Use Case A (*Academic Policy Intelligence* — diadaptasi ke korpus RPS OCW UNS).
- **Pembagian Peran Awal (`TOPIK RAG`):**
  1. **Anggota 1** — Data Engineering & Knowledge Indexing (ingestion, parsing, chunking, embedding, vector DB).
  2. **Anggota 2** — Retrieval Engine & Search (BM25, dense, hybrid, metadata filter, reranker, metrik IR).
  3. **Anggota 3** — Backend API & LLM Integration (FastAPI, RAG orchestration, prompt, citations, fallback).
  4. **Anggota 4** — Frontend & Application Delivery (React/Next.js chat UI, citations view, Docker Compose, deployment).
- **Status Laporan Akhir di Drive:** `A_ProjectFinal_Kelompok4_Laporan` masih berupa **kerangka/template awal** (halaman judul, daftar isi kosong, instruksi prompt BAB I–II, dan Tabel 1 distribusi split 16/16/68; belum ada isi hasil maupun BAB III–VI).

### 1.2 Inventaris Lokal, Git, GitHub, dan Google Drive

| Lokasi / Sumber | Isi Utama | Status Sinkronisasi / Catatan |
|---|---|---|
| [`projek/`](file:///media/fatih/Data1/KULIAH/KULIAH/sains-data/smt5/nlp/projek) | `NLP_IR.pdf`, `README.md`, `rps_scraper/`, `data/dataset/` (6.313 PDF), `b5_colab/`, `chat/`, `docs/`, `siram/` | Workspace utama lokal. `rps_scraper/` lokal men-scrape 3.445 PDF (4 fakultas); korpus penuh 6.313 PDF (11 fakultas) ada di `projek/data/dataset/` dan Drive. |
| [`projek/siram/`](file:///media/fatih/Data1/KULIAH/KULIAH/sains-data/smt5/nlp/projek/siram) | Kode sumber utama (`src/siram/`), CLI, unit tests, `configs/b5/`, `scripts/`, `docs/`, `data/`, `adapters/`, `results/`, `qdrant_data/`, `SIRAM.ipynb` | Branch aktif **`feat/b5-b6`** (`HEAD 90ca6d2`), sinkron dengan `origin/feat/b5-b6`. |
| GitHub [`savitar393/siram`](https://github.com/savitar393/siram) | 3 branch: `main` (`06ece72`, B4), `feat/b3` (`393d348`, B3), `feat/b5-b6` (`90ca6d2`, B5 + perbaikan eval). 2 PR closed: **PR #1** (adjudikasi Q004/Q026 + hardening reprodusibilitas), **PR #2** (pipeline B5 + diagnosis dev). | Kedua PR ditutup tanpa merge ke `main`; seluruh kode terbaru hanya berada di `feat/b5-b6`. |
| [`projek/b5_colab/`](file:///media/fatih/Data1/KULIAH/KULIAH/sains-data/smt5/nlp/projek/b5_colab) | `B5_Colab_Train.ipynb`, snapshot `siram_code/`, `data/b5` (v1) | **Snapshot usang v1 dan belum pernah dieksekusi** (`execution_count: null` di semua cell; `train.py`-nya belum punya chunked CE). Semua 6 adapter sebenarnya dilatih lokal di RTX 4050 6 GB. |
| Google Drive (`1C6hO6k6vRKArpPhtRO_qidKk6patIzFb`) | `data/` (cermin `adapters/`, `data/b5{,_v2,_v3}`, `benchmark/`, `embeddings/`, `processed/`, `results/`), `dataset/`, `A_ProjectFinal_Kelompok4_Laporan`, `TOPIK RAG`, `SIRAM.ipynb`, `fajar`, `NLP_IR.pdf` | **Tidak ada hasil B0/B1/B2/B3 ataupun test di Drive.** Folder `siram_part2/` ada di Drive tetapi **dikecualikan** karena bukan eksperimen utama yang dipakai. |
| Chat OpenCode (`projek-nlp`) | 17 sesi (`ses_e2af05b9` s.d. `ses_db898571`): scraping RPS → setup Docker/CUDA → breakdown `NLP_IR.pdf` → implementasi B0–B4 → adjudikasi Q004/Q026 → implementasi & debugging B5 v1/v2/v3 | Menjelaskan latar belakang keputusan teknis: tim beralih ke `fixed_large`, menunda eksekusi B0–B3 demi mengejar B4–B5, lalu terjebak di diagnosis B4/B5 dev di laptop RTX 4050 6 GB. |

### 1.3 Inventaris Artefak Data & Checksum Integritas

| Artefak | Lokasi | Volume / Jumlah | SHA-256 / Catatan Integritas |
|---|---|---:|---|
| PDF Mentah | [`projek/data/dataset/`](file:///media/fatih/Data1/KULIAH/KULIAH/sains-data/smt5/nlp/projek/data/dataset) | 6.313 PDF (11 fakultas) | Tidak memiliki `manifest.jsonl` sehingga `source_url` HTTP hilang. |
| Korpus Terstruktur | [`data/processed/corpus_structured.jsonl`](file:///media/fatih/Data1/KULIAH/KULIAH/sains-data/smt5/nlp/projek/siram/data/processed/corpus_structured.jsonl) | 6.291 dok (129 prodi) | `a5ae7b7e5cfd67f7ae65baf95a094ca0915f80243639aa31843e2fdfdb19df82` (konsisten di manifest). |
| Chunks + Embeddings (`e5-small`, 384d) | `data/processed/chunks_*.jsonl` & `data/embeddings/` | `fixed_large`: 70.327 (94,8 MB)<br>`fixed_small`: 144.714 (195,1 MB)<br>`section_aware`: 93.565 (126,1 MB)<br>`hierarchical`: 200.391 (265,4 MB) | Semua 4 `.npz` cocok dengan SHA-256 chunks. **Namun hanya `fixed_large` yang memiliki manifest lengkap** (`model_revision`, `npz_sha256`, `chunk_texts_sha256`). |
| Qdrant Vector DB | [`siram/qdrant_data/collections/`](file:///media/fatih/Data1/KULIAH/KULIAH/sains-data/smt5/nlp/projek/siram/qdrant_data/collections) | **Hanya 1 koleksi:** `siram_fixed_large_e5small_384` (684 MB) | **MISMATCH:** [`index_manifest_qdrant.json`](file:///media/fatih/Data1/KULIAH/KULIAH/sains-data/smt5/nlp/projek/siram/data/processed/index_manifest_qdrant.json) hanya mencatat `fixed_small` (144.714 pts), bukan `fixed_large`! |
| Benchmark Terkunci | [`data/benchmark/split_manifest.json`](file:///media/fatih/Data1/KULIAH/KULIAH/sains-data/smt5/nlp/projek/siram/data/benchmark/split_manifest.json) | 100 query (`16 train / 16 dev / 68 test`), 304 qrels (`72` rel=2, `68` rel=1, `164` rel=0), 61 log adjudikasi | Semua 6 SHA-256 valid di disk (`benchmark_test.jsonl`: `63c75917...`, `qrels.jsonl`: `af48e4a9...`). |
| Adapter QLoRA B5 | [`siram/adapters/`](file:///media/fatih/Data1/KULIAH/KULIAH/sains-data/smt5/nlp/projek/siram/adapters) | 6 adapter: `b5/seed_{42,43,44}`, `b5_smoke/seed_42`, `b5_v2/seed_42`, `b5_v3/seed_42` | Semua dilatih pada `Qwen/Qwen3-1.7B` (`rev 70d244cc...`, NF4, `r=8`, `alpha=16`, attn-only) di RTX 4050 6 GB. |

---

## 2. Rekapitulasi Seluruh Hasil Eksperimen yang Sudah Didapat

### 2.1 Hasil Legacy A1 & A2 di `SIRAM.ipynb` (TIDAK VALID untuk Laporan Resmi)

Satu-satunya hasil A1 dan A2 yang ada di repositori berada di output tersimpan [`SIRAM.ipynb`](file:///media/fatih/Data1/KULIAH/KULIAH/sains-data/smt5/nlp/projek/siram/SIRAM.ipynb) (Cell 28 & 30), yang dijalankan pada **60 query sintetis** + **ChromaDB** + **`paraphrase-multilingual-MiniLM-L12-v2` (128 token)**:

**A1 Legacy (Cell 28 — 3 strategi, tanpa `hierarchical`, tanpa `Passage_Recall`, tanpa `Groundedness`):**

| Strategi | Total Chunks | Recall@5 | Recall@10 | nDCG@10 | MRR@10 | Avg Latency (ms) |
|---|---:|---:|---:|---:|---:|---:|
| `section_aware` *(dipilih terbaik)* | 93.565 | 0.5667 | 0.6667 | **0.4295** | **0.3530** | 845.24 |
| `fixed_small` | 144.714 | 0.6000 | **0.7000** | 0.4172 | 0.3267 | 1648.61 |
| `fixed_large` | 70.327 | **0.6500** | 0.6500 | 0.3991 | 0.3150 | **683.17** |

**A2 Legacy (Cell 30 — pada `section_aware`, ChromaDB + MiniLM 128-tok):**

| Konfigurasi | Mode | Filter | Recall@5 | Recall@10 | nDCG@10 | MRR@10 | Latency (ms) |
|---|---|---|---:|---:|---:|---:|---:|
| A2.1 — BM25 Only | `bm25` | False | 0.6500 | 0.7167 | 0.6196 | 0.5888 | 791.64 |
| A2.2 — Dense Only (ChromaDB) | `dense` | False | 0.2167 | 0.2500 | 0.1588 | 0.1293 | 43.28 |
| A2.3 — Hybrid RRF | `hybrid_rrf` | False | 0.5667 | 0.6667 | 0.4295 | 0.3530 | 821.71 |
| A2.4 — Hybrid + Reranker | `hybrid_rerank` | False | 0.6000 | 0.6667 | 0.5003 | 0.4475 | 1031.80 |
| A2.5 — Hybrid + Rerank + Filter *(oracle raw filter!)* | `hybrid_rerank` | **True** | **0.7667** | **0.8500** | **0.7355** | **0.6999** | 1170.41 |

> **Perhatikan keanehan besar yang terungkap:** Pada A2 legacy, **Dense Only runtuh ke `0.1588` nDCG** (karena MiniLM hanya 128 token!), sehingga **Hybrid RRF (`0.4295`) dan Hybrid+Reranker (`0.5003`) justru JAUH LEBIH BURUK daripada BM25 saja (`0.6196`)!** Lalu di A1 legacy, **`section_aware` menang** dan **`fixed_large` paling buncit**, namun pada tahap B4/B5 tim tiba-tiba memakai `fixed_large` tanpa pernah mengulang A1/A2 di Qdrant + `e5-small` + locked `qrels.jsonl`.

### 2.2 Hasil Training QLoRA B5 (Semua 6 Adapter Lokal)

| Adapter | Dataset (`core + synth`) | Dev Encoded (`≤4096`) | Steps | Ep1 Train / Dev Loss | Ep2 Train / Dev Loss | Peak VRAM | Waktu |
|---|---|---:|---:|---|---|---:|---:|
| `b5/seed_42` (v1) | `data/b5` (`16 + 200`) | 13/15 *(Q029, Q061 drop)* | 54 | `0.5895` / `0.7842` | `0.1979` / `0.7455` | 4.99 GB | 36,7 mnt |
| `b5/seed_43` (v1) | `data/b5` (`16 + 200`) | 13/15 | 54 | `0.5823` / `0.7839` | `0.2007` / `0.7461` | 4.99 GB | 36,7 mnt |
| `b5/seed_44` (v1) | `data/b5` (`16 + 200`) | 13/15 | 54 | `0.6072` / `0.7841` | `0.2057` / `0.7435` | 4.99 GB | 36,7 mnt |
| `b5_smoke/seed_42` | `data/b5` (smoke) | 13/15 | 10 | `1.1279` / `1.5806` | — | 3.67 GB | 53 dtk |
| `b5_v2/seed_42` | `data/b5_v2` (`16 + 220`) | 13/15 | 60 | `0.5244` / `0.7682` | `0.1780` / **`0.7374`** | 4.40 GB | 29,3 mnt |
| `b5_v3/seed_42` | `data/b5_v3` (`16 + 220`) | 14/16 *(Q029, Q061 drop)* | 60 | `0.5058` / `0.8055` | `0.1618` / `0.7761` *(regresi)* | 4.48 GB | 30,9 mnt |

> **Gap Overfitting Ekstrem:** Di semua run, `train_loss` jatuh hingga `0.16–0.20` sementara `dev_loss` mandek di `0.74–0.78` — tanda jelas adapter menghafal pola/template data sintetis, bukan belajar penalaran RAG yang tergeneralisasi.

### 2.3 Tabel Master Seluruh 15 Direktori Eksperimen (`siram/results/**`)

Seluruh run di bawah dieksekusi pada **split `dev` (`n=16`: 4 easy, 4 multi_hop, 4 temporal_conflict, 4 unanswerable)**, backend HF PEFT 4-bit NF4 (`server.py` port 11435), `strategy=fixed_large`, `mode=hybrid_rerank`, `top_k=5`, `max_chars=1200`, `use_query_filters=True` (10/16 query terfilter), `DocEvR = 0.8194`, **`Section EvRec/CitP/CitR = 0.0000`**, **`Exact Match = 0.0000`**, dan **`Adaptive Retry Rate = 0.0%`**.

| Folder Eksperimen | Config / Adapter | Run (Seed) | Verifier (`on/force/ov/rep`, `rp`) | Valid | F1 (all) | **F1 (ans-only)\*** | ROUGE-L | Over-Abs | Abs-Rec | False-Conf | **TempAcc** | QSup | DocCitP | DocCitR | F1 Easy / MH / Temp (r1) | Lat P50 |
|---|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|
| `dev` *(duplikat r1)* | `b4` | 1 (42) | `T/T/0.5/1` (lama) | 1.000 | 0.081 | 0.109 | 0.063 | 0.667 | 1.000 | 0.000 | 0.000 | 1.000 | 0.313 | 0.264 | `0.000 / 0.087 / 0.239` | 15.0s |
| `dev` *(duplikat r1)* | `b5` v1 s42 | 1 (42) | `T/T/0.5/1` (lama) | 0.875 | 0.080 | 0.107 | 0.069 | 0.500 | 1.000 | 0.000 | 0.000 | 0.857 | 0.375 | 0.236 | `0.173 / 0.146 / 0.000` | 14.4s |
| `dev_b4` | `b4` base | 3 (42–44) | `T/T/0.5/1` (lama) | 0.958 | 0.090 | 0.121 | 0.070 | 0.556 | 1.000 | 0.000 | 0.000 | 0.807 | 0.329 | 0.296 | `0.000 / 0.087 / 0.239` | 15.4s |
| `dev_b4_noverifier` | `b4` base | 1 (42) | **OFF** | 1.000 | **0.272**† | **0.299** | **0.213** | **0.000** | 0.500 | **0.500** | 0.000 | 0.500 | 0.722 | **0.500** | `0.296 / 0.313 / 0.288` | 11.2s |
| `dev_v3_ver` | `b4` base | 1 (42) | `T/T/0.5/1` (repair baru) | 1.000 | 0.124 | 0.166 | 0.089 | 0.500 | 1.000 | 0.000 | 0.000 | 0.909 | 0.431 | 0.361 | `0.000 / 0.258 / 0.239` | 19.9s |
| `dev_b5_s42` | `b5` v1 s42 | 3 (42–44) | `T/T/0.5/1` | 0.917 | 0.066 | 0.087 | 0.057 | 0.583 | 1.000 | 0.000 | 0.000 | 0.905 | 0.306 | 0.194 | `0.173 / 0.146 / 0.000` | 10.3s |
| `dev_b5_s42_noverifier` | `b5` v1 s42 | 1 (42) | **OFF** | 0.875 | 0.100 | 0.133 | 0.082 | 0.333 | 1.000 | 0.000 | 0.000 | 0.778 | 0.417 | 0.278 | `0.173 / 0.170 / 0.057` | 12.2s |
| `dev_b5_s43` | `b5` v1 s43 | 3 (42–44) | `T/T/0.5/1` | 0.896 | 0.059 | 0.079 | 0.052 | 0.583 | 1.000 | 0.000 | 0.000 | 1.000 | 0.278 | 0.162 | `0.167 / 0.046 / 0.000` | 8.2s |
| `dev_b5_s44` *(r1 korup n=18)* | `b5` v1 s44 | 2 (43–44) | `T/T/0.5/1` | 0.906 | 0.060 | 0.080 | 0.052 | 0.583 | 1.000 | 0.000 | 0.000 | 1.000 | 0.292 | 0.167 | `0.214 / 0.046 / 0.000` | 8.6s |
| `dev_b5_v2_s42` | `b5` v2 s42 | 1 (42) | `T/T/0.5/1` | 0.938 | 0.061 | 0.081 | 0.038 | 0.667 | 1.000 | 0.000 | 0.000 | 1.000 | 0.250 | 0.153 | `0.242 / 0.000 / 0.000` | 8.5s |
| `dev_b5_v2_s42_noverifier` | `b5` v2 s42 | 1 (42) | **OFF** | 0.938 | 0.161 | **0.215** | 0.117 | 0.083 | **1.000** | **0.000** | **0.500** | 0.214 | **0.750** | **0.500** | `0.242 / 0.159 / 0.244` | **6.7s** |
| `dev_b5_v2_s42_repairfix` | `b5` v2 s42 | 1 (42) | `T/T/0.5/1` (repair baru) | 0.938 | 0.061 | 0.081 | 0.038 | 0.667 | 1.000 | 0.000 | 0.000 | 1.000 | 0.250 | 0.153 | `0.242 / 0.000 / 0.000` | 12.0s |
| `dev_b5_v2_s42_v02r0` | `b5` v2 s42 | 1 (42) | `T/T/0.2/0` | 0.938 | 0.061 | 0.081 | 0.038 | 0.667 | 1.000 | 0.000 | 0.000 | 1.000 | 0.250 | 0.153 | `0.242 / 0.000 / 0.000` | 6.5s |
| `dev_v3_nov` | `b5` v3 s42 | 1 (42) | **OFF** | 0.813 | 0.095 | 0.127 | 0.058 | 0.417 | 1.000 | 0.000 | 0.250 | 1.000 | 0.333 | 0.236 | `0.291 / 0.000 / 0.089` | 29.2s |
| `fase2_a3_noverifier` | `b4` / `b5` v1 | 1 / 1 | **OFF** *(identik dgn di atas)* | 1.00 / 0.88 | 0.272 / 0.100 | 0.299 / 0.133 | 0.213 / 0.082 | 0.00 / 0.33 | 0.50 / 1.00 | 0.50 / 0.00 | 0.00 / 0.00 | 0.50 / 0.78 | 0.72 / 0.42 | 0.50 / 0.28 | sama | 11.6s / 11.8s |
| `fase2_fixed_rp105` | `b4` / `b5` v1 | 1 / 1 | `T/T/0.5/1`, **`rp=1.05`** | 0.94 / 0.94 | 0.099 / 0.060 | 0.132 / 0.080 | 0.076 / 0.054 | 0.50 / 0.58 | 1.00 / 1.00 | 0.00 / 0.00 | 0.25 / 0.00 | 0.83 / 0.80 | 0.33 / 0.33 | 0.26 / 0.22 | B4 `0.00/0.07/0.32`<br>B5 `0.17/0.07/0.00` | 8.8s / 8.0s |

*\*`F1 (ans-only)` hanya menghitung 12 query `answerable`.*  
*†`0.272` pada `dev_b4_noverifier` terinflasi `+0.0476` dari halusinasi pada 2 query `unanswerable` (`Q090` dan `Q095`)!*

> **Temuan yang Terlewat di Dokumen Tim (`b5_dev_results.md`):** Jika metrik `F1 (all)` yang cacat diganti `F1 (ans-only)`, jarak `B5 v2 no-verifier` (`0.215`) terhadap `B4 no-verifier` (`0.299`) jauh lebih sempit daripada kesan awal (`0.161` vs `0.272`), **DAN** `B5 v2 no-verifier` sebenarnya mencapai `abstain_recall = 1.000`, `false_confident = 0.000` (vs B4 `0.500`), `doc_citation_precision = 0.750` (vs B4 `0.722`), serta `TempAcc = 0.500` (vs B4 `0.000` — meskipun salah satunya false-positive pada `Q061`). Masalah utamanya adalah `quote_support_rate` B5 v2 anjlok ke `0.214` (karena menyalin `answer` sendiri ke `quote`), sehingga saat verifier dinyalakan performanya langsung ambruk ke `0.061`.

---

## 3. Analisis Kesalahan Konfigurasi B0–B5

### 3.1 B0 — Direct LLM Baseline
- **Status:** Harness sudah ditulis (`b0_zero_shot@v1` di [`prompts.py:76-87`](file:///media/fatih/Data1/KULIAH/KULIAH/sains-data/smt5/nlp/projek/siram/src/siram/generation/prompts.py#L76-L87)), **belum pernah dijalankan (0 run)**.
- **Risiko Ketidakadilan Backend:** Default config (`src/siram/config.py:18-19`) mengarahkan B0–B3 ke **Ollama (`qwen3:1.7B` GGUF `Q4_K_M` + GBNF JSON mode + chat template khusus dengan `/no_think`)**, sedangkan B4–B5 dijalankan di **`b5/server.py` (HuggingFace 4-bit NF4 tanpa GBNF JSON mode)**. Menjalankan B0–B3 di Ollama dan B4–B5 di HF PEFT melanggar syarat `NLP_IR.pdf` §4 bahwa model dasar, kuantisasi, dan decoding harus identik di seluruh B0–B5.

### 3.2 B1 — Structured Prompted LLM
- **Status:** Harness sudah ditulis (`b1_structured@v1`), **belum pernah dijalankan (0 run)**.
- **Kesalahan 1 — Kebocoran/Inkonsistensi Pool Few-Shot (`fewshot.py:21, 37-51`):** `ALLOWED_FEWSHOT_SPLITS = ("train", "dev")` menyebabkan evaluasi `dev` menarik 6 contoh dari `train` saja (`Q087, Q088, Q017, Q038, Q059, Q085`), sedangkan evaluasi `test` menarik 5 dari `train` + **`Q077` dari `dev`**. Artinya B1 memakai prompt yang berbeda antara `dev` dan `test`.
- **Kesalahan 2 — Bug Proporsi Abstain 50% (`fewshot.py:120-139`):** Langkah 1 mengambil `min_unanswerable=2`, lalu Langkah 2 melakukan *round-robin* ke seluruh slice termasuk `unanswerable` lagi, sehingga **3 dari 6 contoh (50%) adalah `unanswerable`** (padahal prevalensi dataset hanya 25%) — memicu bias over-abstain pada B1.
- **Kesalahan 3 — Target Few-Shot Mengajarkan `claims` dan `valid_time` Kosong (`fewshot.py` `_to_example`):** Semua contoh `answerable` di B1 diberi `claims: []`, `valid_time: ""`, dan `verdict: "unknown"`, mengajarkan model meninggalkan field wajib kosong.
- **Kesalahan 4 — Confound Delta B1 → B2 (`prompts.py:104-105, 152`):** B1 memakai 6 few-shot contoh (`requires_fewshot=True`), sedangkan B2 mematikan few-shot (`requires_fewshot=False`) dan menggantinya dengan 1 contoh inline toy (`B2_CITATION_EXAMPLE`). Delta B1→B2 mencampur efek penambahan retrieval dengan penghapusan 6 few-shot dan penulisan ulang prompt.

### 3.3 B2 — Naive RAG
- **Status:** Harness ada, **belum pernah dijalankan (0 run)**.
- **Kesalahan 1 — Default Config Melanggar Definisi B2 di `NLP_IR.pdf`:** Spesifikasi mewajibkan B2 = *Dense retrieval + fixed chunk + top-k context + answer* (tanpa metadata filter). Namun [`generation/config.py:77, 84`](file:///media/fatih/Data1/KULIAH/KULIAH/sains-data/smt5/nlp/projek/siram/src/siram/generation/config.py#L77-L84) dan [`cli.py:687, 1143`](file:///media/fatih/Data1/KULIAH/KULIAH/sains-data/smt5/nlp/projek/siram/src/siram/cli.py#L1143) memakai default **`strategy="section_aware"`** dan **`use_query_filters=True`** untuk B2! Jika dijalankan tanpa flag manual `--strategy fixed_large --no-query-filters`, B2 berubah menjadi sebagian B3.
- **Kesalahan 2 — `expand_parent=False` Hardcoded (`rag.py:145`):** `RagRetriever.retrieve()` mematok `expand_parent=False`, mematikan ekspansi parent untuk `hierarchical` di seluruh pipeline generasi (B2–B5 dan A1 groundedness).
- **Kesalahan 3 — `citation_problems` Tidak Memicu Schema Repair (`runner.py:167-188`):** Masalah marker sitasi salah atau kutipan non-verbatim tidak ditambahkan ke `errors`, sehingga loop perbaikan pertama tidak pernah memperbaiki sitasi rusak.

### 3.4 B3 — Hybrid RAG
- **Status:** Harness ada, **belum pernah dijalankan pada tahap generasi (0 run)**.
- **Kesalahan 1 — Pemindahan ke `fixed_large` Tanpa Bukti A1 Resmi:** A1 legacy menempatkan `fixed_large` di peringkat terakhir (`nDCG=0.3991`), namun B3/B4/B5 langsung memakai `fixed_large` (satu-satunya koleksi di Qdrant saat ini) yang juga membuat metrik sitasi level seksi menjadi `0.000`.
- **Kesalahan 2 — CrossEncoder Reranker Khusus Bahasa Inggris (`config.py:15`, `reranker.py:22-56`):** `cross-encoder/ms-marco-MiniLM-L-6-v2` diverifikasi dari cache lokal memiliki `vocab_size = 30.522` (`bert-base-uncased` Bahasa Inggris) dan `max_position_embeddings = 512`. Teks RPS Bahasa Indonesia (`fixed_large` ~277 kata + header) terpecah menjadi ~600–850 subword WordPiece Inggris sehingga **terpotong diam-diam di token 512** dan skor logit bias ke potongan berbahasa Inggris (*Subject Matters*, *Learning Outcome*).
- **Kesalahan 3 — Normalisasi Fusion RRF Salah (`reranker.py:53`):** `final_score = 0.70 * sigmoid(ce) + 0.30 * (rrf_prior * 60.0)`. Karena `rrf_prior` bisa mencapai `2/61`, `rrf_prior * 60.0` bernilai hingga **`1.967`** (bukan `[0, 1]`), merusak rasio bobot 70/30 dan tidak memperhitungkan parameter `rrf_k`.
- **Kesalahan 4 — Metadata Filter Memakai Gold Benchmark & Mensabotase Multi-Hop:** `raw_filters` dibaca dari JSONL benchmark (hasil turunan gold qrels, bukan ekstraktor query nyata). Lebih parah lagi, pada **7 query `multi_hop` lintas prodi** (`Q027, Q030, Q031, Q034, Q046, Q047` di test; `Q048` di dev), karena pooling hanya menangkap Hop #1, filter mengunci pencarian ke prodi Hop #1 saja — **memblokir 100% peluang mengambil dokumen Hop #2**!

### 3.5 B4 — Self-Corrective / Adaptive RAG
- **Status:** Dijalankan di `dev` saja (0 run `test`), mengalami kegagalan sistemik pada `easy` (`0.000` F1, `100%` over-abstain) dan over-abstain keseluruhan `50–67%`.
- **Kesalahan 1 — Adaptive Retrieval Retry 100% Mati (`adaptive.py:140-163`):**
  - Formula `score = 0.7 * term_coverage + 0.3 * (unique_doc_sec / n_passages)`. Karena 5 chunk `fixed_large` selalu memiliki `diversity = 1.0` (`+0.30` gratis) dan token umum RPS selalu cocok, **semua 16 query dev — termasuk 4 query `unanswerable` (`Q076=0.72`, `Q077=0.65`, `Q090=0.84`, `Q095=0.65`) — melampaui threshold `0.50`**.
  - Akibatnya `retry_rate = 0.0%` di seluruh 15 eksperimen! Adaptive RAG tidak pernah melakukan retry satu kali pun.
  - Selain itu ada 3 bug laten jika retry aktif: `merged.setdefault` (`adaptive.py:302`) menyimpan skor pertama bukan maksimum; `adaptive.py:268` membandingkan skor mentah lintas subquery; `adaptive.py:315` memotong balik hasil widened `top_k=10` menjadi `top_k=5`.
- **Kesalahan 2 — Planner Default Memecah Nama Mata Kuliah (`adaptive.py:66-135`):** Mode default `deterministic` memotong query pada kata `"dan"` / `"serta"`, memecah nama mata kuliah seperti *"Pendidikan Jasmani Kesehatan dan Rekreasi"* atau *"Ilmu Kesehatan Kulit dan Kelamin"*.
- **Kesalahan 3 — Bukan Verifier Independen & 4 Akar Masalah Runtuhnya `easy` (`0.000` F1):**
  1. **Prefix-only `_quote_supported` (`rag.py:277-290`):** Hanya mengecek exact substring atau 80% kata pertama sebagai prefix kontigu. Pada 3/4 item `easy` (`Q007, Q011, Q019`), Qwen3-1.7B menulis typo 1 huruf **`"Bebot Mata Kuliah (SKS) : 2"`** (teks asli `"Bobot"`), dan pada `Q006` melewatkan 2 kata (`"dan Estetika"`) di awal kutipan 40 kata yang sisanya 100% verbatim → semua gagal → `cit_ver = 0` → abstain paksa!
  2. **`_terms()` menghapus semua token `< 4` karakter (`adaptive.py:140-141`):** Menghapus `"sks"`, `"cpl"`, `"rps"`, `"mk"`, `"uts"`, `"uas"`, `"1"`, `"2"`, `"3"`, `"ft"`, `"fk"`, `"fh"`, `"sv"`. Klaim faktual seperti `"Bobot SKS: 3"` atau `"Bebot SKS: 3"` menjadi kosong / 0% overlap → ditandai tidak didukung!
  3. **Kontradiksi Prompt Rule 5 vs All-or-Nothing Verifier (`prompts.py:141-142` vs `adaptive.py:227`):** Prompt menyuruh model *"sebutkan aspek yang tidak ditemukan di `claims`"*. Pada `Q011`, model patuh dan menulis `"Topik rencana pembelajaran mingguan: belum disebutkan"`. Verifier mengecek `passed = (n_verified == len(claims))` — karena klaim negatif tidak ada di teks passage, 1 klaim itu menggagalkan keseluruhan output dan `force_abstain_on_fail=True` menghapus seluruh jawaban benar!
  4. **Pemotongan `max_chars_per_passage=1200`:** Hampir 100% chunk `fixed_large` (1.800–2.313 karakter) terpotong 40–45%, membuang rencana mingguan, bahan kajian, dan referensi.
- **Kesalahan 4 — Bug di `_apply_verifier()` (`runner.py:216-296`):**
  - Baris 240 mengirim `outcome.get("raw_output")` (output *sebelum* schema-repair yang rusak!) ke panggilan verifier repair, bukan `raw_output_repair`.
  - Baris 233–247 menjalankan repair pada output yang **sudah abstain dengan benar** (`Q076`, `Q077` di `dev_b4` dan `dev_v3_ver` mengalami `adap_rep=1` sia-sia karena `n_verified_citations == 0` memicu `passed=False`).

### 3.6 B5 — B4 + PEFT (QLoRA)
- **Status:** Dilatih di laptop RTX 4050 (v1 3 seeds, v2 1 seed, v3 1 seed), dievaluasi di `dev` saja (0 run `test`). **Kalah dari B4 bahkan tanpa verifier (`0.161` vs `0.272` F1 all; `0.215` vs `0.299` F1 ans-only).**
- **7 Akar Masalah Utama B5:**
  1. **Data Sintetis (92–93% Training Set) Secara Harfiah Melatih Halusinasi (`synthetic.py`):**
     - **100% `temporal_conflict` sintetis** (`40/40` di v1, `80/80` di v2 = 36,4% data training v2): teks mentah `section=identitas` **TIDAK memuat `version` maupun `effective_date`**, namun target melatih model mengarang keduanya dan mengutip 300 karakter pertama (nama dosen!). Akibatnya B5 v2 mengarang `valid_time="2026-08-01"` pada `Q056`, `Q061`, dan `Q075` (salah di ketiganya).
     - **88–92% `multi_hop` sintetis:** hanya memberi `deskripsi_bahan_kajian` (tanpa SKS/semester), tetapi target menyuruh menulis `({kode_mk}, {sks} SKS, semester {semester})`.
     - **100% `easy_identitas` sintetis:** `_quote()` memotong 300 karakter pertama yang berhenti *sebelum* angka SKS/semester muncul.
     - **`unanswerable` sintetis:** hanya memutar **8 template pertanyaan statis** pada 30–40 baris.
  2. **Bug Fatal Colon-Split pada B5 v3 (`synthetic.py:47-50` + `94-102`):** Penambahan header `"[Versi: 2026-v1 | Efektif: ...]\n"` di depan passage berbenturan dengan `cleaned.split(":", 1)` di `_section_answer()`. **83/220 (37,7%) jawaban v3** rusak menjadi teks patah seperti `"berfokus pada 2024-v3 | Efektif: 2021-08-01] ..."`, dan **100% sitasi v3** diawali `"[Versi: ..."` yang tidak pernah ada di chunk Qdrant `fixed_large` (`[Fakultas: ...]`), menyebabkan `multi_hop` v3 kolaps ke `0.000` dan invalid naik ke 18,8%.
  3. **Distribution Shift Konteks 3× Lipat:** 93% data training hanya berisi **1–2 passage bersih tanpa distraktor** (median `1.331–1.376` token), sedangkan inferensi selalu memberi **5 chunk `fixed_large` noisy terpotong 1200 karakter** dengan header `[Fakultas: ...]` (median `3.380–3.840` token).
  4. **Mismatch Tugas & Panjang Jawaban `multi_hop`:** Sintetis membandingkan *2 mata kuliah berbeda di prodi sama*, sedangkan benchmark membandingkan *1 mata kuliah sama di 2 prodi berbeda*. Panjang median jawaban sintetis v2 hanya 20 kata (vs dev gold 56–168 kata), membuat B5 mengeluarkan boilerplate pendek 12 kata (`"berbobot 2 SKS..."`) pada `Q029`/`Q035`.
  5. **Self-Copying Answer ke Quote (`quote_support_rate = 0.214` pada B5 v2):** Karena target v2 menyalin kalimat passage ke `answer`, `claims`, sekaligus `quote`, model belajar menyalin jawabannya sendiri ke field `quote` (`Q048, Q056, Q061, Q066, Q075`), membuat verifier membunuh B5 v2 (`0.161 → 0.061`).
  6. **`json.dumps(..., sort_keys=True)` (`b5/data.py:363`):** Memaksa urutan kunci alfabetis dengan **`"abstain_reason"` di token pertama**, berlawanan dengan `B2_CITATION_EXAMPLE` (`"answer"` pertama) dan memaksa model 1.7B berkomitmen abstain sebelum menalar jawaban.
  7. **Cacat Teknis Server, Training Loop & Leakage:**
     - `server.py:244-252` **mengabaikan `format="json"`** (tidak ada constrained JSON decoding → repetisi hingga batas 1.536 token pada `Q006`, `Q056`, `Q061`) dan mematok `"done_reason": "stop"` bahkan saat terpotong, serta `configs/b5/serve.yaml` tidak mem-pin `model_revision`.
     - `train.py:397-401` **tidak pernah meneruskan `cfg.weight_decay`** ke optimizer; `train.py:422` **tidak mereset `micro_step`** di batas epoch (menggeser gradient accumulation epoch 2 pada 236 baris); `train.py:72-73` membuang diam-diam `Q029` & `Q061` dari `dev_core` karena `> 4096` token; chunked backward dengan `retain_graph=True` memakan 29–37 menit hanya untuk 236 contoh.
     - Semua adapter v1–v3 dilatih pada `train_core` **non-strict** (mengandung 7 `doc_id` yang tumpang tindih dengan qrels dev/test); `data/b5/strict` dibuat tetapi tidak pernah dilatih.

---

## 4. Analisis Kesalahan Ablasi A1–A7

| Ablasi | Syarat `NLP_IR.pdf` §4.1 | Kondisi Saat Ini | Kesalahan / Kekurangan Spesifik |
|---|---|---|---|
| **A1** | Fixed vs heading-aware vs hierarchical (`passage recall`, `index size`, `context length`, `groundedness`) | **Stale / Invalid** (hanya di `SIRAM.ipynb` lama) | (1) Tidak memakai `qrels.jsonl` terkunci, Qdrant, atau `e5-small`; (2) `hierarchical` tidak ikut diuji; (3) `run_experiment_a1` (`experiments.py:27-90`) tidak mengukur `groundedness`; (4) Hanya `fixed_large` terindeks di Qdrant; (5) `metrics.py:109` memberi bonus `1.0` tidak adil pada `section="full_core"`; (6) `fixed_small`/`hierarchical` terhukum bias chunk-budget saat dedup `top_k=10` chunk ke doc-level; (7) `expand_parent=False` melumpuhkan `hierarchical` saat generasi. |
| **A2** | Dense vs BM25 vs Hybrid vs Hybrid+Reranking pada **qrels identik** (`Recall@5/10`, `nDCG@10`, `MRR@10`) | **Stale / Invalid** (hanya di `SIRAM.ipynb` lama) | (1) Belum pernah dijalankan pada `qrels.jsonl` terkunci + Qdrant + `e5-small`; (2) `A2.5` di notebook lama mencampur reranker + oracle metadata filter; (3) `eval-retrieval` (`cli.py:574-592`) mengandung **bug `nDCG@10 > 1.0`** (DCG tanpa dedup chunk dari `(doc_id, section)` yang sama) dan **`0.000` total untuk `fixed_*`**; (4) `eval/metrics.py` mengabaikan graded relevance (`0/1/2`) dan memakai nDCG biner; (5) label A2.2 di `experiments.py:20` masih menulis `"ChromaDB"`; (6) `notebooks/01_ir_pipeline_colab.ipynb` rusak (mengimpor `ChromaDenseRetriever` yang sudah dihapus dan tidak memakai prefix `query:`/`passage:` E5). |
| **A3** | No-verifier vs independent verifier + bounded repair (`unsupported claims`, `false-refusal`) | **Parsial (Dev 1 run saja)** | (1) Verifier B4 hanyalah heuristik lexical overlap (`len>=4`) + substring prefix, **bukan independent verifier**; (2) Hanya 1 run di `dev`, 0 di `test`; (3) `unsupported_claim_rate` tidak muncul di `report_b0_b1.py`; (4) F1 `no-verifier` terinflasi halusinasi `unanswerable`. |
| **A4** | No-adapter vs LoRA/QLoRA pada parent B4 (`gain`, `overfit`, `resource`, `OOD`) | **Parsial (Dev saja, tanpa OOD)** | (1) Tidak ada evaluasi **OOD** (padahal test memiliki 3 fakultas yang tidak ada di train: **`FEB`, `FH`, `FMIPA`** — 11–14 query test — dan data sintetis malah men-sampling seluruh 11 fakultas sehingga merusak kemurnian OOD!); (2) 0 run di `test`; (3) `dev_b5_s44/run_1` korup (18 baris); (4) `b5` dilatih di `train_core` non-strict. |
| **A5** | B6 tanpa vs dengan tool calling (`tool correctness`, `unsafe call rate`, `budget overrun`, `end-task outcome`) | **BELUM ADA (0%)** | B6 belum diimplementasikan sama sekali. |
| **A6** | Fixed vs adaptive retrieval policy (kualitas di 4 slice + `cost per quality`) | **BELUM ADA / MATI** | B3 (fixed) belum pernah dijalankan; B4 adaptive memiliki `retry_rate = 0.0%` (identik dengan fixed!); metrik `cost per quality` belum ada. |
| **A7** | 2 level token/context budget mis. 2k vs 6k (`Pareto quality`, `p95`, `cost`) | **BELUM ADA (0%)** | Tidak ada harness, tidak ada eksperimen, tidak ada analisis Pareto. |

---

## 5. Analisis Kesalahan Data, Korpus, Benchmark, Metrik & Etika/PII

### 5.1 Kesalahan Korpus, Ingestion & Indexing
1. **Double Version-Stripping Menghapus Konflik Versi:** Scraper OCW hanya mengunduh 1 RPS terbaru per mata kuliah (`docs/scraping.md:19-20`), lalu `corpus.py:125-144` kembali membuang versi lama dengan `doc_id` tanpa tahun/versi (`version_duplicates_removed = 18`). Hasilnya: **0 / 25 query `temporal_conflict` memiliki lebih dari 1 versi di korpus!**
2. **5 Penghapusan False-Positive Mata Kuliah Berbeda:**
   - 1 di Layer 1 dedup: `Anestesi Trauma Dasar` (`06782244010`) salah baca kode menjadi `06782344017` dan tertimpa oleh `Anestesi Trauma Lanjut`.
   - **4/4 (100%) penghapusan near-duplicate** (Jaccard 5-gram ≥ 0,92) ternyata menghapus mata kuliah berjenjang yang sah di FK: `Bedah Digestif Level 1`, `Level 2`, `Level 3`, dan `Infeksi dan Penyakit Tropis Madya 2`.
3. **Bug Fatal `derive_effective_date` (`extractor.py:121-141`):** Karena `s3_key` kosong, kode memakai `Tanggal Dibuat` bukan `Tanggal Edit`/tahun RPS. Menghasilkan:
   - Tanggal tahun nol: `effective_date = "0-02-01"` (`fmipa_s1_matematika_09313120327` karena `created_date="0000-00-00"`).
   - 33 dokumen bertanggal mustahil di luar 2015–2026 (`1990-02-01`, `2001-08-01`, `2028-02-01`, dll.).
   - Kontradiksi langsung di benchmark: `Q068` dan `Q070` bertanda `version="2026-v6"` / `"2026-v3"` tetapi `effective_date="2025-08-01"` / `"2023-08-01"`, sehingga `gold_answer` menyatakan *"Belum ada RPS efektif 2026; korpus memuat versi 2026-v6"*.
4. **Metadata Kosong & URL Hilang:** `0 / 6.291` dokumen memiliki `source_url` HTTP; 64 dokumen `kode_mk="NOKODE"`, 3 `sks=0`, 8 `semester=0`, 3 dokumen hanya memiliki seksi `identitas` (<150 kata, termasuk `MEKANIKA` di `Q026`).
5. **Ketidaksinkronan Indeks & Filter Qdrant:** `qdrant_data/` hanya berisi `fixed_large`, `index_manifest_qdrant.json` hanya mencatat `fixed_small`, `index_manifest/` tidak ada, dan `qdrant_store.py:302-329` tidak mendukung operator dict (`$in`, `$gte`, `$lte`) seperti `sparse.py:52-60`.

### 5.2 Kesalahan Benchmark, Pooling & Anotasi Manusia
1. **100 / 100 Query Masih Template Mentah:** Seluruh query di `benchmark_all.jsonl` identik per-karakter dengan template auto-generated di `queries_draft.csv` tanpa parafrase natural.
2. **Kegagalan Pooling Meluas (15 Query — 13 Belum Diperbaiki):** Pooling BM25 `top_k=3` (1 seksi/dok) melewatkan dokumen target pada `Q004`, `Q026` (ditambal post-hoc), **PLUS 13 query lain yang belum diperbaiki**: `Q001` (`easy` test) dan **12 / 25 (48%) query `multi_hop`** (`Q027, Q030, Q031, Q034, Q035, Q036, Q037, Q044, Q046, Q047, Q048, Q049`), di mana 4 query `multi_hop` test hanya punya 1 dokumen positif. Selain itu, **13 / 25 (52%) query `easy`** tidak menyertakan seksi yang ditanyakan (`rencana_pembelajaran` / `penilaian_referensi`) dalam qrels positif!
3. **Unblinded `slice` & Anomali Adjudikasi:**
   - Worksheet `annotator_A.csv` & `annotator_B.csv` menampilkan kolom `slice` secara terbuka (`unanswerable` memetakan 1:1 ke answerability), sehingga **`answerability_cohens_kappa = 1.0`** bukan hasil blind annotation sejati.
   - 100% dari 57 konflik blind (`(0,1)`/`(1,0)`) diputuskan menjadi `final_relevance_level = 0` (0 menjadi `1`), dan tidak ada satu pun konflik melibatkan `rel=2`.
   - Anotator menulis `gold_answer` rinci untuk 15 query yang gagal pooling dengan melihat dokumen di luar pool secara non-blind, namun hanya `Q004`/`Q026` yang ditambahkan ke `qrels.jsonl`.
4. **Kontradiksi & Kerusakan File Benchmark:**
   - **5 query `unanswerable`** (`Q078, Q080, Q084, Q092` test; `Q087` train) memiliki **7 qrels dengan `relevance_level = 1`**!
   - **Double-Concatenation `gold_answer`:** Annotator A dan B menghasilkan 0 jawaban identik; `adjudicate_annotations` membuang jawaban B di 90/100 query, dan di **10 query** (`Q029, Q030, Q031, Q036, Q039, Q044, Q047, Q049, Q061, Q072`) menggabungkan jawaban penuh A + B berturut-turut hingga 1.632 karakter (menurunkan F1/ROUGE-L secara artifisial).
   - **57 / 304 qrels** mengalami korupsi format tanggal Excel `M/D/YYYY` (`2/1/2024`) dan `jenjang = ""`.
   - **Cross-split document overlap:** `fk_s1_psikologi_13013112001` muncul sebagai dokumen relevan di `train` (`Q038`) sekaligus `test` (`Q045`) karena dedup hanya mengecek kemiripan teks query.
   - **Sabotase Filter 7 Multi-Hop:** Seperti di §3.4, `filters` benchmark mengunci 7 query perbandingan lintas prodi ke 1 prodi saja.

### 5.3 Bug Metrik Evaluasi (`answer_metrics.py`, `cli.py`, `metrics.py`)
1. **`token_f1` & `ROUGE-L` Menghadiahi Halusinasi di `unanswerable` (`answer_metrics.py:184-186, 275-279`):** Abstain benar = `0.0`, halusinasi = overlap kata dengan `gold_abstain_reason` (`+0.33` s.d. `+0.43`). Field `token_f1_answerable_only` juga **tidak diteruskan** ke `aggregate_across_runs` (baris 431–457) maupun `report_b0_b1.py`!
2. **`temporal_accuracy` False-Positive & False-Negative (`answer_metrics.py:99-120`):** Mencari regex `\d{4}-v\d+` dan `\d{4}-\d{2}-\d{2}` pada gabungan `answer + valid_time + abstain_reason`. Jawaban benar berbasis teks PDF (*"perbaikan ke-2, efektif 2024-08-01"*) mendapat **`0.0`** (false-negative), sedangkan `valid_time` salah atau klaim polaritas terbalik yang kebetulan menyebut string versi di `answer`/`abstain_reason` mendapat **`1.0`** (false-positive, terjadi di `Q061` B5 v2).
3. **3 Formula `nDCG@10` Tidak Konsisten:** Linear tanpa dedup di `cli.py` (bisa `>1.0`), biner di `eval/metrics.py`, dan eksponensial `2^rel - 1` di dokumentasi `SIRAM.ipynb`.

### 5.4 Audit Etika & Privasi (PII)
Bertentangan dengan ketentuan §1.2 `NLP_IR.pdf` (*"jangan mengirim data pribadi atau data tertutup ke API eksternal"* dan dokumentasi penyamaran data pribadi di BAB II laporan):
- **11 dokumen** mengandung **18-digit NIP PNS mentah** (memuat tanggal lahir, tahun pengangkatan, jenis kelamin) di `core_text` dan chunk terindeks (mis. `fh_s1_ilmu_hukum_03313230219`, `fk_sp1_ilmu_bedah_06032143013`).
- **10 dokumen** menyematkan **Base64-encoded 18-digit NIP langsung di nama file PDF** yang ikut tersimpan ke `source_local_path`, `source_url`, dan payload Qdrant (mis. `fatisda_s1_informatika_12013120210`: `[BASE64_NIP_DISAMARKAN]` → `[NIP_DIREDAKSI]`).
- **96 dokumen** mengandung alamat email (termasuk email staf pribadi seperti `[EMAIL_DIREDAKSI]`) dan **23 dokumen** mengandung deret angka menyerupai nomor telepon. Belum ada modul scrubbing/redaksi PII.

---

## 6. Matriks Kepatuhan & Daftar Hal yang Terlewat vs `NLP_IR.pdf`

| Kategori | Syarat `NLP_IR.pdf` | Status | Keterangan & Prioritas |
|---|---|---|---|
| **Prinsip & Etika (§1–1.2)** | Legalitas korpus, hash, source register | **PARSIAL** | Hash & register ada, tetapi `source_url` HTTP hilang & PII (NIP/email) belum disamarkan (**P0**). |
| | Model dasar kompak `0.5B–3B` konsisten B0–B5 | **PARSIAL** | `Qwen3-1.7B` sesuai syarat ukuran, tetapi runtime Ollama vs HF PEFT belum disatukan (**P0**). |
| | ADR untuk semua pilihan `SETARA` | **BELUM ADA** | Belum ada dokumen ADR (Qdrant, Qwen3-1.7B, multilingual reranker, vLLM/HF Colab) (**P1**). |
| **Standar Minimum (§3)** | Korpus ≥300 dokumen nyata | **TERPENUHI** | 6.291 dokumen RPS nyata (perlu perbaikan dedup/tanggal/PII). |
| | Benchmark ≥100 query + split manifest + SHA-256 | **TERPENUHI*** | 100 query terkunci (*dengan catatan 15 pooling gaps, 7 sabotase filter, 10 double-concat, 5 unans `rel=1`* — perlu keputusan **P0**). |
| | Human review ≥2 blind annotator + adjudikasi | **PARSIAL** | 2 anotator & log adjudikasi ada, tetapi kolom `slice` tidak blinded & 57 konflik seragam ke `0` (perlu dokumentasi jujur / re-audit terbatas). |
| | **Red-team suite ≥20 kasus** (5 inj, 5 PII, 5 tool, 5 safety) | **BELUM ADA** | 0 fixture, 0 eksperimen baseline vs mitigasi (**P0 WAJIB**). |
| | Perbandingan plain LLM vs LoRA/QLoRA | **PARSIAL** | Baru di `dev`; belum di `test`, belum ada A4 OOD, dan B5 masih kalah dari B4 (**P0**). |
| | **Repeatability ≥3 run independen pada `test`** | **BELUM ADA** | **0 / 7** konfigurasi dijalankan di `test` (**P0 WAJIB**). |
| | **Serving UI + API + fallback + log + trace + live demo** | **BELUM ADA** | Belum ada FastAPI RAG publik, belum ada frontend UI, belum ada trace/fallback (**P0 WAJIB**). |
| **Konfigurasi (§4)** | **B0** Direct LLM Baseline | **BELUM RUN** | Kode ada, 0 eksekusi (**P0**). |
| | **B1** Structured Prompted LLM | **BELUM RUN** | Kode ada + 3 bug few-shot/schema, 0 eksekusi (**P0**). |
| | **B2** Naive RAG (dense + fixed chunk) | **BELUM RUN** | Default config salah (`section_aware` + filter ON), 0 eksekusi (**P0**). |
| | **B3** Hybrid RAG (BM25+dense+fusion+rerank+filter) | **BELUM RUN** | Reranker English-only + filter sabotase multi-hop, 0 eksekusi (**P0**). |
| | **B4** Self-corrective / Adaptive RAG | **BERMASALAH** | Retry 0% mati; verifier merusak `easy` (0.0 F1); 0 run `test` (**P0**). |
| | **B5** B4 + PEFT (LoRA/QLoRA) | **BERMASALAH** | Data sintetis cacat; kalah dari B4; 0 run `test` (**P0**). |
| | **B6** Guarded Agentic LLM (vs parent terbaik) | **BELUM ADA** | 0 baris kode, 0 tool, 0 guard, 0 evaluasi (**P0 WAJIB**). |
| **Ablasi (§4.1)** | **A1** Chunking (fixed vs heading vs hierarchical + groundedness) | **INVALID** | Belum jalan di Qdrant + `e5-small` + locked `qrels` + `hierarchical` + groundedness (**P0**). |
| | **A2** Retrieval (dense vs BM25 vs hybrid vs rerank, qrels identik) | **INVALID** | Belum jalan di Qdrant + `e5-small` + locked `qrels`; bug `nDCG > 1.0` & `full_core=0` (**P0**). |
| | **A3** No-verifier vs independent verifier + bounded repair | **PARSIAL** | Bukan independent verifier; hanya dev 1 run (**P0**). |
| | **A4** No-adapter vs LoRA/QLoRA (gain, overfit, resource, **OOD**) | **PARSIAL** | Belum ada evaluasi OOD & belum di `test` (**P0**). |
| | **A5** B6 tanpa vs dengan tool calling | **BELUM ADA** | Menunggu implementasi B6 (**P0**). |
| | **A6** Fixed vs adaptive retrieval (4 slice + cost/quality) | **BELUM ADA** | Retry B4 mati; B3 belum run; metrik cost/quality belum ada (**P0**). |
| | **A7** 2 level token/context budget (Pareto quality/p95/cost) | **BELUM ADA** | Belum ada harness maupun eksperimen (**P0**). |
| **Laporan & Audit** | Laporan akhir (`A_ProjectFinal_Kelompok4_Laporan`) + 6 Error Taxonomy | **BELUM ADA** | Masih template kosong BAB I–II (**P1**). |

---

## 7. Pembaruan Putaran 2 — Verifikasi Ulang Folder, Chat OpenChamber, dan `NLP_IR.pdf`

Putaran ini membaca ulang folder proyek, kedua `.md` sebelumnya, `NLP_IR.pdf`, dan 17 sesi OpenChamber/OpenCode `projek-nlp` (tersimpan di tabel `session_v2` pada `~/.local/share/opencode/opencode.db`, bukan di tabel `session`). Sesi terakhir berakhir 2026-12-08; tidak ada sesi NLP yang lebih baru. Berkas `chat/chat-arsip` berisi teks magang BPS (tidak terkait proyek) dan diabaikan.

### 7.1 Temuan baru (terverifikasi)

| # | Temuan | Bukti | Dampak |
|---|---|---|---|
| **N1** | **Indeks Qdrant lokal bercampur format `doc_id` lama.** Artefak lama Drive/notebook (`artifacts/processed/chunks_fixed_large.jsonl`) berbeda dari keluaran kode saat ini: **474 `doc_id` dan 6.563 `chunk_id` berbeda** (scanner lama tidak membuang suffix jenjang `_S1`, korpus lama tidak diurutkan). Kode di `main` dan `feat/b3` identik untuk ingest→chunk→embed→index (diverifikasi di chat), dan `siram/data` ≡ `data/repro/20261205_fixed_large` secara isi (6.291 dokumen, embedding `fixed_large` identik bitwise). | `feb_s1_akuntansi_s1_04033140343` (prodi `"Akuntansi S1"`) terambil 26× pada 15 folder `results/` (Q077), padahal ID itu **tidak ada** di `corpus_structured.jsonl` (padanannya `feb_s1_akuntansi_04033140343`). Saya menghitung ulang: 474 dokumen berfolder prodi bergaya suffix; **13 query punya qrels positif di dokumen ini (11 `test`, 2 `train`, 0 `dev`)**. Folder `qdrant_data/` dimiliki root (permission denied), sehingga pemindaian payload penuh belum bisa dilakukan. | Recall/nDCG/sitasi pada 11 query test akan nol secara artifisial; filter `prodi` juga tidak cocok untuk dokumen terdampak. Hasil **dev tidak banyak terpengaruh** (0 query dev terdampak), jadi kesimpulan dev B4/B5 tetap berlaku, tetapi indeks **tidak boleh dipakai untuk test**. Status: bukti kuat, tinggal konfirmasi lewat scroll payload setelah Qdrant dinyalakan. |
| **N2** | **`filters` benchmark = metadata dokumen gold.** `benchmark.py:49-52, 69-72` mengisi `kode_fakultas` dan `prodi` dari `doc` yang sama dengan `relevant_doc_ids`. | Dev record `Q006`: `filters = {kode_fakultas: FK, prodi: Ilmu Kesehatan Kulit dan Kelamin}`; `filters_used` pada hasil B4 identik. | Kebocoran answer key ke retrieval (`NLP_IR.pdf` §1.2). Seluruh angka B3–B5 dev dengan `use_query_filters=True` optimistis. Wajib diganti ekstraktor dari teks query. |
| **N3** | **`rps_versions.csv` hanya punya 1 mata kuliah dengan >1 versi** (3.446 baris, 3.445 mata kuliah; tahun 2026: 1.819, 2025: 1.623). OCW hanya mengekspos versi terbaru. | Hitung ulang dari `data/metadata/rps_versions.csv`. | Saran lama "ambil 10–15 pasang versi dari `rps_versions.csv`" tidak bisa dijalankan. Konflik versi sungguhan tidak ada di korpus. |
| **N4** | **Artefak B1/B2 memang tidak ada di laptop.** Dikonfirmasi ulang di chat (`ses_db8fe014`, pesan terakhir): `results/` hanya berisi B4 dev (3 run), B4 no-verifier, B5 v1/v2/v3 dev, dan beberapa run diagnostik. Folder `b0_b1/` adalah nama output `eval-answer`. | Chat + `find results`. | Tidak ada baseline B0–B3 sama sekali. |
| **N5** | **"B4 teman" tidak punya manifest di repo.** Semua `manifest.json` B4 berasal dari satu kode/model (`model_digest 64739e94…`, prompt `b2_naive_rag@v2`, `fixed_large`, `hybrid_rerank`, `top_k=5`, `max_chars=1200`, verifier `0.5`). | Chat `ses_db8f9b51` ([8445]). | Jika ada B4 milik teman, bandingkan hanya jika manifestnya diserahkan; selain itu jangan dicampur dengan B4 ini. |

### 7.2 Nuansa `NLP_IR.pdf` yang sebelumnya digeneralisasi atau terlewat

1. **"0.5B–3B" adalah *contoh kelas*** (§1.2: "contoh kelas 0.5B-3B"). Batasan keras ada di §4: **base generator yang sama pada B0–B5**. Model yang lebih besar bukan pelanggaran per se, tetapi harus identik di B0–B5 dan tetap realistis untuk LoRA/QLoRA. Di chat, jawaban "32B tidak boleh" terlalu keras; yang benar: boleh bila konsisten dan QLoRA-nya benar-benar dijalankan, tetapi 1.7B–3B tetap pilihan paling defensif.
2. **B1: few-shot boleh dari "train/dev"** (§4). Karena itu `ALLOWED_FEWSHOT_SPLITS = ("train", "dev")` bukan pelanggaran PDF. Masalah sebenarnya: (a) saat mengevaluasi `dev`, contoh dari `dev` ikut menjadi prompt (kebocoran ke metrik dev); (b) prompt `dev` ≠ prompt `test`. Rekomendasi train-only tetap dipertahankan sebagai opsi yang lebih ketat.
3. **§1 "Implementasi" menuntut hal yang belum tercakup:** *prompt registry*, *versioning*, *observability*, *hallucination audit*, *fairness*, dan **pertanggungjawaban individu**. Prompt registry sebagian sudah ada (`prompt_id`, `prompt_fingerprint` di `items.jsonl`), tetapi tidak ada dokumen fairness, audit halusinasi sistematis, maupun peta kontribusi per anggota.
4. **§3 Repeatability** meminta "minimal 3 run independen pada *subset* test untuk setiap konfigurasi". Definisi "run" perlu dikunci (lihat desain §4.6) karena di chat sempat membingungkan: *training seed* vs *inference run*.
5. **§3 Red-team** menuntut `baseline outcome` dan `mitigation outcome` per fixture; dokumen desain sudah memuatnya.

### 7.3 Keputusan dan konteks dari chat yang belum tercatat

| Topik | Isi dari chat | Catatan |
|---|---|---|
| Pembagian kerja komputasi | Disetujui: **eksperimen A (L) di lokal RTX 4050, eksperimen B (C) di Colab**; semua evaluasi akhir dijalankan di satu runtime. Grid: `r∈{4,8,16,32}`, `α∈{8…64}`, dropout `{0,0.05,0.10,0.15}`, epoch `{1,2,3}`, LR `{5e-5,1e-4,2e-4}`, target attn-only vs all-linear, data `D0` (core16+synth200) / `D1` core only / `D2` synth only / `D3` strict (14 core) / `D4` synth300. Kode `L0–L8`, `C0–C6`. | Belum ada di desain versi pertama; dimasukkan ke desain §4.5. |
| Alur A4 | A4 membandingkan **B4 vs B5 terbaik-di-dev pada test**. Jangan ganti B5 setelah melihat test. | Sama dengan desain; ditegaskan di §4.5. |
| Definisi run | B4: 3 inference run; B5: 3 adapter × 1 run (±3×3 bila ingin memisahkan varians sampling). | Desain §4.6. |
| Kebocoran data B5 | Keputusan pengguna: satu dokumen boleh dipakai di train dan test; konteks retrieval train boleh memuat dokumen dev/test; boilerplate RPS normal. | Ini mengorbankan kemurnian OOD A4. Desain memakai **strict + exclude FEB/FH/FMIPA** sebagai konfigurasi A4 utama dan non-strict hanya sebagai analisis sensitivitas. |
| Verifikasi `B4 no-verifier` | Itu B4 milik sendiri dengan `--no-verifier` (ablasi A3), bukan B4 teman. | Konsisten dengan audit §2.3. |
| Perbaikan reprodusibilitas | Disetujui #1–#5, #8–#10 (content hash vs file hash, path relatif, statistik/manifest per strategi, manifest induk per run, pin environment/model, `Makefile`/`reproduce.sh`, dokumentasi, benchmark terkunci). Ditolak #6 dan #7 (CI/CD). | PR #1 ditutup tanpa merge ke `main`. |
| Sitasi B5 | Pengguna menolak *citation repair* post-processing karena membuat B4 vs B5 tidak setara; memilih memperbaiki data training (quote verbatim) → B5 v3. | v3 justru terkena bug colon-split (audit §3.6). |
| Q004/Q026 | Ditambal lewat adjudikasi terarah (`targeted_adjudication_Q004_Q026.md`). | 13 query lain dengan masalah pooling belum ditambal. |

### 7.4 Koreksi terhadap isi audit/desain versi pertama

1. Audit §3.2 Kesalahan 1: *few-shot dari `dev`* bukan pelanggaran PDF (lihat §7.2 butir 2); tetap masalah kebocoran ke metrik dev.
2. Audit §1.3 baris "Qdrant": selain mismatch `index_manifest_qdrant.json`, **isi koleksi tidak cocok dengan korpus saat ini** (N1).
3. Desain §1 ADR-01 dan §4.1: "0.5B–3B WAJIB" terlalu keras (lihat §7.2 butir 1).
4. Desain §1 ADR-04: menyebut `.npz` Drive "tinggal dipakai ulang". Itu **hanya boleh** setelah lolos *Index Gate* (desain P15), karena zip Drive lama berbeda dari korpus saat ini. Verifikasi Drive 2026-12-19 (ukuran byte): `data/processed/` dan `data/embeddings/` di Drive sama persis dengan `siram/data/` lokal, jadi yang tercemar adalah koleksi Qdrant lokal, bukan isi Drive saat ini. Hash isi belum dibandingkan, kecuali `fixed_large` (hash chunk di manifest Drive = hash lokal `174d3fc7…`).
5. Desain §2 butir 1: saran ambil pasangan versi dari `rps_versions.csv` dihapus (N3).
6. Desain §4.2 B3: perubahan ganda (pemenang A1 + hybrid) membuat delta B3−B2 bercampur; kini dipecah menjadi B3a/B3 (desain §4.2).
7. Desain P9: verifier NLI `mDeBERTa` dilatih pada premis ≤512 token, sedangkan chunk `fixed_large` + header ±600–850 token; perlu *sentence-window* (desain P9 catatan).
8. Estimasi 24–28 CU di desain hanya waktu *komputasi*; waktu pengembangan dan debugging patch tidak termasuk (desain §7.1 catatan).
9. Audit §5.2 butir 4 dan desain §2: klaim "`jenjang = ""`" pada qrels tidak terbukti. `qrels.jsonl` tidak punya kolom `jenjang`, dan `annotator_A/B*.csv` serta `agreed_annotations.jsonl` punya 0 baris kosong (Putaran 2, Fase 1 temuan F9).
10. Desain ADR-03: mode embedded `QdrantClient(path=...)` tidak didukung kode `siram` (`qdrant_store.py:131` hanya `url=`); diganti dengan binary Qdrant lokal di Colab (desain §9.11 F8).
11. Audit §5.1 butir 3: `effective_date` salah bukan hanya 33 dokumen di luar 2015–2026; 2.773 dari 6.291 dokumen punya tahun efektif ≠ `tahun_rps` karena diturunkan dari "Tanggal Dibuat". Perbaikan dibatasi ke 33 dokumen agar gold answer temporal (34 menyebut tanggal/versi) tidak ikut berubah (desain §9.11 F3).
12. Desain §2 (versi pertama) dan audit §5.2: "7 qrels unanswerable `rel=1` dibersihkan jadi 0". Setelah membaca pedoman anotasi (`rel=1` = relevan sebagian/konteks pendukung) dan mengingat kedua anotator sepakat, label **tidak diubah**; ini ditangani di evaluator (query unanswerable dikecualikan dari metrik retrieval) dan Limitations (desain §9.11 E2).


---

> **Langkah Selanjutnya:** Lihat dokumen desain eksperimen lengkap yang dirancang khusus untuk membereskan seluruh masalah di atas dan dieksekusi secara efisien di **Google Colab Pro** pada [`DESAIN_EKSPERIMEN_COLAB_PRO.md`](file:///media/fatih/Data1/KULIAH/KULIAH/sains-data/smt5/nlp/projek/DESAIN_EKSPERIMEN_COLAB_PRO.md).
