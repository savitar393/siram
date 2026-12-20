# Masalah yang ditemukan dan solusinya (Fase 1 sampai 5.1)

Dokumen ini mencatat **masalah nyata** yang ditemukan sejak audit v1 sampai akhir Fase 3, **bukti terukurnya**, **solusi yang diterapkan**, dan **status** tiap item. Tujuannya agar orang yang melanjutkan tahu *mengapa* kode dan keputusan sekarang berbentuk seperti itu, dan tidak mengulang kesalahan yang sama.

- Rencana induk dan catatan status per langkah: `../../DESAIN_EKSPERIMEN_COLAB_PRO.md` (§9.11 A sampai P). Konteks kerja dan aturan: `../../HANDOFF_KONTEKS_UNTUK_AGEN.md` (di luar repo; minta dari pemilik proyek) dan `../AGENTS.md`.
- Audit lengkap cacat v1: `../../AUDIT_LENGKAP_PROJEK_SIRAM.md`.
- Legenda **Status**: **Selesai** (diperbaiki dan diuji), **Sebagian** (ada perbaikan, ada sisa), **Terbuka** (belum dikerjakan), **Keputusan** (sengaja tidak diubah).
- Semua angka di bawah diukur pada data v1.1 atau hasil Colab/lokal yang dicatat di desain; yang berupa estimasi ditandai.

## Ringkasan

| Area | Selesai | Sebagian / Keputusan | Terbuka |
|---|---:|---:|---:|
| A. Data dan benchmark | 4 | 2 | 2 |
| B. Retrieval | 7 | 0 | 0 |
| C. Metrik evaluasi | 5 | 0 | 1 |
| D. Prompt dan few-shot | 6 | 0 | 1 |
| E. Runtime dan infrastruktur | 8 | 1 | 1 |
| F. Komponen yang dijadwalkan Fase 5 sampai 8 | 0 | 0 | 5 |
| G. Temuan Fase 4 (Colab dev) | 5 | 3 | 2 |
| H. Temuan Fase 5.1 (verifier NLI) | 8 | 3 | 1 |
| I. Temuan Fase 5.2 (planner/retry/atribusi) | 2 | 4 | 0 |

---

## A. Data dan benchmark

| # | Masalah dan bukti | Solusi | Status |
|---|---|---|---|
| A1 | **PII di korpus.** NIP 18 digit di 12 dokumen, email di 96 dokumen, telepon berkata kunci di 4 dokumen, dan NIP dalam Base64 pada 10 nama berkas. Pada chunk `fixed_large`: NIP 36, email 484, telepon 16, path Base64 61. Berisiko bocor ke indeks, prompt, dan repo. | Scrubber `ingestion/pii.py` (NIP ketat dengan pemisah opsional, email, telepon berkata kunci, dekode Base64-NIP, `redact_path`); diterapkan pada teks sebelum ekstraksi dan hash, serta pada path. Pemindai `scripts/pii_report.py` (hanya jumlah, nilai tidak dicetak) dan `tests/test_repo_hygiene.py` memindai berkas yang dilacak. Hasil: korpus, 4 set chunk (508.996 chunk), dan benchmark = 0 pada laptop **dan** Colab (G4 hijau). | Selesai |
| A2 | **`effective_date` salah.** Diturunkan dari `created_date` tanpa pemeriksaan wajar, sehingga ada tanggal mustahil. Header setiap chunk memuat `Versi:`/`Efektif:`, jadi tanggal salah ikut meracuni teks chunk dan embedding. | `derive_effective_date_with_source` dengan batas tahun 2015 sampai 2026, urutan sumber (`s3_key`, `created`, `published`, `tahun`) dan penanda `effective_date_source` di metadata/payload. Efek: 33 dokumen berubah tanggal; 2 dokumen berubah versi/tahun. Distribusi sumber: created 5.500, published 789, tahun 2. | Selesai |
| A3 | **Format tanggal qrels campur** (`M/D/YYYY` pada 57 baris) dan 1 baris tidak sinkron dengan korpus bersih. | Benchmark v1.1: hanya `qrels.jsonl` yang berubah (58 baris) dan dinormalisasi ke ISO. Query, label anotator, gold, dan split 16/16/68 **tidak diubah**; hash tercatat (`split_manifest.json`, `CHANGELOG_v1.1.md`). 197 dari 197 `evidence_span` masih ditemukan di korpus v1.1. | Selesai |
| A4 | **Indeks Qdrant lokal memuat `doc_id` gaya lama** (mis. `feb_s1_akuntansi_s1_...`): 474 dokumen dan 6.563 chunk_id berbeda dari artefak benchmark; 13 query ber-qrels positif terdampak (11 test, 2 train, 0 dev). Hasil lama tidak bisa dipercaya. | Indeks dibangun ulang dari artefak yang cocok dengan hash korpus, lalu **Index Gate** (`scripts/index_gate.py`, 7 pemeriksaan per koleksi): jumlah titik = jumlah chunk, `chunk_id` payload = berkas, `doc_id` ada di korpus, **0 `doc_id` gaya lama**, semua `doc_id` qrels ada di payload, 0 PII di payload, filter prodi bekerja. Hasil Colab L4: hijau untuk keempat koleksi (G1). | Selesai |
| A5 | **Benchmark `filters` = kunci jawaban.** Field itu diturunkan dari metadata dokumen gold; memakainya di retrieval membocorkan jawaban (mis. Q012 dikunci ke prodi yang tidak pernah ditulis user). Lima dari enam query "easy" yang hanya menyebut fakultas diberi filter prodi oleh gold. | Dipecahkan di retrieval (B1). Di data, field **tidak diubah namanya** (mengganti nama merusak kode lama); statusnya `gold_scope` dan dilarang untuk retrieval; tes memindai kode agar tidak kembali. | Selesai |
| A6 | **Tujuh baris qrels `rel=1` pada lima query unanswerable** (Q078, Q080, Q084, Q092, Q087). Terlihat seperti kesalahan label. Pedoman anotasi mendefinisikan `rel=1` sebagai "relevan sebagian (konteks pendukung)" dan kedua anotator sepakat. | **Tidak diubah** (mengubah sepihak tanpa anotator melemahkan klaim human review). Dampaknya ditangani di evaluator: query unanswerable tidak dinilai metrik retrieval. Wajib ditulis di Limitations laporan. | Keputusan |
| A7 | **13 celah pooling** (Q001 + 12 multi-hop) dan **10 gold answer yang tersambung (concatenated)**. | Belum diperbaiki (butuh waktu anotator 1 sampai 2 jam). Alternatif yang disepakati: tulis sebagai keterbatasan. | Terbuka (G9 sebagian) |
| A8 | `scripts/verify_artifacts.py` tidak membandingkan hash korpus dengan manifes benchmark. | Sebagian ditutup lewat `phase1_freeze.json` (hash berkas dan isi korpus, hash `split_manifest`) yang cocok dengan laptop dan dengan manifes benchmark. Skrip itu sendiri belum diubah. | Sebagian |
| A9 | `rps_versions.csv` hanya memuat satu mata kuliah multi-versi, sehingga "konflik versi nyata" hampir tidak ada di korpus. | Slice `temporal_conflict` memakai pertanyaan versi/tanggal efektif yang terjawab dari metadata; **Temporal Stress Set** (≥20) dijadwalkan di Fase 8 (desain §10.1). | Terbuka |

## B. Retrieval

| # | Masalah dan bukti | Solusi | Status |
|---|---|---|---|
| B1 | **Filter bocor** (A5) dan 7 query multi-hop terkunci ke satu prodi. | `retrieval/query_filters.py`: `extract_query_filters(query, taksonomi)` hanya dari teks query. Prodi dikenali bila ada isyarat (`prodi`, token jenjang, kode fakultas dalam kurung, atau `di <prodi>` penutup klausa); >1 prodi/fakultas atau kata pembanding → `{}`. Pada benchmark: 25 dari 25 multi-hop → `{}`; 72 dari 72 dokumen relevan penuh (level 2) lolos filter; 50 dari 50 query easy+temporal mendapat filter. Taksonomi: 11 fakultas, 122 pasangan fakultas-prodi (`taxonomy_v1_1.json`). | Selesai |
| B2 | **Dua implementasi nDCG** dengan aturan berbeda: nDCG@10 bisa >1 (dokumen sama dihitung berulang) dan semua chunk `fixed_*` bernilai 0,000 (section `full_core` tak pernah cocok qrels). | `eval/ir_metrics.py` sebagai satu sumber kebenaran: peringkat per dokumen unik, gain bergradasi `2^rel−1`, `Passage_Recall` berbasis tumpang tindih `evidence_span` (adil untuk semua chunking). Tes: oracle = 1,0; nDCG ≤ 1 pada 304 qrels dengan 1.500 peringkat acak penuh duplikat. | Selesai |
| B3 | **Skor RRF tidak ternormalisasi:** `rrf_prior*60` mencapai 1,967, sehingga prior RRF (bobot 0,30) bisa mengalahkan cross-encoder (0,70). | `reciprocal_rank_fusion` menambah `rrf_norm = rrf_score / ((w_dense+w_bm25)/(rrf_k+1))` di (0, 1]; `final_score` selalu di [0, 1]. | Selesai |
| B4 | **Reranker hanya bahasa Inggris** (`ms-marco-MiniLM-L-6-v2`). | `BAAI/bge-reranker-v2-m3`, revisi dipin, `max_length=1024`. Model lama tetap terdaftar sebagai `legacy` untuk reproduksi v1. | Selesai (kode); **belum diuji dengan model sungguhan** |
| B5 | **Sigmoid ganda (ditemukan di Fase 2.5).** `CrossEncoder.predict` pada model satu-label sudah menyigmoid; kode lama menyigmoid lagi sehingga probabilitas terpampat ke (0,5; 0,73). Dibuktikan pada pustaka asli dengan model BERT mini lokal. | Reranker meminta logit mentah (`Identity`) lalu menyigmoid sekali. Nama argumen berbeda antar versi (`activation_fct` v3 sampai v5, `activation_fn` v6): keduanya ditangani, dan gagal keras bila tidak ada. | Selesai (verifikasi BGE nyata di Fase 4) |
| B6 | **Teks passage dipotong 1.200 karakter:** 96% chunk `fixed_large` dan 73% `section_aware` terpotong (di 2.000 karakter, usulan awal, `fixed_large` masih 59%). Bukti di ekor chunk tidak pernah dilihat model. Pada proksi BM25 (train+dev): bukti tampak 73% pada 2.600 karakter vs 53% pada 1.200 vs 35% pada 900. | Batas **2.600** karakter per passage dan **4.000** untuk teks parent, dipilih dari persentil nyata (median `fixed_large` 2.049, p99 2.603; parent median 2.462, p99 3.826). Pemotongan dilakukan sekali di `retrieve`, sehingga verifikasi kutipan melihat persis teks yang dibaca model. Prinsip: kurangi **jumlah** passage, jangan potong **isi**. | Selesai |
| B7 | **`expand_parent=False` hardcoded**; hierarchical tidak pernah memakai parent. Bila diaktifkan, beberapa anak berbagi satu parent (konteks duplikat). | Ekspansi hanya untuk strategi hierarchical; kandidat diambil `k×4` (maks 40) lalu **didedup per parent**; `chunk_id` tetap anak yang cocok; teks parent dimuat dari berkas chunk (tidak ada di payload Qdrant). Penggabungan lintas-subquery B4 memakai `merge_key`. | Selesai |

## C. Metrik evaluasi

| # | Masalah dan bukti | Solusi | Status |
|---|---|---|---|
| C1 | **`token_f1` menghadiahi halusinasi** pada unanswerable (gold "Tidak terjawab..." berbagi kata dengan jawaban karangan) dan membuat sistem sempurna tertahan di 0,75. | Blok `headline` (`eval/answer_metrics.py`): `Answerable_*` hanya pada answerable; `Abstain_Recall`, `False_Confident_Rate`, `Over_Abstain_Rate`, `Unanswerable_Abstain_F1`, `Composite_Task_Score`. Oracle (gold sebagai prediksi) = 1,0 di semua metrik pada 100 query nyata. | Selesai |
| C2 | **`temporal_accuracy` salah di dua arah:** menolak bentuk natural ("perbaikan ke-4") dan meloloskan jawaban yang menyebut versi lama dan baru sekaligus. | `temporal_scores`: strict (versi dan tanggal benar, tidak ada versi/tanggal lain di luar gold, polaritas "belum ada"), lenient, dan khusus `valid_time`; menerima "1 Februari 2023" dan "perbaikan ke-N tahun YYYY". | Selesai |
| C3 | `token_f1_answerable_only` tidak ikut diagregasi lintas-run. | Semua jalur headline masuk `aggregate_across_runs`; `None` berarti tidak ada data (bukan 0). | Selesai |
| C4 | Tidak ada pemisahan ID vs OOD (A4 butuh ini). Sepuluh query multi-hop tidak punya `primary_doc_ids`. | `id_vs_ood` (OOD = FEB, FH, FMIPA); fakultas ditentukan dari `primary_doc_ids`, jatuh ke `relevant_doc_ids` bila kosong. | Selesai |
| C5 | Evaluasi retrieval lewat CLI memakai kunci `(doc_id, section)` dan flag `--include-unanswerable`. | `cli eval-retrieval` memakai `ir_metrics` (kedalaman `--depth` sama untuk semua strategi); flag lama dihapus; unanswerable tidak dinilai. | Selesai |
| C6 | **`Unsupported_Claim_Rate`** membutuhkan penilai klaim independen; angka verifier internal B4 menilai keluarannya sendiri. | Antarmuka siap (`claim_judgements=` atau `item["faithfulness"]`), hasilnya `None` sampai ada penilai NLI. | Terbuka (Fase 5) |

## D. Prompt dan few-shot

| # | Masalah dan bukti | Solusi | Status |
|---|---|---|---|
| D1 | Few-shot B1 diambil dari split `dev` (yang dipakai memilih konfigurasi) dan 3 dari 6 contoh adalah unanswerable; `claims=[]`, `valid_time=""`. | Set tetap `fewshot_v1` dari **train saja**, satu contoh per slice (Q013 easy, Q033 multi-hop, Q073 temporal, Q088 unanswerable) dengan `claims` dan `valid_time` terisi. Pool lama kini hanya train. | Selesai |
| D2 | **Kebocoran lewat dokumen** (bukan hanya query): dokumen contoh few-shot bisa juga relevan untuk query dev/test (B1 tanpa retrieval bisa "tahu" isinya). Dari 16 query train hanya Q038 yang berbagi dokumen. | `validate_fewshot_set` dijalankan di setiap run: menolak contoh non-train, irisan dokumen dengan dev/test atau split yang dievaluasi, distraktor yang ada di qrels, kutipan tidak verbatim, `valid_time` tak sesuai header, PII, dan evaluasi pada split `train`/`all`. Q038 dikecualikan. | Selesai |
| D3 | **B1 dan B2 tidak sebanding:** B2 membuang few-shot dan aturan 5 ("tulis aspek tak ditemukan di `claims`") bertabrakan dengan verifier. | Kerangka tunggal: `peran + kontrak v2 + [abstain] + aturan sumber + 4 contoh + [konteks] + pertanyaan`; hanya aturan sumber dan konteks yang berbeda. `claims` hanya klaim positif, keterbatasan ditulis di `answer`. Prompt: `b0_zero_shot@v2`, `b1_structured@v2`, `b2_rag@v3` (B2 sampai B5). B2 mewarisi prompt B1 agar delta B1→B2 hanya efek retrieval. | Selesai |
| D4 | `evidence_span` tidak memuat header `Versi:`/`Efektif:`, sehingga tidak bisa mengajarkan `valid_time`. Passage "bersih" mengulang pergeseran distribusi yang sudah dicatat di data B5 lama. | Passage contoh dari **chunk asli** (header ikut) ditambah satu distraktor dari dokumen yang tidak ada di qrels. | Selesai |
| D5 | Preset B2 lama = `section_aware` + filter ON (bukan naive RAG sesuai spesifikasi). Konfigurasi B3a (kontrol retrieval murni) tidak ada. | Preset resmi: `b2` = dense + `fixed_large` + filter OFF; `b3a` = hybrid_rerank + `fixed_large` + filter ON; `b3/b4/b5` = hybrid_rerank + filter ON dengan `--strategy` **wajib** (pemenang A1). Menyimpang butuh `--allow-preset-override` dan dicatat di manifest. | Selesai |
| D6 | Keluaran few-shot dan target training memakai `sort_keys=True` (urutan alfabet: `abstain_reason` lebih dulu). | Few-shot memakai urutan kontrak (`answer` lebih dulu). Target training B5 **belum** diselaraskan. | Selesai (few-shot); sisa di Fase 6 |
| D7 | **Awalan few-shot jauh lebih besar dari perkiraan.** Estimasi awal ±1.000 token; terukur ±3.830 token (konteks contoh 2.500, jawaban 1.146, pertanyaan 182). Prompt B2 total median 8.650 token. | Format konteks v2 (baris penanda ringkas) menghemat 622 token (8.650 → 8.028). Opsi lain (buang distraktor ±1.140 token, `top_k` 5→3 ±1.540 token) **sengaja belum dipakai**: butuh pengecekan di dev dan `top_k` adalah variabel A7. | Sebagian; keputusan lanjut di Fase 4/7 |

## E. Runtime dan infrastruktur

| # | Masalah dan bukti | Solusi | Status |
|---|---|---|---|
| E1 | **`num_ctx=8192` tidak cukup.** Prompt B2 `fixed_large` median 8.006 token (maks 8.377), hierarchical maks 10.165; ditambah jatah keluaran 768 dan satu repair, kebutuhan terburuk ±12.000. | `DEFAULT_NUM_CTX = 12288` (CLI, B5, `serve.yaml`); skrip `scripts/measure_prompt_tokens.py` dan `docs/prompt_token_report.json`; `max_seq_length` training B5 minimal **11.264** (rencana lama 6.144 tidak cukup). Tes menjaga `DEFAULT_NUM_CTX ≥` rekomendasi laporan. | Selesai |
| E2 | **Server PEFT lokal memotong prompt dari kiri tanpa tanda** (system prompt dan few-shot hilang) dan selalu melaporkan `done_reason=stop`. | Server melaporkan `prompt_truncated`, `prompt_tokens_original`, dan `done_reason` yang benar. Runner: pra-pemeriksaan eksak (tokenizer + chat template) sebelum memanggil model, `--strict-context`, dan hitungan di manifest (`n_context_overflow_risk`, `n_output_truncated`, `n_prompt_truncated`; harus 0 pada run resmi). | Selesai |
| E3 | **Server PEFT mengabaikan `format: json`** sedangkan vLLM memakai `response_format: json_object`. Efek terukur pada B0 dev: abstain 3 sampai 4 dari 16 (Colab) vs 10 sampai 12 (lokal BF16); token total 2,5× karena banyak repair; satu item bukan JSON sama sekali. | Server melaporkan `format_enforced=false`; klien menandai `json_unenforced`; runner mencatat per item dan `n_json_unenforced` di manifest serta mencetak peringatan; notebook 01 punya gerbang `json_enforced_on_every_call`. **Aturan:** angka resmi hanya dari Colab/vLLM. | Selesai (pengaman); kesenjangan decoding lokal tetap ada |
| E4 | **Kuantisasi 4-bit mengubah keputusan model.** B1: abstain recall 1,0 (lokal 4-bit) vs 0,5 (Colab); BF16 lokal ≈ Colab (0,42). Jumlah abstain sama (9) tetapi item berbeda. | Serving lokal memakai **BF16** (muat: puncak 4,84 GB dari 6,14 GB untuk prompt B2 ±8,4 rb token; 12 sampai 23 detik per panggilan); hasil lokal dilaporkan terpisah dan tidak dipakai untuk tuning. | Keputusan |
| E5 | **Klaim keliru di chat: "adapter B5 v1 dilayani Ollama".** Sebenarnya v1 B4/B5 dilayani server PEFT kustom (4-bit NF4) yang meniru API Ollama. | Dikoreksi di desain §9.11 M. Server itu adalah jalur serving lokal B5 yang terbukti (adapter dipasang langsung, tanpa konversi GGUF). | Selesai (dokumen) |
| E6 | **Qdrant embedded (`path=`) tidak didukung kode**; lokal memakai image GPU pada `compose.yaml`. | Colab memakai **biner** Qdrant v1.20.2 (versi sama dengan compose); snapshot 1,18 GB disimpan di Drive. `qdrant_data_v1_legacy` (lokal) memuat `doc_id` lama: jangan dipakai. | Selesai |
| E7 | **Risiko pemasangan vLLM di Colab (Python 3.13, torch cu130).** | vLLM dipasang di lingkungan terisolasi `uv` + Python 3.12; hasil: vLLM **0.35.0** menyala di L4 dalam 155 detik. Jalur cadangan server PEFT BF16 tersedia (`BACKEND_MODE='peft'`). | Selesai |
| E8 | **Kecocokan tokenizer dan chat template** (pra-pemeriksaan hanya benar bila sama dengan server). | Gerbang di notebook 01: prompt B1 "Apa itu SKS?" = **1.486** token pada laptop, hitungan Colab, dan laporan vLLM. Prompt B1 identik di ketiga stack (73.287 token pada 3 run). | Selesai |
| E9 | **`uv venv` tidak punya `pip`**: `pip freeze` gagal diam-diam, hash lock lingkungan vLLM kosong. | Notebook memakai `uv pip freeze`, menolak lanjut bila kosong, mencatat `vllm_env_torch`. **Lock hasil run Colab pertama masih kosong** dan harus dilengkapi. | Sebagian |
| E10 | **Versi pustaka berbeda:** sentence-transformers Colab 5.7.0 vs laptop 6.3.0 (API aktivasi reranker berbeda). | Kode menangani kedua nama argumen; versi Colab dikunci di `environment_colab.lock.json` setelah lock lengkap. | Sebagian |
| E11 | T4 tidak mendukung BF16. | Notebook menolak GPU tanpa BF16 (rancangan memakai BF16 untuk semua konfigurasi). | Selesai |

## F. Komponen cacat v1 yang dijadwalkan (belum dikerjakan)

Temuan audit yang **belum diperbaiki** dan menunggu fasenya; jangan menganggapnya selesai.

| # | Masalah | Fase | Rencana ringkas |
|---|---|---|---|
| F1 | **Verifier B4:** overlap leksikal membuang token <4 huruf (`sks`, `cpl`, `3`); semua-atau-tidak-sama-sekali membunuh jawaban; repair mengirim `raw_output` lama dan memperbaiki output yang sudah abstain. | 5 | Verifier NLI independen (`mDeBERTa-v3-base-mnli-xnli`) dengan jendela kalimat (premis ≤512 token), menghapus klaim tak didukung alih-alih abstain total |
| F2 | **Sufficiency B4:** `retry_rate = 0%` karena skor `diversity` memberi 0,30 gratis; regex `"dan"` memecah nama mata kuliah. | 5 | Skor dari probabilitas reranker + margin + cakupan entitas, dikalibrasi di dev (target retry ≈0 di easy, 30 sampai 50% di multi-hop/temporal) |
| F3 | **Data dan training B5 v1:** konteks 1 sampai 2 passage bersih (pergeseran 3×), melatih halusinasi `version`/`sks`, bug split titik dua, `weight_decay` tidak diteruskan, sampel 11 fakultas merusak uji OOD. | 6 | Data v4 dari retriever nyata (5 chunk + distraktor), tanpa FEB/FH/FMIPA, `train_core_strict`, TRL SFT LoRA BF16, `max_seq_length ≥ 11.264` |
| F3b | Target training B5 masih `sort_keys=True`; harus selaras dengan urutan kontrak few-shot dan prompt B4. | 6 | |
| F4 | **B6 dan red-team belum ada.** | 7 dan 8 | 4 tool read-only, `max_tool_steps=3`, anggaran bukti (`max_evidence_tokens`, bukan `max_total_tokens=6000`), 20 fixture red-team |
| F5 | **Serving UI + API belum ada.** | 8 | FastAPI + Gradio lokal (BF16), fallback, log JSONL; evaluasi tumpukan lokal dilaporkan terpisah |

## G. Temuan Fase 4 (B0 sampai B3, A1, A2 di dev; detail di desain §9.11 Q)

| # | Masalah dan bukti | Solusi | Status |
|---|---|---|---|
| G1 | **Biner Qdrant `gnu` gagal di Colab** (`GLIBC_2.43 not found`) karena image Colab berubah sejak Fase 1. | Notebook 00 dan 02 memakai `qdrant-x86_64-unknown-linux-musl` (versi tetap 1.20.2) dan memeriksa `qdrant --version` sebelum memakai biner yang sudah ada. | Selesai |
| G2 | **`make_client()` butuh argumen `host`** pada notebook 02 (TypeError saat menyalakan klien vLLM). | Notebook memanggil `make_client('openai', host=API_BASE, api_base=API_BASE, model=SERVED)`. | Selesai |
| G3 | **`eval-retrieval` tidak mencatat latensi** padahal A2 mewajibkan Avg dan p95. | `cli.py` mencatat `latency_ms` per query dan menambah `Avg/p50/p95_Latency_ms` di ringkasan (dengan tes). Catatan: rata-rata query pertama bisa lebih besar dari p95 karena cold start (fixed_small: 109 ms vs p95 45 ms). | Selesai |
| G4 | **Keluaran terpotong (`finish_reason=length`) pada B2, B3a, B3.** Cap 768: 5, 3, 3 panggilan dari 48; cap 1024: 2, 4, 0 (hierarchical 6). Penyebab: model **menyalin passage verbatim** ke `quote` atau `answer` (±3.200 sampai 3.800 karakter) padahal prompt membatasi quote 300 karakter. Menaikkan cap tidak menolong (`[length, length]` = 2.048 token) dan malah menurunkan valid_rate B3a ke 0,938. | Hasil resmi dev = rerun `phase4b` (cap 1024). Gerbang diubah **setelah melihat hasil** (disetujui pemilik) dari "harus 0" menjadi "terpotong ≤ 5% per konfigurasi dan dilaporkan per item"; B3a (8,3%) dicatat sebagai pengecualian. Perbaikan akar masalah (schema `maxLength` pada guided-JSON atau verifier yang memangkas sitasi panjang) dijadwalkan Fase 5 dan menuntut semua konfigurasi diulang. | Sebagian |
| G5 | **Pemenang A1 diputuskan oleh satu query.** Seleksi otomatis memakai Composite (0,75·F1 + 0,25·Abstain_Recall) pada 4 query unanswerable, selisih section_aware vs hierarchical 0,0069. Desain tidak punya aturan pemilih yang dibekukan sebelumnya. | A1 = `section_aware` sebagai **tie-break biaya** (konteks 1.857 vs 3.511 token, indeks 697 vs 944 MB, 0 pemotongan di B3), bukan kemenangan performa. Hierarchical tetap dilaporkan. Pada Fase berikutnya, tulis aturan pemilih sebelum melihat angka. | Keputusan |
| G6 | **Dev terlalu bising untuk delta kecil.** Rerun konfigurasi dan seed identik menggeser Composite sampai 0,037 (B3a 0,4565 → 0,4195); vLLM tidak deterministik sampai tingkat bit; 1 query = 0,0625 Composite. Delta B3a−B2 dan B3−B3a berubah dari +0,038/+0,022 ke +0,010/+0,063. | Dev dipakai sebagai screening saja. Klaim efek hanya untuk selisih besar (B2 vs B1; Doc-evidence recall). Perbandingan resmi memakai paired bootstrap per-query pada test. | Keputusan |
| G7 | **Mode decoding mengubah tanda B1−B0.** B0 tanpa `json_object`: n_abstain 11/11/10, Composite 0,256 (lebih tinggi dari B1 dengan JSON 0,224) karena abstain berlebih (F1 jawaban hanya 0,092); token total 2,5×. Ini mereproduksi perilaku server PEFT lokal (10/12/11). | Semua konfigurasi tetap memakai `json_object`; tulis di Limitations. Penyebab selisih Colab vs lokal pada B0 kini terbukti. | Selesai |
| G8 | **Retrieval: dense lemah, BM25 kuat.** Recall@10 dense 0,61 sampai 0,75 vs BM25 0,94 sampai 0,97 (query penuh nama dan kode mata kuliah; awalan `query:`/`passage:` sudah benar, jadi bukan bug). Filter tidak mengubah angka di fixed_large dan hierarchical. Q075 (3 versi RPS mata kuliah sama, 1 relevan) gagal di fixed_large. | Hybrid + rerank BGE + filter dipakai di B3; Q075 dicatat sebagai ambiguitas versi (dugaan, belum diverifikasi). | Selesai / dugaan |
| G9 | **Provenance manifest bolong.** `git_commit` kosong (zip tanpa `.git`); `generator.host` masih nilai bawaan Ollama padahal backend vLLM. | Belum diperbaiki (kosmetik); isi `git_commit` dari `pack_colab_inputs.py` saat zip dibangun ulang. | Terbuka |
| G10 | **Repair sitasi jarang berguna.** Per konfigurasi ±16 sampai 21 dari 48 item memicu repair (hampir semuanya karena sitasi), tetapi repair hanya dipakai 0 sampai 3 kali; menambah latensi (p50 6 sampai 10 s). | B4 tidak boleh bertumpu pada repair; verifier NLI Fase 5 memangkas klaim/sitasi tak didukung. | Terbuka |

## H. Temuan Fase 5.1 (verifier NLI dan penilai klaim; detail di desain §9.11 R)

| # | Masalah dan bukti | Solusi | Status |
|---|---|---|---|
| H1 | **Model NLI desain tidak dilatih pada bahasa Indonesia.** Metadata HF: `mDeBERTa-v3-base-mnli-xnli` tanpa `id` di daftar bahasa; varian `...-xnli-multilingual-nli-2mil7` memuatnya. | Verifier = varian 2mil7 (revisi dipin di `siram.config.NLI_MODEL_PROFILES`). Ambang dan kualitas pada teks RPS tetap harus diukur di Colab. | Selesai (kode) |
| H2 | **Penilai metrik tidak independen** bila verifier dan metrik memakai model sama. | Penilai = `joeddav/xlm-roberta-large-xnli` (arsitektur dan data berbeda), dijalankan terpisah lewat `judge-claims`; kesepakatan (kappa) diukur. Independensi hanya parsial. | Selesai (kode) |
| H3 | **Memangkas klaim tanpa memangkas jawaban = celah penilaian.** `claims` bisa bersih sementara `answer` masih memuat isi tak didukung. | Verifier juga memangkas kalimat jawaban tak didukung; penilai melaporkan `Unsupported_Answer_Sentence_Rate` di samping `Unsupported_Claim_Rate`. | Selesai (kode) |
| H4 | **Verifier lama:** token <4 huruf dibuang (`sks`, `3`), semua-atau-tidak-sama-sekali, repair mengirim `raw_output` lama dan memperbaiki output yang sudah abstain. | Verifier NLI: angka dan singkatan dipertahankan, pangkas selektif, abstain penuh hanya bila 0 unit didukung, repair 1× dengan keluaran ter-parse terbaru, abstain tidak diverifikasi. | Selesai (kode) |
| H5 | **Premis NLI >512 token.** Chunk bisa 600 sampai 850 token. | Jendela 2 sampai 3 kalimat; skor maksimum antar jendela terbaik; `truncation="only_first"`. | Selesai (kode) |
| H6 | **Teks passage tidak tersimpan di `items.jsonl`** sehingga hasil `phase4`/`phase4b` tidak bisa dinilai penilai independen. | `retrieved[].text` kini disimpan; penilai menolak run lama dengan pesan jelas; rerun B2/B3a/B3 di notebook 03. | Selesai |
| H7 | **Pemotongan keluaran karena penyalinan verbatim** (Fase 4, G4). Rencana awal "salvage JSON terpotong" ditolak: parser sengaja tidak menyelamatkan JSON parsial karena tampak valid padahal kehilangan field. | Repair sadar-terpotong (perintah meringkas; `repair_trigger=truncated`) dan pemangkasan kutipan ≤300 karakter di verifier. Efektivitasnya belum terbukti. | Sebagian |
| H8 | **Ambang NLI 0,5 hanyalah placeholder.** | Sapuan 0,3 sampai 0,9 + kappa di notebook 03; ambang dikunci di A3 pada dev dengan aturan yang ditulis sebelum melihat angka. | Terbuka |
| H9 | **Tokenizer penilai xlm-r gagal di Colab** (protobuf 6.33.6 < gencode 7.36.1; jalan cadangan tiktoken salah format). | `tokenizer_fallback` ke `FacebookAI/xlm-roberta-large@c23d21b0` (berkas `sentencepiece.bpe.model` identik, blob sha1 `db9af13b…`); sumber tokenizer dicatat di `describe()`. | Selesai |
| H10 | **Verifier dan penilai kurang sepakat** (kappa 0,31 sampai 0,39; penilai salah pada “3 SKS”). | Kedua model NLI rentan meloloskan klaim salah-atribusi lintas MK/prodi. `Unsupported_Claim_Rate` dilaporkan sebagai batas bawah dengan keterbatasan, dan audit halusinasi manual direncanakan pada split `test`. | Selesai (terbatas) |
| H11 | **Gate B2 pada rerun 5.1 gagal** (valid 0,938; terpotong 6,3%). | Dicatat sebagai pengecualian; gate tidak diubah lagi; B2 hanya pembanding. | Dicatat |
| H12 | **NLI tidak tahu identitas MK/prodi**: klaim yang teksnya ada di konteks tetapi milik MK/prodi lain lolos (Q029, Q075, Q048). | Pemeriksaan atribusi metadata di verifier (bagian I, I4). | Selesai (kode) |

---

## I. Temuan Fase 5.2 (planner entitas, kecukupan terkalibrasi, retry terbatas, atribusi; detail di desain §9.11 S)

Aturan kalibrasi ditulis sebelum ada angka retrieval B4 (desain S2). Notebook `04_Phase5_2_Adaptive_Calibration.ipynb` hanya retrieval (tanpa vLLM, tanpa test).

| # | Masalah dan bukti | Solusi | Status |
|---|---|---|---|
| I1 | **Pemecah klausa memotong nama MK pada kata “dan”** (P8b). | Planner `entity` dibangun (8/8 multi_hop terpecah, 0/8 easy dan 0/8 temporal pada teks train+dev). **Hasil probe Colab 5.2b:** recall@5 gabungan train+dev turun (0,847 vs 0,882 fixed B3; dev multi_hop turun 0,875 ke 0,667). Sesuai aturan 5, default `planner` B4 dibekukan ke `none` (kode `entity` tetap tersedia untuk ablasi). | Keputusan (5.2b) |
| I2 | **Skor kecukupan lama tidak pernah memicu retry** (`diversity` memberi 0,30 gratis; term coverage kasar). | `calibrated_sufficiency` = 0,6×rerata rerank_prob top-2 + 0,4×cakupan entitas (bobot P8). **Hasil probe Colab 5.2b:** memisahkan unanswerable (`mean_suf1` 0,42–0,44) vs answerable (0,97–1,00); ambang terpilih di train = **`0,95`** dan dibekukan (dev konfirmasi: easy retry `0,00`, multi_hop `0,25`, unanswerable `1,00`; recall gain retry = `0,000`). | Selesai (5.2b) |
| I3 | **Merge hasil retry memakai “yang pertama terlihat”**, bukan skor tertinggi (P8c). | Gabung dengan skor tertinggi; filter per subquery; retry melepas filter dan melebarkan top_k ×2, maksimal 1×. | Selesai |
| I4 | **Klaim salah-atribusi lolos NLI** (S1b). | `check_attribution`: unit ditolak bila menyebut MK/prodi yang tidak cocok dengan passage pendukung (metadata, tanpa model). **Hasil Fase 5.3 (Colab dev):** menolak 26 unit dan mendorong `multi_hop AbstRate` dari `0,167` ke `0,583` karena kalimat komparatif menyebut 2 prodi dalam satu kalimat terhadap satu jendela passage (`Composite -0,0626` melampaui noise band `-0,04`). Varian `b4_no_attr` lulus Aturan 1 (`Composite 0,4767`, `UnsupClaim 0,0185`, `FalseConf 0,000`). Default dibekukan `False`; tetap tersedia via `--attribution-check` untuk ablasi I4. | Keputusan (5.3) |
| I5 | **Ekstraktor entitas keliru pada nama prodi yang juga nama MK** (“Fisika”, “Kimia”, “Komunikasi Pertanian”). Ditemukan dengan membaca teks query train+dev. | Prodi diekstrak lebih dulu dengan isyarat jelas; nama MK identik nama prodi dibuang dari leksikon; tes regresi. | Selesai |
| I6 | **Kalibrasi di dev akan membuat dev tidak bersih.** | Pilih ambang di train (aturan: terbesar dengan retry easy ≤ 25%), dev hanya konfirmasi; menyimpang dari desain asli dan dicatat. | Keputusan |

---

## Koreksi atas klaim yang pernah keliru (jangan dipercaya bila ditemukan di catatan lama)

Selama pengerjaan beberapa pernyataan awal ternyata salah dan sudah dikoreksi. Daftar ini mencegah angka lama bertahan:

1. "Jenjang kosong" sebagai cacat data: **tidak terbukti**.
2. "Drive masih menyimpan versi lama": data di Drive ternyata cocok dengan lokal; yang berbeda hanya berkas PII lama (masih perlu diganti).
3. "11 dokumen ber-NIP": yang benar **12** (satu memakai format berspasi). "23 dokumen bertelepon": regex naif memberi positif palsu; yang benar **4** (berkata kunci).
4. "ADR: Qdrant embedded cukup di Colab": **tidak benar**; kode hanya mendukung `QdrantClient(url=...)`.
5. Rencana awal mengubah 7 qrels unanswerable menjadi 0: **dibatalkan** (A6).
6. "Alur adapter lewat Ollama terbukti di v1": **salah**, itu server PEFT (E5).
7. "98 item v1 dengan `prompt_tokens` > 8192 kemungkinan terpotong": **salah**. Itu penjumlahan beberapa panggilan (repair); panggilan tunggal v1 maksimum 3.558 token. 73% item B4/B5 v1 membutuhkan repair.
8. "Prompt baru sama besarnya dengan v1" dan "awalan few-shot ±1.000 token": **keliru**. Per panggilan v1 ±3.400 token vs ±8.000 sekarang; awalan few-shot ±3.830.
9. "Ada batas 6.000 token di requirements": **tidak ada**. `NLP_IR.pdf` hanya menyebut 2k vs 6k sebagai *contoh* dua level ablasi A7; `max_total_tokens=6000` pada B6 adalah pilihan internal lama (sudah diganti).
10. Estimasi waktu embedding "10 sampai 30 menit": **terukur ±36 menit** di L4. Estimasi waktu lokal "±40 menit per konfigurasi test": terlalu optimistis; prompt B2 lokal 12 sampai 23 detik per panggilan, dan repair bisa 2 sampai 3 panggilan per item.
11. Pemeriksaan kebenaran metrik IR dengan BM25 pernah memakai ke-75 query answerable termasuk split `test` (agregat). Angkanya tidak dipakai memilih apa pun; jangan diulang.
12. "Hybrid + rerank + filter jelas lebih baik daripada hierarchical, section_aware menang A1" (klaim agen Antigravity): selisih hanya satu query dari 12, dan hierarchical lebih tinggi di nDCG dan MRR pada stack B3. Keputusan section_aware adalah tie-break biaya.
13. "Keluaran terpotong karena jawaban memang panjang, naikkan `num_predict` ke 1024": tidak benar. Penyebabnya penyalinan passage verbatim; cap 1024 tidak menghilangkan pemotongan (G4).
14. "Setiap tahap B0 sampai B3 menaikkan skor sesuai teori": hanya B2 vs B1 dan Doc-evidence recall yang tahan terhadap rerun (G6).

## Pelajaran praktis untuk penerus

- **Ukur dulu, baru putuskan angka** (batas passage, `num_ctx`, budget token): tebakan awal meleset 2 sampai 3 kali di tiga tempat.
- Perbedaan **mode decoding dan presisi bisa lebih besar daripada perbedaan konfigurasi B** yang sedang dibandingkan. Satu kondisi decoding untuk semua B.
- **Uji negatif itu penting:** validator, filter, dan kutipan fuzzy masing-masing punya tes yang membuktikan pelanggaran *tertangkap*, bukan hanya data bersih yang lolos.
- Jangan mengubah prompt yang sudah dijalankan; jangan mengubah benchmark terkunci; jangan menyentuh `test` sebelum gerbang hijau.
- Tulis aturan pemilih (kriteria dan tie-break) **sebelum** melihat hasil; jika kriteria berubah setelah melihat data, catat sebagai post-hoc.
- Untuk dev 16 query, jalankan rerun identik sesekali untuk mengukur derau sebelum menafsirkan selisih kecil.
- Jika keluaran terpotong, baca teksnya (sel R3) sebelum mengubah cap; penyebabnya bisa penyalinan, bukan panjang jawaban.
