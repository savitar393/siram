# HANDOFF: Konteks lengkap proyek SIRAM untuk agen berikutnya

Dibuat: 2026-12-19; diperbarui 2026-12-20 (Fase 4 ditutup; Fase 5.1 selesai dan dijalankan di Colab; Fase 5.2 selesai lokal). Ditulis oleh agen sebelumnya (Claude) agar agen lain (Orca / Antigravity / lainnya) dapat melanjutkan **tanpa riwayat percakapan**. Bahasa kerja dengan pengguna: **Bahasa Indonesia**.

> Status satu kalimat: **Fase 1 sampai 4 selesai** (Fase 4 ditutup dengan pengecualian terdokumentasi, desain §9.11 Q); **Fase 5.1 selesai** (verifier NLI + penilai klaim; hasil Colab dan validasi label Claude di desain §9.11 S1/S1b: NLI jarang membuang klaim benar tetapi meloloskan klaim salah-atribusi); **Fase 5.2 selesai lokal** (planner entitas, kecukupan terkalibrasi, retry 1×, pemeriksaan atribusi MK/prodi, probe kalibrasi; desain §9.11 S2; 433 tes); berikutnya notebook `04_Phase5_2_Adaptive_Calibration.ipynb` di Colab (retrieval saja), lalu 5.3 (B4, A3, A6). Semua angka resmi hanya dari Colab dev; dev 16 query itu bising (rerun identik bergeser sampai 0,037 Composite).

## 0. Urutan baca

> **Untuk melanjutkan Fase 5.2b sampai 9, baca lebih dulu `PANDUAN_LANJUT_FASE5_DST.md` (folder yang sama, `docs/`): panduan lengkap yang lebih baru dari dokumen ini.**

1. Dokumen ini (konteks, aturan, status, langkah berikutnya).
2. `DESAIN_EKSPERIMEN_COLAB_PRO.md` (folder yang sama): rencana induk. Bagian terpenting: §4 (desain B0 sampai B6), §5 (ablasi A1 sampai A7), §9 (9 fase) dan **§9.11 A sampai P** (catatan status berurutan; yang terbaru: J, K, L, M, N, O, P), §11 (gerbang G1 sampai G10).
3. `AUDIT_LENGKAP_PROJEK_SIRAM.md`: temuan cacat v1 (alasan seluruh perbaikan).
   - Tambahan: `siram/docs/masalah_dan_solusi.md` = katalog masalah, bukti, solusi, dan status (A sampai F) serta daftar klaim lama yang keliru. Baca ini sebelum mengubah apa pun di retrieval, metrik, prompt, atau runtime.
4. `NLP_IR.pdf`: spesifikasi dosen (sumber kebenaran requirements).
5. `siram/AGENTS.md`: aturan operasional ringkas di dalam repo.

## 1. Proyek dan tujuan

**SIRAM** = sistem RAG tanya-jawab di atas dokumen RPS (Rencana Pembelajaran Semester) UNS, tugas besar NLP Kelompok 4 (FATISDA UNS). Use Case A: "Academic Policy Intelligence". Penilaian mengacu pada `NLP_IR.pdf`:

- **7 konfigurasi pembanding B0 sampai B6**, satu variabel berubah per langkah: B0 LLM langsung; B1 prompt terstruktur + few-shot; B2 naive RAG (dense + fixed chunk + top-k); B3 hybrid (BM25 + dense + fusi + reranker + filter metadata); B4 adaptive/self-corrective (planner, skor kecukupan, retry terbatas, verifier klaim, abstain); B5 = B4 + LoRA/QLoRA; B6 = agen dengan tool terjaga. **Generator dasar harus sama untuk B0 sampai B5.**
- **Ablasi A1 sampai A7** (satu variabel utama per percobaan; dev dipakai memilih): A1 chunking, A2 retrieval, A3 verifier, A4 adapter, A5 tool, A6 retrieval adaptif, A7 anggaran token/konteks (dua level; "misal 2k vs 6k" hanyalah contoh, **bukan batas keras**).
- **Benchmark terkunci** (≥100 query), qrels, human review dua anotator; **red-team ≥20 kasus**; **repeatability ≥3 run**; **serving UI + API** dengan fallback dan demo langsung; laporan.
- **Etika:** dilarang mengoptimalkan memakai test, memasukkan kunci jawaban ke prompt, atau memilih hasil terbaik tanpa eksperimen komprehensif. Tidak mengirim PII ke penyedia model eksternal.

Repo kode: `projek/siram` (git, cabang `feat/colab-pro-v2`, tag `v1-dev-only` pada 90ca6d2, commit terakhir milik pengguna `a1f8213`; remote GitHub `savitar393/siram`). Folder induk `projek/` bukan repo git.

## 2. Aturan kerja dan preferensi pengguna (WAJIB dipatuhi)

- **Jangan pernah `git commit`, `git push`, `git tag`.** Pengguna meng-commit dan mem-push sendiri. Tuliskan daftar berkas yang berubah, jangan mengeksekusinya.
- Balas dan dokumentasikan dalam **Bahasa Indonesia**. Pengguna menyukai penjelasan berbasis angka terukur, dengan pemisahan jelas antara **yang terukur**, **yang diperkirakan**, dan **yang belum terbukti**. Koreksi diri secara terbuka bila menemukan kesalahan sendiri (itu sudah terjadi beberapa kali dan dihargai).
- **Keputusan yang milik pengguna:** pilihan model (ADR-01 sudah disetujui), menambah dependensi baru, menjalankan beban GPU lokal yang lama, mengunduh berkas, apa pun yang menyentuh split `test`. Ajukan satu pertanyaan keputusan yang jelas di akhir jawaban bila langkah berikutnya memang keputusan pengguna.
- **Split `test` terkunci.** Tuning dan pemilihan hanya di `dev`. `test` dijalankan **sekali dalam satu batch di Fase 9** setelah gerbang G1 sampai G10 hijau. (Satu pengecualian yang sudah dicatat jujur: pemeriksaan kebenaran metrik IR dengan BM25 pernah memakai agregat 75 query answerable termasuk test; angkanya tidak dipakai untuk memilih apa pun. Jangan ulangi.)
- **PII:** jangan memasukkan NIP, email, telepon, atau Base64-NIP ke berkas apa pun. Folder `archive_v1/` (di `projek/`) berisi korpus lama **ber-PII**: jangan diunggah atau dikutip. `tests/test_repo_hygiene.py` memindai repo untuk pola itu.
- **Unduh/instal:** mengunduh berkas atau menambah paket ke lingkungan pengguna harus minta izin. Permintaan metadata (mis. API Hugging Face untuk mem-pin revisi) boleh.
- **Proses latar belakang:** hanya hentikan proses yang Anda mulai sendiri (catat PID).
- Jangan membaca berkas besar penuh (chunk 2,2 GB, korpus 322 MB, snapshot Qdrant 1,18 GB); gunakan pencuplikan atau skrip streaming.
- Jangan mengubah teks query, label anotator, split, atau gold di benchmark v1.1 (terkunci; hash tercatat).
- Prompt yang sudah dipakai run resmi tidak boleh diedit di tempat; perubahan = versi baru (`prompts/registry.yaml`). `b2_rag@v3` dibekukan sejak smoke test Fase 3.5 (sudah dijalankan).

## 3. Lingkungan dan cara menjalankan

**Mesin lokal:** Linux, RTX 4050 Laptop **6 GB VRAM**, RAM 31 GB, 28 thread. Python 3.12 di `siram/.venv`.

```bash
cd <folder projek>/siram
.venv/bin/python -m unittest discover -s tests      # 348 tes, 2 dilewati (butuh folder PDF dataset)
ruff check src tests scripts                         # ruff dari sistem; masih ada beberapa peringatan lama (cli.py, eval/__init__.py, dense.py, embedder.py, dua tes lama) yang BUKAN dari pekerjaan Fase 1-3
.venv/bin/python scripts/build_prompt_registry.py --check
.venv/bin/python scripts/build_fewshot_v1.py --check # butuh data/processed_v1_1/chunks_fixed_large.jsonl
.venv/bin/python scripts/build_taxonomy.py --check
```

- `pytest` **tidak** terpasang; pakai `unittest`.
- Ada kebiasaan buruk lingkungan: direktori kerja shell bisa berpindah antara `projek/` dan `projek/siram/`. **Selalu pakai path absolut** atau `cd` eksplisit. Di zsh, kutip glob (`'*.py'`).
- CLI: `python -m siram {ingest,chunk,embed,index,index-status,eval-retrieval,generate,eval-answer,eval-ir,search,benchmark}`.
- Contoh generate (Colab, vLLM): `python -m siram generate --config b2 --split dev --runs 3 --backend openai --api-base http://localhost:8000/v1 --model qwen3-1.7b --benchmark-dir <dir> --results-dir <dir> --num-ctx 12288 --tokenizer Qwen/Qwen3-1.7B --tokenizer-download --strict-context --no-progress` (untuk b3/b4/b5 wajib `--strategy <pemenang A1>`; preset b2/b3a otomatis; menyimpang dari preset butuh `--allow-preset-override` dan hanya untuk ablasi di dev).
- Server PEFT lokal (jalur lokal, **tidak setara** dengan vLLM): `python scripts/b5/serve.py --config configs/b5/serve.yaml --base-only --no-4bit --model-name qwen3-1.7b --port 11435`, lalu `--backend ollama --ollama-host http://127.0.0.1:11435`.

## 4. Peta berkas penting

**Repo `siram/`:**

| Area | Berkas | Isi |
|---|---|---|
| Ingestion | `src/siram/ingestion/{extractor,corpus,pii,scanner}.py` | ekstraksi RPS, tanggal efektif (`derive_effective_date_with_source`), scrubber PII |
| Retrieval | `src/siram/retrieval/{chunking,dense,sparse,reranker,api,qdrant_store,query_filters}.py`, `taxonomy_v1_1.json` | 4 strategi chunk; BM25; RRF (+`rrf_norm`); reranker BGE (logit mentah, tanpa sigmoid ganda); `extract_query_filters` murni dari teks query |
| Generasi | `src/siram/generation/{config,prompts,fewshot,rag,runner,adaptive,client,tokens,schema}.py`, `fewshot_v1.json` | preset, prompt berkerangka tunggal, few-shot tetap + validator kebocoran, konteks, runner dengan pengaman konteks, B4, dua backend klien |
| Evaluasi | `src/siram/eval/{ir_metrics,metrics,answer_metrics,report_b0_b1,...}.py` | metrik IR tunggal; metrik jawaban headline (P12) |
| B5 | `src/siram/generation/b5/*`, `scripts/b5/*`, `configs/b5/*` | **data/training B5 lama (v1) masih cacat; didesain ulang di Fase 6** |
| Skrip | `scripts/{index_gate,pack_colab_inputs,measure_prompt_tokens,build_*,compare_chunks,pii_report,verify_artifacts}.py` | lihat docstring masing-masing |
| Notebook | `notebooks/colab/00_Setup_Patch_Index.ipynb`, `01_Runtime_vLLM_Smoke.ipynb` | Fase 1 (embed + Qdrant + gate) dan Fase 3 (vLLM + smoke) |
| Data | `data/benchmark_v1_1/` (terkunci), `data/processed_v1_1/` (korpus + 4 chunk; **git-ignored**), `data/phase1/` (freeze/gate/PII dari Colab) | |
| Lain | `prompts/registry.yaml`, `docs/{prompt_token_report.json,pii_report.md,model_card.md,data_card.md,b0_b1_harness.md}` | |

**Folder `projek/` (di luar git):** `NLP_IR.pdf`, `DESAIN_EKSPERIMEN_COLAB_PRO.md`, `AUDIT_LENGKAP_PROJEK_SIRAM.md`, `archive_v1/` (arsip v1; **ber-PII**), `colab_inputs/` (paket unggahan Fase 1), `colab_update/` (zip kode + notebook; **zip-nya sudah usang**, lihat §9), `chat/` dan `rps_scraper/`, `data/` (artefak scraping lama). Folder Drive `siram_part2` di Drive lama **bukan eksperimen utama: abaikan**.

**Drive eksperimen (`MyDrive/SIRAM_EXP_V2`, id `12IuDaM1_LQg5DRnqv0M-3uEPsbso8os4`)**, dua akun Google terlibat (pemilik berbeda untuk inputs dan outputs); akses status "siapa pun dengan tautan":
- `inputs/` (id `1IbMl_oHYZR6aSw25B4VqYSuvdO9mYJGe`): `siram_repo.zip`, `benchmark_v1_1/`, `processed_v1_1/` (korpus, `source_register.json`, `ingestion_stats.json`), `expected_chunk_stats/`.
- `outputs/` (id `1cs4LtadH70SzRVwRaSwtaZ_I-Qg9gWVH`): `embeddings_v1_1/` (4 `.npz` + manifes), **`qdrant_snapshot_v1_1.tar.gz`** (1,18 GB, 4 koleksi), `manifests/` (`phase1_freeze.json`, `index_gate.json`, `pii_report.*`, `index_manifest_*.json`, `phase3_runtime.json`, `environment_colab.lock.json`, `pip_freeze_colab_main.txt`, `generator_server.log`), `results/phase3_smoke/`.
- Pola kerja yang berhasil: pengguna menjalankan notebook di Colab dan menyimpan hasil ke Drive; agen membaca manifes kecil lewat konektor Drive (tanpa unduh). Simpan hasil run berikutnya di `outputs/results/<nama>/`.

## 5. Status per fase

| Fase | Isi | Status |
|---|---|---|
| 1 | Data dan indeks: PII scrub, tanggal efektif, benchmark v1.1, embed 4 strategi, Qdrant, Index Gate | **Selesai** (G1 dan G4 hijau; Colab L4, hash cocok dengan laptop) |
| 2 | Kode dan metrik: 2.1 filter query-side, 2.2 metrik IR, 2.3 metrik jawaban, 2.4 prompt dan preset, 2.5 reranker BGE + RRF, 2.6 generasi | **Selesai lokal** (G2, G3, G6; sisa verifikasi pada indeks nyata di Fase 4) |
| 3 | Runtime Colab (vLLM), klien dua backend, ukur token, pengaman konteks, ADR-01, kesetaraan lokal | **Selesai** (kecuali melengkapi lock vLLM, §9) |
| 4 | B0 sampai B3, A1, A2 di dev | **Selesai 2026-12-20** (hasil resmi = rerun `phase4b`, cap 1024; A1 = `section_aware` sebagai tie-break biaya; gerbang pemotongan diubah menjadi ≤5% dengan pengecualian B3a; desain §9.11 Q) |
| 5 | B4, A3, A6 (planner, kecukupan, verifier NLI mDeBERTa, kalibrasi) | **SEDANG BERJALAN**: 5.1 selesai + dijalankan di Colab; 5.2 selesai lokal (433 tes; desain §9.11 S); berikutnya notebook 04 di Colab (kalibrasi ambang), lalu 5.3 B4+A3+A6 |
| 6 | B5, A4 (data v4 retrieval-matched, TRL SFT LoRA, 3 seed) | belum |
| 7 | B6, A5, A7 | belum |
| 8 | Red-team 20 kasus, serving lokal, tambahan | belum |
| 9 | Gerbang, test ×3 dalam satu batch, laporan | belum |

**Gerbang (detail di desain §11):** G1, G2, G4 hijau; G3, G6 lulus tes lokal; G5 sebagian (B0 sampai B3 dev lulus, B4 sampai B6 belum); G9 sebagian (CHANGELOG v1.1 ada; paragraf Limitations belum); G10 sebagian (registry terisi, fixture red-team belum); G7 dan G8 belum.

## 6. Keputusan kunci dan angka terukur

**Model dan runtime (ADR-01 disetujui).** Generator **Qwen/Qwen3-1.7B**, revisi `70d244cc86ccca08cf5af4e1e306ecf908b1ad5e`, BF16, `think` mati. Embedding `intfloat/multilingual-e5-small` rev `614241f6…` (384 dim). Reranker **`BAAI/bge-reranker-v2-m3`** rev `953dc6f6f85a1b2dbfca4c34a2796e7dde08d41e`, `max_length=1024`, skor `0,70·sigmoid(logit) + 0,30·rrf_norm`. vLLM **0.35.0** di lingkungan `uv` Python 3.12 (Colab utama Python 3.13.18, torch 2.14.1+cu130, sentence-transformers 5.7.0; **laptop 6.3.0**). Sampling: `temperature 0,2`, `top_p 0,95`, `top_k 20`, `num_predict 768`, seed 42/43/44.

**Decoding (penting).** Kondisi resmi: vLLM `response_format: json_object` untuk **semua** konfigurasi. Server PEFT lokal **mengabaikan** `format: json`; ini terdeteksi dan ditandai (`json_unenforced`, `stats.n_json_unenforced`). `--guided-json` (skema) ada tetapi mati.

**Konteks dan token (tokenizer Qwen3 asli).** `DEFAULT_NUM_CTX = 12288`; passage maks 2.600 karakter dan parent hierarchical maks 4.000 (dipilih dari persentil: median `fixed_large` 2.049 karakter, p99 2.603; parent median 2.462, p99 3.826); `CONTEXT_FORMAT_VERSION = 2`; `top_k = 5`. Prompt B0 ±486 token, B1 ±1.532, B2 `fixed_large` median 8.006 (maks 8.377), hierarchical maks 10.165; `max_seq_length` training B5 minimal **11.264**. Laporan: `docs/prompt_token_report.json`.

**Preset resmi.** `b2` = dense + `fixed_large` + filter OFF + tanpa rerank. `b3a` = `hybrid_rerank` + `fixed_large` + filter ON (kontrol retrieval murni). `b3`, `b4`, `b5` = `hybrid_rerank` + filter ON + **`--strategy` wajib diisi (pemenang A1)**. Prompt: `b0_zero_shot@v2`, `b1_structured@v2`, `b2_rag@v3` (dipakai B2 sampai B5). B5 harus dilatih dengan **awalan few-shot yang sama** dengan B4 (`B5_PROMPT_ID = CONFIG_PROMPTS["b4"]`).

**Few-shot tetap `fewshot_v1`:** Q013 (easy), Q033 (multi-hop), Q073 (temporal), Q088 (unanswerable); train saja; Q038 dikecualikan karena berbagi dokumen dengan dev/test. B1: tanpa konteks (contoh temporal berupa abstain). B2 sampai B5: berkonteks. Divalidasi `validate_fewshot_set` pada setiap run.

**Filter query-side:** `extract_query_filters` hanya dari teks query + taksonomi (11 fakultas, 122 pasangan fakultas-prodi); kata pembanding atau >1 prodi/fakultas → `{}`. Field `filters` pada benchmark = `gold_scope` (kunci jawaban; **jangan pernah dipakai** untuk retrieval). Tes menjaga hal ini.

**Metrik.** IR (`eval/ir_metrics.py`): peringkat per dokumen unik, nDCG bergradasi `2^rel−1`, `Passage_Recall` berbasis tumpang tindih `evidence_span` (shingle 5 kata, ambang 0,5); query unanswerable **tidak** dinilai metrik retrieval. Jawaban (`answer_metrics.py`, blok `headline`): `Answerable_Token_F1/ROUGE_L/EM` (hanya answerable), `Abstain_Recall`, `False_Confident_Rate`, `Over_Abstain_Rate`, `Unanswerable_Abstain_F1`, `Composite_Task_Score`, `Temporal_Accuracy` (ketat, plus lenient dan `valid_time`), `Unsupported_Claim_Rate` (hanya bila ada penilai independen; kini `None`), `id_vs_ood` (OOD = FEB, FH, FMIPA). Nilai `None` = tidak ada data, bukan 0.

**Benchmark v1.1:** 100 query (train 16 / dev 16 / test 68; 25 per slice: easy, multi_hop, temporal_conflict, unanswerable); 304 baris qrels (72 level 2, 68 level 1, 164 level 0). Dev: 12 answerable, 4 unanswerable. Tujuh baris qrels `rel=1` pada lima query unanswerable **sengaja tidak diubah** (konteks pengecoh sah menurut pedoman; ditulis di Limitations).

**Korpus:** 6.291 dokumen; chunk: `fixed_small` 144.713, `fixed_large` 70.327, `section_aware` 93.565, `hierarchical` 200.391. Hash korpus `35d400c7…` (sama dengan manifes benchmark).

**Hasil dev B0/B1 (Colab, 3 run; metrik P12):**

| | B0 | B1 |
|---|---:|---:|
| Answerable F1 | 0,170 | 0,133 |
| Abstain recall / false-confident | 0,25 / 0,75 | 0,50 / 0,50 |
| Over-abstain | 0,222 | 0,583 |
| Composite | 0,190 | 0,225 |
| valid_rate | 1,0 | 1,0 |

Temporal 0 pada keduanya (wajar: tanpa dokumen). Ketiga run nyaris identik (suhu 0,2). Sampel dev kecil (satu query unanswerable = 25 poin recall).

**Kesetaraan lokal vs Colab (desain §9.11 P):** prompt/token identik; **4-bit mengubah keputusan abstain** (B1 abstain recall 1,0 vs 0,5); **server PEFT tanpa decoding terkendala membuat B0 jauh berbeda** (abstain 10 sampai 14 vs 3 sampai 4 dari 16). **Aturan: angka resmi B0 sampai B6 hanya dari Colab/vLLM; hasil lokal dilaporkan terpisah, tidak dicampur, tidak dipakai tuning.** Serving lokal memakai **BF16** (puncak VRAM 4,84 GB dari 6,14 untuk prompt B2 ±8,4 rb token; 12 sampai 23 detik per panggilan; 4-bit puncak 2,86 GB, 7 sampai 14 detik).

**Hasil dev Fase 4 (Colab, 3 run; resmi = `phase4b`, cap 1024; detail desain §9.11 Q):**

| | B0 | B1 | B2 | B3a | B3 (section_aware) |
|---|---:|---:|---:|---:|---:|
| Answerable F1 | 0,165 | 0,131 | 0,296 | 0,309 | 0,365 |
| Composite | 0,186 | 0,224 | 0,409 | 0,420 | 0,482 |
| Abstain recall | 0,25 | 0,50 | 0,75 | 0,75 | 0,83 |
| Temporal | 0,00 | 0,00 | 0,25 | 0,50 | 0,83 |
| Doc-evidence recall | 0,00 | 0,00 | 0,49 | 0,82 | 0,92 |
| valid_rate | 1,00 | 1,00 | 1,00 | 0,94 | 1,00 |
| keluaran terpotong (dari 48) | 0 | 0 | 2 | 4 | 0 |

Hanya "B2 jauh di atas B1" dan kenaikan Doc-evidence recall yang kuat; selisih B3a−B2 dan B3−B3a ada di dalam derau (rerun identik bergeser sampai 0,037). A1 = `section_aware` sebagai tie-break biaya (performa seri). A2: BM25 jauh di atas dense; hybrid + rerank BGE + filter terbaik; filter hanya berpengaruh pada section_aware dan fixed_small. Pemotongan keluaran disebabkan penyalinan passage verbatim (bukan loop murni).

## 7. Pelajaran dan jebakan (jangan diulang)

1. Benchmark `filters` bocor dari metadata dokumen gold; sudah ditutup (P2). Lima dari enam query "easy" yang hanya menyebut fakultas dulu diberi filter prodi.
2. Pemotongan passage 1.200 karakter dulu membuang bukti (96% chunk `fixed_large` terpotong); kini 2.600/4.000. Memotong isi passage jauh lebih merugikan daripada mengurangi jumlah passage (proksi BM25, train+dev: bukti tampak 73% pada top 5 batas 2.600 vs 53% pada batas 1.200).
3. `CrossEncoder.predict` pada model satu-label sudah menyigmoid; kode lama menyigmoid lagi (probabilitas terpampat). Kini logit mentah (`activation_fn` pada sentence-transformers 6.x, `activation_fct` pada 3 sampai 5; keduanya ditangani; **verifikasi dengan BGE sungguhan di Colab**).
4. Pencocokan kutipan fuzzy menerima salah ketik satu huruf tetapi **menolak angka yang berubah** ("SKS : 5" untuk "SKS : 3"). Jangan melonggarkan aturan digit.
5. Server PEFT dulu memotong prompt dari kiri tanpa tanda dan selalu `done_reason=stop`; kini dilaporkan. v1 B4/B5 dilayani server ini (4-bit), **bukan Ollama asli** (pernyataan lama di chat yang berkata sebaliknya salah).
6. Item v1 dengan `prompt_tokens > 8192` adalah jumlah beberapa panggilan (repair), bukan prompt terpotong. 73% item B4/B5 v1 butuh repair; biaya per item pada prompt baru bisa 2 sampai 3 panggilan besar.
7. `uv venv` tidak menyertakan `pip`: `python -m pip freeze` gagal diam-diam (lock vLLM sempat kosong).
8. Tidak ada batas keras 6.000 token di `NLP_IR.pdf`. `max_total_tokens=6000` pada rancangan B6 lama adalah pilihan internal dan sudah diganti `max_evidence_tokens`.
9. Index Gate informasional `dev_doc_hit@10 = 9/12` sama untuk keempat strategi (dense, tanpa filter): tiga query dev tidak punya dokumen relevan di 10 teratas. **Selidiki di A2** (query mana; apakah filter atau BM25 membantu).
10. Qdrant embedded (`path=`) tidak didukung kode; Colab memakai biner Qdrant v1.20.2; lokal `compose.yaml` memakai image GPU. Folder `qdrant_data_v1_legacy` memuat `doc_id` gaya lama: jangan dipakai.
11. Pemeriksaan unit "oracle" (gold sebagai prediksi) harus bernilai 1,0 pada metrik headline; jangan mengubah metrik tanpa menjaga tes itu.
12. Ketiga run (suhu 0,2, seed 42/43/44) hampir identik; laporkan sebagaimana adanya, jangan menyebutnya "variansi besar".

## 8. Hal yang belum terbukti (setelah Fase 4)

- `Unsupported_Claim_Rate` (butuh penilai NLI independen; Fase 5.1).
- Penyebab pasti gap B0 lokal vs Colab sudah terbukti sebagian: B0 tanpa `json_object` di Colab mereproduksi perilaku lokal (n_abstain 11/11/10 vs lokal 10/12/11), jadi mode JSON adalah penyebab utama. Sisanya (presisi, mesin) kecil dan belum diukur terpisah.
- Penyebab Q075 (fixed_large gagal di semua mode hybrid; ada 3 versi mata kuliah yang sama, hanya 1 relevan): dugaan ambiguitas versi, belum diverifikasi.
- Apakah batas panjang quote/answer lewat guided-JSON schema (`maxLength`) menghilangkan pemotongan tanpa merusak kualitas: belum dicoba (Fase 5).
- Penjelasan penurunan Quote_Support B3 (section_aware): hipotesis (chunk pendek → parafrase), belum diuji.
- BGE reranker, filter nyata, `expand_parent`, dan prompt `b2_rag@v3` dengan retrieval nyata sudah terbukti di Fase 4 (§9.11 Q).

## 9. Pekerjaan untuk Fase 5 dan seterusnya

**Langkah Colab berikutnya (5.2b):** ganti `inputs/siram_repo.zip` di Drive dengan `colab_update_p5/siram_repo.zip` (sudah memuat `entities.py`, `probe.py`), unggah `notebooks/04_Phase5_2_Adaptive_Calibration.ipynb`, jalankan sel 1, 2, 3 lalu P0 sampai P3 (retrieval saja, tanpa vLLM, tanpa test). Aturan pemilihan ambang ditulis di sel pertama notebook dan desain §9.11 S2; jangan diubah setelah melihat angka. Hasil: `manifests/phase5b_calibration.json`.

**Fase 5 sisa:**
- **5.2 B4 adaptive:** KODE SELESAI (planner `entity`, `calibrated_sufficiency`, retry 1×, atribusi, probe). Sisa: jalankan notebook 04 (pemilihan ambang di train, konfirmasi dev), tulis hasil ke desain §9.11 S dan `docs/masalah_dan_solusi.md` bagian I, lalu bekukan `sufficiency_threshold` di `AdaptiveConfig`/CLI.
- **5.3 B4 end-to-end + A3 + A6** di Colab (dev ×3, `--strict-context`): A3 = B4 tanpa vs dengan verifier (tentukan ambang NLI); A6 = B3 vs B4 per slice, retry trigger rate dan gain, biaya per kualitas.
- Temuan Fase 4 yang berlaku: repair sitasi jarang berguna; B4 tidak boleh bertumpu padanya.
- Pemilih ambang/konfigurasi A3 dan A6 harus ditulis SEBELUM melihat angka.

**Provenance (kecil):** `git_commit` kosong dan `generator.host` bawaan Ollama pada manifest (zip tanpa `.git`); perbaiki di `pack_colab_inputs.py`/runner saat sempat.

**Sesudahnya (ringkas, rincian di desain):** Fase 6 (data B5 v4 dari retriever nyata + distraktor, TRL SFT LoRA BF16 `r=16, alpha=32`, `max_seq_length ≥ 11.264` atau ±9.216 karena A1 = section_aware, seri tuning C0 sampai C7, 3 seed); Fase 7 (B6 dengan 4 tool read-only, `max_tool_steps=3`, `max_evidence_tokens`; A5; A7 dengan top_k 3/5/8); Fase 8 (20 fixture red-team, serving lokal BF16, evaluasi tumpukan lokal terpisah, kontribusi individu); Fase 9 (gerbang, test ×3 dengan paired bootstrap per-query, laporan).

## 10. Berkas yang belum di-commit (pengguna yang meng-commit)

Commit Fase 1 sampai 4 sudah dibuat pemilik. Perubahan Fase 5.1 dan 5.2 (belum di-commit; 5.2 menambah `src/siram/generation/{entities,probe}.py`, `tests/test_adaptive_p52.py`, `notebooks/colab/04_Phase5_2_Adaptive_Calibration.ipynb`, dan mengubah `adaptive/nli/rag/runner/config.py`, `cli.py`, `tests/test_{b4_adaptive,colab_notebook}.py`): `src/siram/generation/nli.py` (baru), `src/siram/eval/claim_judge.py` (baru), `src/siram/{cli,config}.py`, `src/siram/generation/{adaptive,config,rag,runner,schema}.py`, `src/siram/eval/{answer_metrics,report_b0_b1}.py`, `tests/test_nli_p51.py` (baru), `tests/{test_b4_adaptive,test_eval_runner_fixes,test_colab_notebook}.py`, `notebooks/colab/03_Phase5_Verifier_Judge.ipynb` (baru), `docs/masalah_dan_solusi.md`, `AGENTS.md`. Tes terakhir: 433 lulus, 2 dilewati. Dokumen di luar git (kirim terpisah): `DESAIN_EKSPERIMEN_COLAB_PRO.md`, `AUDIT_LENGKAP_PROJEK_SIRAM.md`, berkas ini. Paket Colab terbaru: `colab_update_p5/` (di luar git).

## 11. Risiko dan ketidakpastian yang diketahui

- Penilai bisa membaca "Naive RAG" sebagai B2 tanpa few-shot (B2 mewarisi prompt B1 agar delta B1→B2 hanya efek retrieval); catat sebagai ADR.
- Sampel dev kecil (16 query; 4 unanswerable): selisih antar-konfigurasi di dev bukan bukti statistik. Pilih konfigurasi dengan jujur dan laporkan semua varian screening.
- Hanya 4 contoh few-shot dari 16 query train: sensitif terhadap pilihan contoh; rencanakan cek sensitivitas di dev dengan set alternatif.
- Awalan few-shot B2 ±3,8 rb token dan prompt total ±8 rb: biaya per item tinggi (repair 2 sampai 3 panggilan); tuas: `context_top_k`, buang distraktor few-shot (±1.140 token; **harus dicek dulu di dev**), tetapi **`top_k` baru diputuskan oleh A7**.
- Serving lokal bukan sistem yang dievaluasi di Colab: kuantisasi dan decoding berbeda; wajib diukur dan dilaporkan terpisah (langkah 8.5).
- Dua akun Google dan folder Drive berstatus "siapa pun dengan tautan": pertimbangkan membatasi akses (korpus 332 MB, bersih PII).
- Efek `unsupported_claim` belum bisa diukur sampai penilai NLI ada.

## 12. Glosarium singkat

- **B0–B6, A1–A7:** konfigurasi dan ablasi di §1. **Preset:** konfigurasi retrieval resmi tiap B (`generation/config.py`). **Run:** tiga run inferensi (seed 42/43/44) untuk konfigurasi tanpa training; B5 = tiga adapter × satu run.
- **G1–G10:** gerbang Go/No-Go sebelum menyentuh test (desain §11).
- **Index Gate:** `scripts/index_gate.py`, 7 pemeriksaan per koleksi Qdrant.
- **OOD:** query yang dokumen utamanya dari FEB, FH, atau FMIPA (tidak dilihat B5 saat training).
- **`gold_scope`:** field `filters` di benchmark (kunci jawaban; dilarang untuk retrieval).
- **Composite_Task_Score:** F1 untuk answerable; 1,0 bila abstain benar, 0,0 bila tidak, untuk unanswerable.
