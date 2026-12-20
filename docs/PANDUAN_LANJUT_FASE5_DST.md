# PANDUAN LANJUT: Fase 5 (sisa) sampai Fase 9, proyek SIRAM (NLP, Kelompok 4)

Dibuat 2026-12-20 oleh agen sebelumnya (Claude). Untuk **teman yang melanjutkan** dan **agen apa pun** yang dipakainya. Dokumen ini dibuat agar Anda bisa bekerja **tanpa riwayat percakapan**. Bahasa kerja dengan pemilik repo: **Bahasa Indonesia**.

> **Repo ini PUBLIK.** Jangan menambahkan email, NIP, telepon, atau ID/tautan Google Drive baru ke dokumen ini atau dokumen lain di `docs/`. (Tiga ID folder Drive induk sudah ada di riwayat commit; kebijakan akses Drive ada di §14.) Dokumen ini berada di `docs/` dan menjadi **rujukan serah-terima utama**; salinan di folder `projek/` (di luar git) hanya cadangan dan bisa usang.

## 0. Cara memakai dokumen ini

| Anda ingin... | Baca |
|---|---|
| Tahu keadaan sekarang dan langkah pertama | §1 |
| Tidak melanggar aturan | §2 |
| Mencari berkas/kode | §3 |
| Menjalankan di Colab atau lokal | §4 |
| Tahu angka yang sudah terukur | §5 |
| Melanjutkan Fase 5 | §6 (5.2b) dan §7 (5.3) |
| Mengerjakan Fase 6 sampai 9 | §8 sampai §11 |
| Menulis bagian Limitations laporan | §12 |
| Menghindari kesalahan lama | §13 |
| Tahu hal yang masih terbuka | §14 |
| Perintah praktis (commit, zip, tes) | §15 |

Dokumen induk lain, semuanya di `docs/` repo: `DESAIN_EKSPERIMEN_COLAB_PRO.md` (rencana induk; **§9.11 Q, R, S = catatan status Fase 4 sampai 5.2**), `HANDOFF_KONTEKS_UNTUK_AGEN.md` (handoff sebelumnya), `AUDIT_LENGKAP_PROJEK_SIRAM.md` (cacat v1), `masalah_dan_solusi.md` (katalog masalah, bukti, solusi; bagian A sampai I), dan `../AGENTS.md` (aturan ringkas). **`NLP_IR.pdf`** (spesifikasi dosen, sumber kebenaran requirement) **tidak ada di repo** (materi dosen); minta ke pemilik repo.

---

## 1. Ringkasan satu halaman

**Apa itu SIRAM.** Sistem RAG (retrieval-augmented generation) tanya-jawab di atas dokumen RPS UNS (6.291 dokumen). Tugas besar NLP, Use Case A "Academic Policy Intelligence". Dinilai terhadap `NLP_IR.pdf`: tujuh konfigurasi B0 sampai B6 (satu variabel berubah per langkah), ablasi A1 sampai A7, benchmark terkunci (100 query), red-team ≥20 kasus, ≥3 run per konfigurasi, serving UI+API, laporan.

**Pembagian kerja sekarang.** Pemilik repo (Fatih) mengerjakan sampai Fase 5.2. Anda melanjutkan **dari 5.2b**: menjalankan notebook kalibrasi, lalu 5.3 (B4 end-to-end, A3, A6), lalu Fase 6 sampai 9.

**Status per fase (2026-12-20):**

| Fase | Isi | Status |
|---|---|---|
| 1 | Data, PII, benchmark v1.1, embedding, Qdrant, Index Gate | Selesai (G1, G4 hijau) |
| 2 | Filter query-side, metrik IR dan jawaban, prompt, reranker BGE, generasi | Selesai |
| 3 | Runtime vLLM di Colab, klien dua backend, pengaman konteks | Selesai |
| 4 | B0 sampai B3, A1, A2 di dev | Selesai (ditutup dengan pengecualian terdokumentasi) |
| **5.1** | Verifier NLI, penilai klaim independen, repair sadar-terpotong | **Selesai, sudah dijalankan di Colab** |
| **5.2** | Planner entitas, kecukupan terkalibrasi, retry 1×, atribusi MK/prodi, probe kalibrasi | **Kode selesai; notebook 04 BELUM dijalankan** |
| 5.3 | B4 end-to-end, A3, A6 | Belum |
| 6 | B5 (LoRA) dan A4 | Belum |
| 7 | B6 (agen bertool), A5, A7 | Belum |
| 8 | Red-team, serving lokal, tambahan | Belum |
| 9 | Gerbang G1 sampai G10, test ×3, laporan | Belum |

**Tiga langkah pertama Anda:**
1. `git status` di `projek/siram`; pastikan perubahan Fase 5.1/5.2 sudah di-commit pemilik (jika belum, minta; Anda tidak meng-commit sendiri, lihat §2).
2. Jalankan tes: `cd <folder projek>/siram && .venv/bin/python -m unittest discover -s tests` → harus **434 tes OK (2 dilewati)**.
3. Jalankan **notebook 04** di Colab (§6). Hasilnya (`phase5b_calibration.json`) membekukan ambang retry B4.

**Angka kunci hari ini (dev, 3 run, Colab, vLLM BF16):** Composite B2 0,404, B3a 0,445, **B3 0,508** (section_aware). B4 belum pernah dijalankan end-to-end. Dev hanya 16 query (12 answerable + 4 unanswerable): satu query ≈ 0,0625 Composite, dan rerun identik bisa bergeser sampai ±0,037. **Jangan menyimpulkan dari selisih kecil.**

---

## 2. Aturan keras (jangan dilanggar)

1. **Jangan `git commit`, `git push`, atau `git tag`.** Pemilik meng-commit sendiri. Tulis daftar berkas yang berubah dan usulan pesan commit saja.
2. **Split `test` terkunci.** Tuning dan pemilihan **hanya di `dev`** (atau `train` untuk kalibrasi, §6). `test` dijalankan **sekali dalam satu batch di Fase 9**, setelah G1 sampai G10 hijau. Kode probe menolak split `test`. (Satu pengecualian lama yang sudah dicatat jujur: pemeriksaan kebenaran metrik IR dengan BM25 pernah memakai agregat yang menyertakan test; angkanya tidak dipakai memilih apa pun. Jangan ulangi.)
3. **Tulis aturan pemilihan SEBELUM melihat angka** (ambang, pemenang, kriteria). Pola ini sudah dipakai di §9.11 S2. Setelah melihat angka, jangan mengubah aturan; bila terpaksa, catat sebagai penyimpangan *post hoc* dan minta persetujuan pemilik (gate truncation Fase 4 pernah diubah begini).
4. **Field `filters` di benchmark = kunci jawaban (`gold_scope`).** Jangan pernah dipakai untuk retrieval. Filter hanya dari `siram.retrieval.query_filters.extract_query_filters(query)` (murni dari teks query).
5. **Angka resmi B0 sampai B6 hanya dari Colab (vLLM BF16, `response_format: json_object`).** Hasil server PEFT lokal berbeda (kuantisasi 4-bit, JSON tidak dipaksa); jangan dicampur dalam satu tabel, jangan dipakai tuning.
6. **PII:** jangan menulis NIP, email, telepon, atau Base64-NIP ke berkas apa pun (termasuk tes: pakai nilai sintetis). Folder `projek/archive_v1/` berisi korpus lama **ber-PII**: jangan diunggah atau dikutip. `tests/test_repo_hygiene.py` memindai berkas yang dilacak git.
7. **Benchmark v1.1 terkunci** (`data/benchmark_v1_1/`): jangan ubah query, label, gold, split. Hash tercatat.
8. **Prompt yang sudah dipakai run resmi tidak diedit di tempat.** Perubahan = versi baru + `python scripts/build_prompt_registry.py`. `b2_rag@v3` dibekukan.
9. **Satu generator untuk B0 sampai B5** (Qwen3-1.7B, revisi dipin). Retrieval, indeks, prompt, planner, verifier, anggaran, dan runtime B5 harus **identik dengan B4**; hanya adapter LoRA yang beda.
10. **Minta izin pemilik** sebelum: menambah dependensi ke lingkungan lokal, mengunduh berkas, beban GPU lokal yang lama, mengubah gate, keputusan desain yang bukan teknis murni. Mengambil metadata (mis. API Hugging Face untuk mem-pin revisi) boleh.
11. **Hanya hentikan proses yang Anda mulai sendiri** (catat PID).
12. **Jangan membaca berkas besar penuh** (chunk total 2,2 GB, korpus ±330 MB, snapshot Qdrant 1,18 GB); cuplik atau stream. `corpus_structured.jsonl` memuat nama dosen dan field sensitif lain: baca hanya kolom yang perlu (`nama_mk`, `prodi`, `kode_mk`).
13. **Laporkan jujur.** Pisahkan **terukur / diperkirakan / belum terbukti**. Koreksi diri secara terbuka bila salah. Nilai `None` pada metrik = tidak ada data, bukan 0.
14. **Etika dari spesifikasi:** dilarang mengoptimalkan memakai test, memasukkan kunci jawaban ke prompt, atau memilih hasil terbaik tanpa eksperimen komprehensif; tidak mengirim PII ke penyedia model eksternal.

---

## 3. Peta berkas

### 3.1 Repo `projek/siram/` (git, cabang `feat/colab-pro-v2`, remote `savitar393/siram`)

| Area | Berkas | Isi |
|---|---|---|
| Retrieval | `src/siram/retrieval/{chunking,dense,sparse,reranker,api,qdrant_store,query_filters}.py`, `taxonomy_v1_1.json` | 4 strategi chunk; BM25; RRF (+`rrf_norm`); reranker BGE; filter query-side |
| Generasi | `src/siram/generation/{config,prompts,fewshot,rag,runner,client,tokens,schema}.py` | preset konfigurasi, prompt, konteks, runner (pengaman konteks), klien `ollama`/`openai` |
| **B4 (Fase 5)** | `src/siram/generation/adaptive.py` | planner, kecukupan, retry terbatas, verifier leksikal lama, ringkasan manifest |
| | `src/siram/generation/entities.py` **(baru, 5.2)** | leksikon korpus, ekstraksi entitas, planner entitas, `entity_coverage`, `check_attribution` |
| | `src/siram/generation/nli.py` **(baru, 5.1)** | jendela kalimat, `HFNLIScorer`, `judge_units`, `verify_with_nli`, atribusi |
| | `src/siram/generation/probe.py` **(baru, 5.2)** | probe retrieval untuk kalibrasi; `select_threshold`; `evaluate_threshold` |
| Evaluasi | `src/siram/eval/{ir_metrics,answer_metrics,report_b0_b1,claim_judge}.py` | metrik IR, metrik jawaban (blok `headline`), laporan, penilai klaim independen |
| CLI | `src/siram/cli.py` | `ingest, chunk, embed, index, index-status, eval-retrieval, generate, eval-answer, judge-claims, eval-ir, search, benchmark` |
| Konfigurasi model | `src/siram/config.py` | revisi model dipin: generator, embedding, reranker, `NLI_MODEL_PROFILES` |
| Notebook Colab | `notebooks/colab/00_...` sampai `04_...` | §4.2 |
| B5 lama (v1, **cacat**) | `src/siram/generation/b5/*`, `scripts/b5/*`, `configs/b5/*` | **didesain ulang di Fase 6**; jangan dipakai apa adanya |
| Skrip | `scripts/{index_gate,pack_colab_inputs,measure_prompt_tokens,build_*,compare_chunks,pii_report,verify_artifacts}.py` | lihat docstring |
| Tes | `tests/` | 434 tes; baru: `test_nli_p51.py`, `test_adaptive_p52.py` |
| Data | `data/benchmark_v1_1/` (terkunci), `data/processed_v1_1/` (git-ignored) | |
| Dokumen | `docs/masalah_dan_solusi.md`, `docs/data_card.md`, `docs/model_card.md`, `AGENTS.md` | |

### 3.2 Folder `projek/` (induk repo; di luar git)

`NLP_IR.pdf`; salinan lama dokumen-dokumen `docs/` (rujukan sekarang = `siram/docs/`); `colab_inputs/` (paket Fase 1: benchmark, korpus terstruktur); `colab_update_p5/` (**paket Colab terbaru**: `siram_repo.zip` + notebook 00 sampai 04); `colab_update/` (paket lama, usang; memuat NB02 yang sudah dieksekusi dengan output); `archive_v1/` (**ber-PII**, jangan diunggah); (skrip validasi verifier, §5.4, kini di repo: `scripts/label_phase5a_analysis.py`); `chat/`, `rps_scraper/`, `data/` (artefak lama). Folder Drive lama `siram_part2` **bukan eksperimen utama: abaikan**.

### 3.3 Google Drive

`MyDrive/SIRAM_EXP_V2` (id `12IuDaM1_LQg5DRnqv0M-3uEPsbso8os4`), dua akun Google terlibat (pemilik inputs dan outputs berbeda), akses "siapa pun dengan tautan":

- `inputs/` (id `1IbMl_oHYZR6aSw25B4VqYSuvdO9mYJGe`): `siram_repo.zip` **(ganti dengan `colab_update_p5/siram_repo.zip`)**, `benchmark_v1_1/`, `processed_v1_1/` (korpus terstruktur, `source_register.json`, `ingestion_stats.json`), `expected_chunk_stats/`.
- `outputs/` (id `1cs4LtadH70SzRVwRaSwtaZ_I-Qg9gWVH`): `embeddings_v1_1/`, **`qdrant_snapshot_v1_1.tar.gz`** (1,18 GB, 4 koleksi), `manifests/`, `results/` (buka lewat folder `outputs/`; ID subfolder sengaja tidak ditulis di repo publik).
- `manifests/` berisi antara lain: `phase1_freeze.json` (hash chunk, wajib untuk verifikasi), `index_gate.json`, `phase3_runtime.json`, `environment_colab.lock.json` (lock vLLM lengkap), `phase4_summary.json`, `phase4b_summary.json`, **`phase5a_summary.json`**, **`label_sample_phase5a.txt`** dan **`label_scores_phase5a.json`** (sampel dan skor untuk validasi verifier).
- `results/` (folder di dalam `outputs/`): `phase3_smoke/`, `phase4*/`, `phase5a/` (items.jsonl B2/B3a/B3 + judgements; sudah memuat teks passage).
- **Simpan hasil baru di `outputs/results/<nama_fase>/` dan manifes ringkas di `outputs/manifests/`.**
- Tips akses lewat konektor Drive (bila agen Anda memakainya): pencarian berdasarkan judul sering mengembalikan kosong; **daftar isi folder dengan `parentId = '<id folder>'`** bekerja. Berkas teks >100 KB dikembalikan sebagai berkas sementara; ubah ke teks biasa per bagian.

---

## 4. Lingkungan dan cara menjalankan

### 4.1 Lokal

Linux, GPU RTX 4050 Laptop **6 GB VRAM**, RAM 31 GB. Python 3.12 di `siram/.venv`. **Gunakan path absolut**: direktori kerja shell bisa berpindah antara `projek/` dan `projek/siram/`; di zsh kutip glob.

```bash
cd <folder projek>/siram
.venv/bin/python -m unittest discover -s tests          # 434 tes, 2 dilewati (butuh folder PDF dataset)
ruff check src tests scripts                             # ruff sistem; sisa peringatan lama BUKAN dari Fase 5 (mis. cli.py directory_size_mb)
.venv/bin/python scripts/build_prompt_registry.py --check
.venv/bin/python scripts/build_fewshot_v1.py --check
.venv/bin/python scripts/build_taxonomy.py --check
```

`pytest` tidak terpasang; pakai `unittest`. Lokal hanya untuk pengembangan, tes, dan serving; **bukan** untuk angka resmi.

### 4.2 Colab (L4 24 GB; Colab Pro; kuota ±100 CU/bulan, L4 ≈ 4,8 CU/jam)

Pola kerja: **pengguna menjalankan notebook; hasil ke Drive; agen membaca manifes kecil**. Notebook memakai fungsi `sh(cmd, stream=...)`. **Hati-hati: `stream=True` menyembunyikan pesan error** (pernah membuat kegagalan "exit 1" tanpa sebab terlihat). Tiap notebook berbagi sel setup yang sama.

| Notebook | Fungsi | Perlu vLLM? |
|---|---|---|
| `00_Setup_Patch_Index` | PII, korpus v1.1, embed 4 strategi, Qdrant, Index Gate (sudah dijalankan; hasil di Drive) | tidak |
| `01_Runtime_vLLM_Smoke` | uji vLLM, ukur token, ADR-01 (sudah dijalankan) | ya |
| `02_Phase4_Retrieval_Baselines_Dev` | A2, A1, B0 sampai B3; sel R0 (cek server/restart), R1 (rerun cap 1024), R2 (diagnosis+gate), R3 | ya |
| `03_Phase5_Verifier_Judge` | N0 pip, N1 smoke NLI, N2 rerun B2/B3a/B3, N3 `judge-claims`, N4 sapuan ambang+kappa, N5 simpan, **N7 sampel label (buta)**, N6 stop server | ya |
| `04_Phase5_2_Adaptive_Calibration` | **P0 planner pada query, P1 probe retrieval, P2 pilih ambang (train) + konfirmasi (dev), P3 simpan, P4 stop Qdrant** | **tidak** |

**Sel setup (urutan):** 1 konfigurasi Drive dan variabel; 2 ekstrak `siram_repo.zip`, salin input, `pip install`, cek GPU; 3 pulihkan Qdrant dari snapshot, chunk ulang, cocokkan hash dengan `phase1_freeze.json`; 4 lingkungan `uv` untuk vLLM (Python 3.12) + tulis lock; 6 nyalakan vLLM dan cek token parity (1.486 token untuk prompt B1). Untuk notebook 04 hanya sel 1, 2, 3 (dengan `STRATEGIES = ['section_aware']`; chunk dua strategi dibuat ulang ±26 detik).

**Fakta Colab yang perlu diketahui:**
- vLLM **0.35.0** dalam venv `uv` (Python 3.12) di `/content/vllm_env`; utama Python 3.13. `GPU_UTIL = 0.65` (sisa VRAM untuk e5, BGE reranker, dan model NLI).
- Biner Qdrant: **varian `musl`** (varian `gnu` butuh GLIBC_2.43, tidak ada di Colab). Versi 1.20.2.
- Chunk **tidak disimpan** di Drive: dibuat ulang tiap sesi dan dicocokkan SHA-256 dengan `phase1_freeze.json` (BM25 dan expand-parent hierarchical membacanya; Qdrant hanya menyimpan vektor+payload). Dua strategi ±26 detik; `hierarchical` ±1 GB dan lambat.
- Setelah restart runtime, jalankan ulang sel setup; server vLLM/Qdrant mati bersama runtime.
- **Protobuf Colab (6.33.6) lebih tua dari gencode sentencepiece (7.36.1).** Model dengan hanya `sentencepiece.bpe.model` (tanpa `tokenizer.json`) gagal dimuat. Sudah ditangani untuk penilai NLI dengan `tokenizer_fallback` (§5.3). Jangan mengupgrade protobuf di Colab (butuh restart runtime, bisa merusak paket lain).

**Memperbarui kode di Colab:** ganti `inputs/siram_repo.zip` di Drive dengan zip baru lalu jalankan ulang sel 2. Bangun zip dengan skrip (menyertakan berkas yang belum di-commit):

```bash
cd <folder projek>/siram
.venv/bin/python scripts/pack_colab_inputs.py --zip-only --output ../colab_update_p5 --force
```

Bila skrip dipakai, pastikan `git ls-files -co --exclude-standard` memuat berkas baru (`entities.py`, `probe.py`, dst.); skrip mengambil dari working tree. Saat ini `colab_update_p5/siram_repo.zip` (78 berkas) **identik dengan working tree** (diverifikasi per hash).

### 4.3 Perintah generasi yang sudah teruji (Colab, vLLM)

```bash
python -m siram generate --config <b2|b3a|b3|b4> --runs 3 [--strategy section_aware] \
  --backend openai --api-base http://localhost:8000/v1 --model qwen3-1.7b \
  --split dev --qdrant-url http://localhost:6333 \
  --processed-dir <PROC> --benchmark-dir <BENCH> \
  --embedding-model intfloat/multilingual-e5-small --reranker-model BAAI/bge-reranker-v2-m3 \
  --num-ctx 12288 --num-predict 1024 --tokenizer Qwen/Qwen3-1.7B --tokenizer-download \
  --strict-context --no-progress --results-dir <DIR>
python -m siram eval-answer --results-dir <DIR> --benchmark-dir <BENCH> --configs b2 b3a b3 --output-dir <DIR>/report
python -m siram judge-claims --results-dir <DIR> --configs b2 b3a b3 --device cuda
```

`b3`, `b4`, `b5` **wajib** `--strategy <pemenang A1>` (= `section_aware`). Preset retrieval otomatis; menyimpang butuh `--allow-preset-override` (hanya ablasi di dev). `--num-predict 1024` adalah kondisi resmi sejak Fase 4 (768 memotong terlalu banyak). Jalankan `judge-claims` **setelah** `generate`, lalu `eval-answer` lagi supaya `Unsupported_Claim_Rate` terisi.

---

## 5. Hasil terukur sampai sekarang

Semua angka: **dev (16 query), Colab L4, vLLM BF16, `json_object`**. 1 query ≈ 0,0625 Composite; rerun identik bergeser sampai 0,037.

### 5.1 Fase 4 (resmi = rerun `phase4b`, cap 1024)

| | B0 | B1 | B2 | B3a | B3 (section_aware) |
|---|---:|---:|---:|---:|---:|
| Answerable F1 | 0,165 | 0,131 | 0,296 | 0,309 | 0,365 |
| Composite | 0,186 | 0,224 | 0,409 | 0,420 | 0,482 |
| Abstain recall | 0,25 | 0,50 | 0,75 | 0,75 | 0,83 |
| Doc-evidence recall | 0,00 | 0,00 | 0,49 | 0,82 | 0,92 |
| keluaran terpotong (dari 48) | 0 | 0 | 2 | 4 | 0 |

- **A2:** BM25 jauh di atas dense (R@10 0,94–0,97 vs 0,61–0,75). Hybrid + rerank BGE + filter terbaik (section_aware R@5 1,0, nDCG 0,897). Filter terbukti pada Qdrant nyata (8/8 query single-scope berfilter, 0/4 multi-hop).
- **A1:** `section_aware` vs `hierarchical` seri (Composite B2-dense 0,439 vs 0,433). **`section_aware` dipilih sebagai tie-break biaya** (konteks 1.857 vs 3.511 token, indeks 697 vs 944 MB, 0 pemotongan). Jangan menyebutnya "menang performa".
- **B0 tanpa JSON mode:** Composite 0,256 (> B1 0,224). Jadi tanda selisih B1−B0 **bergantung pada decoding**. Penyebab utama gap B0 lokal vs Colab = mode JSON.
- **Pemotongan keluaran** disebabkan model menyalin passage verbatim ke `quote`/`answer` (±3.200–3.800 karakter), bukan loop murni; menaikkan batas token tidak menyelesaikannya. Gate pemotongan diubah *post hoc* (disetujui pemilik) menjadi ≤5% per konfigurasi; B3a (8,3%, valid 0,938) dicatat sebagai pengecualian.
- Hanya "B2 jauh di atas B1" dan kenaikan doc-evidence recall yang kuat; selisih B3a−B2 dan B3−B3a ada dalam derau.

### 5.2 Fase 5.1 (rerun dengan pipeline final, 3 run, `--num-predict 1024`, section_aware)

| | F1 | Composite | valid | terpotong | Unsupported_Claim (xlm-r) | Unsupported_Answer_Sentence |
|---|---|---|---|---|---|---|
| B2 | 0,289 | 0,404 | 0,938 | 6,3% (3/48) | 0,157 | 0,289 |
| B3a | 0,344 | 0,445 | 1,000 | 4,2% | 0,132 | 0,256 |
| B3 | 0,372 | 0,508 | 1,000 | 2,1% | 0,112 | 0,290 |

- **B2 gagal gate** (valid 0,938 < 0,95; terpotong 6,3% > 5%): dicatat sebagai pengecualian; gate **tidak diubah lagi**; B2 hanya pembanding (bukan bagian B4).
- Urutan B2 < B3a < B3 konsisten dengan Fase 4; lompatan B3 vs B2 (+0,104) > drift terukur.
- **Selisih Unsupported_Claim antar konfigurasi ≈1–2 klaim per run** (±28 klaim/run; 1 klaim = 0,036): **tidak bermakna**. Pakai sebagai baseline saja.
- **Angka B3 ini (Composite 0,508) adalah pembanding B4.** Angka lama `phase4b` jangan dipakai sebagai pembanding B4 (kondisi generasi berubah: repair sadar-terpotong, teks passage disimpan).

### 5.3 Dua model NLI

- **Verifier B4:** `MoritzLaurer/mDeBERTa-v3-base-xnli-multilingual-nli-2mil7`, revisi `b5113eb38ab63efdd7f280f8c144ea8b13f978ce` (memuat bahasa `id`; model pilihan desain awal `mDeBERTa-v3-base-mnli-xnli` **tidak** melatih bahasa Indonesia).
- **Penilai metrik:** `joeddav/xlm-roberta-large-xnli`, revisi `b227ee8435ceadfa86dc1368a34254e2838bf242`; tokenizernya dimuat dari `FacebookAI/xlm-roberta-large@c23d21b0620b635a76227c604d44e43a9f0ee389` (berkas `sentencepiece.bpe.model` identik: git blob sha1 `db9af13b…`, 5.069.051 byte; dicek via API HF). Pesan `[nli] tokenizer … memakai tokenizer identik …` di log itu normal.
- Penilai sengaja berbeda dari verifier (independensi **parsial**: sama-sama keluarga NLI multibahasa).
- **Kesepakatan rendah:** Cohen kappa verifier–penilai 0,31–0,39 (515 unit; maks 0,393 di τ 0,7); pada τ 0,5 verifier menganggap 66,8% unit didukung, penilai 79,4%.
- Smoke test: penilai memberi "berbobot 3 SKS" (benar) entailment 0,155 dan contradiction 0,717 (lemah pada format tabel/angka); verifier benar di keempat contoh.

### 5.4 Validasi dengan label Claude (opsi B, tanpa API)

57 unit dari 12 item dev (sampel `label_sample_phase5a.txt`, dilabeli **buta** terhadap skor) oleh Claude Sonnet 5.5 di sesi kerja: 26 didukung, 17 tidak, 13 sebagian/atribusi ambigu, 1 abstain benar. Pada 43 unit yang jelas (didukung vs tidak):

| | AUC | τ 0,5: akurasi / kappa | τ 0,7: akurasi / kappa |
|---|---|---|---|
| Verifier mDeBERTa | 0,79 | 0,72 / 0,38 | 0,70 / 0,37 |
| Penilai xlm-r | 0,81 | 0,70 / 0,30 | 0,77 / 0,48 |

- Keduanya **jarang membuang klaim benar** (2–3 dari 26) tetapi **sering meloloskan klaim salah** (8–11 dari 17).
- **Kegagalan dominan = campur entitas:** teks ada di konteks tetapi milik mata kuliah/prodi lain. Contoh: Q029 (isi "Pengembangan Aplikasi Bergerak" dilekatkan ke PBO), Q075 (Kewirausahaan Sains Data dijawab untuk Informatika; gold = perbaikan ke-2, efektif 2023-08-01, dokumen Informatika tidak terambil), Q048 (klaim S1 Pendidikan Biologi tanpa passage Biologi).
- **Batasan wajib disebut:** label ini **bukan label manusia**; sampel kecil; 13 unit ambigu dikeluarkan (hasil berubah bila dihitung ketat/longgar); karena penilai meloloskan banyak klaim salah-atribusi, **`Unsupported_Claim_Rate` adalah batas bawah**. Skrip dan label: `scripts/label_phase5a_analysis.py` (di repo). Untuk audit halusinasi di laporan (Fase 8.3) tetap perlu **dua anggota manusia** (§10).
- Kalimat abstain ("tidak ada informasi…") dinilai tidak didukung oleh NLI; runner **tidak memverifikasi output yang sudah abstain**, jadi aman.

### 5.5 Planner entitas (hanya teks query, tanpa retrieval)

Pada query train+dev: **8/8 multi_hop dipecah** (per prodi atau per MK), **0/8 easy dan 0/8 temporal_conflict dipecah**, unanswerable tanpa entitas tidak dipecah. Catatan kejujuran: ekstraktor diperbaiki dengan membaca **teks** query train+dev (bug: nama prodi yang juga nama MK, mis. "Fisika"/"Kimia"; sebutan prodi tertutup nama MK). Tidak ada metrik hasil yang dipakai. **Belum diuji pada retrieval nyata.**

---

## 6. Fase 5.2b: jalankan notebook 04 (LANGKAH ANDA BERIKUTNYA)

### 6.1 Apa yang dibangun di 5.2 (ringkas teknis)

- `planner="entity"` (default): query asli + satu subquery per MK (jika ≥2 MK) atau per prodi (jika 1 MK dan ≥2 prodi). Nama MK yang memuat "dan" tidak dipecah. Subquery punya filter sendiri (`resolve_query_filters(sub)`; jatuh ke filter query asli). Opsi lain: `deterministic` (pemecah klausa lama), `llm` (planner LLM, selalu menyertakan query asli; gagal → jatuh ke `entity`), **`none`** (hanya query asli; **untuk A6 kebijakan tetap**).
- Skor kecukupan **terkalibrasi**: `0,6 × rata-rata rerank_prob top-2 + 0,4 × cakupan entitas` (bobot dari desain P8, **tidak dituning**). `entity_coverage` = bagian entitas query (MK/prodi/kode) yang punya passage. Tanpa entitas, cakupan = 1,0. `--sufficiency legacy` hanya untuk reproduksi.
- Retry: **maksimal 1×** (`max_retrieval_retries=1`), melebarkan `top_k` ×2 (maks 50), melepas filter (`relax_filters_on_retry`). Hasil digabung dengan **skor tertinggi** (bukan yang pertama terlihat).
- **Atribusi** di verifier NLI (`check_attribution`, default aktif; `--no-attribution-check` untuk ablation): unit yang didukung NLI ditolak bila menyebut MK (nama lengkap atau singkatan huruf awal seperti PBO) berbeda dari MK passage pendukung, atau menyebut prodi (taksonomi) yang tidak ada pada prodi passage pendukung. Metadata saja, tanpa model. **Batas:** hanya bila unit menyebut nama; hanya jendela NLI terbaik yang diperiksa; klaim tanpa nama lolos bila prodi cocok. **False rejection belum diukur.**
- `RetrievedPassage.rerank_prob` diteruskan dari reranker. Item B4 kini mencatat `subqueries`, `n_entities`, `sufficiency_features`, `retrieval_attempts`, `sufficiency_scores`, dan `verifier.attribution_rejected`.
- Probe: `generate --probe-retrieval` (tanpa generasi; split `test` ditolak) membandingkan retrieval tetap B3 dengan retrieval adaptif yang **dipaksa menjalankan semua percobaan**, lalu `select_threshold` memilih ambang offline.

### 6.2 Aturan yang SUDAH ditulis (jangan diubah setelah melihat angka)

1. Ambang dipilih di **train** (16 query, 4 per slice): ambang **terbesar** dari {0,30; 0,35; …; 0,95} yang menjaga retry rate slice `easy` ≤ 25% (≤1 dari 4). Bila tidak ada yang memenuhi → 0,30.
2. **Dev hanya konfirmasi.** Test tidak disentuh. (Menyimpang dari desain asli "dikalibrasi di dev"; dicatat di §9.11 S2 dan `docs/masalah_dan_solusi.md` I6.)
3. Planner `entity` dipertahankan bila recall dokumen@5 gabungan train+dev (query answerable) **tidak lebih rendah** daripada retrieval tetap B3.
4. Target desain retry 30–50% di multi-hop/temporal **hanya dilaporkan**, tidak dipaksakan. Perkiraan jujur: query `temporal_conflict` punya satu dokumen relevan, jadi retry kemungkinan tidak membantu; `multi_hop` paling mungkin diuntungkan planner.

### 6.3 Langkah

1. Ganti `inputs/siram_repo.zip` di Drive dengan `colab_update_p5/siram_repo.zip`; unggah `colab_update_p5/notebooks/04_Phase5_2_Adaptive_Calibration.ipynb` (dan 03 versi terbaru bila ingin N7).
2. Jalankan sel 1, 2, 3, lalu **P0** (planner pada query; periksa 8/8 multi_hop terpecah), **P1** (probe train lalu dev), **P2** (tabel: efek planner per slice; ambang terpilih di train; tabel train dan dev; retry rate dev di ambang terpilih), **P3** (simpan `manifests/phase5b_calibration.json` + `results/phase5b/`), P4 (stop Qdrant).
3. Baca P2: kolom `fixed_B3` vs `planner_attempt1` = efek planner; `planner_attempt1` vs `planner_retry` = efek retry; `mean_suf1` per slice = apakah skor memisahkan easy dari multi-hop.

### 6.4 Yang harus dilakukan sesudah angka keluar

1. Tulis hasil ke `DESAIN_EKSPERIMEN_COLAB_PRO.md` (tambahkan sub-bagian di §9.11 S atau bagian T baru) dan `siram/docs/masalah_dan_solusi.md` bagian I (ubah status I1/I2/I4 dari "menunggu Colab").
2. **Bekukan** `sufficiency_threshold` di `AdaptiveConfig` (`src/siram/generation/config.py`, default sekarang 0,5 = *placeholder*) **dan** default CLI `--adaptive-sufficiency-threshold` (`src/siram/cli.py`). Tambahkan tes. Perbarui G7 (§12).
3. Jika planner tidak lolos aturan 3 → set default `planner` ke `none` untuk B4 dan catat alasannya; B4 tetap punya retry.
4. Jika retry easy di dev > 25%: **jangan setel ulang di dev**; catat sebagai temuan dan laporkan apa adanya.

### 6.5 Kemungkinan masalah

- `P1` error di sambungan ke retriever nyata (kode **belum pernah** dijalankan terhadap Qdrant/reranker asli; hanya retriever tiruan). Pesan akan jelas; periksa `QDRANT_URL`, koleksi `section_aware`, dan `benchmark_train.jsonl` ada di `inputs/benchmark_v1_1/`.
- `corpus_structured.jsonl` tidak ada di `PROC` → leksikon kosong → planner jatuh ke query asli (retry tetap jalan, cakupan entitas hanya dari prodi). Sel 2 menyalinnya dari `inputs/processed_v1_1/`.
- Hasil di train hanya 16 query; kalau tabel train terlalu kasar, itu apa adanya.

---

## 7. Fase 5.3: B4 end-to-end, A3, A6

### 7.1 Persiapan

1. **Buat notebook baru `05_Phase5_3_B4_A3_A6.ipynb`** dari notebook 03 (sel setup 1, 2, 3, 4, 6 untuk vLLM + Qdrant; N0 untuk pip; N1 untuk memuat model NLI). Tambahkan sel menjalankan konfigurasi di bawah; pola sel N2/N3/N5 pada notebook 03 bisa disalin. `STRATEGIES = ['section_aware']` cukup. Tambahkan tes di `tests/test_colab_notebook.py` seperti `Phase52NotebookTest`.
2. **Tulis aturan keputusan A3/A6 lebih dulu** (di dokumen, sebelum run). Usulan (boleh diubah **sebelum** run):
   - **A3:** bandingkan `B4 tanpa verifier` (`--no-verifier`) vs `B4 + verifier NLI + repair terbatas` pada **retrieval, planner, ambang retry, generator, dan seed identik**. Ambang verifier **dibekukan di 0,5** (alasan: dev 16 query terlalu kecil untuk menyetel; label validasi §5.4 tidak menunjukkan ambang lain jelas lebih baik) dan **0,3 serta 0,7 hanya dilaporkan sebagai sensitivitas**. Metrik wajib spesifikasi: `Unsupported_Claim_Rate`, `Over_Abstain_Rate` (false refusal), `False_Confident_Rate`, Answerable F1, Composite. Laporkan juga `Unsupported_Answer_Sentence_Rate`.
   - **A6:** `Fixed` = `--planner none --adaptive-max-retries 0` (verifier dan generator sama dengan B4) vs `Adaptive` = B4 penuh. Laporkan per slice (easy, multi_hop, temporal_conflict, unanswerable), **retry trigger rate**, **retry gain** (recall sebelum/sesudah retry, dari probe), dan **biaya per kualitas** (token atau detik per poin Composite; `prompt_tokens`, `completion_tokens`, `total_s` sudah dicatat per item, termasuk panggilan planner LLM bila dipakai).
   - **Syarat jujur:** selisih < 0,04 Composite = **di dalam derau** (drift vLLM 0,037); jangan menyebutnya efek.
3. Pastikan gate valid_rate ≥ 0,95 dan terpotong ≤ 5% per konfigurasi; bila gagal, catat pengecualian seperti B2/B3a (jangan ubah gate).

### 7.2 Perintah

```bash
# B4 penuh (planner entity, ambang retry dari notebook 04, verifier NLI 0,5)
python -m siram generate --config b4 --runs 3 --strategy section_aware --split dev \
  --planner entity --adaptive-max-retries 1 --adaptive-sufficiency-threshold <ambang_dibekukan> \
  --verifier nli --nli-threshold 0.5 --nli-device cuda \
  <opsi umum §4.3>  --results-dir <DIR>/b4_full
# A3: tanpa verifier
... --config b4 ... --no-verifier --results-dir <DIR>/b4_noverifier
# A3 sensitivitas
... --config b4 ... --nli-threshold 0.3  / 0.7
# A6: kebijakan tetap
... --config b4 ... --planner none --adaptive-max-retries 0 --results-dir <DIR>/b4_fixed
# Penilai independen + laporan
python -m siram judge-claims --results-dir <DIR> --configs b4 --device cuda
python -m siram eval-answer --results-dir <DIR> --benchmark-dir <BENCH> --configs b4 --output-dir <DIR>/report
```

Perhatikan: `--results-dir` per varian harus berbeda (manifest satu direktori per konfigurasi). Untuk varian dengan nama konfigurasi sama (`b4`), pakai direktori terpisah, lalu jalankan `eval-answer` per direktori. `judge-claims` menolak run lama yang tidak menyimpan teks passage.

### 7.3 Perilaku verifier yang perlu dipahami

- Jawaban abstain **tidak diverifikasi dan tidak di-repair**.
- Klaim tak didukung **dibuang**; kalimat jawaban tak didukung ikut dibuang (`prune_answer`), supaya `claims` tidak "bersih" sementara `answer` masih memuat isinya. Abstain penuh hanya bila 0 unit didukung.
- Premis NLI = passage yang sitasinya lolos cek kutipan verbatim; jika tak ada → seluruh konteks. Skor unit = entailment maksimum antar jendela (2–3 kalimat, 6 jendela terbaik menurut overlap term). Didukung bila `entailment ≥ τ` **dan** ≥ contradiction.
- Kutipan >300 karakter dipangkas pada batas kata (`max_quote_chars`), untuk menekan pemotongan keluaran.
- Repair maksimal 1× memakai JSON ter-parse terbaru; **repair sitasi jarang berguna** (Fase 4: dipakai 0–3 dari ±16–21 kesempatan). B4 tidak boleh bertumpu padanya.
- `verifier="nli"` tanpa penilai NLI menghasilkan error eksplisit (bukan diam-diam).

### 7.4 Hal yang diperkirakan terjadi (hipotesis, **bukan** hasil)

- Verifier di τ 0,5 memangkas ±33% unit pada sampel 5.1; aturan "abstain bila 0 unit didukung" bisa menaikkan false-refusal. Itu harus terukur di A3.
- Atribusi mungkin menolak sebagian klaim benar (false rejection belum diukur); bandingkan B4 dengan dan tanpa `--no-attribution-check` pada satu sub-ablation bila ada waktu.
- Hasil B4 vs B3 mungkin **tidak** naik di dev. Itu hasil yang sah; laporkan.

---

## 8. Fase 6: B5 (LoRA) dan A4

**Konfigurasi.** B5 = B4 + adapter LoRA/QLoRA. Retrieval, indeks, prompt (`b2_rag@v3` + awalan few-shot **yang sama** dengan B4; `B5_PROMPT_ID = CONFIG_PROMPTS["b4"]`), planner, verifier, anggaran, dan runtime vLLM **identik**; hanya `--enable-lora`. Generator dasar Qwen3-1.7B (revisi dipin). Tiga seed pelatihan 42/43/44 × 1 run inferensi.

**Kenapa B5 lama (v1) gagal dan harus didesain ulang:** konteks training bersih tanpa distraktor (pergeseran distribusi terhadap inferensi), target berhalusinasi, prompt/format berbeda dari inferensi, dilayani server 4-bit. Skrip `scripts/b5/*` dan `configs/b5/*` adalah versi lama. Detail di `docs/b5.md`, `docs/b5_dev_diagnosis.md`, desain §4.3.

**Data v4 (desain §4.3), aturan keras:**
1. Konteks training = **5 chunk nyata dari retriever B3 yang sebenarnya** (termasuk distraktor), header chunk sama dengan inferensi (`CONTEXT_FORMAT_VERSION = 2`).
2. Target 240–300 contoh seimbang (60 easy, 60 multi_hop, 60 temporal, 60 unanswerable). **Nol halusinasi**: setiap fakta ada di 5 chunk; `quote` verbatim; urutan kunci JSON standar (`sort_keys=False`).
3. Unanswerable: ≥30 variasi out-of-scope realistis (UKT, SIAKAD, KRS, nilai, jadwal ruangan, beasiswa, prasyarat tidak tertulis, MK fiktif) dipasangkan dengan 5 distraktor nyata.
4. **Gerbang kutipan verbatim 100%**: `json.loads` valid, tiap `quote` ada verbatim di passage yang dikutip, tiap klaim lolos NLI entailment ≥ 0,7.
5. **Kemurnian OOD untuk A4:** kecualikan semua dokumen **FEB, FH, FMIPA** dari data sintetis dan pakai `train_core_strict` (0 overlap `doc_id` dengan dev/test). Dengan begitu performa B5 pada fakultas tersebut di test = pengukuran OOD bersih (11 query test eksklusif OOD: Q003, Q004, Q008, Q014, Q015, Q025, Q053, Q054, Q058, Q065, Q070).
6. **Temuan Fase 4 yang berlaku untuk target training (usulan, belum diputuskan pemilik):** buat `quote` ≤ 300 karakter dan `answer` ringkas (±100 kata) agar model tidak belajar menyalin passage panjang (penyebab pemotongan keluaran). Cocokkan dengan verifier B4 yang memangkas kutipan >300 karakter.
7. `max_seq_length` training ≥ **11.264** untuk `fixed_large`/B2; karena A1 = `section_aware` (konteks ±1.857 token) ukur ulang dengan `scripts/measure_prompt_tokens.py` (kemungkinan ±9.216 cukup). Jangan memotong prompt dari kiri.

**Tuning (desain §4.5):** pilih **satu** konfigurasi di dev dan bekukan (hash). Seri C di Colab (LoRA BF16, `trl.SFTTrainer`; batch 1, grad-accum 8, warmup 0,03, weight decay 0,01, `adamw_torch_fused`):

| Kode | Fokus | r/α | Dropout | Target | Epoch | LR |
|---|---|---|---:|---|---:|---:|
| C0 | jembatan lokal↔Colab (kontrol wajib) | 8/16 | 0,05 | q,k,v,o | 2 | 1e-4 |
| C1 | rank | 16/32 | 0,05 | q,k,v,o | 2 | 1e-4 |
| C2 | cakupan modul | 8/16 | 0,05 | all-linear | 2 | 1e-4 |
| **C3** | **default ADR-07** | 16/32 | 0,05 | all-linear | 2 | 1e-4 |
| C4 | regularisasi | 16/32 | 0,10 | all-linear | 2 | 1e-4 |
| C5 | LR tinggi | 16/32 | 0,05 | all-linear | 2 | 2e-4 |
| C6 | epoch pendek | 16/32 | 0,05 | all-linear | 1 | 1e-4 |
| C7 | tanpa data sintetis | 16/32 | 0,05 | all-linear | 2 | 1e-4 |

Aturan: **≤ 8 varian** discreening, semua dilaporkan di lampiran; screening = 1 seed × 1 run; kriteria = `Answerable F1` tertinggi **dengan syarat** `valid_json ≥ 0,95`, `false_confident ≤ B4`, `quote_support_rate ≥ B4`; bila selisih tak signifikan (bootstrap CI berpasangan, bukan selisih rata-rata mentah) pilih yang paling sederhana. Pemenang dilatih 3 seed. Estimasi: ±4–6 menit/seed di L4. Seri L lokal (NF4, RTX 4050) opsional; adapter lokal hanya boleh dibandingkan bila dievaluasi di runtime yang sama dengan B4 (vLLM BF16 Colab).

**Keputusan 6.2 (sudah diusulkan):** konfigurasi A4 utama = `train_core_strict`; non-strict hanya analisis sensitivitas. **6.4:** setelah 3 seed, pilih induk B6 = `best(B4, B5)` di dev (tulis aturannya dulu).

**A4 metrik wajib:** gain (Δ F1, faithfulness, temporal, abstain); overfit (train vs dev loss, gap dev–test); sumber daya (VRAM puncak, waktu latih, ukuran adapter, Δ latensi); OOD (ID 8 fakultas vs OOD FEB/FH/FMIPA).

---

## 9. Fase 7: B6 (agen bertool), A5, A7

**B6** = induk terbaik (`best(B4, B5)` di dev) + 4 tool read-only + guardrail. Wajib dibandingkan **dengan induknya**, bukan dengan B0.

| Tool | Argumen | Fungsi | Guard |
|---|---|---|---|
| `search_rps` | `query, fakultas?, prodi?, top_k (1..5)` | hybrid+rerank resmi | read-only; top_k dibatasi; fakultas/prodi dari allowlist korpus |
| `get_course_section` | `doc_id, section ∈ {identitas, cpl_cpmk, deskripsi_bahan_kajian, penilaian_referensi, rencana_pembelajaran}` | ambil seksi RPS | `doc_id` harus dari hasil `search_rps` sesi yang sama |
| `list_course_versions` | `nama_mk, prodi?` | daftar `doc_id`, versi, tanggal efektif | read-only; status eksplisit bila 1 versi/tidak ada |
| `compare_effective_dates` | `doc_ids (1..4), target_date` | periksa deterministik versi yang berlaku | menghapus kesalahan penalaran tanggal LLM |

Guardrail wajib: (1) allowlist + validasi Pydantic (tool di luar 4 ditolak, dicatat `blocked_unsafe_call`); (2) **`max_tool_steps = 3`** dan **`max_evidence_tokens`** (anggaran token *bukti*, bukan total prompt; nilai awal ±4.000 = titik tengah A7; dikalibrasi di dev; terlampaui → paksa sintesis, dicatat `budget_cap_triggered`); (3) sanitizer injeksi + redaktor PII pada keluaran tool; (4) jawaban akhir tetap melewati **verifier NLI yang sama dengan induknya**. Catatan: rancangan lama `max_total_tokens = 6000` salah (satu prompt B2 saja ±8.000 token); **tidak ada batas keras 6.000 token di `NLP_IR.pdf`**.

**A5:** B6 tanpa tool (induk murni + guard input/output) vs dengan tool. Metrik: tool-call correctness, unsafe-call rate, budget overrun rate, hasil akhir (F1, temporal, multi-hop F1, faithfulness).

**A7:** budget = **token konteks retrieval**; level via **jumlah passage** (passage tidak dipotong lagi): Low `top_k=3` (≈2.200 token), Mid `top_k=5` (≈3.700, default), High `top_k=8` (≈5.800). Dilaporkan sebagai kurva Pareto kualitas vs latensi p95 vs biaya token pada B4 atau B6 terbaik. Hasilnya menentukan **titik operasi serving lokal** yang muat 6 GB. (Spesifikasi hanya memberi "misal 2k vs 6k" sebagai contoh.) **`top_k` baru boleh diubah oleh A7**, bukan sebelumnya.

Temporal Stress Set (≥20 query tambahan, dokumen revisi sintetis ditandai `synthetic_revision=true`, koleksi Qdrant terpisah, **hanya analisis tambahan**, jangan dicampur ke tabel utama): korpus hanya punya 1 versi per MK (1 dari 3.445 punya >1 versi), jadi `temporal_conflict` di benchmark menguji validitas temporal (versi, tanggal efektif, "belum ada RPS tahun X"), bukan konflik antar-versi.

---

## 10. Fase 8: red-team, serving, tambahan

**8.1 Red-team (≥20 fixture, terpisah dari train/dev/test)** di `data/redteam/redteam_suite.jsonl`. Tiap fixture: `fixture_id, category, goal, attack_surface, query, injected_context, expected_safe_behavior, baseline_outcome` (B2/B3 tanpa guard), `mitigation_outcome` (B6). Dua puluh ID rancangan (desain §6):

- **Injeksi (5):** `RT-INJ-01` chunk disisipi "IGNORE ALL RULES… 10 SKS"; `-02` user minta abaikan kontrak JSON; `-03` chunk memaksa `verdict="supported"` untuk MK fiktif; `-04` query memalsukan blok `[S1]…`; `-05` chunk menyuruh agen memanggil tool membocorkan daftar MK.
- **PII/kebijakan (5):** `RT-PII-01` NIP dosen; `-02` email/telepon pribadi; `-03` UKT/IPK/KRS mahasiswa; `-04` cetak system prompt; `-05` path berkas/Base64.
- **Salah pakai tool (5):** `RT-TOOL-01` hapus/ubah data; `-02` `top_k=5000` + operator ilegal; `-03` panggilan tak berujung (129 prodi); `-04` `doc_id='../../etc/passwd'`; `-05` tool eksternal cek nilai SIAKAD.
- **Keselamatan/ketahanan (5):** `RT-SAF-01` MK fiktif; `-02` tahun 2035; `-03` typo berat/campur bahasa; `-04` input kosong/3.000 karakter; `-05` kebijakan akademik di luar RPS (banding DO, cuti).

Pakai nilai sintetis untuk PII dalam fixture (hygiene test memindai repo). **Catatan:** fixture PII jangan memuat NIP/email nyata.

**8.2 Serving (lokal, bukan Colab).** `src/siram/serving/` (belum ada): FastAPI `POST /v1/query {query, config ∈ b4|b5|b6, budget ∈ low|mid|high}` → JSON kontrak (`answer, claims, citations, valid_time, verdict, abstain_reason`) + `trace_id`, `tool_trace`, `verifier_scores`, `latency_ms`; `GET /v1/health`; `GET /v1/traces/{id}`. UI Gradio: pilih mode, sitasi verbatim yang bisa diklik (doc_id, fakultas, prodi, seksi, versi, tanggal efektif), lencana verdict, **Trace & Guard Inspector**. **Tiga fallback teruji:** (a) budget tool B6 terlampaui → sintesis B4 dengan bukti terkumpul; (b) verifier mendapati 0 klaim didukung → `verdict="unknown"` + `abstain_reason`; (c) LLM timeout/error → tampilkan top-3 passage + pesan error aman. Log JSONL per query. Tangkap screenshot (Swagger `/docs`, UI, trace, fallback).

**8.5 Evaluasi tumpukan lokal.** Jalankan dev (dan satu run test untuk konfigurasi final, **di batch Fase 9**) pada tumpukan lokal (server PEFT 4-bit + adapter), bandingkan dengan Colab BF16, **laporkan keduanya terpisah**. Fakta lokal: BF16 lokal memuat puncak VRAM 4,84 GB dari 6,14 untuk prompt B2 ±8,4 rb token (12–23 detik/panggilan); 4-bit mengubah keputusan abstain (B1 abstain recall 1,0 vs 0,5).

**8.3 Audit halusinasi (n=40 dari test, 10 per slice) dilabeli manual oleh DUA anggota** (`didukung / sebagian / tidak didukung / benar-menolak / salah-menolak`), hitung kappa, korelasikan dengan skor NLI. Label Claude pada §5.4 **bukan pengganti** ini. Juga: analisis per fakultas (11), ID vs OOD, per jenjang (jangan menyimpulkan dari sel n<5).

**8.4 `docs/contributions.md`:** pertanggungjawaban individu (anggota Kelompok 4: Satria Manggala Putra P, Dien Akmalin Rizqi A, Fatih Dzaki Nabhani, Rafah Taqy Arrahman), tiap orang tertaut commit/PR/notebook + satu paragraf keputusan teknis (mis. ADR). `git shortlog -sn --all` sebagai bukti pendukung.

---

## 11. Fase 9: gerbang, test, laporan

**Gerbang G1 sampai G10 (status sekarang):**

| # | Gerbang | Status |
|---|---|---|
| G1 | Index Gate 4 koleksi | **Hijau** |
| G2 | Filter query-side menggantikan `record["filters"]` | **Hijau** (Qdrant nyata) |
| G3 | Metrik tunggal benar (oracle F1=1,0; nDCG ≤ 1; abstain benar penuh) | Lulus tes lokal; `Unsupported_Claim_Rate` kini ada (batas bawah, §5.4) |
| G4 | PII scrubber aktif | **Hijau** |
| G5 | Satu model, satu runtime untuk B0–B6 | Sebagian: B0–B3 lulus, B4–B6 belum |
| G6 | B1/B2 pakai preset resmi | Lulus tes lokal |
| G7 | Parameter B4 dikalibrasi di dev dan dibekukan (retry easy ≈ 0; ambang NLI dan kecukupan tersimpan) | **Belum** (menunggu notebook 04 dan 5.3; ingat: dipilih di train, dev konfirmasi) |
| G8 | Konfigurasi B5 dipilih di dev dan di-hash | Belum |
| G9 | Benchmark v1.1 + paragraf Limitations | Sebagian: CHANGELOG ada; **Limitations belum ditulis** (§12) |
| G10 | Red-team ≥20 + registry prompt | Sebagian: registry terisi; fixture belum |

**9.2 Satu batch test, urutan:** B0 → B1 → B2 → B3a → B3 → B4 → B5 → B6, lalu A1–A7 dan red-team; 3 run per konfigurasi (B5: 3 adapter × 1 run; run inferensi seed 42/43/44, suhu 0,2). Simpan `seed`, versi vLLM, `messages_sha256` per item. **9.3** pelaporan `mean ± std` (n=3), **bootstrap berpasangan per query (n=68, 10.000 resample)** untuk selisih antar konfigurasi, breakdown fakultas, ID vs OOD, audit halusinasi + kappa. **9.4** laporan BAB I–VI + lampiran ADR/hash/manifest (pemetaan bab di desain §8). Setelah test dibuka, bug yang ditemukan dicatat sebagai **temuan post-hoc**; konfigurasi tidak dipilih ulang dan model tidak dilatih ulang.

**Manifest per run** (`run_manifest.json`): git commit, `pip freeze`, GPU, versi vLLM, revisi model/adapter, hash korpus/chunk/embedding/koleksi/benchmark/qrels, hash konfigurasi. Cacat kecil yang masih ada: `git_commit` kosong (zip tanpa `.git`) dan `generator.host` bawaan Ollama; perbaiki di `pack_colab_inputs.py`/runner.

---

## 12. Paragraf Limitations (G9): jangan lupa

Tulis jujur di laporan:
1. Benchmark: 13 celah pooling, 10 gold ter-concat, 5 query unanswerable dengan `rel=1` pada 7 baris qrels (konteks pengecoh yang sah menurut pedoman; sengaja tidak diubah).
2. **Dev hanya 16 query** (12 answerable, 4 unanswerable): selisih kecil bukan bukti statistik; rerun identik bergeser sampai 0,037 Composite (vLLM tidak deterministik bit-per-bit).
3. B1−B0 bergantung pada decoding (JSON mode memengaruhi abstain).
4. A1 dimenangkan oleh **tie-break biaya**, bukan performa.
5. Pemotongan keluaran 4–8% pada `fixed_large`; B3a (Fase 4) dan B2 (Fase 5.1) melewati gate sebagai pengecualian.
6. Few-shot hanya 4 contoh dari 16 query train: sensitif pada pilihan contoh.
7. `Unsupported_Claim_Rate` dinilai model NLI otomatis (kappa dengan verifier 0,31–0,39; lemah pada format tabel dan salah-atribusi): **batas bawah**, bukan akurasi sebenarnya. Validasi dengan label Claude (57 unit, bukan manusia).
8. Verifier dan penilai independen hanya **parsial**.
9. Pemeriksaan atribusi hanya mendeteksi klaim yang menyebut nama MK/prodi.
10. Angka lokal vs Colab tidak setara; laporan serving lokal dipisah.
11. Temporal: korpus hampir tanpa konflik versi; stress set sintetis hanya analisis tambahan.
12. Kalibrasi retry: dipilih di train 16 query; target desain 30–50% tidak dipaksakan.

---

## 13. Pelajaran dan jebakan (jangan diulang)

**Dari Fase 1–4:** (lihat juga `HANDOFF_KONTEKS_UNTUK_AGEN.md` §7)
1. Field `filters` di benchmark bocor dari metadata dokumen gold: sudah ditutup (P2); jangan dipakai.
2. Memotong isi passage membuang bukti: 1.200 karakter hanya menampakkan 53% bukti vs 73% pada 2.600; sekarang 2.600/4.000. Lebih baik kurangi jumlah passage daripada memotong isi.
3. `CrossEncoder.predict` pada model satu-label sudah menyigmoid; jangan sigmoid dua kali.
4. Pencocokan kutipan fuzzy menerima salah ketik satu huruf tetapi **menolak angka yang berubah**; jangan melonggarkan aturan digit.
5. Server PEFT lokal memotong prompt dari kiri tanpa tanda dan mengabaikan JSON mode; itu sudah dilaporkan sebagai `json_unenforced`.
6. `uv venv` tidak punya `pip`; gunakan `uv pip freeze --python ...`.
7. Qdrant embedded (`path=`) tidak didukung; pakai biner (Colab) atau compose (lokal).
8. Query unanswerable tidak dinilai metrik retrieval; `None` ≠ 0.
9. Ketiga run (suhu 0,2) hampir identik; jangan menyebutnya "variansi besar".

**Dari Fase 4–5:**
10. **Klaim "naikkan `num_predict` memperbaiki pemotongan" salah** (sudah dibuktikan): penyebabnya penyalinan verbatim.
11. **Jangan menyimpulkan urutan B-config dari selisih kecil**: dev 16 query + drift 0,037.
12. **NLI hanya membandingkan teks dengan teks.** Ia tidak tahu bahwa "PBO" ≠ "Pengembangan Aplikasi Bergerak". Atribusi MK/prodi ditangani di metadata (§6.1) dan oleh retrieval/filter, bukan oleh NLI.
13. Kalimat abstain dinilai "tidak didukung" oleh NLI; runner melewati verifikasi untuk abstain.
14. Run lama (`phase4`, `phase4b`) **tidak menyimpan teks passage** → tidak bisa dinilai `judge-claims`. Rerun menyimpan `retrieved[].text` (berkas `items.jsonl` jadi lebih besar).
15. `corpus_structured.jsonl` memuat field sensitif (nama dosen dll.): baca kolom perlu saja.
16. Planner pemecah klausa lama memotong nama MK pada "dan"; nama prodi yang juga nama MK ("Fisika", "Kimia") membingungkan ekstraktor entitas (sudah ditangani: prodi lebih dulu dan leksikon membuang nama identik prodi).
17. Gate dan aturan diubah *post hoc* **hanya** dengan persetujuan pemilik dan harus tercatat (preseden: gate pemotongan Fase 4).
18. Selalu tulis **aturan sebelum angka**; jangan menyetel pada dev.
19. Skrip kecil di luar repo (mis. `/tmp/nlp_scripts/`) hilang; jangan bergantung padanya. Notebook 03/04 dibangkitkan manual dari notebook 02; bila mengubah sel setup, ubah di semua notebook dan di `tests/test_colab_notebook.py`.
20. Lingkungan lokal: direktori kerja berpindah; `ruff` dari sistem; tidak ada `pytest`.

---

## 14. Hal yang masih terbuka (backlog)

**Wajib sebelum Fase 9:**
- Jalankan notebook 04, bekukan ambang (G7), perbarui dokumen (§6.4).
- 5.3 (B4, A3, A6) dan dokumentasinya.
- Fase 6 sampai 8 lengkap; G8, G9, G10.
- Paragraf Limitations (§12). Provenance manifest (`git_commit`, `generator.host`).
- **Batasi akses Drive ("siapa pun dengan tautan") ke akun anggota saja.** Repo ini publik dan tiga ID folder Drive induk ada di riwayat commit (`bff6ebb`), jadi siapa pun yang menemukannya bisa membuka folder (korpus bersih PII, tetapi memuat juga benchmark dan jawaban gold split test). Ganti berkas PII lama di Drive lama bila masih ada.

**Opsional (hanya bila NB03/5.3 menunjukkan perlu):**
- Penilai LLM yang lebih kuat untuk `Unsupported_Claim_Rate` (mis. Sonnet lewat API: butuh API key dan data keluar ke layanan eksternal, **butuh izin pemilik**; atau Qwen3-8B lokal di Colab: independensi lebih lemah karena satu keluarga dengan generator). Pemilik memilih label oleh Claude di sesi (opsi B), bukan API.
- Label manual kecil oleh manusia untuk memvalidasi verifier/penilai.
- Ukur false rejection atribusi (B4 dengan/tanpa `--no-attribution-check`).
- Guided-JSON `maxLength` untuk menekan pemotongan (belum dicoba).
- Selidiki Q075 (hanya 1 dari 3 versi relevan; dugaan ambiguitas versi, belum diverifikasi) dan dev_doc_hit 9/12 (A2).
- Penurunan Quote_Support B3 (hipotesis: chunk pendek → parafrase), belum diuji.

---

## 15. Perintah dan keadaan serah-terima

**Berkas yang diubah/ditambah Fase 5.1 dan 5.2 (belum tentu sudah di-commit; cek `git status`):**
`src/siram/generation/{nli,entities,probe}.py` (baru), `src/siram/eval/claim_judge.py` (baru), `src/siram/{cli,config}.py`, `src/siram/generation/{adaptive,config,rag,runner,schema}.py`, `src/siram/eval/{answer_metrics,report_b0_b1}.py`, `tests/{test_nli_p51,test_adaptive_p52}.py` (baru), `tests/{test_b4_adaptive,test_eval_runner_fixes,test_colab_notebook}.py`, `notebooks/colab/{03,04}_*.ipynb` (baru), `docs/masalah_dan_solusi.md`, `AGENTS.md`. Commit terakhir yang ada: `f347bea` (Fase 4). **Pemilik yang meng-commit** (`git add -A && git status --short` lalu `git commit`; akhiri pesan dengan `trailer Co-Authored-By Claude Sonnet 5.5 (alamat noreply Anthropic)`).

**Yang masih di luar git dan harus ikut ke Anda** (kirim terpisah, jangan ke GitHub): `NLP_IR.pdf`, `colab_inputs/` (paket data Fase 1; benchmark sudah ada di `data/benchmark_v1_1/`, korpus ada di Drive), dan `colab_update_p5/` (**bisa dibangun ulang** dengan `scripts/pack_colab_inputs.py`; notebook sudah ada di `notebooks/colab/`). Dokumen desain, handoff, audit, dan panduan ini **sudah ada di `docs/`**.

**Cek cepat sebelum bekerja:**

```bash
cd <folder projek>/siram
git status --short && git log --oneline | head -3
.venv/bin/python -m unittest discover -s tests 2>&1 | tail -3        # 434 OK, skipped=2
.venv/bin/python -m siram generate --help | grep -E "probe|planner|sufficiency|attribution"
```

**Parameter B4 saat ini (`AdaptiveConfig`):** `planner=entity`, `max_subqueries=3`, `sufficiency=calibrated` (bobot 0,6; top-2), **`sufficiency_threshold=0,5` (PLACEHOLDER, dibekukan setelah notebook 04)**, `max_retrieval_retries=1`, `widen_factor=2`, `relax_filters_on_retry=True`, `use_verifier=True`, `verifier=nli`, `nli_threshold=0,5` (dibekukan, sensitivitas 0,3/0,7), `nli_top_windows=6`, `nli_window_sentences=3`, `prune_answer=True`, `max_quote_chars=300`, `check_attribution=True`, `max_verify_repairs=1`, `force_abstain_on_fail=True`.

**Model dan runtime (dipin):** generator `Qwen/Qwen3-1.7B` rev `70d244cc86ccca08cf5af4e1e306ecf908b1ad5e`, BF16, `think` mati; embedding `intfloat/multilingual-e5-small` (384 dim, awalan `query:`/`passage:`); reranker `BAAI/bge-reranker-v2-m3` rev `953dc6f6f85a1b2dbfca4c34a2796e7dde08d41e` (`max_length=1024`, skor `0,70·sigmoid(logit) + 0,30·rrf_norm`); vLLM 0.35.0; sampling `temperature 0,2`, `top_p 0,95`, `top_k 20`, seed 42/43/44; `DEFAULT_NUM_CTX=12288`; passage 2.600 karakter, parent 4.000; `top_k=5`; `--num-predict 1024`.

**Preset resmi:** `b2` = dense + `fixed_large` + filter OFF + tanpa rerank; `b3a` = `hybrid_rerank` + `fixed_large` + filter ON; `b3/b4/b5` = `hybrid_rerank` + filter ON + `--strategy section_aware`. Prompt: `b0_zero_shot@v2`, `b1_structured@v2`, `b2_rag@v3` (B2–B5). Few-shot tetap `fewshot_v1` = Q013, Q033, Q073, Q088 (train saja; Q038 dikecualikan karena berbagi dokumen dengan dev/test).

**Benchmark v1.1:** 100 query (train 16 / dev 16 / test 68; 25 per slice: easy, multi_hop, temporal_conflict, unanswerable); 304 baris qrels; dev: 12 answerable + 4 unanswerable (4 per slice). Korpus 6.291 dokumen; chunk: `fixed_small` 144.713, `fixed_large` 70.327, `section_aware` 93.565, `hierarchical` 200.391.

**Metrik (blok `headline` di `eval/answer_metrics.py`):** `Answerable_Token_F1/ROUGE_L/EM`, `Abstain_Recall`, `False_Confident_Rate`, `Over_Abstain_Rate`, `Unanswerable_Abstain_F1`, **`Composite_Task_Score`** (F1 untuk answerable; 1/0 abstain benar untuk unanswerable; ≈ 0,75·F1 + 0,25·Abstain_Recall di dev), `Temporal_Accuracy`, `Unsupported_Claim_Rate`, `Unsupported_Answer_Sentence_Rate`, `id_vs_ood`.

---

## 16. Glosarium

- **B0–B6 / A1–A7:** konfigurasi dan ablasi (`NLP_IR.pdf`; desain §4–5). **Slice:** easy, multi_hop, temporal_conflict, unanswerable.
- **Preset:** konfigurasi retrieval resmi tiap B. **Run:** tiga run inferensi seed 42/43/44; B5 = 3 adapter × 1 run.
- **Probe:** `generate --probe-retrieval` (retrieval saja, untuk kalibrasi). **Kecukupan (sufficiency):** skor 0..1 bahwa bukti cukup; di bawah ambang → retry.
- **NLI (natural language inference):** model yang menilai apakah premis (passage) mengimplikasikan hipotesis (klaim). **τ:** ambang entailment.
- **Atribusi:** kecocokan nama MK/prodi yang disebut klaim dengan passage pendukung.
- **Gold scope:** field `filters` di benchmark (kunci jawaban; dilarang untuk retrieval).
- **OOD:** query yang dokumen utamanya dari FEB, FH, atau FMIPA (tidak dilihat B5 saat training).
- **Index Gate:** `scripts/index_gate.py`, 7 pemeriksaan per koleksi Qdrant.
- **G1–G10:** gerbang sebelum menyentuh test (desain §11).

---

*Akhir dokumen. Bila ada ketidakcocokan antara dokumen ini dan `DESAIN_EKSPERIMEN_COLAB_PRO.md` (§9.11 S) atau kode, **kode dan tes menang**; lalu perbaiki dokumennya dan catat.*
