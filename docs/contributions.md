# Pertanggungjawaban dan Kontribusi Individu — Kelompok 4 (SIRAM)

Dokumen ini mencatat pembagian peran, bukti kontribusi teknis yang dapat ditelusuri di repositori Git, serta keputusan desain (ADR) yang dipertanggungjawabkan oleh setiap anggota Kelompok 4 (FATISDA UNS, 2026) sesuai ketentuan `NLP_IR.pdf` §1.

## 1. Ringkasan Statistik Commit Git

Diambil dari `git shortlog -sn --all` pada cabang `main` (per 20 Desember 2026, 52 commit):

| Anggota | NIM | Akun / Author Git | Jumlah Commit |
| :--- | :---: | :--- | :---: |
| Rafah Taqy Arrahman | L0224047 | `rafah` | 28 |
| Fatih Dzaki Nabhani | L0224042 | `fatihnabani` | 12 |
| Satria Manggala Putra Pratama | L0224024 | `Satria Manggala Putra Pratama` | 11 |
| Dien Akmalin Rizqi A | L0224028 | `Dien` | 1 |

*(Catatan: statistik commit hanya bukti pendukung; pekerjaan anotasi independen, adjudikasi benchmark, eksekusi eksperimen Colab, dan penyusunan laporan tidak seluruhnya tercermin dalam jumlah commit.)*

## 2. Pembagian Peran dan Keputusan Teknis (Tabel 6.4 Laporan)

| Nama dan NIM | Bagian yang Dikerjakan | Bukti Kode, Anotasi, atau Eksperimen | Keputusan Teknis yang Dipertanggungjawabkan |
| :--- | :--- | :--- | :--- |
| **Rafah Taqy Arrahman (L0224047)** | Orkestrasi eksperimen Colab Pro v1.1, integrasi vLLM BF16 & HF artifacts, pipeline B4/B5/B6, UI/UX & Serving API, serta suite Fase 8–9 | `scripts/colab_bootstrap.py`, `notebooks/colab/04`–`09`, `src/siram/generation/b5/`, `src/siram/serving/`, `frontend/`, `scripts/phase8_*.py`, `scripts/phase9_test_runner.py` | Memutuskan migrasi ke satu runtime vLLM BF16 (`ADR-02`), membekukan `b4_current` (`check_attribution=False`, `planner=none`), membekukan `B5 c0` dan `B6 v1 (A5.1)` berdasarkan bukti dev, serta merancang pemisahan antarmuka User vs Admin pada serving lokal. |
| **Fatih Dzaki Nabhani (L0224042)** | Pipeline *ingestion* PDF, *chunking* 4 strategi, *retrieval* hybrid/reranker, pengindeksan Qdrant, dan skrip reproduksibilitas | `src/siram/ingestion/`, `src/siram/retrieval/`, `scripts/verify_artifacts.py`, `notebooks/colab/00`–`03`, `data/processed_v1_1/` | Memutuskan 4 strategi chunking (`fixed_small`, `fixed_large`, `section_aware`, `hierarchical`), pemisahan `corpus_content_sha256` vs `corpus_file_sha256`, normalisasi skor RRF + upgrade reranker ke `BAAI/bge-reranker-v2-m3` (`ADR-05`), dan *Index Gate* P15. |
| **Satria Manggala Putra Pratama (L0224024)** | Harness generasi B0–B4, *prompt registry*, *few-shot* bebas leakage, evaluasi metrik IR/jawaban, dan dokumentasi desain eksperimen | `src/siram/generation/{prompts,schema,adaptive,nli,runner}.py`, `src/siram/eval/`, `prompts/registry.yaml`, `docs/DESAIN_EKSPERIMEN_COLAB_PRO.md` | Merancang kontrak keluaran JSON 6 field, memisahkan penilai NLI independen (`xlm-roberta-large-xnli`) dari verifier B4 (`mDeBERTa-v3`), menetapkan pemisahan metrik *answerable* vs *unanswerable* (P12), dan mendefinisikan protokol uji berpasangan bootstrap 95% CI. |
| **Dien Akmalin Rizqi A (L0224028)** | Anotasi benchmark independen, adjudikasi konflik qrels, pengujian *red-team* / verifikasi kualitas jawaban, dan penyusunan naskah laporan | `data/benchmark_v1_1/` (`annotator_A/B`, `adjudication_resolution_log.jsonl`, `agreement_report.json`), `docs/references/` | Memastikan anotasi 100 pertanyaan (304 qrels, 4 kategori seimbang 16/16/68) dilakukan secara independen dengan $\kappa$ relevansi `0,704` dan 61 resolusi adjudikasi, serta mengawal kesesuaian seluruh artefak terhadap rubrik `NLP_IR.pdf`. |
