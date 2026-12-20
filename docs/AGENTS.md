# AGENTS.md: aturan operasional untuk agen di repo SIRAM

**Mulai dari `docs/PANDUAN_LANJUT_FASE5_DST.md`** (panduan serah-terima Fase 5.2b sampai 9). Konteks sebelumnya: `docs/HANDOFF_KONTEKS_UNTUK_AGEN.md`; rencana induk: `docs/DESAIN_EKSPERIMEN_COLAB_PRO.md`; temuan cacat v1: `docs/AUDIT_LENGKAP_PROJEK_SIRAM.md`. Berkas ini hanya ringkasan aturan yang tidak boleh dilanggar.

Katalog masalah dan solusi yang sudah dikerjakan (beserta bukti dan klaim lama yang keliru): `docs/masalah_dan_solusi.md`.

## Aturan keras
- **Jangan menjalankan `git commit`, `git push`, atau `git tag`.** Pemilik repo meng-commit sendiri. Laporkan daftar berkas yang berubah.
- Bahasa kerja dengan pemilik: **Bahasa Indonesia**. Bedakan yang *terukur*, *diperkirakan*, dan *belum terbukti*.
- **Jangan menyentuh split `test`** (evaluasi, tuning, atau memilih konfigurasi). `test` hanya dijalankan sekali dalam satu batch di Fase 9 setelah gerbang G1 sampai G10 hijau.
- **Jangan memakai field `filters` pada benchmark untuk retrieval** (itu kunci jawaban, `gold_scope`). Filter hanya dari `siram.retrieval.query_filters.extract_query_filters(query)`.
- **PII:** jangan menulis NIP, email, telepon, atau Base64-NIP ke berkas apa pun, termasuk tes (pakai nilai sintetis). `tests/test_repo_hygiene.py` memindai repo.
- Jangan mengubah `data/benchmark_v1_1/` (terkunci: query, label, gold, split). Jangan mengunggah `archive_v1/` (di luar repo, ber-PII).
- Prompt yang sudah dipakai run resmi tidak diedit di tempat: buat versi baru dan perbarui `prompts/registry.yaml` (`python scripts/build_prompt_registry.py`). `b2_rag@v3` sudah dibekukan.
- Angka resmi B0 sampai B6 **hanya dari Colab (vLLM BF16, `response_format: json_object`)**. Hasil dari server PEFT lokal tidak setara (kuantisasi dan tanpa decoding terkendala); jangan dicampur dalam satu tabel dan jangan dipakai untuk tuning.
- Tanyakan dulu sebelum: menambah dependensi, mengunduh berkas, menjalankan beban GPU lokal yang lama, atau mengambil keputusan desain yang menjadi milik pemilik.
- Hanya hentikan proses yang Anda mulai sendiri (catat PID).

## Perintah umum
```bash
.venv/bin/python -m unittest discover -s tests        # 433 tes, 2 dilewati; pytest tidak terpasang
ruff check src tests scripts                           # ruff sistem
.venv/bin/python scripts/build_prompt_registry.py --check
.venv/bin/python scripts/build_fewshot_v1.py --check
.venv/bin/python scripts/build_taxonomy.py --check
.venv/bin/python scripts/pack_colab_inputs.py --zip-only --output ../colab_update_p5 --force   # paket kode + notebook untuk Drive
```
Selalu pakai path absolut (direktori kerja shell bisa berpindah antara `projek/` dan `projek/siram/`). Di zsh, kutip glob.

## Konvensi kode
- Konfigurasi generasi: `src/siram/generation/config.py` (preset `b2`, `b3a`, `b3`, `b4`, `b5`; `DEFAULT_NUM_CTX=12288`; batas passage 2.600/4.000 karakter). Backend LLM: `--backend ollama|openai` (`generation/client.py`).
- Setiap item hasil mencatat pengaman: `context_overflow_risk`, `output_truncated`, `prompt_truncated`, `json_unenforced`; manifest menghitungnya (`n_*`). Run resmi harus 0 untuk semuanya; gunakan `--strict-context` dan tokenizer eksak.
- Metrik: `eval/ir_metrics.py` (retrieval; unanswerable tidak dinilai) dan `eval/answer_metrics.py` (blok `headline`). Nilai `None` berarti tidak ada data, bukan 0.
- Tes harus tetap lulus; tambahkan tes bersama setiap perubahan perilaku. Tes yang membutuhkan data lokal harus `skipUnless` bila data tidak ada.
- Dokumentasikan keputusan dan hasil di `docs/DESAIN_EKSPERIMEN_COLAB_PRO.md` §9.11 (bagian status berikutnya: Q, R, ...).

## Status singkat
Fase 1 sampai 7 selesai pada split `dev` (G1, G2, G4, G7, G8 hijau; B4 final = `b4_current`/`b4_no_attr`; B5 final = `c0` 3 seed tervalidasi di Fase 6.5 L4; B6 final = `v1` `A5.1` 4 alat inti pada induk `b4_current` setelah `07b`/`v2` gagal gerbang teknis dan diarsipkan sebagai temuan negatif; detail di desain §9.11 Q–AC). **Berikutnya Fase 8 (Ablasi A7 Pareto, Red-Team 20 kasus, Temporal Stress Set, Serving live, Visualisasi & Kontribusi) lalu Fase 9 (Evaluasi Akhir `test` terkunci 68 query).** Rincian di `docs/PANDUAN_LANJUT_FASE5_DST.md`.
