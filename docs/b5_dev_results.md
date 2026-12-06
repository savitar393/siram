# B5 Development Results — Ringkasan Dev

Dokumen ini merangkum hasil pengembangan B5, perbaikan evaluasi, dan keputusan
sementara. Catatan diagnosis rinci ada di
[`b5_dev_diagnosis.md`](b5_dev_diagnosis.md); panduan menjalankan B5 ada di
[`b5.md`](b5.md).

> **Status:** test belum dijalankan. B5 v2 adalah kandidat terbaik saat ini,
> tetapi belum layak menjadi B5 final karena verifier dan citation behavior
> masih bermasalah. B5 v3 **tidak dipakai**.

## 1. Artefak utama

| Artefak | Lokasi |
|---|---|
| Data baseline | `data/b5/` |
| Data v2 | `data/b5_v2/` |
| Data v3 | `data/b5_v3/` |
| Adapter baseline | `adapters/b5/seed_{42,43,44}/best` |
| Adapter v2 | `adapters/b5_v2/seed_42/best` |
| Adapter v3 | `adapters/b5_v3/seed_42/best` |
| Hasil dev B4 | `results/dev_b4/`, `results/dev_b4_noverifier/` |
| Hasil dev B5 v1 | `results/dev_b5_s42/`, `results/dev_b5_s43/`, `results/dev_b5_s44/` |
| Hasil dev B5 v2 | `results/dev_b5_v2_s42*` |
| Hasil dev B5 v3 | `results/dev_v3_ver/`, `results/dev_v3_nov/` |

Data dan adapter besar tetap di-`.gitignore`; yang masuk Git hanya kode,
konfigurasi, test, dan dokumentasi.

## 2. Perbaikan yang sudah masuk

### 2.1. Runner dan evaluasi

- `n_citations_accepted` dan `n_citations_verified` direset ketika verifier
  memaksa abstain.
- `_parse_once` membuang accepted citations bila answer kosong atau konfigurasi
  tidak mengizinkan sitasi.
- `--resume` tidak lagi membuat baris duplikat: row lama untuk `query_id` yang
  diulang dibuang sebelum digabung.
- `quote_support_rate` dibatasi agar tidak melebihi `1.0`.
- Metrik doc-level ditambahkan:
  - `doc_evidence_recall`
  - `doc_citation_precision`
  - `doc_citation_recall`
- `cost.latency_s.p50/p95` dan `retrieval_s.p50/p95` diperbaiki pada agregasi.
- `build_verifier_instruction` diubah agar mempertahankan jawaban yang didukung
  dan menambahkan quote verbatim, bukan langsung abstain.
- CLI `generate` mendapat:
  - `--claim-overlap-threshold`
  - `--adaptive-max-verify-repairs`
  - `--no-force-abstain`

### 2.2. B5 data

- Baseline: 16 core + 200 synthetic.
- v2: 16 core + 220 synthetic; temporal 80; `penilaian_referensi` dihapus;
  `valid_time` temporal diisi; target dipendekkan.
- v3: claim–quote alignment dan header versi/efektif pada passage sintetis.

## 3. Hasil dev utama

### 3.1. B4

| Kondisi | Run | F1 | Over-abstain | False-confident | Doc citation recall |
|---|---:|---:|---:|---:|---:|
| B4 verifier lama | 3 | 0.090 | 0.556 | 0.000 | 0.296 |
| B4 no-verifier | 1 | **0.272** | 0.000 | **0.500** | **0.500** |
| B4 verifier baru | 1 | 0.124 | 0.500 | 0.000 | 0.361 |

Temuan: verifier B4 terlalu agresif. Tanpa verifier F1 jauh lebih tinggi, tetapi
model menjawab 2/4 unanswerable (`false-confident = 0.5`). Jadi solusinya bukan
mematikan verifier permanen, melainkan kalibrasi verifier/repair.

### 3.2. B5

| Kondisi | Valid | F1 | Over-abstain | Temporal F1 | Doc citation recall |
|---|---:|---:|---:|---:|---:|
| B5 v1 no-verifier | 0.875 | 0.100 | 0.333 | 0.056 | 0.278 |
| B5 v2 no-verifier | **0.938** | **0.161** | **0.083** | **0.244** | **0.500** |
| B5 v2 + verifier | 0.938 | 0.060 | 0.667 | 0.000 | 0.153 |
| B5 v3 no-verifier | 0.812 | 0.095 | 0.417 | 0.089 | 0.236 |

Temuan:

- v2 memperbaiki temporal, sitasi, valid rate, dan over-abstain dibanding v1.
- v2 + verifier masih runtuh; verifier menolak kutipan yang tidak verbatim.
- v3 **regresi**: multi-hop `0.000`, temporal turun, sitasi turun, dan ada
  invalid baru (`Q056`, `Q061`) selain `Q006`.

### 3.3. Repetition penalty

`repetition_penalty=1.05` tidak memperbaiki B5 dan tidak menghilangkan
over-abstain B4 `easy`; jangan dijadikan default tanpa evaluasi lebih lanjut.

## 4. Keputusan

1. **B5 v2 adalah basis terbaik saat ini**, bukan v3.
2. **B5 v3 tidak dilanjutkan** ke 3 seed atau test.
3. **Test belum dijalankan** dan tidak boleh dipakai untuk memilih konfigurasi.
4. Citation repair tidak dipakai; perbaikan harus datang dari data training dan
   perilaku model.
5. B4/B5 dengan verifier belum sehat; `easy` masih over-abstain.

## 5. Pekerjaan berikutnya

1. Perbaiki verifier/repair:
   - cek mengapa claim lolos secara terbatas tetapi jawaban tetap abstain;
   - uji `--no-force-abstain` dan threshold pada dev;
   - B4 dan B5 harus memakai setting identik.
2. Pertahankan data v2; jangan lanjutkan v3.
3. Uji kapasitas adapter pada data v2:
   - `r=16` attention-only;
   - all-linear jika diperlukan.
4. Setelah dev stabil, latih 3 seed dan baru jalankan test.
5. Dokumentasikan batasan query-level split dan citation behavior.

## 6. Reproduksibilitas

Test yang tersedia:

```bash
.venv/bin/python -m unittest discover -s tests
```

Verifikasi artefak:

```bash
.venv/bin/python scripts/verify_artifacts.py \
  --processed-dir data/processed \
  --embeddings-dir data/embeddings \
  --benchmark-dir data/benchmark \
  --strategy fixed_large
```

Audit leakage B5:

```bash
.venv/bin/python scripts/b5/audit_leakage.py --data-dir data/b5
```

Evaluasi dev:

```bash
.venv/bin/python -m siram eval-answer \
  --results-dir results/dev_b5_v2_s42 \
  --configs b5
```
