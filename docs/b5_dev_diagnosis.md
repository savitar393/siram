# Diagnosis Hasil Evaluasi Dev B4 vs B5 Baseline

Dokumen ini mencatat seluruh temuan dan kekurangan dari evaluasi dev baseline
(`results/dev_b4/`, `results/dev_b5_s42/`, `results/dev_b5_s43/`,
`results/dev_b5_s44/`) sebelum dilakukan perbaikan kode, data, maupun tuning L/C.

> **Kesimpulan utama:** B5 baseline (`r=8`, `alpha=16`, `dropout=0.05`,
> `epochs=2`) **belum lebih baik dari B4** secara agregat. Masalah dominan
> berasal dari kombinasi bug metrik/runner, output JSON terpotong (`num_predict`),
> over-abstain + verifier, dan hilangnya performa B5 pada slice `temporal_conflict`.

---

## 1. Ringkasan Angka Dev (Baseline)

| Metrik | B4 (3 run) | B5 s42 (3 run) | B5 s43 (3 run) | B5 s44 (run 2–3*) |
|---|---:|---:|---:|---:|
| Valid rate | **0.958** | 0.917 | 0.896 | 0.906 |
| Token F1 | **0.090** | 0.066 | 0.059 | 0.060 |
| ROUGE-L | **0.070** | 0.057 | 0.052 | 0.052 |
| Over-abstain (`answerable`) | 0.556 | 0.583 | 0.583 | 0.583 |
| Abstain recall (`unanswerable`) | 1.000 | 1.000 | 1.000 | 1.000 |
| False-confident rate | 0.000 | 0.000 | 0.000 | 0.000 |
| Rerata sitasi / item | **0.625** | 0.333 | 0.208 | 0.219 |
| Doc-level evidence recall | 0.819 | 0.819 | 0.819 | 0.819 |
| Doc-level citation precision | 0.329 | 0.306 | 0.278 | 0.292 |
| Doc-level citation recall | **0.296** | 0.194 | 0.162 | 0.167 |
| Temporal accuracy | 0.000 | 0.000 | 0.000 | 0.000 |

`*` `results/dev_b5_s44/b5/run_1` dikecualikan karena korup/duplikat (18 baris).

### Perbandingan per slice (Token F1)

| Slice | B4 | B5 s42 | B5 s43 | B5 s44 (3 run raw) |
|---|---:|---:|---:|---:|
| `easy` | 0.000 | **0.190** | **0.191** | **0.207** |
| `multi_hop` | **0.102** | 0.072 | 0.046 | 0.079 |
| `temporal_conflict` | **0.259** | 0.000 | 0.000 | 0.000 |
| `unanswerable` | 0.000 | 0.000 | 0.000 | 0.000 |

---

## 2. Kekurangan pada Kualitas Model & Data

### 2.1. B5 collapse di `temporal_conflict` (0.000 vs B4 0.259)
- B4 masih menjawab 3/4 query temporal di dev, sedangkan B5 s42/s43/s44 jatuh ke
  `0.000` (mayoritas abstain seperti `Q056`, `Q066`, `Q075`, atau JSON invalid di
  `Q061`).
- Di `src/siram/generation/b5/data.py` (`build_target_from_record`), field
  `valid_time` untuk `train_core.jsonl` diset `""` (kosong), termasuk untuk 4
  query `temporal_conflict` train (`Q051`, `Q059`, `Q073`, `Q074`).
- Di data sintetis (`src/siram/generation/b5/synthetic.py`), hanya 6 dari 40
  contoh temporal berupa perbandingan dua versi; 34 sisanya single-version.

### 2.2. Over-abstain sangat tinggi pada B4 maupun B5
- B4 over-abstain `0.556` (pada `run_1`, `12/16` item terkena
  `verifier_abstained=True`, termasuk hampir semua item `easy`).
- B5 over-abstain `0.583` dan lebih jarang menyertakan sitasi (`0.208–0.333`
  sitasi/item vs B4 `0.625`; doc citation recall `0.162–0.194` vs B4 `0.296`).
- Akibat over-abstain ini, `abstain_recall=1.0` dan `false_confident=0.0` tidak
  mencerminkan kualitas diskriminasi model, melainkan model/verifier terlalu
  mudah menolak menjawab.

### 2.3. Output JSON invalid dan terpotong (`num_predict=768`)
- Valid rate B5 (`0.863–0.917`) lebih rendah daripada B4 (`0.958`).
- Hampir seluruh item invalid (`Q006`, `Q029`, `Q050`, `Q061`) menyentuh batas
  `completion_tokens = 1536` (`768` panggilan awal + `768` panggilan repair),
  baik karena jawaban terlalu panjang atau pengulangan frasa (contoh `Q061` B5
  s42 mengulang `"bobot simulasi 0"` hingga terpotong).
- Server PEFT (`src/siram/generation/b5/server.py`) belum menerapkan constraint
  JSON (`format="json"` diabaikan), sehingga kadang muncul output non-JSON atau
  markdown/key-value rusak seperti di `Q011` B4 `run_3`.

### 2.4. `temporal_accuracy = 0.000` untuk semua run
- Baik B4 maupun B5 belum memformat atau menyebut `version` (`2026-v1`) dan
  `effective_date` (`YYYY-MM-DD`) secara konsisten di `answer`/`valid_time`.

### 2.5. Gap train loss vs dev loss saat training B5
- `train_loss` epoch 2 turun ke `0.198–0.206`, sedangkan `dev_loss` berhenti di
  `0.744–0.746` — indikasi adapter mulai menghafal pola/gaya data training
  (termasuk data sintetis) dan kurang generalisasi ke struktur jawaban dev.

---

## 3. Bug Kode, Runner, dan Evaluasi yang Ditemukan

### 3.1. Duplikat baris saat `--resume` (`src/siram/generation/runner.py`)
- Lokasi: `src/siram/generation/runner.py` baris `375–382` dan `516`.
- `done_ids` hanya menyimpan `query_id` dengan `valid == True`, sehingga item
  invalid diulang masuk ke `todo`. Namun saat menulis hasil, `rows =
  existing_rows + new_rows` langsung menggabungkan baris lama (termasuk baris
  invalid) dengan baris baru tanpa dedup.
- Dampak nyata: `results/dev_b5_s44/b5/run_1/items.jsonl` memiliki **18 baris**
  (duplikat `Q061` dan `Q075`).

### 3.2. `quote_support_rate > 1.0` (mustahil secara matematis)
- Lokasi: `src/siram/generation/runner.py` baris `201` dan `278–291`, serta
  `src/siram/eval/answer_metrics.py` baris `188` dan `293`.
- Ketika `_apply_verifier` memaksa abstain (`force_abstain_on_fail=True`), ia
  mengosongkan `parsed["citations"] = []`, tetapi **tidak mereset**
  `outcome["n_citations_verified"] = 0` maupun `outcome["n_citations_accepted"] =
  0`.
- Contoh nyata: `Q029` di `B5 s42 run_1` tercatat `n_citations_verified=1`
  tetapi `len(parsed["citations"])=0`. Akibatnya `sum(n_citations_verified) /
  sum(n_citations)` menghasilkan nilai `1.11 – 1.67`.

### 3.3. Section mismatch membuat metrik retrieval/citation = `0.000`
- Lokasi: `src/siram/eval/answer_metrics.py` baris `204–212`.
- `evaluate_items` mencocokkan `(doc_id, section)` secara eksak terhadap
  `qrels.jsonl`.
- Pada strategi `fixed_large`, seluruh chunk memiliki `section="full_core"`,
  sedangkan `qrels.jsonl` memakai nama seksi spesifik (`identitas`,
  `cpl_cpmk`, `deskripsi_bahan_kajian`, `penilaian_referensi`).
- Akibatnya `evidence_recall`, `citation_precision`, dan `citation_recall`
  terbaca `0.000` padahal doc-level `evidence_recall` sebenarnya `0.819`.

### 3.4. `cost.latency_s.p50` dan `p95` selalu `None` pada agregasi
- Lokasi: `src/siram/eval/answer_metrics.py` baris `407–410`.
- `metric_paths` di `aggregate_across_runs` menulis `("cost", "latency_s.p50")`
  (2 elemen dengan titik di dalam string), padahal strukturnya bersarang
  (`metrics["cost"]["latency_s"]["p50"]`), sehingga harusnya tuple 3 elemen:
  `("cost", "latency_s", "p50")`. Hal yang sama terjadi pada `latency_s.p95`,
  `retrieval_s.p50`, dan `retrieval_s.p95`.

### 3.5. Kebersihan direktori hasil dev
- Ada folder sisa/duplikat lama (`results/dev/b4/`, `results/dev/b5/`) di luar
  struktur utama (`results/dev_b4/`, `results/dev_b5_s42/`), sehingga berisiko
  salah baca saat pelaporan.

---

## 4. Fase 2 — Hasil A3 (Verifier Off) dan Diagnosis JSON Invalid

### 4.1. A3 dev: B4 vs B5 seed 42 tanpa verifier (`--no-verifier`, 1 run)

| Metrik | B4 + verifier | B4 no-verifier | B5 s42 + verifier | B5 s42 no-verifier |
|---|---:|---:|---:|---:|
| Valid rate | 1.000 | 1.000 | 0.875 | 0.875 |
| Token F1 | 0.081 | **0.272** | 0.080 | 0.100 |
| ROUGE-L | 0.063 | **0.224** | 0.069 | 0.085 |
| Over-abstain (answerable) | 0.667 | **0.000** | 0.500 | 0.333 |
| Abstain recall (unanswerable) | 1.000 | **0.500** | 1.000 | 1.000 |
| False-confident rate | 0.000 | **0.500** | 0.000 | 0.000 |
| Rerata sitasi/item | 0.438 | **1.375** | 0.438 | 0.563 |
| Doc citation recall | 0.264 | **0.500** | 0.236 | 0.278 |
| `easy` F1 | 0.000 | 0.295 | 0.173 | 0.173 |
| `multi_hop` F1 | 0.086 | 0.313 | 0.146 | 0.170 |
| `temporal_conflict` F1 | 0.239 | 0.287 | 0.000 | 0.056 |
| `unanswerable` F1 | 0.000 | 0.190 | 0.000 | 0.000 |

### 4.2. Kesimpulan A3

- **Verifier B4 terlalu agresif**: mematikan verifier menaikkan F1 B4 dari
  `0.081` ke `0.272` dan menghapus over-abstain, tetapi memunculkan
  `false-confident = 0.500` (2 dari 4 unanswerable dijawab). Jadi solusinya bukan
  `--no-verifier` permanen, melainkan **kalibrasi threshold verifier di dev**.
- **B5 tetap kalah jauh dari B4 meskipun verifier dimatikan**:
  F1 `0.100` vs `0.272`. Artinya kelemahan B5 bukan disebabkan verifier saja;
  adapter/objektif/data training B5 memang belum mengungguli B4.
- B5 no-verifier masih kalah di `easy` (`0.173` vs `0.295`), `multi_hop`
  (`0.170` vs `0.313`), dan `temporal_conflict` (`0.056` vs `0.287`).
- B5 no-verifier hanya menyisakan 2 item invalid; F1 yang rendah bukan sekadar
  akibat JSON invalid.

### 4.3. JSON invalid/terpotong

Item invalid B5 s42 no-verifier:

| Query | Slice | Completion token | Temuan |
|---|---|---:|---|
| `Q006` | easy | 1536 | output berupa daftar topik panjang, bukan JSON; menyentuh batas 2×768 |
| `Q061` | temporal_conflict | 1536 | repetisi `"bobot simulasi 0"` hingga terpotong |

B4 no-verifier tidak memiliki item invalid; masalah JSON ini spesifik perilaku
adapter B5, bukan parser global. Karena itu prioritas perbaikan adalah data
training/prompt, bukan sekadar menambah fallback parser.

### 4.4. Rekomendasi Fase 2

1. **Kalibrasi verifier B4 di dev** (`claim_overlap_threshold`,
   `sufficiency_threshold`, `force_abstain_on_fail`) sebelum membandingkan B5;
   target: menekan over-abstain tanpa mengembalikan false-confident.
2. **Perbaiki data/prompt B5** agar output tidak repetitif/terlalu panjang:
   buang atau perpendek contoh `penilaian_referensi` yang panjang, tambahkan
   instruksi ringkas, dan pertimbangkan `repetition_penalty` yang sama untuk
   B4/B5 setelah diuji di dev.
3. **Jangan menganggap B5 kalah hanya karena verifier**; A3 membuktikan B5
   masih kalah dengan verifier off.

---

## 5. Fase 3 — Data B5 v2 (eksperimen baru, baseline lama disimpan)

Data v2 dibuat terpisah di `data/b5_v2/`; `data/b5/`, `adapters/b5/`, dan
`results/dev_b4/` tidak dihapus/ditimpa.

| Aspek | Baseline `data/b5` | Data v2 `data/b5_v2` |
|---|---:|---:|
| Train core | 16 | 16 |
| Synthetic | 200 | 220 |
| `easy` | 80 | 60 |
| `multi_hop` | 40 | 50 |
| `temporal_conflict` | 40 | **80** |
| `unanswerable` | 40 | 30 |
| Contoh `penilaian_referensi` | 20 | **0** |
| Batas kata jawaban sintetis | — | 90 |
| `valid_time` temporal train core | kosong | **terisi** (`2023-02-01`, dst.) |

Perubahan kode:

- `src/siram/generation/b5/data.py`: `valid_time` diisi dari tanggal/versi pada
  `gold_answer` untuk slice `temporal_conflict`.
- `src/siram/generation/b5/synthetic.py`: opsi `exclude_kinds` dan
  `max_answer_words`; contoh penilaian panjang tidak lagi dipakai.

Adapter v2 akan disimpan di `adapters/b5_v2/`; hasil evaluasi nanti di
`results/dev_b5_v2_s42/`, bukan menimpa hasil lama.

---

## 6. Fase 3 — Hasil B5 v2 seed 42 di Dev

Training v2:

```text
data        : data/b5_v2
adapter     : adapters/b5_v2/seed_42/best
best dev loss: 0.7374 (baseline 0.7455)
peak VRAM   : 4.400 GB
```

Evaluasi dev 1 run:

| Metrik | B4 no-verifier | B5 v1 no-verifier | B5 v2 no-verifier | B5 v2 + verifier |
|---|---:|---:|---:|---:|
| Valid rate | 1.000 | 0.875 | 0.938 | 0.938 |
| Token F1 | **0.272** | 0.100 | 0.161 | 0.060 |
| ROUGE-L | **0.213** | 0.082 | 0.117 | 0.038 |
| Over-abstain | 0.000 | 0.333 | **0.083** | 0.667 |
| False-confident | 0.500 | 0.000 | 0.000 | 0.000 |
| Sitasi/item | **1.375** | 0.563 | 0.875 | 0.188 |
| Doc citation recall | **0.500** | 0.278 | **0.500** | 0.153 |
| `easy` F1 | 0.295 | 0.173 | 0.242 | 0.242 |
| `multi_hop` F1 | **0.313** | 0.170 | 0.159 | 0.000 |
| `temporal_conflict` F1 | **0.287** | 0.056 | 0.244 | 0.000 |

### Temuan

1. **Data v2 berhasil memperbaiki temporal B5**: `0.056 → 0.244`.
2. **Over-abstain turun** dari `0.333` ke `0.083` saat verifier off.
3. **Sitasi membaik**: `0.563 → 0.875` per item; doc citation recall `0.278 → 0.500`.
4. **Invalid temporal Q061 hilang**; sisa 1 invalid (`Q006`, output panjang).
5. **Verifier masih menjadi bottleneck besar**: dengan verifier, over-abstain
   `0.667`, multi-hop/temporal F1 `0.000`.
6. Threshold verifier `0.2`, repair `0`, dan instruksi repair yang meminta
   menambah sitasi **belum cukup**: model tetap menghasilkan kutipan yang tidak
   lolos `_quote_supported` sehingga verifier memaksa abstain.
7. B5 v2 no-verifier masih kalah dari B4 no-verifier (F1 `0.161` vs `0.272`),
   terutama di `multi_hop` (`0.159` vs `0.313`).

### Keputusan

- Data v2 **layak dipertahankan** sebagai basis perbaikan berikutnya.
- Jangan langsung melatih 3 seed v2 sampai kebijakan verifier dan citation
  behavior diputuskan.
- Baseline B4/B5 lama tetap disimpan; tidak ada penghapusan.

### Opsi lanjutan

1. **Kebijakan verifier**: uji `--no-force-abstain` pada B4/B5 v2 dengan setting
   identik; verifier hanya menandai, tidak membuang jawaban.
2. **Citation behavior**: tambah data training yang menekankan quote verbatim
   (bukan ringkasan), atau tambahkan post-processing kutipan yang mengambil
   kalimat terdekat dari passage secara deterministik.
3. **Tuning adapter**: setelah verifier/citation diputuskan, baru coba rank/all-linear
   pada data v2.

---

## 7. Fase 3 lanjutan — Data v3 (claim–quote alignment)

Data v3 dibuat di `data/b5_v3/` dengan perubahan:

- setiap claim target dicarikan quote verbatim yang mendukungnya;
- claim yang tidak punya quote cukup akan dibuang dari `claims`;
- quote temporal diambil di sekitar header `Versi`/`Efektif`, bukan awal section;
- contoh sintetis diberi header versi/efektif agar pertanyaan temporal punya
  bukti tekstual di konteks;
- contoh `penilaian_referensi` tetap dihapus; batas kata tetap 90.

Catatan komparabilitas:

- Perubahan data training hanya mengubah adapter B5, sehingga B0–B4 lama tetap
  dapat dipakai sebagai pembanding **selama prompt/retrieval/verifier/sampling
  inference tidak berubah**.
- `build_verifier_instruction` sempat diperbaiki. Karena itu, B4 lama dengan
  verifier tidak boleh dibandingkan langsung dengan B5 v3 yang memakai instruksi
  repair baru. B4 perlu dijalankan ulang sebagai `B4 v2` dengan instruksi baru.
- B4 no-verifier lama tetap dapat dipakai untuk perbandingan A3 karena verifier
  tidak aktif.

---

## 8. Hasil B5 v3 dan eksperimen repetisi

### 8.1. V3 tidak lebih baik dari v2

| Kondisi | Valid | F1 | Over-abstain | Sitasi/item | Doc citation recall | Easy F1 | Multi-hop F1 | Temporal F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| B5 v2 no-verifier | 0.938 | **0.161** | **0.083** | 0.875 | **0.500** | 0.242 | 0.159 | **0.244** |
| B5 v3 no-verifier | 0.812 | 0.095 | 0.417 | 0.250 | 0.236 | **0.291** | **0.000** | 0.089 |
| B5 v3 + verifier | — | — | — | — | — | — | — | — |

V3 invalid: `Q006`, `Q056`, `Q061` (semua menyentuh `completion_tokens=1536`).
V3 multi-hop abstain total (over-abstain `1.00`), temporal turun dari `0.244` ke
`0.089`. V3 hanya menang tipis di `easy`.

**Keputusan:** v3 **tidak dipakai** sebagai kandidat final; v2 tetap basis terbaik
B5 saat ini. Artefak v3 tetap disimpan.

### 8.2. B4 dengan instruksi repair baru

| Kondisi | F1 | Over-abstain | False-confident | Sitasi/item | Doc citation recall |
|---|---:|---:|---:|---:|---:|
| B4 verifier lama | 0.081 | 0.667 | 0.000 | 0.438 | 0.264 |
| B4 verifier baru | 0.124 | 0.500 | 0.000 | 0.688 | 0.361 |
| B4 no-verifier | **0.272** | 0.000 | 0.500 | 1.375 | 0.500 |

Instruksi repair baru memperbaiki B4, tetapi `easy` masih over-abstain `1.00`.

### 8.3. Repetition penalty 1.05

| Kondisi | Valid | F1 | Over-abstain | Temporal F1 | Catatan |
|---|---:|---:|---:|---:|---|
| B4 rp=1.05 | 0.938 | 0.099 | 0.500 | 0.323 | invalid `Q050` |
| B5 v1 rp=1.05 | 0.938 | 0.060 | 0.583 | 0.000 | invalid `Q006` |

`repetition_penalty=1.05` tidak memperbaiki B5 dan tidak menghilangkan over-abstain
B4 `easy`. Jangan jadikan default final tanpa uji lebih lanjut.
