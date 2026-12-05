# Targeted adjudication Q004 dan Q026

Tanggal: 2026-12-05

## Alasan

Pooling awal memakai `top_k=3` dokumen dan hanya mengambil satu seksi per dokumen.
Untuk dua query ini, dokumen target berada di luar tiga kandidat teratas, sehingga
annotator hanya melihat kandidat non-target dan memberi `relevance_level=0` pada
semua kandidat. Query tetap `answerable` karena dokumen target ada di korpus dan
`gold_answer` disusun dari dokumen tersebut.

Ini adalah **pooling coverage failure**, bukan kesalahan anotator.

## Q004 — HUKUM PERUSAHAAN

- Query: “Apa saja komponen penilaian dan buku referensi yang digunakan pada mata kuliah HUKUM PERUSAHAAN di FH?”
- Dokumen target: `fh_s1_ilmu_hukum_03313220222` (HUKUM PERUSAHAAN, 2026-v2, efektif 2023-02-01)
- Seksi: `penilaian_referensi`
- Peringkat BM25 filtered: dokumen peringkat 4; seksi `penilaian_referensi` peringkat 53.
- Keputusan adjudikasi: `relevance_level=2`
- Dasar: seksi memuat komponen penilaian (Aktivitas Partisipatif/Case Method 50%, UTS 25%, UAS 25%) dan daftar referensi yang persis menjawab query.

## Q026 — MEKANIKA vs Asesmen Pembelajaran Fisika

- Query: “Bagaimana perbedaan fokus materi dan capaian pembelajaran antara mata kuliah MEKANIKA dan Asesmen Pembelajaran Fisika pada prodi S1 Pendidikan Fisika (FKIP)?”
- Dokumen target 1: `fkip_s1_pendidikan_fisika_02053242051` (Asesmen Pembelajaran Fisika, 2025-v0, efektif 2025-02-01)
  - Seksi `cpl_cpmk`: peringkat 6 filtered; relevance 2.
  - Seksi `deskripsi_bahan_kajian`: peringkat 7 filtered; relevance 2.
  - Dasar: memuat PLO-5/CPMK dan fokus materi penilaian pembelajaran fisika.
- Dokumen target 2: `fkip_s1_pendidikan_fisika_02053143014` (MEKANIKA, 2023-v0, efektif 2023-08-01)
  - Seksi `identitas`: peringkat 20 filtered; relevance 1.
  - Dasar: RPS MEKANIKA hanya memuat seksi identitas (117 kata), tanpa CPL/CPMK, bahan kajian, atau penilaian. Relevansi 1 menandai bukti parsial bahwa fokus materi/CPL tidak tercatat.

## Metode

Empat baris adjudikasi terarah ditambahkan ke `disagreement_log.csv` dengan
`conflict_fields=pooling_gap_targeted_adjudication`. Kandidat ini tidak pernah
dilihat oleh annotator A/B pada pool awal, sehingga bukan anotasi blind.
`resolution_note` menjelaskan alasan dan peringkat pooling.

## Dampak

- `qrels.jsonl`: 300 → 304 baris.
- Qrels relevance ≥1: 136 → 140.
- Seluruh 51 query answerable di test sekarang memiliki minimal satu qrel positif.
- Split tidak berubah: train 16, dev 16, test 68.
- `split_manifest.json` diperbarui dan di-hash ulang.

## Batasan

Karena kandidat target tidak ada di pool awal, ini adalah perbaikan pasca-pooling.
Untuk benchmark yang sepenuhnya blind, sebaiknya lakukan re-pooling dengan
`top_k` lebih besar, sertakan `seed_doc_ids`, dan sertakan beberapa seksi per
dokumen (terutama `penilaian_referensi`, `cpl_cpmk`, dan `deskripsi_bahan_kajian`).
