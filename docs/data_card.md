# Data Card — Korpus RPS UNS

## Sumber

- **Sumber**: OCW Universitas Sebelas Maret, `https://ocw.uns.ac.id`
- **Jenis**: Rencana Pembelajaran Semester (RPS) dalam PDF
- **Lisensi/peruntukan**: dokumen akademik publik untuk riset dan pendidikan;
  pertahankan atribusi dan versi sumber.
- **Cakupan**: 11 fakultas/sekolah, berbagai program studi dan jenjang
  (S1, S2, S3, D3/D4, profesi, spesialis).

## Ukuran

| Item | Nilai |
|---|---:|
| PDF input | 6.313 |
| Dokumen setelah deduplikasi | 6.291 |
| Duplikat versi dihapus | 18 |
| Duplikat exact dihapus | 0 |
| Near-duplicate dihapus | 4 |
| Tahun/versi | bervariasi, mengikuti field RPS |

Angka aktual dapat berubah jika dataset OCW diperbarui.

## Struktur

```text
data/dataset/<FAKULTAS>/<PRODI>/<TAHUN>/<file>.pdf
```

Metadata yang diekstrak:

- fakultas, prodi, jenjang;
- kode/nama mata kuliah, SKS, semester, jenis MK;
- dosen pengembang, kaprodi;
- versi/perbaikan, tanggal dibuat/edit, tanggal efektif;
- seksi: identitas, CPL/CPMK, deskripsi/bahan kajian, penilaian/referensi,
  rencana pembelajaran, rubrik/lampiran.

## Privasi dan etika

- Jangan menambahkan PII baru ke korpus.
- Jangan mengirim dokumen nonpublik atau data pribadi ke penyedia model eksternal
  tanpa dasar yang jelas.
- Nama dosen yang tercantum di RPS adalah informasi akademik publik; hindari
  mengekstrak kontak pribadi yang tidak diperlukan.
- Benchmark `gold_answer`/qrels adalah answer key dan tidak boleh dimasukkan ke
  prompt model.

### Penyamaran PII (korpus v1.1)

`siram ingest` menyamarkan PII sebelum metadata, hash, dan chunk dibuat
(`src/siram/ingestion/pii.py`):

| Jenis | Aturan | Pengganti |
|---|---|---|
| NIP | 18 digit dengan struktur tanggal lahir, TMT, dan jenis kelamin valid; pemisah spasi atau titik diizinkan | `[NIP_DIREDAKSI]` |
| NIP dalam Base64 pada nama file | token yang dekodenya NIP valid | stem file jadi `redacted-<sha8>` pada metadata |
| Email | pola alamat email standar | `[EMAIL_DIREDAKSI]` |
| Telepon | hanya bila didahului kata kunci (telp, hp, wa, whatsapp, phone, kontak, mobile) | `[TELEPON_DIREDAKSI]` |

Sengaja tidak disamarkan: nama dosen pengembang (informasi publik di OCW), kode MK
(banyak diawali `08` sehingga pola angka telanjang menimbulkan salah deteksi),
tahun, SKS, NIDN, NIM. Nomor telepon tanpa kata kunci tidak terdeteksi; ini batas
yang diketahui.

PDF asli tidak diubah. Peta `path_bersih -> path_asli` disimpan di
`data/private/path_map.json` (masuk `.gitignore`, jangan dibagikan). Hitungan per
jenis ada di `docs/pii_report.md` (`make pii-report`; `FAIL=1` untuk gagal bila
masih ada PII). Benchmark (query, gold answer, qrels, lembar anotator) tidak
mengandung PII dan tidak berubah.

## Keterbatasan

- Kualitas ekstraksi bergantung pada PyMuPDF dan struktur PDF; OCR/teks rusak
  dapat menurunkan kualitas chunk.
- Beberapa RPS hanya memuat seksi identitas (mis. MEKANIKA di Pendidikan Fisika),
  sehingga pertanyaan tentang CPL/materi tidak selalu dapat dijawab penuh.
- Versi/tanggal efektif tidak selalu konsisten antar dokumen.
- Dokumen dapat berubah di OCW; gunakan `source_register.json` dan hash untuk
  mengunci versi yang dipakai.

## Verifikasi

```bash
.venv/bin/python scripts/verify_artifacts.py --deep
```

Lihat `source_register.json` untuk daftar dokumen, `content_hash`, dan
`corpus_content_sha256`.
