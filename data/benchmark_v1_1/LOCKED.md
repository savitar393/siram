# Benchmark terkunci (v1.1)

Status: **LOCKED**  
Tanggal lock: 2026-12-19 (v1.1; v1.0: 2026-12-05)  
Aturan anotasi: `1.0`

## Isi

| Item | Nilai |
|---|---:|
| Query | 100 |
| Qrels | 304 |
| Qrels relevance ≥ 1 | 140 |
| Split | train 16 / dev 16 / test 68 |
| Query test answerable | 51 |
| Query test answerable dengan qrel positif | 51 |

## Aturan

1. Jangan mengubah `qrels.jsonl`, `benchmark_test.jsonl`, atau split setelah test
   dipakai untuk melihat hasil model.
2. Gunakan `benchmark_dev.jsonl` untuk memilih konfigurasi.
3. Gunakan `benchmark_test.jsonl` hanya untuk laporan akhir.
4. Jangan memasukkan `gold_answer`, qrels, atau label test ke prompt.
5. Jika benchmark harus diperbaiki, buat versi baru, lock ulang, lalu jalankan
   ulang semua konfigurasi B yang dibandingkan.

## Verifikasi

```bash
cd siram
.venv/bin/python scripts/verify_artifacts.py --deep
```

`split_manifest.json` menyimpan SHA-256 untuk setiap file split, qrels, dan log
adjudikasi. Jika hash tidak cocok, benchmark dianggap berubah.

## Catatan Q004/Q026

Q004 dan Q026 memiliki adjudikasi terarah karena pooling awal `top_k=3` tidak
memasukkan dokumen target. Detail ada di
`targeted_adjudication_Q004_Q026.md`. Ini adalah perbaikan pasca-pooling, bukan
anotasi blind ulang.

## Versi 1.1

Lihat `CHANGELOG_v1.1.md`. Hanya format dan sinkronisasi tanggal/versi pada `qrels.jsonl` yang berubah; label anotator, query, gold answer, dan split sama dengan v1.0.
