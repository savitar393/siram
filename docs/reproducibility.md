# Reproducibility SIRAM

Dokumen ini menjelaskan cara membuat hasil SIRAM dapat diulang di mesin lain.
Prinsipnya: **pisahkan identitas isi dari representasi file**, catat semua versi,
dan jangan mengubah benchmark setelah test dipakai.

## 1. Dua jenis hash

| Hash | Dihitung dari | Kapan berubah |
|---|---|---|
| `corpus_file_sha256` | byte `corpus_structured.jsonl` | path/metadata/format file berubah |
| `corpus_content_sha256` | `(doc_id, content_hash, versi, metadata inti)` | isi dokumen/metadata inti berubah |
| `chunk_file_sha256` | byte `chunks_<strategi>.jsonl` | metadata/path/format chunk berubah |
| `chunk_texts_sha256` | `(chunk_id, text)` | teks atau ID chunk berubah |
| `npz_sha256` | byte file embedding `.npz` | file embedding berubah |
| `texts_fingerprint` | urutan teks yang di-embed | input embedding berubah |

Contoh: dua run dengan path dataset berbeda dapat memiliki
`corpus_file_sha256` berbeda tetapi `corpus_content_sha256` sama. Itu bukan
masalah; berarti isinya sama dan representasi path-nya berbeda.

## 2. Path relatif

`scan_dataset_directory` menyimpan `local_pdf_path` relatif terhadap dataset root,
misalnya:

```text
FATISDA/Informatika/12013120218_....pdf
```

Path absolut tetap ada di `resolved_pdf_path` untuk I/O. Dengan begitu, corpus dan
chunk tidak berubah hanya karena proyek dipindah dari `/home/a/...` ke
`/media/b/...`.

## 3. Statistik dan manifest per strategi

Setiap `siram chunk` menulis:

```text
data/processed/chunk_stats/<strategi>.json
data/processed/chunk_stats.json          # gabungan, tidak menimpa strategi lain
```

Setiap `siram index` menulis:

```text
data/processed/index_manifest/<strategi>.json
data/processed/index_manifest_qdrant.json  # gabungan
```

Dengan demikian, run `fixed_small` tidak menghapus catatan `fixed_large`.

## 4. Manifest induk per run

Setiap run generasi menulis:

```text
results/<config>/run_<n>/run_manifest.json
```

Isinya:

- commit Git dan status dirty;
- versi Python, paket, Torch/CUDA/GPU;
- nama dan digest model;
- prompt ID/version/fingerprint;
- sampling;
- retrieval (collection, mode, top-k, filter);
- hash file split, qrels, dan `split_manifest.json`;
- hash `manifest.json` run tersebut.

`manifest.json` lama tetap dipertahankan untuk kompatibilitas.

## 5. Environment lock

Buat:

```bash
.venv/bin/python scripts/lock_environment.py
```

Hasilnya `environment.lock.json`, berisi:

- versi paket (`sentence-transformers`, `torch`, `qdrant-client`, `pymupdf`, dll.);
- revisi model embedding;
- nama model reranker dan generator;
- image Docker dari `compose.yaml`;
- hash `pyproject.toml`, `uv.lock`, dan `compose.yaml`.

Gunakan:

```bash
uv sync --frozen
```

Jangan menjalankan `uv lock --upgrade` setelah benchmark dikunci tanpa membuat
versi eksperimen baru.

## 6. Benchmark terkunci

`data/benchmark/split_manifest.json` menyimpan SHA-256 untuk split dan qrels.
Aturan:

1. Jangan mengubah `qrels.jsonl`, `benchmark_test.jsonl`, atau split setelah test
   dipakai untuk melihat hasil model.
2. Gunakan `dev` untuk memilih konfigurasi.
3. Gunakan `test` hanya untuk laporan akhir.
4. Jika benchmark harus diperbaiki, buat versi baru, lock ulang, lalu jalankan
   ulang semua konfigurasi yang dibandingkan.
5. Verifikasi dengan:

```bash
.venv/bin/python scripts/verify_artifacts.py --deep
```

Benchmark saat ini: 100 query, 304 qrels, split 16/16/68, 51 query answerable di
test. Q004/Q026 memiliki adjudikasi terarah karena pooling awal tidak memasukkan
dokumen target; lihat `data/benchmark/targeted_adjudication_Q004_Q026.md`.

## 7. Perintah reproduksi

Dari folder `siram/`:

```bash
make setup
make services
make ingest
make chunk STRATEGIES="fixed_large"
make embed STRATEGY=fixed_large
make index STRATEGY=fixed_large COLLECTION=siram_fixed_large_e5small_384
make verify STRATEGY=fixed_large
```

Atau:

```bash
./scripts/reproduce.sh
```

Untuk menjalankan B0–B4:

```bash
make generate CONFIG=b0 SPLIT=test RUNS=3
make generate CONFIG=b1 SPLIT=test RUNS=3
```

B5 (LoRA/QLoRA) bersifat opsional dan tidak termasuk `make reproduce` default.
Data, training, dan server adapter dijelaskan di
[`docs/b5.md`](b5.md); manifest training mencatat hash data, revisi snapshot HF,
hyperparameter, peak VRAM, dan hash adapter.

## 8. Ekspektasi artefak

| Artefak | Nilai referensi |
|---|---:|
| PDF input | 6.313 |
| Dokumen korpus | 6.291 |
| Chunk `fixed_small` | 144.714 |
| Chunk `fixed_large` | 70.327 |
| Chunk `section_aware` | 93.565 |
| Chunk `hierarchical` | 200.391 |
| Dimensi embedding | 384 |
| Query benchmark | 100 |
| Qrels | 304 |
| Split | 16 / 16 / 68 |
| Query test answerable | 51 |

Angka ini dapat berubah jika dataset atau strategi diubah; dalam hal itu,
perbarui `verify_artifacts.py` dan dokumentasi versi.

## 9. Batasan

- GPU dapat menghasilkan perbedaan float sangat kecil; gunakan toleransi
  `cosine >= 0.9999` atau `np.allclose`, bukan `np.array_equal`.
- `source_local_path` sengaja relatif; jangan membandingkan file hash mentah
  antar mesin tanpa membandingkan content hash.
- Benchmark Q004/Q026 adalah adjudikasi terarah pasca-pooling, bukan anotasi
  blind ulang. Untuk benchmark yang sepenuhnya blind, lakukan re-pooling dengan
  `top_k` lebih besar dan sertakan `seed_doc_ids`.
