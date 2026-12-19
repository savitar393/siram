# Changelog benchmark v1.1

Dibuat: 2026-12-19T16:55:54.166104
Induk: v1.0 (`split_manifest.json` SHA-256 `9d744a893236a50f0ff2366dbd766db9d21296095ffc1c3ccc2bba49863264be`)
Korpus acuan: v1.1 (`corpus_sha256` `35d400c73940ba3342619b20252b222b149a74570a2d78aafe7dc0b1625353fb`)

## Yang berubah

| Perubahan | Jumlah |
|---|---:|
| Baris `qrels.jsonl` yang diubah | 58 |
| `effective_date` format `M/D/YYYY` menjadi ISO | 57 |
| `effective_date` atau `version` disinkronkan ke korpus v1.1 | 1 |

Rincian per baris: `qrels_v1_1_changes.jsonl`.

## Yang tidak berubah

- Teks query, `gold_answer`, `filters`, split train/dev/test (16/16/68), dan seluruh berkas `benchmark_*.jsonl`
  (hash sama persis dengan v1.0: train, dev, test, all, adjudication_log).
- `relevance_level`, `answerability`, dan `evidence_span` seluruh 304 qrels. Label anotator tidak diubah.
- `agreed_annotations.jsonl`, `disagreement_log.csv`, dan lembar anotator. Karena `qrels.jsonl` v1.1 ditambal setelah
  penguncian, menjalankan ulang `siram benchmark lock` akan menghasilkan qrels v1.0; gunakan skrip ini sebagai sumber.

## Keputusan yang sengaja ditunda (butuh anotator atau keputusan tim)

1. **7 qrels `rel=1` pada 5 query unanswerable** (Q078, Q080, Q084, Q087, Q092). Pedoman anotasi mendefinisikan
   `rel=1` sebagai "relevan sebagian (konteks pendukung)", jadi baris itu bisa berarti dokumen pengecoh yang berkaitan
   topik, bukan kesalahan pasti. Label tidak diubah; evaluator retrieval harus mengecualikan query unanswerable
   (atau melaporkannya sebagai near-miss) dan perlu dicatat di Limitations.
2. **13 query dengan celah pooling** (Q001 dan 12 multi-hop) dan **10 gold answer ter-concat** memerlukan dua anotator.
3. **Field `filters`** pada `benchmark_*.jsonl` berisi metadata dokumen gold (`gold_scope`). Pipeline tidak boleh
   membacanya untuk retrieval; larangan ditegakkan oleh patch P2 dan gerbang G2.

## Pemeriksaan keselamatan

- Dokumen yang `effective_date`/`version`/`content_hash`-nya berubah antara korpus v1.0 dan v1.1: 138.
- Query yang `relevant_doc_ids`-nya menyentuh dokumen itu: ['Q006', 'Q016', 'Q048'].
- Qrels pada dokumen yang tanggal atau versinya berubah: [('Q091', 0)].
- Query yang dokumen relevannya berubah hanya karena penyamaran PII (teks di luar `evidence_span`): lihat daftar query terdampak di atas.
- `evidence_span` yang masih ditemukan pada teks korpus v1.1: 197 dari 197; hilang: tidak ada.
