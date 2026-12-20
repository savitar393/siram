# Laporan PII

Dibuat: 2026-12-19T14:30:52  
Nilai PII tidak pernah dicetak; hanya jumlah dan ID rekaman.

| Sumber | Rekaman | NIP | Email | Telepon | Path Base64-NIP | Status |
|---|---:|---:|---:|---:|---:|---|
| corpus_structured | 6291 | 0 | 0 | 0 | 0 | bersih |
| chunks_fixed_small | 144713 | 0 | 0 | 0 | 0 | bersih |
| chunks_fixed_large | 70327 | 0 | 0 | 0 | 0 | bersih |
| chunks_section_aware | 93565 | 0 | 0 | 0 | 0 | bersih |
| chunks_hierarchical | 200391 | 0 | 0 | 0 | 0 | bersih |
| benchmark | 21 | 0 | 0 | 0 | 0 | bersih |

Kolom NIP, Email, dan Telepon menghitung **rekaman** (dokumen, chunk, atau berkas) yang mengandung jenis itu.

## Aturan deteksi

- NIP: 18 digit dengan struktur tanggal lahir, TMT, dan jenis kelamin valid; pemisah spasi atau titik diizinkan.
- Email: pola alamat email standar.
- Telepon: hanya bila didahului kata kunci (telp, hp, wa, whatsapp, phone, kontak, mobile).
- NIP dalam Base64 pada nama file: token yang hasil dekodenya 18 digit NIP valid.
- Tidak disamarkan: nama dosen pengembang (informasi publik OCW), kode MK, tahun, SKS, NIDN, NIM.

