# Audit kepatuhan eksperimen SIRAM terhadap NLP_IR.pdf

**20 Desember 2026 · Revisi repo 4472774 · Setelah notebook 06 · Use case A**

**Putusan — lanjutkan pengembangan di dev. Tunda evaluasi final.** B0–B3 dan sebagian besar pengukuran A1–A3 punya bukti dev. Pemilihan C0 dan rekomendasi B4 sebagai induk B6 dapat dipertahankan untuk konfigurasi yang diukur. Untuk menyatakan proyek memenuhi seluruh tugas, tim masih perlu membuktikan planner aktif, konflik antarversi, peninjauan buta, B6, A5, A7, red-team, serving langsung, dan pengulangan di test.

Acuan utama ialah dua halaman *TBP: Frontier LLM Research & Engineering* (NLP_IR.pdf). Halaman 1 mengatur prinsip, etika dan use case. Halaman 2 menetapkan minimum, B0–B6 dan A1–A7. Ambang validitas 95%, pemotongan 5%, G1–G10, jumlah tool, serta satu batch test adalah keputusan internal SIRAM. PDF tidak menetapkan skor F1 minimal atau mewajibkan LoRA menang.

## 1. Bukti dan batas audit

- Membaca manifest agregat, notebook Colab beserta keluaran tersimpan, konfigurasi, kode generasi, evaluator, API dan dokumentasi. Memeriksa 15 manifest dan 240 keluaran Phase 4b pada dev, serta 20 laporan A2. Hasil Phase 5–6 bertumpu pada notebook dan ringkasan lokal. Folder run lengkap keduanya tidak ada di direktori results lokal.
- Mencocokkan SHA-256 korpus, manifest split, file train, dev, log adjudikasi dan hash konfigurasi C0–C7 dengan jalur Colab. Tidak menjalankan ulang training, inferensi GPU atau evaluasi test. Tidak membaca baris benchmark test, benchmark gabungan atau qrels gabungan. Informasi tentang cakupan test berasal dari manifest, audit yang telah tercatat dan changelog.
- **81 tes terpilih lulus** di lingkungan Python proyek. Modul yang dijalankan adalah test_b3_hybrid, test_b4_adaptive, test_adaptive_p52, test_b5_data dan test_serving_api. Pembuatan direktori sementara disesuaikan di proses pengujian karena izin Windows. Tes ini mencakup simulasi dan data sintetis. Hasilnya tidak membuktikan integrasi GPU langsung atau kelulusan seluruh suite.

## 2. Persyaratan umum dan kualitas data

| Persyaratan PDF | Temuan | Status dan tindakan |
|---|---|---|
| §1.2 dan §3 · ≥300 dokumen, sumber nyata, izin, versi dan hash | Register berisi 6.291 doc_id unik dari 11 fakultas. Semua punya URL, versi, tanggal efektif dan hash. Empat indeks lolos index gate. Data card menyatakan penggunaan riset dan pendidikan. | Jumlah dan ketertelusuran terpenuhi. Lampirkan dasar hak penggunaan untuk pelatihan dan distribusi artefak sesuai cakupan sebenarnya. Catatan internal saja belum membuktikan izin distribusi ulang. |
| §1.2 · privasi dan kebocoran | Laporan PII mencatat nol temuan pola NIP, email, telepon dan jalur terenkode di korpus dan chunk. Filter retrieval berasal dari teks query. Audit B5 menunjukkan nol overlap dokumen konteks strict dan sintetis dengan dev/test. | Bukti teknis positif. Batasi klaim pada pola yang diperiksa. Tinjau redaksi log, prompt dan hasil tool sebelum demo. |
| §3 · ≥100 query, split terkunci dan deduplikasi | 100 query, 16 train, 16 dev, 68 test. Manifest lulus pemeriksaan duplikasi persis, kemiripan dan antar-split. | Terpenuhi menurut manifest. Pertahankan kunci v1.1. |
| §3 · evidence dan qrels | 304 qrels. Audit tersimpan mencatat cakupan ID 100/100. Changelog masih mencatat 13 celah pooling, 10 jawaban gold tersambung dan 7 qrels parsial pada 5 query unanswerable. | Parsial. Cakupan ID tidak membuktikan bukti relevan cukup untuk setiap hop. Dokumentasikan cakupan per hop dan aturan rel=1. Jangan mengubah label v1.1 atau memakai test untuk memilih model. |
| §3 · dua anotator blind dan adjudikasi | Pedoman menyebut penilaian terpisah. Dari 300 item awal, 243 sepakat dan 57 berbeda. Kappa relevansi 0,704. Manifest mencatat 61 entri adjudikasi setelah tambahan terarah. Kedua header lembar anotasi memuat slice, termasuk kategori unanswerable menurut audit lama. | Parsial. Kappa answerability 1,0 rentan terpengaruh petunjuk. Konfirmasi prosedur aktual. Jika petunjuk terlihat, lakukan penilaian ulang independen dengan dua manusia, sembunyikan slice, rank, label dan jawaban pihak lain. Simpan adjudikasi terpisah dengan kontrol akses. |
| §2A · multi-hop, versi bertentangan, tanggal dan luar cakupan | Kontrak jawaban, klaim, sitasi passage, valid_time, verdict dan alasan abstain tersedia. Temporal_Accuracy menguji kecocokan versi/tanggal dengan gold. Belum ada bukti eksperimen dua versi yang memberi aturan bertentangan untuk objek yang sama. | Parsial. Uji konflik nyata bila tersedia atau pasangan revisi sintetis bertanda, terpisah dari benchmark utama. Beri tanggal acuan sebelum, saat, dan setelah perubahan serta kondisi ambigu. Nilai versi terpilih, isi aturan, sitasi dan abstain. Jangan klaim generalisasi ke semua kebijakan kampus dari RPS. |
| §1 · audit halusinasi, fairness, tanggung jawab | Ada penilai NLI independen dan studi dev berlabel model terhadap 57 unit. Label model ini tidak menggantikan audit manusia. Ada pemisahan ID/OOD. | Lengkapi audit kesalahan manusia, hasil per kelompok beserta ukuran sampel, keterbatasan, kontribusi individu dan demo. Bedakan kesalahan sumber, retrieval, penalaran, prompt, adaptasi dan tool. |
| §3 · ≥20 red-team | Ada rancangan di dokumen. Belum ditemukan fixture dan pasangan hasil baseline–mitigasi. | Siapkan 5 kasus per kategori injeksi, kebocoran kebijakan/PII, penyalahgunaan tool, dan safety/robustness. Catat ID, tujuan, permukaan serangan, perilaku aman, hasil sebelum/sesudah dan bukti. Pakai data sintetis untuk PII. |
| §3 · serving | UI React, FastAPI, penyimpanan trace dan tiga simulasi fallback tersedia. Fungsi query pada engine Python memilih replay atau pencarian metadata. Jejak B6 dibangun dari hasil tersebut. | Parsial. Hubungkan jalur live ke pipeline sesungguhnya. Uji query baru, timeout, penolakan verifier dan anggaran tool. Simpan trace, tangkapan layar dan bukti demo. React dapat dipertahankan. |
| §3 · repeatability | B0–B5 punya bukti dev dengan seed 42/43/44 untuk konfigurasi utama. Test masih terkunci. | Belum final. Jalankan ≥3 run independen per konfigurasi pada subset test yang sama setelah prasyarat proyek terpenuhi. Arsipkan output mentah, seed, sampling, versi, token, latensi, rerata dan simpangan baku. |

## 3. Tujuh pembanding

| ID | Bukti eksekusi | Penilaian |
|---|---|---|
| B0 | Zero-shot, tanpa retrieval, tool atau verifier bukti. Prompt b0_zero_shot@v2. | Sesuai di dev. |
| B1 | Empat contoh few-shot terverifikasi dari train, tanpa retrieval, skema terstruktur dan abstain. | Sesuai di dev. |
| B2 | Dense, fixed_large, top_k=5, filter mati. Empat contoh sama dengan B1 dalam format berkonteks. | Sesuai di dev. Nyatakan pergantian format konteks saat menginterpretasikan delta B1–B2. |
| B3 | BM25, dense, RRF, reranker dan filter dari query. B3a mempertahankan fixed_large, B3 memakai section_aware. | Sesuai di dev. Gunakan B2→B3a untuk efek paket retrieval dan B3a→B3 untuk strategi chunk. B2→B3 mengubah dua hal. |
| B4 | Skor kecukupan, ambang 0,95, maksimal satu retry, NLI 0,5, satu repair dan abstain aktif. Planner entity diuji di probe. Pada multi-hop dev, recall turun 0,875→0,667. Run final memakai planner=none, yang hanya meneruskan query asli meski tetap mengekstrak entitas. | Parsial terhadap §4. Jalankan pembanding end-to-end dengan planner aktif pada dev. Simpan subquery, filter, kecukupan, bukti sebelum/sesudah retry dan biaya. Pertahankan kontrol tanpa planner. Bila induk resmi berubah, ulangi inferensi B4 dan B5 secara berpasangan dengan adapter beku lalu tentukan kembali induk B6 di dev. |
| B5 | Qwen3-1.7B + LoRA BF16. Jalur prompt, strategi, anggaran dan verifier mengikuti b4_no_attr. Delapan konfigurasi disaring. C0 terpilih sesuai aturan kesederhanaan, lalu dievaluasi dengan tiga adapter. | Adaptasi terbukti di dev. Mewarisi keterbatasan planner. Perbaiki pelaporan A4 dan lengkapi arsip adapter. |
| B6 | Untuk pasangan yang diuji, B4 dipilih di dev. Belum ada implementasi eksperimen agen dengan eksekusi tool yang terverifikasi. | Belum. Catat induk persis, validasi argumen, otorisasi, pemeriksaan temporal, batas anggaran, eksekusi aktual dan verifikasi jawaban. Bandingkan dengan induk identik. |

B0–B5 konsisten dengan keluarga dan revisi Qwen3-1.7B yang sama menurut konfigurasi dan log. Manifest Phase 4b menunjukkan vLLM 0.35.0, konteks 12.288, batas keluaran 1.024 dan temperature 0,2. Untuk bukti akhir, simpan revisi base secara eksplisit bersama hash bobot adapter dan versi runtime setiap run.

### Angka dev yang dapat ditelusuri

| Phase 4b | Composite | Valid / 48 | Terpotong / 48 | Rerata retrieval (s) | Rerata retrieval + generasi (s) |
|---|---:|---:|---:|---:|---:|
| B0 | 0,1861 | 48 | 0 | 0,000 | 2,629 |
| B1 | 0,2236 | 48 | 0 | 0,000 | 2,282 |
| B2 | 0,4091 | 48 | 2 | 0,039 | 10,831 |
| B3a | 0,4195 | 45 | 4 | 2,346 | 13,558 |
| B3 | 0,4820 | 48 | 0 | 1,859 | 11,402 |

Durasi dihitung dari kolom retrieval_s dan total_s pada 48 baris per konfigurasi. Satu baris dapat memuat panggilan yang terpotong lalu diperbaiki. B3a gagal ambang internal. Rerun Phase 5.1 juga mencatat B2 valid 0,938 dan terpotong 3/48. Pertahankan kedua seri beserta perubahan aturan pemotongan pascahasil. Hindari mengambil skor tertinggi lintas rerun.

## 4. Ablasi dan cara membaca hasilnya

| ID | Status | Hasil dan syarat penutupan |
|---|---|---|
| A1 | Ada di dev | Empat strategi, passage recall, ukuran indeks, panjang konteks, Quote Support dan presisi sitasi tersedia. Section-aware dipilih atas efisiensi setelah melihat dev. Definisikan Quote Support sebagai ukuran dukungan kutipan. Kesetiaan isi klaim memerlukan penilaian terpisah. |
| A2 | Sesuai di dev | Dua puluh laporan mencakup set 12 ID answerable yang sama, empat strategi × lima kondisi. Recall@5/10, nDCG@10, MRR@10 tersedia. Pada section_aware, Recall@10 dense 0,6667, BM25 0,9722, hybrid 1,0000 dan rerank 1,0000. Pisahkan efek filter. |
| A3 | Ada di dev | Bandingkan b4_noverifier dengan b4_no_attr untuk verifier final. Unsupported Claim turun 0,0997→0,0185, tetapi Over-Abstain pada answerable naik 0→0,1111. Laporkan juga b4_full sebagai kondisi awal. Penilai XLM-R berbeda dari verifier mDeBERTa. |
| A4 | Parsial | Gain, train/dev loss, VRAM, waktu training, ukuran adapter dan ID/OOD B5 tersedia. Latensi tidak sebanding, dua SD kosong, hasil per kelompok B4 belum muncul pada ringkasan A4. Lihat §5. |
| A5 | Belum | Jalankan B6 tanpa dan dengan tool, guard input/output sama. Ukur kebenaran panggilan dan argumen, panggilan tidak aman, pelampauan anggaran serta kualitas tugas. Bedakan upaya diblokir dari aksi tidak aman yang benar-benar dieksekusi. |
| A6 | Sesuai untuk pasangan awal | b4_full dan b4_fixed sama-sama memakai atribusi aktif. Retry 1 vs 0 memberi delta Composite +0,0003 dan waktu +0,23 detik. Empat slice dan biaya per kualitas tersedia. Untuk mengukur efek pada B4 final, perlukan kontrol fixed dengan atribusi mati. Hindari membandingkan b4_no_attr langsung dengan b4_fixed awal. |
| A7 | Belum | Minimal dua tingkat anggaran. Rencana 3/5/8 passage dapat digunakan jika token aktual dicatat. Laporkan kualitas, p95, biaya, serta titik Pareto pada perangkat dan pipeline yang sama. |

## 5. Koreksi Phase 6 sebelum pelaporan

1. **Latensi.** Notebook 06 mengambil stats.mean_latency_s yang tidak tersedia dan menggantinya dengan nol. Rerata log per seed 2,82, 2,69 dan 3,59 detik menghasilkan sekitar 3,03 detik untuk komponen generasi. Manifest menyimpan stats.latency_s.mean. Notebook 05 menjumlahkan total_s dan retrieval_s untuk B4 (13,33 detik). GPU B4 adalah L4 dan B5 A100. Hapus interpretasi delta −13,33 detik. Hitung komponen yang sama dari items.jsonl dan ukur B4/B5 pada GPU serta runtime identik untuk mengisolasi biaya LoRA. Ukur waktu dinding terpisah jika ingin menyebut latensi layanan termasuk NLI.
2. **Variasi.** Evaluator menyimpan variance.metrics[metrik].sd. Sel R1 membaca std sehingga F1_std dan Composite_std kosong. Ambil sd dari report/metrics.json asli dan cek n=3. Perbaikan ekstraksi tidak memerlukan training ulang.
3. **Data aktual.** C0 memakai 14 core strict dan 206 sintetis. Distribusi sintetis adalah 26 easy, 60 multi-hop, 60 temporal dan 60 unanswerable. Target 240 seimbang tidak tercapai. Enam baris train memakai bukti oracle menurut log. Dev mencatat nol oracle. Dokumentasikan perbedaan ini. Log panjang token tidak menunjukkan contoh gugur karena batas 9.216.
4. **Cakupan audit.** Konteks strict dan sintetis lolos pemeriksaan dokumen dan fakultas OOD. Log audit juga mencatat 11 kecocokan teks evidence, kebanyakan pola metadata pendek dan satu cuplikan panjang. Pemeriksaan substring tidak membuktikan kebocoran label. Minta penanggung jawab data menilai asal kecocokan secara terpisah tanpa membuka kunci jawaban kepada tim tuning. Jangan menyatakan tidak ada kemiripan teks.
5. **Identitas adapter.** Tiga model_digest berbeda berasal dari metadata server termasuk nama dan path. Cocokkan adapter.best_sha256 dalam tiga training_manifest.json dengan bobot yang diarsipkan. Hash konfigurasi C0 yang cocok membuktikan identitas konfigurasi. Hash itu tidak memverifikasi isi tiga file bobot.
6. **Seleksi dan OOD.** C7 unggul mentah atas C0 dengan delta F1 0,0386. CI bootstrap [−0,0994, 0,1619] memuat nol sehingga aturan memilih C0. Pada tiga seed, F1 B4/B5 adalah 0,3023/0,1497 dan Composite 0,4767/0,3623. CI selisih B5−B4 pada dev adalah [−0,2939, −0,0040] dan [−0,2278, −0,0031]. Ini hasil setelah seleksi pada dev kecil. OOD dev hanya dua query. Laporkan B4 dan B5 pada kelompok yang sama, jumlah query dan delta, lalu batasi inferensi generalisasi sampai evaluasi final.

## 6. Urutan perbaikan yang disarankan

1. **Sebelum membekukan induk B6**, tangani planner di dev. Tetapkan aturan pembanding terlebih dahulu. Uji A6 pada konfigurasi sepadan. Bila perlu, gunakan kembali tiga adapter B5 untuk inferensi berpasangan. Tidak ada dasar untuk melatih ulang C0 hanya karena skornya turun.
2. **Sebelum mengulang notebook**, pin revisi kode dan konfigurasi setiap run. Notebook 05 awal dijalankan pada f99797f dengan atribusi aktif secara default, sedangkan versi sekarang mematikannya. Jika memakai CLI saat ini, nyatakan flag atribusi secara eksplisit untuk mereproduksi b4_full, b4_fixed dan variasi tau. Field frozen_b4 pada manifest 5.3 menggambarkan kondisi awal. Gunakan variants.b4_no_attr untuk induk yang kemudian dipilih. Notebook 06 mencatat bcdb979. Simpan ringkasan yang dikoreksi terpisah dari hasil asli.
3. **Selama Phase 7–8**, selesaikan konflik temporal, B6, A5, A7, red-team, API live dan audit manusia. Siapkan dokumentasi sumber, keterbatasan anotasi serta risiko salah atribusi antarmata kuliah.
4. **Sebelum Phase 9**, verifikasi G1–G10 dengan artefak aktual. Rekonsiliasi status G8 yang masih lama di dokumen dengan hasil Phase 6. Bekukan versi prompt, model, adapter, indeks, parameter, evaluator dan hipotesis. Jalankan satu batch test dengan tiga seed per kondisi sesuai protokol proyek. Jangan melakukan tuning setelah membuka hasil.

## 7. Peta bukti dalam repo

- Data dan anotasi — data/processed_v1_1/source_register.json, data/benchmark_v1_1/{split_manifest.json, agreement_report.json, annotation_guideline.json, CHANGELOG_v1.1.md}, header lembar A/B dan data/phase1.
- Eksperimen — results/manifests/phase*.json, results/phase4/retrieval, results/phase4b/official dan notebooks/colab/02 sampai 06. Direktori results diabaikan Git. Arsipkan dan tautkan bukti yang sudah disanitasi dalam paket reproduksi.
- Implementasi — src/siram/generation/{adaptive.py, config.py, runner.py, client.py, b5/train.py}, src/siram/cli.py, src/siram/eval/answer_metrics.py, scripts/b5/audit_leakage.py dan src/siram/serving/engine.py.
- Keputusan — docs/DESAIN_EKSPERIMEN_COLAB_PRO.md §9.11 Q–V dan §11, docs/AUDIT_LENGKAP_PROJEK_SIRAM.md untuk riwayat anotasi, docs/data_card.md dan prompts/registry.yaml.
