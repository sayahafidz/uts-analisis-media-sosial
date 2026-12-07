# Proyek UTS Analisis Media Sosial — Topik 2 (Penggunaan AI Generatif di Kampus dan Tempat Kerja)

Paket proyek lengkap untuk **Ujian Tengah Semester (UTS) Mata Kuliah Analisis Media Sosial** Program Studi Sistem Informasi PJJ S1, Universitas Siber Asia (Semester Ganjil 2026/2027).

## Struktur Direktori
- `config_kelompok.json` — Konfigurasi terpusat identitas kelompok (Nama, NIM, Kelas, Pembagian Peran, dan Pernyataan Penggunaan AI).
- `src/01_collect_youtube.py` — Pengumpulan komentar publik YouTube berbahasa Indonesia periode 6 bulan terakhir (`2026-06-07` s/d `2026-12-07`), deduplikasi, dan anonimisasi PII langsung di memori.
- `src/02_preprocess.py` — Pipeline preprocessing teks Bahasa Indonesia (URL/mention/hashtag/emoji, case folding, normalisasi slang media sosial, selective stopword removal yang mempertahankan negasi, dan stemming Sastrawi).
- `src/03_label_sentiment.py` — Pelabelan sentimen 3 kelas (`Positif`, `Netral`, `Negatif`) menggunakan InSet Lexicon + ekstensi domain AI/kampus/kerja + kurasi audit manual (`data/manual_review_overrides.csv`).
- `src/04_train_evaluate.py` — Pelatihan & evaluasi 3 model (`Naive Bayes`, `SVM LinearSVC`, `Logistic Regression`) berbasis `Pipeline` TF-IDF bebas *data leakage*, 5-Fold Stratified CV, eksperimen `class_weight='balanced'`, error analysis, dan pembangkitan 6 grafik resolusi 300 DPI.
- `src/05_generate_report.py` — Pembangkitan laporan akademis PDF (`laporan/Laporan_UTS_AMS_Kelompok.pdf`) secara dinamis dari seluruh keluaran data & metrik.
- `src/06_generate_presentation.py` — Pembangkitan slide PowerPoint (`presentasi/Slide_Presentasi_UTS_AMS.pptx`).
- `notebooks/UTS_AMS_Analisis_Sentimen_AI_Generatif.ipynb` — Jupyter Notebook end-to-end beserta seluruh output eksekusi.
- `presentasi/Naskah_Presentasi_10_15_Menit.md` — Naskah berbicara berdurasi ~13 menit untuk 4 anggota kelompok + tanya jawab antisipasi dosen.

## Cara Mengisi Nama, NIM, dan Kelas Anggota Kelompok
1. Buka file `config_kelompok.json` dan ganti bagian placeholder (`kelas`, `nama_kelompok`, serta `nama` dan `nim` untuk keempat anggota).
2. Jalankan perintah berikut untuk memperbarui Laporan PDF dan Slide PPTX secara otomatis:

```bash
.venv/bin/python src/05_generate_report.py
.venv/bin/python src/06_generate_presentation.py
```

## Menjalankan Ulang Seluruh Pipeline Analisis
```bash
.venv/bin/python src/02_preprocess.py
.venv/bin/python src/03_label_sentiment.py
.venv/bin/python src/04_train_evaluate.py
.venv/bin/python src/05_generate_report.py
.venv/bin/python src/06_generate_presentation.py
```
