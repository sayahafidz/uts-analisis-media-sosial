# Naskah Video Presentasi UTS Analisis Media Sosial (Durasi Target: ~13 Menit)

**Ketentuan Ujian:** Durasi video 10–15 menit dan **setiap anggota wajib tampil menjelaskan bagian yang ia kerjakan** (termasuk mampu menjelaskan baris kode dan hasil jawaban).

---

## Ringkasan Pembagian Waktu (Total ~13 Menit 15 Detik)
| Pembicara | Slide | Topik yang Dijelaskan | Durasi & Rentang Waktu |
|---|---|---|---|
| **Anggota 1 (Ketua & Data Engineer)** | Slide 1 – 5 | Pembukaan, Pembagian Peran, Soal 1 (Perumusan Masalah), & Soal 2 (Pengumpulan Data & Anonimisasi) | 3 menit 30 detik (`00:00 – 03:30`) |
| **Anggota 2 (NLP Specialist)** | Slide 6 – 7 | Soal 3 (Pipeline Preprocessing 5 Tahap, Kamus Slang, Contoh Nyata, & Informasi yang Hilang) | 3 menit 00 detik (`03:30 – 06:30`) |
| **Anggota 3 (ML Engineer)** | Slide 8 – 10 | Soal 4 (Pelabelan InSet + Audit Manual, TF-IDF Pipeline Anti-Leakage, Contoh Benar/Salah, & Imbalance) | 3 menit 15 detik (`06:30 – 09:45`) |
| **Anggota 4 (Evaluator & Report Lead)** | Slide 11 – 15 | Soal 5 (Metrik Evaluasi, Confusion Matrix, Accuracy Paradox, Error Analysis, Insight, Rekomendasi, & Penutup) | 3 menit 30 detik (`09:45 – 13:15`) |

---

## Naskah Per Slide

### Bagian Anggota 1 (`00:00 – 03:30`)

#### Slide 1 — Cover (`00:00 – 00:35`)
> "Assalamu'alaikum warahmatullahi wabarakatuh, salam sejahtera untuk kita semua. Yang terhormat Bapak Abdul Azzam Ajhari, S.Kom., M.Kom. selaku dosen pengampu mata kuliah Analisis Media Sosial, serta rekan-rekan sekalian. Kami dari [Nama Kelompok] kelas [Kelas] Program Studi Sistem Informasi PJJ S1 Universitas Siber Asia akan mempresentasikan hasil proyek UTS kami dengan judul *Analisis Sentimen Persepsi Publik Indonesia terhadap Penggunaan AI Generatif di Kampus dan Tempat Kerja pada Komentar YouTube*."

#### Slide 2 — Pembagian Peran & Pernyataan AI (`00:35 – 01:15`)
> "Sebelum masuk ke materi, izinkan saya memperkenalkan anggota kelompok kami beserta pembagian perannya. Saya [Nama Anggota 1] sebagai Ketua dan Data Engineer bertanggung jawab pada Soal 1 dan Soal 2. Selanjutnya [Nama Anggota 2] menangani pipeline preprocessing pada Soal 3; [Nama Anggota 3] menangani pelabelan dan pemodelan sentimen pada Soal 4; serta [Nama Anggota 4] menangani evaluasi, error analysis, rekomendasi, serta penyusunan laporan dan slide pada Soal 5. Sesuai ketentuan ujian, kami juga menyatakan penggunaan asisten AI generatif secara transparan untuk membantu penulisan kerangka kode, debugging regex, dan penyuntingan laporan, sedangkan seluruh pengujian dijalankan mandiri dan dapat kami jelaskan secara penuh."

#### Slide 3 — Soal 1: Latar Belakang & Rumusan Masalah (`01:15 – 02:05`)
> "Mengapa kami memilih Topik 2? Di tahun 2026, ChatGPT, Gemini, dan Claude sudah menjadi bagian keseharian di kampus maupun kantor. Data ILO menunjukkan sekitar 21,7% pekerjaan memiliki paparan langsung terhadap AI generatif. Fenomena ini memicu dua sisi: mahasiswa terbantu menyusun kerangka belajar tetapi rawan ketergantungan; pekerja lebih produktif tetapi cemas akan disrupsi PHK. Karena itu kami merumuskan empat pertanyaan analisis: bagaimana sebaran sentimen Positif, Netral, dan Negatif publik Indonesia dalam 6 bulan terakhir; apakah ada perbedaan antara konteks Kampus dan Dunia Kerja; model TF-IDF mana yang paling akurat dan seimbang menurut Macro F1; serta pola bahasa media sosial apa yang paling sering memicu kesalahan prediksi."

#### Slide 4 — Soal 1: Text Mining, Manfaat, & Batasan (`02:05 – 02:40`)
> "Proyek ini menghubungkan konsep *text mining*—yaitu mengubah komentar tidak terstruktur menjadi matriks TF-IDF unigram-bigram untuk klasifikasi terawasi—dengan *social listening* pada Analisis Media Sosial yang menjaga etika privasi. Manfaatnya adalah memberi rekomendasi berbasis bukti bagi kampus dan HR perusahaan. Adapun batasannya adalah data berfokus pada satu platform yaitu YouTube Indonesia dalam jendela waktu 6 bulan terakhir."

#### Slide 5 — Soal 2: Pengumpulan Data & Anonimisasi (`02:40 – 03:30`)
> "Pada Soal 2, kami mencari video menggunakan `yt-dlp` dengan 9 kata kunci seimbang antara pro, kontra, kampus, dan dunia kerja, lalu menarik komentar terbaru melalui `youtube-comment-downloader` menggunakan `SORT_BY_RECENT`. Dari 1.799 komentar mentah pada 30 video, kami menyaring ketat hanya komentar berbahasa Indonesia pada rentang **7 Juni sampai 7 Desember 2026**, membuang spam promosi terselubung dan duplikat, hingga diperoleh **875 komentar unik** (lalu 847 bersih setelah cleaning). Yang paling penting, anonimisasi dilakukan langsung di memori sebelum disimpan ke CSV: nama akun di-hash SHA-256 menjadi `USR_...`, sedangkan nomor telepon, email, NIK, dan mention `@username` disamarkan menjadi token `<PHONE>`, `<EMAIL>`, `<SENSITIVE_ID>`, dan `@<USER>`. Sekarang bagian preprocessing akan dilanjutkan oleh [Nama Anggota 2]."

---

### Bagian Anggota 2 (`03:30 – 06:30`)

#### Slide 6 — Soal 3: Pipeline Preprocessing 5 Tahap (`03:30 – 05:00`)
> "Terima kasih [Nama Anggota 1]. Saya [Nama Anggota 2] akan menjelaskan tahapan preprocessing pada `src/02_preprocess.py`. Tahap pertama adalah penanganan token media sosial: URL dan `@<USER>` dihapus karena tidak membawa sentimen, simbol `#` pada tagar dibuang namun katanya tetap disimpan, sedangkan emoji ekspresif populer kami konversi ke kata Bahasa Indonesia—misalnya emoji tertawa menjadi `tertawa` dan jempol menjadi `bagus`.
> Tahap kedua adalah pembersihan karakter, *case folding*, penyeragaman tawa seperti `wkwkwk`, dan ringkasan huruf berulang seperti `baguuuusss`. Tahap ketiga, kami menyusun kamus normalisasi berisi 322 kata bahasa gaul dan singkatan media sosial seperti `yg` menjadi `yang`, `gak/ga/gk` menjadi `tidak`, `bgt` menjadi `banget`, `mager` menjadi `malas`, dan `cuan` menjadi `untung`.
> Tahap keempat adalah tokenisasi dan *selective stopword removal*. Dari 796 stopword umum, kami sengaja melindungi 21 kata negasi dan pembalik kontras seperti `tidak`, `bukan`, `jangan`, `belum`, `tapi`, dan `namun` agar kalimat negatif tidak berbalik arti. Terakhir, tahap kelima menggunakan stemming Sastrawi dengan proteksi kata domain seperti `ai`, `chatgpt`, `skripsi`, `kampus`, dan `phk`. Hasilnya, rata-rata panjang komentar menyusut dari 21,39 kata menjadi 12,20 token inti."

#### Slide 7 — Soal 3: Contoh Sebelum–Sesudah & Informasi yang Hilang (`05:00 – 06:30`)
> "Pada tabel ini terlihat beberapa contoh nyata dari 15 sampel di laporan kami. Misalnya komentar ber-URL, komentar ber-mention `@<USER>`, kalimat CAPS LOCK penuh tentang kekhawatiran AI, serta kalimat bernegasi seperti `Secara gak langsung udah banyak belajar sama gemini... Tapi tetep harus di saring`.
> Namun, preprocessing juga berpotensi menghilangkan informasi penting: pertama, penghapusan tanda tanya membuat kalimat tanya netral kehilangan intonasi bertanya; kedua, penghapusan tanda seru dan huruf kapital mengurangi intensitas emosi; ketiga, emoji tertawa yang dipetakan menjadi `tertawa` bisa menyamarkan makna sarkasme; dan keempat, Sastrawi sesekali melakukan *over-stemming* seperti mengubah `perusahaan` menjadi `usah`. Untuk tahap pelabelan dan pemodelan selanjutnya akan dijelaskan oleh [Nama Anggota 3]."

---

### Bagian Anggota 3 (`06:30 – 09:45`)

#### Slide 8 — Soal 4: Pelabelan Sentimen & Audit Manual (`06:30 – 07:35`)
> "Terima kasih [Nama Anggota 2]. Saya [Nama Anggota 3] akan menjelaskan Soal 4 mengenai pelabelan dan pemodelan sentimen. Pada `src/03_label_sentiment.py`, kami menggabungkan **InSet Lexicon** karya Koto & Rahmaningtyas (2017) dengan kamus domain AI kampus dan dunia kerja hingga total 8.423 kosakata, disertai aturan jendela negasi 2 kata, intensifier, dan bobot lebih besar untuk klausa setelah kata `tapi/namun`.
> Karena leksikon sering keliru pada pertanyaan dan sindiran, kelompok melakukan **audit manual terhadap 95 komentar berisiko ambigu** dan mengoreksi 28 label di `manual_review_overrides.csv`, dengan tingkat kesepakatan subset audit 70,53% (Cohen's Kappa 0,486) dan kesepakatan keseluruhan 96,69%. Distribusi akhir pada 847 komentar unik adalah: **Negatif 323 (38,13%)**, **Netral 302 (35,66%)**, dan **Positif 222 (26,21%)**."

#### Slide 9 — Soal 4: TF-IDF, Anti-Leakage, & Risiko Ketidakseimbangan (`07:35 – 08:45`)
> "Untuk pemodelan pada `src/04_train_evaluate.py`, data dibagi **Stratified 80:20**—yaitu 677 data latih dan 170 data uji. Bagaimana kami mencegah *data leakage*? Ada tiga lapis: pertama, deduplikasi tuntas sebelum split; kedua, `TfidfVectorizer` unigram-bigram dibungkus di dalam `sklearn.pipeline.Pipeline` sehingga kamus IDF sebanyak 1.312 fitur hanya di-fit pada `X_train`; ketiga, proses *5-Fold Cross-Validation* juga menghitung TF-IDF ulang di tiap fold latih.
> Kami membandingkan Multinomial Naive Bayes, SVM `LinearSVC`, dan Logistic Regression. Terkait risiko bias dan *class imbalance*, judul video bertema ancaman PHK membuat kelas Negatif lebih dominan (38,13%) dibanding Positif (26,21%). Ketika kami uji mitigasi `class_weight='balanced'`, Macro F1 Logistic Regression meningkat dari 59,42% menjadi 61,32%."

#### Slide 10 — Soal 4: Contoh Prediksi Benar & Salah (`08:45 – 09:45`)
> "Di slide ini kita melihat contoh prediksi benar dan salah nyata dari ketiga model. Naive Bayes dan Logistic Regression berhasil tepat pada komentar bernada apresiasi jelas atau pertanyaan eksplisit, tetapi pada komentar dengan bahasa gaul, singkatan tak baku seperti `promt`, atau negasi berderet seperti `Grok, Claude, chatgpt, meta gak bisa chatting 24 jam`, model masih dapat keliru menebak kelas. Evaluasi metrik lengkap serta rekomendasi akan dipaparkan oleh [Nama Anggota 4]."

---

### Bagian Anggota 4 (`09:45 – 13:15`)

#### Slide 11 — Soal 5: Perbandingan Metrik Evaluasi (`09:45 – 10:35`)
> "Terima kasih [Nama Anggota 3]. Saya [Nama Anggota 4] akan menyampaikan evaluasi akhir pada Soal 5. Dari tabel perbandingan metrik pada 170 data uji, **SVM (LinearSVC)** menjadi model terbaik dengan **Accuracy 62,94%**, **Macro Precision 62,37%**, **Macro Recall 62,10%**, dan **Macro F1-Score 62,01%**. Sementara itu, Logistic Regression berada di posisi kedua dengan Macro F1 59,42% namun menunjukkan stabilitas tertinggi pada 5-Fold CV di data latih yaitu 58,08%. Naive Bayes tertinggal di Macro F1 45,15%."

#### Slide 12 — Soal 5: Confusion Matrix & Accuracy Paradox (`10:35 – 11:25`)
> "Mengapa kami memilih **Macro F1-Score** dan bukan *Accuracy* semata? Perhatikan garis merah baseline mayoritas: jika sebuah model bodoh hanya menebak semua komentar sebagai Negatif, Accuracy-nya sudah **38,24%** padahal gagal total mengenali kelas lain. Bukti nyatanya terlihat di Confusion Matrix Naive Bayes: Recall kelas Negatif memang tinggi di 78,5%, tetapi Recall Netral anjlok ke 27,9% dan Positif ke 31,8%. Sebaliknya, SVM memiliki diagonal Confusion Matrix yang jauh lebih merata di ketiga kelas."

#### Slide 13 — Soal 5: Error Analysis (`11:25 – 12:05`)
> "Dari 63 kesalahan prediksi pada model terbaik SVM, penyebab terbanyak adalah **Negasi Kompleks (15 kasus)** karena TF-IDF belum memahami ruang lingkup negasi lintas klausa; diikuti **Ambiguitas Semantik & Teks Pendek (25 kasus gabungan)** seperti komentar pertanyaan atau kiasan singkat tanpa konteks video; **Bahasa Gaul/Typo (13 kasus)**; serta **Kalimat Kontras dan Sarkasme (10 kasus gabungan)**."

#### Slide 14 — Soal 5: Insight Utama & Rekomendasi (`12:05 – 12:45`)
> "Berdasarkan distribusi sentimen dan fitur TF-IDF dominan, kami menarik tiga insight utama: pertama, kecemasan publik masih mendominasi (38,13%) dipicu isu ancaman kerja dan penyalahgunaan AI; kedua, porsi Netral sangat besar (35,66%) yang berisi pertanyaan praktis cara memanfaatkan AI; ketiga, sentimen Positif (26,21%) sangat kuat menyoroti percepatan belajar dan otomatisasi kerja. Karena itu kami merekomendasikan perguruan tinggi menerapkan pedoman deklarasi AI yang etis dan asesmen berbasis proses, serta perusahaan menyelenggarakan pelatihan *human-in-the-loop* agar AI menjadi *co-pilot* bagi karyawan."

#### Slide 15 — Keterbatasan, Perbaikan, & Penutup (`12:45 – 13:15`)
> "Sebagai penutup, keterbatasan penelitian ini adalah cakupan satu platform (YouTube), pelabelan semi-otomatis dengan audit parsial 95 sampel, dan keterbatasan representasi *bag-of-words*. Ke depan, penelitian ini dapat dikembangkan ke multi-platform dengan tiga penilai manusia independen serta model *deep learning* **IndoBERT**. Terima kasih atas perhatian Bapak Dosen dan rekan-rekan. Wassalamu'alaikum warahmatullahi wabarakatuh."

---

## Daftar 10 Pertanyaan Antisipasi Dosen & Panduan Jawaban

1. **Tanya (untuk Anggota 1): Bagaimana kalian menjamin tidak ada data pribadi pengguna YouTube yang tersimpan di CSV?**
   - **Jawab:** Anonimisasi dilakukan di memori dalam fungsi `hash_author()` dan `anonymize_text()` pada `src/01_collect_youtube.py` *sebelum* data dimasukkan ke list maupun ditulis ke `raw_comments_anonymized.csv`. Nama akun diubah dengan SHA-256 salted hash (`USR_...`), dan nomor telepon, email, NIK, serta `@username` direplace via regex.
2. **Tanya (untuk Anggota 1): Dari mana memastikan komentar benar-benar 6 bulan terakhir (Juni–Desember 2026)?**
   - **Jawab:** Komentar ditarik menggunakan `SORT_BY_RECENT` dan disaring ketat berdasarkan `time_parsed` antara timestamp `2026-06-07` dan `2026-12-08`. Sebanyak 707 komentar di luar rentang waktu itu dibuang otomatis.
3. **Tanya (untuk Anggota 2): Mengapa kata `tidak`, `bukan`, dan `tapi` tidak ikut dihapus di stopword removal?**
   - **Jawab:** Karena menghapus kata negasi akan membalik polaritas kalimat (misalnya *"tidak membantu"* menjadi *"membantu"*). Karena itu di `build_stopwords()` kami mengurangkan himpunan `NEGATION_AND_CONTRAST_KEEP` dari daftar stopword Sastrawi.
4. **Tanya (untuk Anggota 2): Apa bukti adanya informasi penting yang hilang setelah preprocessing?**
   - **Jawab:** Pada 15 sampel `outputs/preprocessing_examples.csv`, terlihat tanda tanya pada komentar *"rakyat kelas menengah ke bawah mau kerja apa ?"* hilang sehingga mirip pernyataan, dan kata *"perusahaan"* mengalami *over-stemming* menjadi *"usah"*.
5. **Tanya (untuk Anggota 3): Apakah ada kebocoran data (*data leakage*) saat membuat fitur TF-IDF?**
   - **Jawab:** Tidak ada. Pertama, deduplikasi diselesaikan sebelum split. Kedua, `TfidfVectorizer` dibungkus di dalam `sklearn.pipeline.Pipeline` sehingga `.fit()` hanya pernah melihat `X_train` (677 data) atau fold latih saat 5-Fold CV, tidak pernah melihat `X_test`.
6. **Tanya (untuk Anggota 3): Mengapa memakai InSet Lexicon dan bagaimana mencegah bias aturan?**
   - **Jawab:** InSet Lexicon (Koto & Rahmaningtyas, 2017) adalah leksikon sentimen Bahasa Indonesia yang terpublikasi ilmiah. Untuk mengurangi bias leksikon pada pertanyaan teknis dan sindiran, kami menambahkan kamus domain AI, jendela negasi 2 kata, serta melakukan audit manual pada 95 komentar ambigu (mengoreksi 28 label).
7. **Tanya (untuk Anggota 3): Bagaimana kalian menangani ketimpangan kelas (*class imbalance*)?**
   - **Jawab:** Kami memakai *Stratified Split* agar proporsi kelas konsisten, mengevaluasi dengan *Macro F1* (bukan hanya Accuracy), dan menguji eksperimen `class_weight='balanced'` yang menaikkan Macro F1 Logistic Regression dari 59,42% menjadi 61,32%.
8. **Tanya (untuk Anggota 4): Mengapa SVM `LinearSVC` lebih unggul dari Naive Bayes pada data teks kalian?**
   - **Jawab:** Naive Bayes mengasumsikan independensi antar-fitur dan sangat terpengaruh *class prior* sehingga Recall kelas Netral (27,9%) dan Positif (31,8%) anjlok. SVM mencari *hyperplane* dengan margin maksimal pada ruang vektor TF-IDF berdimensi 1.312 fitur tanpa asumsi independensi, sehingga jauh lebih seimbang di semua kelas.
9. **Tanya (untuk Anggota 4): Mengapa skor Accuracy dan F1 berada di kisaran ~62% dan belum 90%?**
   - **Jawab:** Itu hasil autentik pada data komentar media sosial nyata yang pendek, banyak bahasa gaul/typo, mengandung kalimat tanya/sarkasme, serta label hasil kurasi parsial pada 3 kelas yang relatif seimbang (jauh di atas baseline acak 33% dan mayoritas 38,2%). Dengan dataset lebih besar dan IndoBERT, skor dapat ditingkatkan lebih lanjut.
10. **Tanya (untuk Semua): Jika diberikan waktu lanjutan, apa satu perbaikan paling berdampak?**
    - **Jawab:** Anotasi manual penuh oleh 3 penilai independen (Fleiss' Kappa) untuk menghilangkan *label noise*, lalu mengganti TF-IDF dengan fine-tuning **IndoBERT** agar konteks negasi dan kalimat panjang tertangkap penuh.
