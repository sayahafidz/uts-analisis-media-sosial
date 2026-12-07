"""
06_generate_presentation.py
Membuat dek presentasi 15 slide (16:9) untuk video presentasi UTS 10-15 menit
menggunakan python-pptx, membaca data aktual dari config_kelompok.json, outputs/, dan figures/.
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import PP_ALIGN
from pptx.util import Inches, Pt

BASE_DIR = Path(__file__).resolve().parent.parent
OUTPUTS_DIR = BASE_DIR / "outputs"
FIGURES_DIR = OUTPUTS_DIR / "figures"
PRES_DIR = BASE_DIR / "presentasi"

NAVY = RGBColor(0x1E, 0x3A, 0x5F)
TEAL = RGBColor(0x0F, 0x76, 0x6E)
SLATE = RGBColor(0x33, 0x41, 0x55)
MUTED = RGBColor(0x64, 0x74, 0x8B)
BG_LIGHT = RGBColor(0xF8, 0xFA, 0xFC)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
BORDER = RGBColor(0xCB, 0xD5, 0xE1)
AMBER = RGBColor(0xB4, 0x53, 0x09)
GREEN = RGBColor(0x15, 0x80, 0x3D)
RED = RGBColor(0xB9, 0x1C, 0x1C)


def set_bg(slide, color: RGBColor) -> None:
    bg = slide.background
    fill = bg.fill
    fill.solid()
    fill.fore_color.rgb = color


def add_header(slide, title: str, speaker_badge: str, slide_num: int) -> None:
    # Top bar
    bar = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), Inches(13.333), Inches(0.95))
    bar.fill.solid()
    bar.fill.fore_color.rgb = NAVY
    bar.line.fill.background()

    # Title text
    tb = slide.shapes.add_textbox(Inches(0.5), Inches(0.15), Inches(9.5), Inches(0.65))
    tf = tb.text_frame
    tf.word_wrap = True
    p = tf.paragraphs[0]
    p.text = title
    p.font.name = "DejaVu Sans"
    p.font.size = Pt(21)
    p.font.bold = True
    p.font.color.rgb = WHITE

    # Speaker badge
    badge = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(10.1), Inches(0.22), Inches(2.85), Inches(0.5))
    badge.fill.solid()
    badge.fill.fore_color.rgb = TEAL
    badge.line.fill.background()
    btf = badge.text_frame
    bp = btf.paragraphs[0]
    bp.alignment = PP_ALIGN.CENTER
    bp.text = speaker_badge
    bp.font.name = "DejaVu Sans"
    bp.font.size = Pt(11.5)
    bp.font.bold = True
    bp.font.color.rgb = WHITE

    # Footer
    ft = slide.shapes.add_textbox(Inches(0.5), Inches(7.12), Inches(12.3), Inches(0.3))
    fp = ft.text_frame.paragraphs[0]
    fp.text = f"UTS Analisis Media Sosial — Universitas Siber Asia (Topik 2: AI Generatif)   |   Slide {slide_num} / 15"
    fp.font.name = "DejaVu Sans"
    fp.font.size = Pt(9.5)
    fp.font.color.rgb = MUTED


def add_bullets(slide, left: float, top: float, width: float, height: float, items: list[tuple[str, str]], font_size: int = 13.5) -> None:
    tb = slide.shapes.add_textbox(Inches(left), Inches(top), Inches(width), Inches(height))
    tf = tb.text_frame
    tf.word_wrap = True
    for i, (head, body) in enumerate(items):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.space_after = Pt(8)
        r1 = p.add_run()
        r1.text = f"• {head}: " if head else "• "
        r1.font.name = "DejaVu Sans"
        r1.font.size = Pt(font_size)
        r1.font.bold = True
        r1.font.color.rgb = NAVY
        r2 = p.add_run()
        r2.text = body
        r2.font.name = "DejaVu Sans"
        r2.font.size = Pt(font_size)
        r2.font.color.rgb = SLATE


def add_card(slide, left: float, top: float, width: float, height: float, val: str, lbl: str, accent: RGBColor = TEAL) -> None:
    card = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(left), Inches(top), Inches(width), Inches(height))
    card.fill.solid()
    card.fill.fore_color.rgb = WHITE
    card.line.color.rgb = BORDER

    stripe = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(left), Inches(top), Inches(width), Inches(0.08))
    stripe.fill.solid()
    stripe.fill.fore_color.rgb = accent
    stripe.line.fill.background()

    tb = slide.shapes.add_textbox(Inches(left + 0.1), Inches(top + 0.16), Inches(width - 0.2), Inches(height - 0.2))
    tf = tb.text_frame
    tf.word_wrap = True
    p1 = tf.paragraphs[0]
    p1.alignment = PP_ALIGN.CENTER
    p1.text = val
    p1.font.name = "DejaVu Sans"
    p1.font.size = Pt(22)
    p1.font.bold = True
    p1.font.color.rgb = NAVY

    p2 = tf.add_paragraph()
    p2.alignment = PP_ALIGN.CENTER
    p2.text = lbl
    p2.font.name = "DejaVu Sans"
    p2.font.size = Pt(10.5)
    p2.font.color.rgb = MUTED


def add_table(slide, left: float, top: float, width: float, height: float, headers: list[str], rows: list[list[str]], font_size: int = 10.5) -> None:
    shape = slide.shapes.add_table(len(rows) + 1, len(headers), Inches(left), Inches(top), Inches(width), Inches(height))
    tbl = shape.table
    for c_idx, h in enumerate(headers):
        cell = tbl.cell(0, c_idx)
        cell.fill.solid()
        cell.fill.fore_color.rgb = NAVY
        p = cell.text_frame.paragraphs[0]
        p.text = h
        p.font.name = "DejaVu Sans"
        p.font.size = Pt(font_size)
        p.font.bold = True
        p.font.color.rgb = WHITE
    for r_idx, row in enumerate(rows, start=1):
        for c_idx, val in enumerate(row):
            cell = tbl.cell(r_idx, c_idx)
            cell.fill.solid()
            cell.fill.fore_color.rgb = WHITE if r_idx % 2 == 1 else BG_LIGHT
            p = cell.text_frame.paragraphs[0]
            p.text = str(val)
            p.font.name = "DejaVu Sans"
            p.font.size = Pt(font_size - 0.5)
            p.font.color.rgb = SLATE


def pct(v: float) -> str:
    return f"{v * 100:.2f}%"


def main() -> None:
    PRES_DIR.mkdir(parents=True, exist_ok=True)
    cfg = json.loads((BASE_DIR / "config_kelompok.json").read_text(encoding="utf-8"))
    col_stats = json.loads((OUTPUTS_DIR / "collection_stats.json").read_text(encoding="utf-8"))
    prep_stats = json.loads((OUTPUTS_DIR / "preprocessing_stats.json").read_text(encoding="utf-8"))
    lbl_stats = json.loads((OUTPUTS_DIR / "labeling_stats.json").read_text(encoding="utf-8"))
    metrics = json.loads((OUTPUTS_DIR / "metrics_summary.json").read_text(encoding="utf-8"))
    df_prep_ex = pd.read_csv(OUTPUTS_DIR / "preprocessing_examples.csv", encoding="utf-8")
    df_err = pd.read_csv(OUTPUTS_DIR / "error_analysis_samples.csv", encoding="utf-8")

    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)
    blank = prs.slide_layouts[6]

    # SLIDE 1: Cover
    s1 = prs.slides.add_slide(blank)
    set_bg(s1, NAVY)
    band = s1.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(5.3), Inches(13.333), Inches(2.2))
    band.fill.solid()
    band.fill.fore_color.rgb = TEAL
    band.line.fill.background()

    tb = s1.shapes.add_textbox(Inches(0.8), Inches(0.8), Inches(11.7), Inches(4.2))
    tf = tb.text_frame
    tf.word_wrap = True
    p0 = tf.paragraphs[0]
    p0.text = "UJIAN TENGAH SEMESTER — ANALISIS MEDIA SOSIAL (GANJIL 2026/2027)"
    p0.font.name = "DejaVu Sans"
    p0.font.size = Pt(13)
    p0.font.bold = True
    p0.font.color.rgb = RGBColor(0x99, 0xF6, 0xE4)

    p1 = tf.add_paragraph()
    p1.space_before = Pt(14)
    p1.text = cfg["judul_proyek"]
    p1.font.name = "DejaVu Sans"
    p1.font.size = Pt(28)
    p1.font.bold = True
    p1.font.color.rgb = WHITE

    p2 = tf.add_paragraph()
    p2.space_before = Pt(14)
    p2.text = f"{cfg['topik_pilihan']}   |   Periode Data: {cfg['rentang_waktu_data']}"
    p2.font.name = "DejaVu Sans"
    p2.font.size = Pt(15)
    p2.font.color.rgb = RGBColor(0xE2, 0xE8, 0xF0)

    tb2 = s1.shapes.add_textbox(Inches(0.8), Inches(5.55), Inches(11.7), Inches(1.6))
    tf2 = tb2.text_frame
    tf2.word_wrap = True
    pa = tf2.paragraphs[0]
    pa.text = f"{cfg['nama_kelompok']}  •  Kelas: {cfg['kelas']}  •  Program Studi Sistem Informasi PJJ S1 — Universitas Siber Asia"
    pa.font.name = "DejaVu Sans"
    pa.font.size = Pt(14)
    pa.font.bold = True
    pa.font.color.rgb = WHITE
    pb = tf2.add_paragraph()
    pb.space_before = Pt(8)
    pb.text = f"Dosen Pengampu: {cfg['dosen_pengampu']}   |   Estimasi Presentasi: 13 Menit (4 Pembicara)"
    pb.font.name = "DejaVu Sans"
    pb.font.size = Pt(12.5)
    pb.font.color.rgb = WHITE

    # SLIDE 2: Pembagian Peran & Pernyataan AI
    s2 = prs.slides.add_slide(blank)
    set_bg(s2, BG_LIGHT)
    add_header(s2, "Pembagian Peran Anggota & Pernyataan Penggunaan AI", "Semua Anggota", 2)
    rows_a = [[f"{a['urutan']}. {a['nama']}\n(NIM: {a['nim']})", a["peran"], a["tanggung_jawab"], a["bagian_presentasi"]] for a in cfg["anggota"]]
    add_table(s2, 0.5, 1.2, 12.3, 4.1, ["Anggota", "Peran", "Tanggung Jawab Teknis", "Alokasi Presentasi"], rows_a, font_size=10.5)

    ai_box = s2.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(0.5), Inches(5.55), Inches(12.3), Inches(1.35))
    ai_box.fill.solid()
    ai_box.fill.fore_color.rgb = RGBColor(0xF0, 0xFD, 0xFA)
    ai_box.line.color.rgb = TEAL
    atf = ai_box.text_frame
    atf.word_wrap = True
    ap = atf.paragraphs[0]
    ap.text = f"Pernyataan Penggunaan AI: Kelompok menggunakan bantuan {cfg['pernyataan_ai']['alat_yang_digunakan']} untuk perancangan struktur skrip Python, debugging regex/NLP, dan penyuntingan laporan. Seluruh kode dijalankan mandiri pada data YouTube nyata dan dipahami oleh tiap anggota."
    ap.font.name = "DejaVu Sans"
    ap.font.size = Pt(11.5)
    ap.font.color.rgb = SLATE

    # SLIDE 3: Soal 1 - Latar Belakang & Rumusan Masalah
    s3 = prs.slides.add_slide(blank)
    set_bg(s3, BG_LIGHT)
    add_header(s3, "Soal 1 — Latar Belakang & Rumusan Masalah", "Anggota 1 (Ketua)", 3)
    add_card(s3, 0.5, 1.2, 2.9, 1.35, "21,7%", "Pekerja Terpapar AI (ILO 2025)", NAVY)
    add_card(s3, 3.6, 1.2, 2.9, 1.35, str(lbl_stats["total_labeled"]), "Komentar Unik Dianalisis", TEAL)
    add_card(s3, 6.7, 1.2, 2.9, 1.35, "6 Bulan", "Jun – Des 2026 (Terkini)", NAVY)
    add_card(s3, 9.8, 1.2, 3.0, 1.35, "3 Kelas", "Positif, Netral, Negatif", TEAL)
    add_bullets(s3, 0.5, 2.85, 12.3, 4.1, [
        ("Alasan Pemilihan Isu", "Adopsi ChatGPT, Gemini, dan Claude pada 2026 memicu paradoks di kampus (produktivitas vs plagiarisme) dan tempat kerja (efisiensi vs kecemasan PHK)."),
        ("Pertanyaan 1 (Distribusi)", "Bagaimana proporsi sentimen Positif, Netral, dan Negatif publik Indonesia di komentar YouTube 6 bulan terakhir?"),
        ("Pertanyaan 2 (Konteks)", "Apakah terdapat perbedaan kecenderungan sentimen antara topik Kampus dan Dunia Kerja?"),
        ("Pertanyaan 3 & 4 (Pemodelan & Bahasa)", "Model TF-IDF mana terbaik menurut Macro F1, dan pola bahasa medsos apa yang paling sering memicu salah prediksi?"),
    ], font_size=14)

    # SLIDE 4: Soal 1 - Text Mining, Manfaat, & Batasan
    s4 = prs.slides.add_slide(blank)
    set_bg(s4, BG_LIGHT)
    add_header(s4, "Soal 1 — Keterkaitan Text Mining, Manfaat, & Batasan", "Anggota 1 (Ketua)", 4)
    add_bullets(s4, 0.5, 1.3, 12.3, 5.5, [
        ("Keterkaitan Text Mining", "Mengubah teks komentar tidak terstruktur menjadi matriks fitur numerik TF-IDF (unigram-bigram) lalu melatih model klasifikasi terawasi (Naive Bayes, SVM, Logistic Regression)."),
        ("Keterkaitan Analisis Media Sosial", "Social listening pada ruang diskusi publik YouTube Indonesia, pemetaan isu per aspek & waktu bulanan, serta perlindungan privasi lewat anonimisasi PII."),
        ("Manfaat Analisis", "Memberi landasan empiris bagi kampus (kebijakan etika AI berbasis transparansi), HR perusahaan (program upskilling/reskilling), dan praktisi NLP Bahasa Indonesia."),
        ("Batasan Analisis", "Terbatas pada 1 platform (YouTube Indonesia), jendela 6 bulan terakhir, pelabelan semi-otomatis InSet Lexicon + 95 audit manual, serta model TF-IDF non-transformer."),
    ], font_size=14.5)

    # SLIDE 5: Soal 2 - Pengumpulan Data & Anonimisasi
    s5 = prs.slides.add_slide(blank)
    set_bg(s5, BG_LIGHT)
    add_header(s5, "Soal 2 — Pengumpulan Data YouTube & Anonimisasi PII", "Anggota 1 (Ketua)", 5)
    add_bullets(s5, 0.5, 1.15, 5.4, 5.8, [
        ("Sumber & Metode", f"{col_stats['videos_with_valid_comments']} video YouTube Indonesia dari 9 kueri seimbang (Kampus & Kerja) via yt-dlp + youtube-comment-downloader (SORT_BY_RECENT)."),
        ("Filter Ketat 6 Bulan", f"{col_stats['raw_comments_fetched']} komentar mentah -> buang {col_stats['dropped_out_of_date_range']} di luar 7 Jun–7 Des 2026 & {col_stats['dropped_too_short_or_non_id']} pendek/spam -> {col_stats['final_unique_comments']} unik ({lbl_stats['total_labeled']} bersih)."),
        ("Anonimisasi di Memori", "Author -> SHA-256 salted hash (USR_...); redaksi regex telepon (<PHONE>), email (<EMAIL>), NIK (<SENSITIVE_ID>), & mention (@<USER>)."),
        ("Keterbatasan", "Volume komentar Dunia Kerja (535) lebih dominan daripada Kampus (62); sebagian komentar lama bergantung pada konversi timestamp relatif."),
    ], font_size=12.5)
    s5.shapes.add_picture(str(FIGURES_DIR / "fig1_distribusi_waktu_dan_sumber.png"), Inches(6.05), Inches(1.5), width=Inches(6.85))

    # SLIDE 6: Soal 3 - Pipeline Preprocessing
    s6 = prs.slides.add_slide(blank)
    set_bg(s6, BG_LIGHT)
    add_header(s6, "Soal 3 — Pipeline Preprocessing Teks Bahasa Indonesia", "Anggota 2 (NLP)", 6)
    add_bullets(s6, 0.5, 1.2, 12.3, 5.7, [
        ("Stage 1 — URL, Mention, Tagar & Emoji", "Hapus URL & @<USER>; pertahankan kata #tagar; petakan emoji ekspresif populer ke teks Indonesia (😂->tertawa, 👍->bagus, 😡->marah, 😅->canggung)."),
        ("Stage 2 — Cleaning & Case Folding", "Huruf kecil seluruh teks, seragamkan tawa (wkwk->tertawa) & elongasi (baguuus->bagus), hapus angka berdiri sendiri & tanda baca."),
        ("Stage 3 — Kamus Bahasa Gaul & Singkatan", f"Normalisasi {prep_stats['slang_dictionary_size']} entri slang/singkatan medsos (yg->yang, ga/gk/nggak->tidak, bgt->banget, mager->malas, cuan->untung)."),
        ("Stage 4 — Selective Stopword Removal", f"Hapus {prep_stats['stopwords_count']} kata fungsi umum, KECUALI {len(prep_stats['protected_negation_words'])} kata negasi & kontras (tidak, bukan, jangan, belum, tapi, namun)."),
        ("Stage 5 — Stemming Sastrawi Terproteksi", f"Reduksi imbuhan via PySastrawi ({prep_stats['stem_cache_unique_tokens']} token cache) sambil melindungi kata domain (ai, chatgpt, skripsi, phk). Rata-rata token turun {prep_stats['avg_tokens_before']} -> {prep_stats['avg_tokens_after']}."),
    ], font_size=13.5)

    # SLIDE 7: Soal 3 - Contoh & Informasi Hilang
    s7 = prs.slides.add_slide(blank)
    set_bg(s7, BG_LIGHT)
    add_header(s7, "Soal 3 — Contoh Sebelum–Sesudah & Informasi yang Hilang", "Anggota 2 (NLP)", 7)
    ex_rows = []
    for _, r in df_prep_ex.head(6).iterrows():
        ex_rows.append([
            r["fenomena_teks"],
            str(r["text_raw_anonymized"])[:62] + ("..." if len(str(r["text_raw_anonymized"])) > 62 else ""),
            str(r["text_clean"])[:52] + ("..." if len(str(r["text_clean"])) > 52 else ""),
            str(r["info_hilang_catatan"])[:65] + ("..." if len(str(r["info_hilang_catatan"])) > 65 else ""),
        ])
    add_table(s7, 0.45, 1.15, 12.4, 4.3, ["Fenomena", "Teks Sebelum", "Teks Sesudah", "Informasi Hilang"], ex_rows, font_size=9.5)
    add_bullets(s7, 0.5, 5.65, 12.3, 1.3, [
        ("Dampak Informasi Hilang", "Hilangnya tanda tanya/seru dan CAPS LOCK melemahkan deteksi nada kalimat tanya atau emosi; over-stemming (mis. perusahaan->usah) berpotensi menyatukan konteks berbeda."),
    ], font_size=12.5)

    # SLIDE 8: Soal 4 - Pelabelan Sentimen
    s8 = prs.slides.add_slide(blank)
    set_bg(s8, BG_LIGHT)
    add_header(s8, "Soal 4 — Metode Pelabelan Sentimen & Audit Manual", "Anggota 3 (ML)", 8)
    add_bullets(s8, 0.5, 1.2, 5.5, 5.7, [
        ("Leksikon & Aturan", f"InSet Lexicon (Koto & Rahmaningtyas, 2017) + ekstensi domain AI/kampus/kerja ({lbl_stats['lexicon_vocab_size']} kata), negasi window-2, intensifier, dan bobot klausa kontras (tapi/namun)."),
        ("Audit Manual 95 Sampel", f"Kurasi manual pada 95 komentar ambigu/tanya/kontras: {lbl_stats['manual_label_changes']} label dikoreksi. Kesepakatan subset audit = {pct(lbl_stats['audited_subset_agreement'])} (Kappa = {lbl_stats['audited_subset_kappa']:.3f}); keseluruhan Kappa = {lbl_stats['cohens_kappa_lexicon_vs_final']:.3f}."),
        ("Distribusi Akhir (n=847)", f"Negatif: {lbl_stats['distribution_final_counts']['Negatif']} ({lbl_stats['distribution_final_percent']['Negatif']}%) | Netral: {lbl_stats['distribution_final_counts']['Netral']} ({lbl_stats['distribution_final_percent']['Netral']}%) | Positif: {lbl_stats['distribution_final_counts']['Positif']} ({lbl_stats['distribution_final_percent']['Positif']}%)."),
    ], font_size=12.5)
    s8.shapes.add_picture(str(FIGURES_DIR / "fig2_distribusi_sentimen.png"), Inches(6.1), Inches(1.5), width=Inches(6.8))

    # SLIDE 9: Soal 4 - Pemodelan TF-IDF, Anti-Leakage, & Imbalance
    s9 = prs.slides.add_slide(blank)
    set_bg(s9, BG_LIGHT)
    add_header(s9, "Soal 4 — Pemodelan TF-IDF, Anti-Leakage, & Risiko Bias", "Anggota 3 (ML)", 9)
    add_bullets(s9, 0.5, 1.2, 12.3, 5.7, [
        ("Pembagian Data Stratified 80:20", f"{metrics['train_size']} data latih dan {metrics['test_size']} data uji (stratify=y, random_state=42) dengan proporsi kelas identik."),
        ("Pencegahan Data Leakage", f"1) Deduplikasi diselesaikan sebelum split; 2) TfidfVectorizer(1-2 gram, max_features=5000, min_df=2) berada di dalam sklearn Pipeline dan di-fit HANYA pada X_train ({metrics['tfidf_vocab_size_train']} fitur) serta tiap fold 5-Fold CV."),
        ("Tiga Model Pembanding", "Multinomial Naive Bayes (alpha=1.0), Support Vector Machine (LinearSVC C=1.0), dan Logistic Regression (C=1.0, max_iter=1000)."),
        ("Risiko Bias & Ketidakseimbangan Kelas", f"Judul video bernada ancaman PHK memicu kelas Negatif dominan (38,13%) vs Positif (26,21%). Uji mitigasi class_weight='balanced' pada Logistic Regression meningkatkan Macro F1 dari {pct(metrics['models']['Logistic Regression']['test']['macro_f1'])} menjadi {pct(metrics['balanced_weight_experiment']['Logistic Regression + balanced']['macro_f1'])}."),
    ], font_size=13.5)

    # SLIDE 10: Soal 4 - Contoh Prediksi Benar & Salah
    s10 = prs.slides.add_slide(blank)
    set_bg(s10, BG_LIGHT)
    add_header(s10, "Soal 4 — Contoh Prediksi Benar & Salah Tiap Model", "Anggota 3 (ML)", 10)
    err_rows = []
    # Ambil 1 benar dan 1 salah per model (6 baris agar lega terbaca)
    for m in ["Naive Bayes", "SVM (LinearSVC)", "Logistic Regression"]:
        for st in ["Benar", "Salah"]:
            sub = df_err[(df_err["model"] == m) & (df_err["status"] == st)].iloc[0]
            txt = str(sub["text_raw_anonymized"])[:68] + ("..." if len(str(sub["text_raw_anonymized"])) > 68 else "")
            err_rows.append([m, st, txt, sub["label_actual"], sub["label_predicted"], sub["kategori_analisis"]])
    add_table(s10, 0.45, 1.2, 12.4, 5.4, ["Model", "Status", "Komentar Uji", "Aktual", "Prediksi", "Kategori Analisis"], err_rows, font_size=10)

    # SLIDE 11: Soal 5 - Perbandingan Metrik
    s11 = prs.slides.add_slide(blank)
    set_bg(s11, BG_LIGHT)
    add_header(s11, "Soal 5 — Perbandingan Metrik Evaluasi Ketiga Model", "Anggota 4 (Evaluator)", 11)
    m_rows = []
    for mname in ["Naive Bayes", "SVM (LinearSVC)", "Logistic Regression"]:
        md = metrics["models"][mname]
        t = md["test"]
        cv = md["cv_5fold"]
        m_rows.append([mname, pct(t["accuracy"]), pct(t["macro_precision"]), pct(t["macro_recall"]), pct(t["macro_f1"]), f"{pct(cv['macro_f1_mean'])} ± {pct(cv['macro_f1_std'])}"])
    add_table(s11, 0.5, 1.15, 12.3, 1.9, ["Model", "Accuracy", "Macro Precision", "Macro Recall", "Macro F1", "5-Fold CV F1"], m_rows, font_size=10.5)
    s11.shapes.add_picture(str(FIGURES_DIR / "fig4_perbandingan_metrik_model.png"), Inches(1.4), Inches(3.25), width=Inches(10.5))

    # SLIDE 12: Soal 5 - Confusion Matrix & Accuracy Paradox
    s12 = prs.slides.add_slide(blank)
    set_bg(s12, BG_LIGHT)
    add_header(s12, "Soal 5 — Confusion Matrix & Mengapa Accuracy Saja Tidak Cukup", "Anggota 4 (Evaluator)", 12)
    s12.shapes.add_picture(str(FIGURES_DIR / "fig5_confusion_matrices.png"), Inches(0.45), Inches(1.15), width=Inches(12.4))
    add_bullets(s12, 0.5, 5.15, 12.3, 1.85, [
        ("Model Terbaik: SVM (LinearSVC)", f"Unggul di data uji dengan Macro F1 {pct(metrics['models']['SVM (LinearSVC)']['test']['macro_f1'])} dan Accuracy {pct(metrics['models']['SVM (LinearSVC)']['test']['accuracy'])} (Logistic Regression unggul stabilitas CV: {pct(metrics['models']['Logistic Regression']['cv_5fold']['macro_f1_mean'])})."),
        ("Accuracy Paradox", f"Baseline kelas mayoritas (Negatif) mencapai Accuracy {pct(metrics['majority_class_baseline_accuracy'])} tanpa mengenali kelas lain. Naive Bayes meraih Recall Negatif {pct(metrics['models']['Naive Bayes']['per_class']['Negatif']['recall'])}, namun Recall Netral hanya {pct(metrics['models']['Naive Bayes']['per_class']['Netral']['recall'])} dan Positif {pct(metrics['models']['Naive Bayes']['per_class']['Positif']['recall'])}."),
    ], font_size=12)

    # SLIDE 13: Soal 5 - Error Analysis
    s13 = prs.slides.add_slide(blank)
    set_bg(s13, BG_LIGHT)
    add_header(s13, "Soal 5 — Jenis Teks yang Paling Sering Salah Diklasifikasikan", "Anggota 4 (Evaluator)", 13)
    brk = metrics["best_model_error_breakdown"]
    brk_rows = [[k, str(v), f"{v / sum(brk.values()) * 100:.1f}%"] for k, v in brk.items()]
    add_table(s13, 0.5, 1.25, 5.6, 3.8, ["Kategori Error (SVM)", "Kasus", "Proporsi"], brk_rows, font_size=10.5)
    add_bullets(s13, 6.35, 1.25, 6.45, 5.5, [
        ("1. Negasi Kompleks (15 kasus)", "TF-IDF unigram-bigram gagal melacak jangkauan kata 'tidak/gak' pada klausa panjang atau daftar entitas."),
        ("2. Bahasa Gaul & Typo (13 kasus)", "Variasi ejaan spontan seperti 'betol', 'promt', 'pemahanam' tidak dikenali sebagai fitur yang sama."),
        ("3. Ambiguitas & Teks Pendek (25 kasus)", "Komentar singkat tanpa konteks video atau kalimat tanya tanpa kata tanya eksplisit sering tertukar antara Netral dan Negatif."),
        ("4. Kalimat Kontras & Sarkasme (10 kasus)", "Kalimat campuran 'tapi/namun' dan sindiran berkosakata positif membingungkan bobot linear."),
    ], font_size=12.5)

    # SLIDE 14: Soal 5 - Insight & Rekomendasi
    s14 = prs.slides.add_slide(blank)
    set_bg(s14, BG_LIGHT)
    add_header(s14, "Soal 5 — Insight Utama & Rekomendasi Strategis", "Anggota 4 (Evaluator)", 14)
    s14.shapes.add_picture(str(FIGURES_DIR / "fig3_top_kata_per_sentimen.png"), Inches(0.45), Inches(1.15), width=Inches(12.4))
    add_bullets(s14, 0.5, 5.2, 12.3, 1.85, [
        ("Insight Utama", "Publik paling cemas pada ancaman kerja/ketergantungan (Negatif 38,13%: 'bahaya, takut, fitnah'), namun sikap pragmatis ingin belajar sangat tinggi (Netral 35,66%) dan apresiasi produktivitas nyata (Positif 26,21%: 'senang, bagus, bantu')."),
        ("Rekomendasi", "Kampus perlu panduan deklarasi etis & asesmen proses (bukan larangan total); Perusahaan perlu pelatihan human-in-the-loop agar AI menjadi co-pilot pekerja."),
    ], font_size=12)

    # SLIDE 15: Keterbatasan, Rencana Perbaikan, & Kesimpulan
    s15 = prs.slides.add_slide(blank)
    set_bg(s15, BG_LIGHT)
    add_header(s15, "Keterbatasan, Rencana Perbaikan, & Kesimpulan", "Anggota 4 (Evaluator)", 15)
    add_bullets(s15, 0.5, 1.25, 12.3, 5.6, [
        ("Keterbatasan Penelitian", "Data terbatas pada 1 platform (YouTube Indonesia), label mengandalkan InSet Lexicon + audit parsial 95 sampel (masih ada noise kata ambigu), dan TF-IDF belum memahami konteks urutan kalimat."),
        ("Rencana Perbaikan", "1) Anotasi penuh oleh 3 penilai independen (Fleiss' Kappa); 2) Perluasan data lintas platform (X, TikTok, forum kampus); 3) Fine-tuning IndoBERT / Aspect-Based Sentiment Analysis."),
        ("Kesimpulan Utama", f"Dari {lbl_stats['total_labeled']} komentar unik periode 6 bulan terakhir, SVM (LinearSVC) meraih performa terbaik (Macro F1 {pct(metrics['models']['SVM (LinearSVC)']['test']['macro_f1'])}, Acc {pct(metrics['models']['SVM (LinearSVC)']['test']['accuracy'])}) pada pipeline bebas data leakage."),
        ("Penutup", "Terima kasih kepada Bapak Abdul Azzam Ajhari, S.Kom., M.Kom. — Seluruh kode, dataset teranonimkan, notebook, dan laporan PDF siap diperiksa."),
    ], font_size=13.5)

    out_pptx = PRES_DIR / "Slide_Presentasi_UTS_AMS.pptx"
    prs.save(str(out_pptx))
    print(f"[OK] Slide presentasi tersimpan: {out_pptx} ({len(prs.slides)} slide)")


if __name__ == "__main__":
    main()
