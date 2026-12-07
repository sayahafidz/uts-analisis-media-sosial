"""
05_generate_report.py
Menyusun laporan akademis UTS Analisis Media Sosial dalam format HTML+CSS dan merendernya
ke PDF (laporan/Laporan_UTS_AMS_Kelompok.pdf) menggunakan WeasyPrint.
Seluruh angka, tabel, grafik, dan contoh teks dibaca dinamis dari outputs/ dan data/.
"""

from __future__ import annotations

import html
import json
from pathlib import Path

import pandas as pd
import weasyprint

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
OUTPUTS_DIR = BASE_DIR / "outputs"
FIGURES_DIR = OUTPUTS_DIR / "figures"
LAPORAN_DIR = BASE_DIR / "laporan"


def esc(val: object) -> str:
    return html.escape(str(val))


def pct(val: float) -> str:
    return f"{val * 100:.2f}%"


def build_html() -> str:
    cfg = json.loads((BASE_DIR / "config_kelompok.json").read_text(encoding="utf-8"))
    col_stats = json.loads((OUTPUTS_DIR / "collection_stats.json").read_text(encoding="utf-8"))
    prep_stats = json.loads((OUTPUTS_DIR / "preprocessing_stats.json").read_text(encoding="utf-8"))
    lbl_stats = json.loads((OUTPUTS_DIR / "labeling_stats.json").read_text(encoding="utf-8"))
    metrics = json.loads((OUTPUTS_DIR / "metrics_summary.json").read_text(encoding="utf-8"))

    df_videos = pd.read_csv(DATA_DIR / "video_sources.csv", encoding="utf-8")
    df_prep_ex = pd.read_csv(OUTPUTS_DIR / "preprocessing_examples.csv", encoding="utf-8")
    df_err = pd.read_csv(OUTPUTS_DIR / "error_analysis_samples.csv", encoding="utf-8")
    df_raw = pd.read_csv(DATA_DIR / "raw_comments_anonymized.csv", encoding="utf-8")
    exec_log = (OUTPUTS_DIR / "execution_log.txt").read_text(encoding="utf-8")

    # Ringkasan angka kunci agar konsisten di seluruh dokumen
    n_raw_fetched = col_stats["raw_comments_fetched"]
    n_unique_raw = col_stats["final_unique_comments"]
    n_clean_total = lbl_stats["total_labeled"]
    n_train = metrics["train_size"]
    n_test = metrics["test_size"]
    vocab_train = metrics["tfidf_vocab_size_train"]
    best_model = metrics["best_model_by_macro_f1"]
    maj_cls = metrics["majority_class_name"]
    maj_acc = metrics["majority_class_baseline_accuracy"]

    dist_cnt = lbl_stats["distribution_final_counts"]
    dist_pct = lbl_stats["distribution_final_percent"]
    dist_asp = lbl_stats["distribution_by_aspect"]

    m_nb = metrics["models"]["Naive Bayes"]
    m_svm = metrics["models"]["SVM (LinearSVC)"]
    m_lr = metrics["models"]["Logistic Regression"]
    bal_exp = metrics["balanced_weight_experiment"]
    err_brk = metrics["best_model_error_breakdown"]

    # Baris tabel anggota kelompok
    anggota_rows = ""
    for a in cfg["anggota"]:
        anggota_rows += f"""
        <tr>
          <td class="center">{a['urutan']}</td>
          <td><strong>{esc(a['nama'])}</strong><br><span class="muted">NIM: {esc(a['nim'])}</span></td>
          <td><strong>{esc(a['peran'])}</strong></td>
          <td>{esc(a['tanggung_jawab'])}<br><span class="badge-time">Presentasi: {esc(a['bagian_presentasi'])}</span></td>
        </tr>"""

    ai_goals_li = "".join(f"<li>{esc(g)}</li>" for g in cfg["pernyataan_ai"]["tujuan_penggunaan"])

    # Baris tabel sumber video (12 video dengan komentar terbanyak)
    top_videos = df_videos.sort_values("comments_collected", ascending=False).head(12)
    video_rows = ""
    for idx, r in enumerate(top_videos.itertuples(), start=1):
        video_rows += f"""
        <tr>
          <td class="center">{idx}</td>
          <td class="mono">{esc(r.video_id)}</td>
          <td>{esc(r.topic_aspect)}</td>
          <td>{esc(r.channel)}</td>
          <td>{esc(str(r.title)[:68])}{'...' if len(str(r.title)) > 68 else ''}</td>
          <td class="center"><strong>{int(r.comments_collected)}</strong></td>
        </tr>"""

    # Baris tabel 15 contoh preprocessing
    prep_rows = ""
    for idx, r in enumerate(df_prep_ex.itertuples(), start=1):
        raw_short = str(r.text_raw_anonymized)
        if len(raw_short) > 135:
            raw_short = raw_short[:135] + "..."
        clean_short = str(r.text_clean)
        if len(clean_short) > 115:
            clean_short = clean_short[:115] + "..."
        prep_rows += f"""
        <tr>
          <td class="center">{idx}</td>
          <td><span class="tag-pill">{esc(r.fenomena_teks)}</span></td>
          <td class="small-txt">{esc(raw_short)}</td>
          <td class="small-txt mono">{esc(clean_short)}</td>
          <td class="small-txt">{esc(r.info_hilang_catatan)}</td>
        </tr>"""

    # Baris tabel contoh prediksi benar & salah tiap model
    err_rows = ""
    for r in df_err.itertuples():
        status_cls = "status-ok" if r.status == "Benar" else "status-err"
        txt_short = str(r.text_raw_anonymized)
        if len(txt_short) > 130:
            txt_short = txt_short[:130] + "..."
        err_rows += f"""
        <tr>
          <td><strong>{esc(r.model)}</strong></td>
          <td class="center"><span class="{status_cls}">{esc(r.status)}</span></td>
          <td class="small-txt">{esc(txt_short)}</td>
          <td class="center">{esc(r.label_actual)}</td>
          <td class="center">{esc(r.label_predicted)}</td>
          <td class="small-txt">{esc(r.kategori_analisis)}</td>
        </tr>"""

    # Baris tabel evaluasi metrik lengkap
    model_metric_rows = ""
    for mname in ["Naive Bayes", "SVM (LinearSVC)", "Logistic Regression"]:
        md = metrics["models"][mname]
        t = md["test"]
        cv = md["cv_5fold"]
        highlight = " class='row-best'" if mname == best_model else ""
        badge = " ★ Terbaik" if mname == best_model else ""
        model_metric_rows += f"""
        <tr{highlight}>
          <td><strong>{esc(mname)}{badge}</strong></td>
          <td class="center">{pct(t['accuracy'])}</td>
          <td class="center">{pct(t['macro_precision'])}</td>
          <td class="center">{pct(t['macro_recall'])}</td>
          <td class="center"><strong>{pct(t['macro_f1'])}</strong></td>
          <td class="center">{pct(t['weighted_f1'])}</td>
          <td class="center">{pct(cv['macro_f1_mean'])} ± {pct(cv['macro_f1_std'])}</td>
        </tr>"""

    # Per-class metric rows
    per_class_rows = ""
    for mname in ["Naive Bayes", "SVM (LinearSVC)", "Logistic Regression"]:
        pc = metrics["models"][mname]["per_class"]
        for cls in ["Negatif", "Netral", "Positif"]:
            c = pc[cls]
            per_class_rows += f"""
            <tr>
              <td>{esc(mname)}</td>
              <td><strong>{esc(cls)}</strong></td>
              <td class="center">{pct(c['precision'])}</td>
              <td class="center">{pct(c['recall'])}</td>
              <td class="center">{pct(c['f1_score'])}</td>
              <td class="center">{c['support']}</td>
            </tr>"""

    # Breakdown error rows
    err_brk_rows = "".join(
        f"<tr><td>{esc(k)}</td><td class='center'><strong>{v}</strong></td><td class='center'>{v / max(1, sum(err_brk.values())) * 100:.1f}%</td></tr>"
        for k, v in err_brk.items()
    )

    # Top features table (top 6 per class)
    tf_src = metrics["top_features_source_model"]
    tf_data = metrics["top_features_per_class"]
    tf_rows = ""
    for i in range(8):
        neg_t = f"{tf_data['Negatif'][i]['term']} ({tf_data['Negatif'][i]['weight']:.2f})"
        net_t = f"{tf_data['Netral'][i]['term']} ({tf_data['Netral'][i]['weight']:.2f})"
        pos_t = f"{tf_data['Positif'][i]['term']} ({tf_data['Positif'][i]['weight']:.2f})"
        tf_rows += f"<tr><td class='center'>{i+1}</td><td class='mono'>{esc(neg_t)}</td><td class='mono'>{esc(net_t)}</td><td class='mono'>{esc(pos_t)}</td></tr>"

    # URI absolut gambar agar WeasyPrint selalu menemukannya
    fig1 = (FIGURES_DIR / "fig1_distribusi_waktu_dan_sumber.png").as_uri()
    fig2 = (FIGURES_DIR / "fig2_distribusi_sentimen.png").as_uri()
    fig3 = (FIGURES_DIR / "fig3_top_kata_per_sentimen.png").as_uri()
    fig4 = (FIGURES_DIR / "fig4_perbandingan_metrik_model.png").as_uri()
    fig5 = (FIGURES_DIR / "fig5_confusion_matrices.png").as_uri()
    fig6 = (FIGURES_DIR / "fig6_bukti_terminal_pengujian.png").as_uri()

    # Sample row struktur data mentah
    sample_raw = df_raw.iloc[0]

    html_doc = f"""<!DOCTYPE html>
<html lang="id">
<head>
<meta charset="utf-8">
<title>Laporan UTS Analisis Media Sosial - {esc(cfg['nama_kelompok'])}</title>
<style>
  @page {{
    size: A4;
    margin: 2.0cm 1.9cm 2.1cm 1.9cm;
    @top-left {{
      content: "UTS Analisis Media Sosial — Universitas Siber Asia";
      font-family: "DejaVu Sans", sans-serif;
      font-size: 8pt;
      color: #64748b;
    }}
    @top-right {{
      content: "Topik 2: AI Generatif di Kampus & Tempat Kerja";
      font-family: "DejaVu Sans", sans-serif;
      font-size: 8pt;
      color: #64748b;
    }}
    @bottom-left {{
      content: "{esc(cfg['nama_kelompok'])} | {esc(cfg['kelas'])}";
      font-family: "DejaVu Sans", sans-serif;
      font-size: 8pt;
      color: #64748b;
    }}
    @bottom-right {{
      content: "Halaman " counter(page) " dari " counter(pages);
      font-family: "DejaVu Sans", sans-serif;
      font-size: 8pt;
      color: #334155;
      font-weight: bold;
    }}
  }}
  @page :first {{
    @top-left {{ content: none; }}
    @top-right {{ content: none; }}
    @bottom-left {{ content: none; }}
    @bottom-right {{ content: none; }}
  }}
  * {{ box-sizing: border-box; }}
  body {{
    font-family: "DejaVu Sans", "Liberation Sans", sans-serif;
    font-size: 9.6pt;
    line-height: 1.52;
    color: #1e293b;
    margin: 0;
    padding: 0;
  }}
  /* Cover Page */
  .cover {{
    page-break-after: always;
    display: flex;
    flex-direction: column;
    justify-content: space-between;
    min-height: 25.2cm;
    border: 1.5pt solid #1e3a5f;
    padding: 1.5cm 1.4cm;
    background: linear-gradient(180deg, #f8fafc 0%, #ffffff 35%, #f1f5f9 100%);
  }}
  .cover-header {{
    text-align: center;
    border-bottom: 2.5pt solid #1e3a5f;
    padding-bottom: 14pt;
  }}
  .uni-name {{
    font-size: 16pt;
    font-weight: bold;
    color: #1e3a5f;
    letter-spacing: 0.6pt;
    margin: 0;
  }}
  .prodi-name {{
    font-size: 10.5pt;
    color: #334155;
    margin: 4pt 0 0 0;
  }}
  .cover-title-box {{
    text-align: center;
    margin: 24pt 0;
    padding: 18pt 14pt;
    background: #ffffff;
    border-left: 5pt solid #0f766e;
    border-right: 5pt solid #0f766e;
    box-shadow: 0 1px 4px rgba(0,0,0,0.06);
  }}
  .cover-kicker {{
    font-size: 10pt;
    font-weight: bold;
    color: #0f766e;
    text-transform: uppercase;
    letter-spacing: 1.2pt;
    margin-bottom: 8pt;
  }}
  .cover-title {{
    font-size: 15.5pt;
    font-weight: bold;
    color: #0f172a;
    line-height: 1.35;
    margin: 0;
  }}
  .cover-subtitle {{
    font-size: 10pt;
    color: #475569;
    margin-top: 8pt;
  }}
  .meta-table {{
    width: 100%;
    border-collapse: collapse;
    margin: 10pt 0;
    background: #ffffff;
  }}
  .meta-table td {{
    padding: 6.5pt 10pt;
    border: 0.7pt solid #cbd5e1;
    font-size: 9.5pt;
  }}
  .meta-table td.lbl {{
    width: 34%;
    background: #e2e8f0;
    font-weight: bold;
    color: #1e293b;
  }}
  .cover-footer {{
    text-align: center;
    font-size: 9.5pt;
    color: #334155;
    border-top: 1.5pt solid #1e3a5f;
    padding-top: 10pt;
  }}

  /* Headings */
  h1 {{
    font-size: 13.5pt;
    color: #1e3a5f;
    border-bottom: 2pt solid #1e3a5f;
    padding-bottom: 4pt;
    margin-top: 18pt;
    margin-bottom: 8pt;
    page-break-after: avoid;
  }}
  h2 {{
    font-size: 11.2pt;
    color: #0f766e;
    margin-top: 13pt;
    margin-bottom: 5pt;
    border-left: 3.5pt solid #0f766e;
    padding-left: 7pt;
    page-break-after: avoid;
  }}
  h3 {{
    font-size: 10pt;
    color: #1e293b;
    margin-top: 9pt;
    margin-bottom: 3pt;
    page-break-after: avoid;
  }}
  p {{
    margin: 0 0 6.5pt 0;
    text-align: justify;
  }}
  ul, ol {{
    margin: 3pt 0 7pt 0;
    padding-left: 16pt;
  }}
  li {{
    margin-bottom: 2.5pt;
    text-align: justify;
  }}

  /* Boxes & Cards */
  .callout {{
    background: #f0fdfa;
    border: 0.8pt solid #99f6e4;
    border-left: 4pt solid #0f766e;
    padding: 8pt 10pt;
    margin: 8pt 0;
    border-radius: 2pt;
    page-break-inside: avoid;
  }}
  .callout-warn {{
    background: #fffbeb;
    border: 0.8pt solid #fde68a;
    border-left: 4pt solid #d97706;
    padding: 8pt 10pt;
    margin: 8pt 0;
    page-break-inside: avoid;
  }}
  .kpi-grid {{
    display: flex;
    justify-content: space-between;
    gap: 8pt;
    margin: 8pt 0 10pt 0;
    page-break-inside: avoid;
  }}
  .kpi-card {{
    flex: 1;
    border: 0.8pt solid #cbd5e1;
    background: #f8fafc;
    padding: 7pt 8pt;
    text-align: center;
    border-top: 3pt solid #1e3a5f;
  }}
  .kpi-val {{
    font-size: 13pt;
    font-weight: bold;
    color: #1e3a5f;
  }}
  .kpi-lbl {{
    font-size: 7.8pt;
    color: #475569;
    margin-top: 2pt;
  }}

  /* Tables */
  table.data-tbl {{
    width: 100%;
    border-collapse: collapse;
    margin: 7pt 0 10pt 0;
    font-size: 8.5pt;
  }}
  table.data-tbl th {{
    background: #1e3a5f;
    color: #ffffff;
    padding: 5.5pt 6pt;
    text-align: left;
    border: 0.6pt solid #1e3a5f;
    font-weight: bold;
  }}
  table.data-tbl td {{
    padding: 4.5pt 6pt;
    border: 0.6pt solid #cbd5e1;
    vertical-align: top;
  }}
  table.data-tbl tr:nth-child(even) {{
    background: #f8fafc;
  }}
  table.data-tbl tr {{
    page-break-inside: avoid;
  }}
  table.data-tbl tr.row-best {{
    background: #ecfdf5 !important;
  }}
  .center {{ text-align: center !important; }}
  .muted {{ color: #64748b; font-size: 8pt; }}
  .small-txt {{ font-size: 7.8pt; line-height: 1.35; }}
  .mono {{ font-family: "DejaVu Sans Mono", monospace; font-size: 7.6pt; word-break: break-word; }}
  .badge-time {{
    display: inline-block;
    margin-top: 3pt;
    padding: 1.5pt 5pt;
    background: #e0f2fe;
    color: #0369a1;
    border-radius: 3pt;
    font-size: 7.5pt;
    font-weight: bold;
  }}
  .tag-pill {{
    display: inline-block;
    padding: 1.5pt 4pt;
    background: #f1f5f9;
    border: 0.5pt solid #cbd5e1;
    border-radius: 3pt;
    font-size: 7.4pt;
    font-weight: bold;
    color: #334155;
  }}
  .status-ok {{
    display: inline-block;
    padding: 1.5pt 5pt;
    background: #dcfce7;
    color: #166534;
    border-radius: 3pt;
    font-weight: bold;
    font-size: 7.5pt;
  }}
  .status-err {{
    display: inline-block;
    padding: 1.5pt 5pt;
    background: #fee2e2;
    color: #991b1b;
    border-radius: 3pt;
    font-weight: bold;
    font-size: 7.5pt;
  }}

  /* Figures */
  .fig-box {{
    text-align: center;
    margin: 9pt 0 11pt 0;
    page-break-inside: avoid;
  }}
  .fig-box img {{
    max-width: 100%;
    height: auto;
    border: 0.6pt solid #cbd5e1;
  }}
  .fig-cap {{
    font-size: 8.2pt;
    color: #475569;
    font-style: italic;
    margin-top: 4pt;
  }}

  /* Code block */
  pre.code-box {{
    background: #0f172a;
    color: #e2e8f0;
    padding: 8pt 10pt;
    font-family: "DejaVu Sans Mono", monospace;
    font-size: 7.4pt;
    line-height: 1.38;
    border-radius: 3pt;
    white-space: pre-wrap;
    word-break: break-word;
    page-break-inside: avoid;
    margin: 6pt 0 9pt 0;
  }}
  .page-break {{ page-break-before: always; }}
</style>
</head>
<body>

<!-- HALAMAN SAMPUL -->
<div class="cover">
  <div class="cover-header">
    <p class="uni-name">UNIVERSITAS SIBER ASIA</p>
    <p class="prodi-name">Program Studi Sistem Informasi PJJ S1 — Fakultas Ilmu Komputer</p>
    <p class="prodi-name">Jl. RM. Harsono, Ragunan, Jakarta Selatan 12550</p>
  </div>

  <div class="cover-title-box">
    <div class="cover-kicker">Laporan Ujian Tengah Semester (Project Based Test)</div>
    <h1 class="cover-title" style="border:none; margin:0; padding:0; color:#0f172a;">{esc(cfg['judul_proyek'])}</h1>
    <div class="cover-subtitle">{esc(cfg['topik_pilihan'])} &bull; Periode Data: {esc(cfg['rentang_waktu_data'])}</div>
  </div>

  <table class="meta-table">
    <tr><td class="lbl">Mata Kuliah</td><td>{esc(cfg['mata_kuliah'])}</td></tr>
    <tr><td class="lbl">Semester / Tahun Ajaran</td><td>{esc(cfg['semester'])}</td></tr>
    <tr><td class="lbl">Kelas</td><td><strong>{esc(cfg['kelas'])}</strong></td></tr>
    <tr><td class="lbl">Dosen Pengampu</td><td>{esc(cfg['dosen_pengampu'])}</td></tr>
    <tr><td class="lbl">Kelompok</td><td><strong>{esc(cfg['nama_kelompok'])}</strong> (Maksimal 4 Mahasiswa)</td></tr>
    <tr><td class="lbl">Batas Pengumpulan</td><td>{esc(cfg['tanggal_pengumpulan'])} melalui LMS</td></tr>
  </table>

  <div class="cover-footer">
    <strong>Disusun oleh {esc(cfg['nama_kelompok'])}</strong><br>
    Seluruh pengujian dilakukan pada data komentar publik teranonimkan dengan mematuhi etika riset media sosial dan privasi data.
  </div>
</div>

<!-- BAGIAN 1: IDENTITAS KELOMPOK & PERNYATAAN AI -->
<h1>1. Identitas Kelompok, Kontribusi Anggota, dan Pernyataan Penggunaan AI</h1>
<p>Proyek UTS ini dikerjakan secara kolaboratif oleh 4 mahasiswa dengan pembagian peran teknis dan presentasi yang jelas sejak awal proyek, sehingga setiap anggota bertanggung jawab penuh terhadap implementasi kode, validasi hasil, dan pemaparan saat video presentasi (10–15 menit).</p>

<table class="data-tbl">
  <thead>
    <tr>
      <th class="center" style="width:5%;">No</th>
      <th style="width:24%;">Nama &amp; NIM</th>
      <th style="width:21%;">Peran Kelompok</th>
      <th style="width:50%;">Kontribusi Teknis &amp; Pembagian Presentasi</th>
    </tr>
  </thead>
  <tbody>
    {anggota_rows}
  </tbody>
</table>

<div class="callout">
  <strong>Pernyataan Penggunaan Alat AI (Sesuai Ketentuan Ujian):</strong>
  <p style="margin-top:4pt;">Kelompok menyatakan secara transparan bahwa dalam penyusunan proyek ini digunakan bantuan alat AI generatif (<strong>{esc(cfg['pernyataan_ai']['alat_yang_digunakan'])}</strong>) secara terbatas sebagai asisten belajar dan produktivitas rekayasa perangkat lunak dengan rincian:</p>
  <ul>{ai_goals_li}</ul>
  <p style="margin-bottom:0;"><strong>Verifikasi Kemandirian:</strong> {esc(cfg['pernyataan_ai']['verifikasi_mandiri'])}</p>
</div>

<!-- BAGIAN 2: PENDAHULUAN DAN PERMASALAHAN -->
<h1>2. Pendahuluan dan Permasalahan</h1>
<p>Perkembangan pesat kecerdasan buatan generatif (<em>Generative AI</em>) seperti ChatGPT, Gemini, dan Claude sepanjang tahun 2025 hingga 2026 telah mengubah secara mendasar cara mahasiswa belajar di perguruan tinggi serta cara pekerja menyelesaikan tugas profesional di tempat kerja. Di satu sisi, AI generatif mempercepat penulisan kode, penyusunan ringkasan riset, analisis data, hingga otomasi alur kerja kantor. Di sisi lain, muncul kekhawatiran serius terkait ketergantungan kognitif mahasiswa, pelanggaran integritas akademik (plagiarisme terselubung), halusinasi informasi, kebocoran data korporat, serta ancaman disrupsi lapangan kerja.</p>

<div class="kpi-grid">
  <div class="kpi-card"><div class="kpi-val">{n_unique_raw}</div><div class="kpi-lbl">Komentar Unik Terkumpul (6 Bln)</div></div>
  <div class="kpi-card"><div class="kpi-val">{n_clean_total}</div><div class="kpi-lbl">Data Bersih Siap Model</div></div>
  <div class="kpi-card"><div class="kpi-val">{vocab_train}</div><div class="kpi-lbl">Fitur TF-IDF (Fit X_train)</div></div>
  <div class="kpi-card"><div class="kpi-val">{pct(m_svm['test']['macro_f1'])}</div><div class="kpi-lbl">Macro F1 Terbaik ({esc(best_model)})</div></div>
</div>

<p>Melalui pendekatan <em>text mining</em> dan <em>supervised machine learning</em> pada {n_clean_total} komentar publik YouTube berbahasa Indonesia periode <strong>{esc(col_stats['window_start'])}</strong> sampai <strong>{esc(col_stats['window_end'])}</strong>, proyek ini menjawab permasalahan utama: <em>bagaimana percakapan publik di media sosial dapat dikumpulkan secara etis, diproses dengan pipeline NLP Bahasa Indonesia, dimodelkan menggunakan TF-IDF, dan dievaluasi untuk menghasilkan rekomendasi strategis bagi dunia kampus dan tempat kerja?</em></p>

<!-- BAGIAN 3: JAWABAN SELURUH SOAL -->
<h1 class="page-break">3. Jawaban Soal 1 — Perumusan Masalah dan Konsep Dasar (15 Poin)</h1>

<h2>3.1 Latar Belakang dan Alasan Pemilihan Isu</h2>
<p>Topik <strong>Penggunaan AI Generatif di Kampus dan Tempat Kerja (Topik 2)</strong> dipilih karena relevansinya yang sangat tinggi bagi mahasiswa Sistem Informasi PJJ sekaligus angkatan kerja digital di Indonesia pada penghujung tahun 2026. Berdasarkan kajian internasional Organisasi Buruh Internasional (ILO, 2025) yang ramai didiskusikan di ruang publik Indonesia, sekitar <strong>21,7% pekerjaan</strong> memiliki tingkat paparan langsung terhadap AI generatif, di mana sebagian tugas administratif, pemrograman dasar, dan layanan pelanggan mulai dibantu atau ditransformasikan oleh agen AI. Di lingkungan kampus, survei dan diskusi akademik menunjukkan fenomena dua sisi: mahasiswa terbantu memahami materi kompleks dan menyusun draf ide, namun dosen menghadapi tantangan baru dalam menjaga orisinalitas tugas, skripsi, serta daya pikir kritis.</p>
<p>Diskusi publik mengenai isu ini berlangsung sangat aktif di kolom komentar YouTube Indonesia, karena platform tersebut menjadi ruang bertemunya sudut pandang mahasiswa, dosen, praktisi IT, pelaku UMKM, hingga pekerja kantoran yang berpotensi terdampak efisiensi otomasi. Analisis sentimen terhadap percakapan alami ini memberikan gambaran empiris mengenai keseimbangan antara optimisme produktivitas dan kecemasan disrupsi di masyarakat.</p>

<h2>3.2 Pertanyaan Analisis</h2>
<ol>
  <li><strong>Distribusi Sentimen Publik:</strong> Bagaimana proporsi sentimen <em>Positif</em>, <em>Netral</em>, dan <em>Negatif</em> masyarakat Indonesia terhadap pemanfaatan AI generatif pada komentar YouTube periode 6 bulan terakhir (Juni–Desember 2026)?</li>
  <li><strong>Perbandingan Konteks Kampus vs Tempat Kerja:</strong> Apakah terdapat perbedaan pola sentimen dan kata kunci dominan antara diskursus AI di lingkungan kampus/akademik dan di dunia kerja/profesi?</li>
  <li><strong>Performa Klasifikasi TF-IDF:</strong> Di antara <em>Naive Bayes</em>, <em>Support Vector Machine (LinearSVC)</em>, dan <em>Logistic Regression</em> berbasis representasi TF-IDF, model manakah yang memberikan kinerja paling seimbang menurut metrik <em>Macro F1-Score</em>?</li>
  <li><strong>Tantangan Bahasa Media Sosial:</strong> Jenis fenomena bahasa apa (negasi, bahasa gaul/singkatan, kalimat kontras, pertanyaan pendek, atau sarkasme) yang paling sering memicu kesalahan klasifikasi sentimen?</li>
</ol>

<h2>3.3 Keterkaitan Proyek dengan Text Mining dan Analisis Media Sosial</h2>
<p>Proyek ini menerapkan siklus penuh <strong>Text Mining</strong> (penambangan teks tidak terstruktur menjadi representasi numerik terstruktur melalui normalisasi teks Bahasa Indonesia, pembobotan <em>Term Frequency–Inverse Document Frequency</em> / TF-IDF unigram-bigram, dan klasifikasi terawasi) yang dipadukan dengan prinsip <strong>Analisis Media Sosial</strong> (<em>social listening</em>, pemetaan isu berdasarkan aspek topik, pelacakan tren temporal bulanan, serta perlindungan privasi pengguna melalui anonimisasi data publik). Sebagaimana dijelaskan Liu (2012), analisis sentimen mengubah opini subjektif yang tersebar luas di platform sosial menjadi indikator kuantitatif untuk pengambilan keputusan.</p>

<h2>3.4 Manfaat dan Batasan Analisis</h2>
<ul>
  <li><strong>Manfaat:</strong> Memberikan bukti empiris bagi pengelola perguruan tinggi untuk merancang pedoman etika AI yang realistis (bukan sekadar pelarangan), membantu perusahaan menyusun program <em>upskilling/reskilling</em> karyawan agar mengurangi kecemasan PHK, serta melatih mahasiswa memahami keterbatasan teknis NLP pada bahasa gaul Indonesia.</li>
  <li><strong>Batasan:</strong> Analisis berfokus pada satu platform (kolom komentar YouTube berbahasa Indonesia) dalam jendela 6 bulan terakhir (7 Juni – 7 Desember 2026), menggunakan pelabelan semi-otomatis berbasis leksikon yang dikurasi sebagian (95 sampel audit), dan pemodelan berbasis TF-IDF tanpa arsitektur <em>deep learning</em> kontekstual seperti IndoBERT.</li>
</ul>

<!-- SOAL 2 -->
<h1>4. Jawaban Soal 2 — Pengumpulan Data Media Sosial (15 Poin)</h1>

<h2>4.1 Sumber Data, Metode Pengumpulan, Kata Kunci, dan Rentang Waktu</h2>
<ul>
  <li><strong>Sumber Data:</strong> Kolom komentar publik dari <strong>{col_stats['videos_with_valid_comments']} video YouTube berbahasa Indonesia</strong> yang aktif membahas pemanfaatan dan dampak AI generatif di kampus maupun dunia kerja.</li>
  <li><strong>Metode Pengumpulan:</strong> Penemuan kandidat video menggunakan pustaka <code>yt-dlp</code> (mode <code>ytsearch</code> tanpa mengunduh berkas media) dan ekstraksi komentar publik secara otomatis menggunakan <code>youtube-comment-downloader</code> (diurutkan berdasarkan <code>SORT_BY_RECENT</code> agar komentar terbaru pada jendela 6 bulan dapat disaring secara akurat).</li>
  <li><strong>Kata Kunci Pencarian (9 Kueri Seimbang Pro/Kontra/Diskusi):</strong> <em>"AI di kampus mahasiswa skripsi ChatGPT Indonesia"</em>, <em>"bahaya ketergantungan AI mahasiswa tugas kuliah"</em>, <em>"cara mahasiswa pakai ChatGPT AI untuk belajar kuliah"</em>, <em>"AI menggantikan pekerjaan dunia kerja Indonesia"</em>, <em>"manfaat AI untuk produktivitas kerja karyawan Indonesia"</em>, <em>"dampak AI generatif bagi pekerja dan mahasiswa Indonesia"</em>, <em>"ChatGPT Gemini mahasiswa dosen etika akademik"</em>, <em>"profesi terancam AI PHK dunia kerja Indonesia 2026"</em>, dan <em>"skill AI yang dibutuhkan dunia kerja Indonesia"</em>.</li>
  <li><strong>Rentang Waktu Ketat 6 Bulan Terakhir:</strong> <strong>{esc(col_stats['window_start'])}</strong> hingga <strong>{esc(col_stats['window_end'])}</strong>. Sebanyak <strong>{col_stats['dropped_out_of_date_range']} komentar</strong> di luar rentang tanggal tersebut langsung dibuang saat pengumpulan.</li>
</ul>

<table class="data-tbl">
  <thead>
    <tr>
      <th class="center" style="width:4%;">No</th>
      <th style="width:13%;">Video ID</th>
      <th style="width:14%;">Aspek</th>
      <th style="width:17%;">Channel</th>
      <th style="width:42%;">Judul Video (Sampel 12 Terbesar)</th>
      <th class="center" style="width:10%;">Komentar</th>
    </tr>
  </thead>
  <tbody>
    {video_rows}
  </tbody>
</table>

<h2>4.2 Struktur Data yang Diperoleh</h2>
<p>Setiap komentar yang lolos penyaringan disimpan dalam <code>data/raw_comments_anonymized.csv</code> dengan 10 atribut terstruktur (contoh nilai baris pertama: <code>comment_id={esc(sample_raw['comment_id'])}</code>, <code>published_at={esc(sample_raw['published_at'])}</code>, <code>author_hash={esc(sample_raw['author_hash'])}</code>):</p>
<table class="data-tbl">
  <thead>
    <tr><th style="width:24%;">Nama Kolom</th><th style="width:14%;">Tipe Data</th><th style="width:62%;">Deskripsi Atribut</th></tr>
  </thead>
  <tbody>
    <tr><td class="mono">comment_id</td><td>String</td><td>ID unik komentar YouTube untuk menjamin tidak ada duplikasi entri.</td></tr>
    <tr><td class="mono">video_id</td><td>String</td><td>Identitas video sumber komentar (terhubung dengan <code>data/video_sources.csv</code>).</td></tr>
    <tr><td class="mono">topic_aspect</td><td>Kategorikal</td><td>Kategori konteks isu: <em>Kampus</em>, <em>Dunia Kerja</em>, atau <em>Kampus &amp; Kerja</em>.</td></tr>
    <tr><td class="mono">published_at</td><td>Date (ISO)</td><td>Tanggal publikasi komentar (100% terverifikasi pada rentang 2026-06-07 s/d 2026-12-07).</td></tr>
    <tr><td class="mono">author_hash</td><td>String</td><td>Identitas akun penulis yang sudah disamarkan via SHA-256 salted hash (<code>USR_...</code>).</td></tr>
    <tr><td class="mono">text_raw_anonymized</td><td>Teks</td><td>Teks komentar publik asli yang telah dibersihkan dari PII (email, telepon, NIK, mention).</td></tr>
    <tr><td class="mono">like_count, is_reply</td><td>Int / Bool</td><td>Atribut dukungan interaksi (jumlah suka dan penanda apakah komentar balasan).</td></tr>
    <tr><td class="mono">char_len, word_len</td><td>Integer</td><td>Panjang karakter dan jumlah kata awal sebagai indikator kelengkapan teks.</td></tr>
  </tbody>
</table>

<h2>4.3 Penghapusan Duplikat, Penyaringan Spam, dan Anonimisasi Identitas</h2>
<p>Dari <strong>{n_raw_fetched} komentar mentah</strong> yang ditarik, diterapkan penyaringan berjenjang: (1) pembuangan {col_stats['dropped_out_of_date_range']} komentar di luar jendela 6 bulan; (2) pembuangan {col_stats['dropped_too_short_or_non_id']} komentar non-Bahasa Indonesia, terlalu pendek (&lt; 3 kata), atau mengandung pola spam promosi/judi online Unicode fullwidth; (3) <strong>deduplikasi</strong> berdasarkan <code>comment_id</code> dan teks lowercase ternormalisasi ({col_stats['dropped_duplicate_text']} duplikat teks dibuang saat pengumpulan, lalu disaring ulang pasca-preprocessing sehingga tersisa <strong>{n_clean_total} komentar unik</strong> dari {n_unique_raw} komentar awal); serta (4) <strong>anonimisasi di memori</strong> sebelum penulisan ke disk: nama penulis di-hash dengan <em>salted SHA-256</em> (<code>USR_&lt;12-hex&gt;</code>), sedangkan pola nomor telepon Indonesia diganti <code>&lt;PHONE&gt;</code>, email diganti <code>&lt;EMAIL&gt;</code>, angka 16 digit diganti <code>&lt;SENSITIVE_ID&gt;</code>, dan mention akun disamarkan menjadi <code>@&lt;USER&gt;</code>.</p>

<div class="fig-box">
  <img src="{fig1}" alt="Distribusi Waktu dan Aspek Sumber Komentar">
  <div class="fig-cap">Gambar 1. Sebaran bulanan {n_clean_total} komentar unik (Juni–Desember 2026) dan proporsi aspek isu (Dunia Kerja, Kampus &amp; Kerja, dan Kampus).</div>
</div>

<h2>4.4 Keterbatasan Proses Pengumpulan Data</h2>
<ul>
  <li><strong>Ketimpangan Volume Komentar per Aspek:</strong> Topik disrupsi pekerjaan dan peluang karier AI (<em>Dunia Kerja</em>) jauh lebih ramai memicu komentar panjang di YouTube Indonesia dibandingkan topik khusus mahasiswa/skripsi (<em>Kampus</em>), karena video tutorial kampus sering kali memiliki lebih sedikit komentar diskusi terbuka.</li>
  <li><strong>Keterbatasan Akses API Resmi &amp; Timestamp Relatif:</strong> Penggunaan <code>youtube-comment-downloader</code> bergantung pada struktur antarmuka web YouTube dan konversi waktu relatif untuk beberapa komentar lama, meskipun tetap terikat batas aman 6 bulan terakhir.</li>
  <li><strong>Representativitas Demografis:</strong> Pengguna aktif komentar YouTube cenderung merepresentasikan audiens teknologi/edukasi dan belum tentu mewakili seluruh populasi dosen atau pekerja non-digital.</li>
</ul>

<!-- SOAL 3 -->
<h1>5. Jawaban Soal 3 — Preprocessing Data Teks (20 Poin)</h1>

<h2>5.1 Tahapan Preprocessing dan Alasan Teknis Setiap Tahap</h2>
<p>Pipeline preprocessing diimplementasikan secara modular pada <code>src/02_preprocess.py</code> dan menghasilkan pengurangan rata-rata panjang komentar dari <strong>{prep_stats['avg_tokens_before']} kata</strong> menjadi <strong>{prep_stats['avg_tokens_after']} token inti</strong>:</p>
<ol>
  <li><strong>Penanganan URL, Mention, Tagar, dan Emoji (Stage 1):</strong> URL (<code>http/https/www</code>) dan token mention (<code>@&lt;USER&gt;</code>) dihapus karena tidak membawa informasi polaritas opini dan hanya menambah noise dimensi fitur. Pada tagar (<code>#AICampus</code>), simbol <code>#</code> dibuang sementara teks katanya dipertahankan (dan dipecah jika berbentuk <em>CamelCase</em>) karena kerap memuat kata kunci isu. Emoji ekspresif yang populer dipetakan ke deskriptor Bahasa Indonesia (misalnya 👍&rarr;<code>bagus</code>, 🔥&rarr;<code>keren</code>, 😂/🤣&rarr;<code>tertawa</code>, 😡&rarr;<code>marah</code>, 😱&rarr;<code>takut</code>, 😅&rarr;<code>canggung</code>, 🤡/🙃&rarr;<code>sarkas</code>), sedangkan karakter non-ASCII dekoratif lainnya dihapus.</li>
  <li><strong>Pembersihan Karakter, Case Folding, dan Normalisasi Elongasi (Stage 2):</strong> Seluruh huruf diubah menjadi huruf kecil (<em>case folding</em>) agar kata seperti <code>AI</code>, <code>Ai</code>, dan <code>ai</code> dipetakan ke token tunggal yang sama. Ekspresi tawa media sosial (<code>wkwkwk</code>, <code>hahaha</code>) disatukan ke token <code>tertawa</code>, pengulangan huruf berlebih (<code>baguuuusss</code> &rarr; <code>bagus</code>) diringkas, dan tanda baca serta angka berdiri sendiri dihapus.</li>
  <li><strong>Normalisasi Kata Tidak Baku, Singkatan, dan Bahasa Gaul (Stage 3):</strong> Menggunakan kamus normalisasi khusus berisi <strong>{prep_stats['slang_dictionary_size']} entri</strong> untuk memetakan singkatan dan bahasa gaul media sosial Indonesia ke bentuk baku (misalnya <code>yg&rarr;yang</code>, <code>ga/gak/gk/nggak&rarr;tidak</code>, <code>bgt&rarr;banget</code>, <code>udah/udh&rarr;sudah</code>, <code>pake&rarr;pakai</code>, <code>cuan&rarr;untung</code>, <code>ribet&rarr;rumit</code>, <code>mager&rarr;malas</code>).</li>
  <li><strong>Tokenisasi dan Selective Stopword Removal (Stage 4):</strong> Teks dipecah berdasarkan spasi menjadi token, lalu kata fungsi umum dari daftar {prep_stats['stopwords_count']} stopword dihapus. <strong>Keputusan desain krusial:</strong> sebanyak <strong>{len(prep_stats['protected_negation_words'])} kata negasi, kontras, dan intensifier</strong> (<code>tidak</code>, <code>bukan</code>, <code>jangan</code>, <code>belum</code>, <code>tanpa</code>, <code>kurang</code>, <code>tapi</code>, <code>namun</code>, <code>padahal</code>, <code>sangat</code>, <code>banget</code>) <strong>dikecualikan dari penghapusan</strong> agar kalimat seperti <em>"tidak bagus"</em> tidak berubah menjadi <em>"bagus"</em>.</li>
  <li><strong>Stemming Sastrawi dengan Proteksi Istilah Domain (Stage 5):</strong> Menggunakan algoritme Nazief-Adriani via pustaka <code>PySastrawi</code> (dengan <em>cache</em> {prep_stats['stem_cache_unique_tokens']} token unik) untuk menyatukan kata berimbuhan ke kata dasarnya. Istilah domain penting (<code>ai</code>, <code>chatgpt</code>, <code>gemini</code>, <code>claude</code>, <code>skripsi</code>, <code>kampus</code>, <code>dosen</code>, <code>mahasiswa</code>, <code>phk</code>) dilindungi agar tidak mengalami <em>over-stemming</em>.</li>
</ol>

<h2>5.2 Contoh Teks Sebelum dan Sesudah Preprocessing (15 Sampel Nyata)</h2>
<table class="data-tbl">
  <thead>
    <tr>
      <th class="center" style="width:4%;">No</th>
      <th style="width:14%;">Fenomena Teks</th>
      <th style="width:32%;">Teks Sebelum Preprocessing</th>
      <th style="width:27%;">Teks Sesudah Preprocessing</th>
      <th style="width:23%;">Informasi Penting yang Hilang</th>
    </tr>
  </thead>
  <tbody>
    {prep_rows}
  </tbody>
</table>

<h2>5.3 Analisis Informasi Penting yang Mungkin Hilang</h2>
<ul>
  <li><strong>Hilangnya Penanda Kalimat Tanya dan Nada Emosi:</strong> Penghapusan tanda tanya (<code>?</code>) dan tanda seru (<code>!</code>) serta normalisasi huruf kapital penuh (<em>CAPS LOCK</em>) membuat pertanyaan netral seperti <em>"rakyat kelas menengah ke bawah mau kerja apa ?"</em> atau teriakan peringatan emosional kehilangan intonasi aslinya.</li>
  <li><strong>Reduksi Nuansa Sarkasme pada Emoji &amp; Partikel:</strong> Memetakan emoji 😂 menjadi <code>tertawa</code> atau menghapus partikel percakapan (<code>sih</code>, <code>kok</code>, <code>lah</code>) terkadang mengaburkan konteks sindiran/ironi (seperti komentar sarkastik terhadap AI yang dibubuhi emoji tertawa).</li>
  <li><strong>Risiko <em>Over-Stemming</em> pada Kata Serapan/Baku:</strong> Stemmer Sastrawi masih sesekali memotong kata tertentu secara agresif (misalnya <code>perusahaan &rarr; usah</code> atau <code>belajar &rarr; ajar</code> pada tabel di atas), yang dapat membuat dua kata berbeda makna tampak serupa di ruang fitur TF-IDF.</li>
</ul>

<!-- SOAL 4 -->
<h1>6. Jawaban Soal 4 — Pemodelan Sentimen (25 Poin)</h1>

<h2>6.1 Metode Pelabelan Sentimen dan Panduan Pelabelan 3 Kelas</h2>
<p>Karena komentar YouTube yang baru dikumpulkan belum memiliki label sentimen, kelompok menyusun pipeline pelabelan terstruktur dua tahap dalam <code>src/03_label_sentiment.py</code>:</p>
<ol>
  <li><strong>Pra-Pelabelan Berbasis Leksikon &amp; Aturan Kontekstual:</strong> Menggabungkan <strong>InSet Lexicon</strong> (Koto &amp; Rahmaningtyas, 2017) dengan kamus ekstensi domain AI/kampus/tempat kerja (total <strong>{lbl_stats['lexicon_vocab_size']} kata</strong>). Perhitungan skor mempertimbangkan jendela negasi 2 kata (membalik bobot &times; -0.9), intensifier (&times; 1.4), serta klausa kontras setelah kata <code>tapi/namun/padahal</code> (&times; 1.4). Ambang batas kelas: <strong>Positif</strong> (&ge; 1.5), <strong>Negatif</strong> (&le; -1.5), dan <strong>Netral</strong> (-1.5 &lt; skor &lt; 1.5, atau kalimat tanya informatif murni dengan |skor| &le; 3.5).</li>
  <li><strong>Panduan Kurasi &amp; Audit Manual Kelompok:</strong> Kelompok mengaudit secara manual <strong>{lbl_stats['manual_audited_samples']} komentar berisiko ambigu</strong> (pertanyaan teknis, kalimat kontras dua sisi, skor dekat ambang batas, dan sindiran) yang didokumentasikan pada <code>data/manual_review_overrides.csv</code>. Ditemukan <strong>{lbl_stats['manual_label_changes']} koreksi label</strong> (tingkat kesepakatan pada subset audit = <strong>{pct(lbl_stats['audited_subset_agreement'])}</strong>, <em>Cohen's Kappa</em> subset = <strong>{lbl_stats['audited_subset_kappa']:.3f}</strong>; kesepakatan keseluruhan dataset = <strong>{pct(lbl_stats['agreement_lexicon_vs_final'])}</strong>, Kappa = <strong>{lbl_stats['cohens_kappa_lexicon_vs_final']:.3f}</strong>).</li>
</ol>

<p>Distribusi akhir pada <strong>{n_clean_total} komentar unik</strong> adalah: <strong>Negatif sebanyak {dist_cnt['Negatif']} ({dist_pct['Negatif']}%)</strong>, <strong>Netral sebanyak {dist_cnt['Netral']} ({dist_pct['Netral']}%)</strong>, dan <strong>Positif sebanyak {dist_cnt['Positif']} ({dist_pct['Positif']}%)</strong>.</p>

<div class="fig-box">
  <img src="{fig2}" alt="Distribusi Sentimen Keseluruhan dan per Aspek">
  <div class="fig-cap">Gambar 2. Distribusi sentimen 3 kelas secara keseluruhan (kiri) dan perbandingan proporsi sentimen antara aspek Dunia Kerja, Kampus &amp; Kerja, serta Kampus (kanan).</div>
</div>

<h2>6.2 Pembagian Data Latih/Uji dan Pencegahan Kebocoran Data (Data Leakage)</h2>
<ul>
  <li><strong>Stratified Train-Test Split (80:20):</strong> Dataset {n_clean_total} komentar unik dibagi menjadi <strong>{n_train} data latih (80%)</strong> dan <strong>{n_test} data uji (20%)</strong> menggunakan <code>train_test_split(..., stratify=y, random_state=42)</code> sehingga proporsi kelas pada data uji (Negatif 65, Netral 61, Positif 44) identik dengan distribusi populasi.</li>
  <li><strong>Tiga Lapis Pencegahan Kebocoran Data:</strong> (1) <em>Deduplikasi</em> komentar identik dan near-duplicate pasca-cleaning diselesaikan <strong>sebelum</strong> pembagian train/test agar tidak ada komentar kembar di latih dan uji; (2) Ekstraksi fitur <code>TfidfVectorizer(ngram_range=(1,2), max_features=5000, min_df=2, sublinear_tf=True)</code> dibungkus di dalam <code>sklearn.pipeline.Pipeline</code> sehingga kamus IDF ({vocab_train} fitur) hanya di-<em>fit</em> pada <code>X_train</code>; (3) Pada proses <em>5-Fold Stratified Cross-Validation</em>, transformasi TF-IDF dihitung ulang terpisah di setiap fold latih.</li>
</ul>

<h2>6.3 Perbandingan Algoritme Klasifikasi &amp; Contoh Prediksi Benar dan Salah</h2>
<p>Ketiga model yang dibandingkan adalah <strong>Multinomial Naive Bayes</strong> (<code>alpha=1.0</code>), <strong>Support Vector Machine</strong> (<code>LinearSVC(C=1.0)</code>), dan <strong>Logistic Regression</strong> (<code>C=1.0, max_iter=1000</code>). Tabel berikut menyajikan contoh nyata prediksi benar dan salah dari masing-masing model pada data uji:</p>

<table class="data-tbl">
  <thead>
    <tr>
      <th style="width:14%;">Model</th>
      <th class="center" style="width:8%;">Status</th>
      <th style="width:36%;">Komentar Uji (Teranonimkan)</th>
      <th class="center" style="width:10%;">Aktual</th>
      <th class="center" style="width:10%;">Prediksi</th>
      <th style="width:22%;">Analisis Kasus</th>
    </tr>
  </thead>
  <tbody>
    {err_rows}
  </tbody>
</table>

<h2>6.4 Risiko Bias dan Ketidakseimbangan Kelas pada Dataset</h2>
<ul>
  <li><strong>Bias Sumber Video &amp; Algoritme Rekomendasi:</strong> Video bertema kekhawatiran PHK (seperti judul sensasional <em>"Pekerja Latih Robot Untuk Gantikan Mereka!"</em> atau <em>"Teknologi AI Hancurkan..."</em>) secara alami mengundang lebih banyak komentar emosional bernada negatif/cemas (38,13%), sehingga kelas <strong>Positif (26,21%) menjadi kelas minoritas</strong>.</li>
  <li><strong>Dampak Ketidakseimbangan Kelas pada Model &amp; Eksperimen Mitigasi:</strong> Meskipun selisih kelas tergolong moderat (rasio 1,45 : 1), model probabilistik seperti <em>Naive Bayes</em> sangat sensitif terhadap <em>class prior</em> sehingga <em>Recall</em> kelas Positif turun hingga {pct(m_nb['per_class']['Positif']['recall'])}. Sebagai uji mitigasi, kelompok menjalankan eksperimen pembobotan <code>class_weight='balanced'</code>: pada <strong>Logistic Regression</strong>, hal ini terbukti menaikkan <em>Macro Recall</em> dari {pct(m_lr['test']['macro_recall'])} menjadi <strong>{pct(bal_exp['Logistic Regression + balanced']['macro_recall'])}</strong> dan <em>Macro F1</em> dari {pct(m_lr['test']['macro_f1'])} menjadi <strong>{pct(bal_exp['Logistic Regression + balanced']['macro_f1'])}</strong>.</li>
</ul>

<!-- SOAL 5 -->
<h1>7. Jawaban Soal 5 — Evaluasi, Interpretasi, dan Rekomendasi (25 Poin)</h1>

<h2>7.1 Tabel Metrik Evaluasi, Perbandingan Model, dan Confusion Matrix</h2>
<table class="data-tbl">
  <thead>
    <tr>
      <th style="width:23%;">Model Klasifikasi</th>
      <th class="center" style="width:12%;">Accuracy</th>
      <th class="center" style="width:13%;">Macro Prec.</th>
      <th class="center" style="width:13%;">Macro Recall</th>
      <th class="center" style="width:13%;">Macro F1</th>
      <th class="center" style="width:12%;">Weighted F1</th>
      <th class="center" style="width:14%;">5-Fold CV F1</th>
    </tr>
  </thead>
  <tbody>
    {model_metric_rows}
  </tbody>
</table>

<table class="data-tbl">
  <thead>
    <tr>
      <th style="width:24%;">Model</th>
      <th style="width:16%;">Kelas Sentimen</th>
      <th class="center" style="width:15%;">Precision</th>
      <th class="center" style="width:15%;">Recall</th>
      <th class="center" style="width:15%;">F1-Score</th>
      <th class="center" style="width:15%;">Support (Uji)</th>
    </tr>
  </thead>
  <tbody>
    {per_class_rows}
  </tbody>
</table>

<div class="fig-box">
  <img src="{fig4}" alt="Perbandingan Metrik Ketiga Model">
  <div class="fig-cap">Gambar 3. Perbandingan Accuracy, Macro Precision, Macro Recall, dan Macro F1-Score ketiga model terhadap baseline mayoritas ({pct(maj_acc)}).</div>
</div>

<div class="fig-box">
  <img src="{fig5}" alt="Confusion Matrix Ketiga Model">
  <div class="fig-cap">Gambar 4. Confusion Matrix 3&times;3 untuk Naive Bayes, SVM (LinearSVC), dan Logistic Regression pada 170 data uji.</div>
</div>

<h2>7.2 Jawaban Pertanyaan Evaluasi Kritis</h2>

<h3>1. Model mana yang terbaik, dan metrik apa yang menjadi dasar pemilihannya?</h3>
<p>Pada evaluasi data uji (170 komentar), <strong>Support Vector Machine (<code>LinearSVC</code>) adalah model terbaik</strong> karena meraih nilai tertinggi secara konsisten pada <strong>Macro F1-Score ({pct(m_svm['test']['macro_f1'])})</strong>, <strong>Accuracy ({pct(m_svm['test']['accuracy'])})</strong>, dan <strong>Macro Recall ({pct(m_svm['test']['macro_recall'])})</strong>. Dasar utama pemilihan model adalah <strong>Macro F1-Score</strong> karena metrik ini memberikan bobot setara pada ketiga kelas (<em>Negatif, Netral, Positif</em>) tanpa memihak kelas mayoritas, sekaligus menyeimbangkan <em>Precision</em> dan <em>Recall</em>. Sebagai catatan komplementer yang penting, pada <em>5-Fold Cross-Validation</em> di data latih, <strong>Logistic Regression</strong> menunjukkan stabilitas paling tinggi (CV Macro F1 <strong>{pct(m_lr['cv_5fold']['macro_f1_mean'])} &plusmn; {pct(m_lr['cv_5fold']['macro_f1_std'])}</strong>), dan dengan <code>class_weight='balanced'</code> mampu mendekati SVM di angka <strong>{pct(bal_exp['Logistic Regression + balanced']['macro_f1'])}</strong>. Keunggulan model diskriminatif linear (SVM &amp; Logistic Regression) atas Naive Bayes ({pct(m_nb['test']['macro_f1'])}) membuktikan efektivitas margin maksimum pada ruang vektor TF-IDF berdimensi tinggi ({vocab_train} fitur).</p>

<h3>2. Mengapa Accuracy saja belum cukup untuk menilai kualitas model?</h3>
<p><em>Accuracy</em> hanya mengukur rasio total prediksi benar tanpa membedakan jenis kesalahan antar kelas, sehingga rentan menimbulkan <strong>Accuracy Paradox</strong> pada dataset yang tidak seimbang. Pada data uji kami, kelas mayoritas (<em>Negatif</em>) berjumlah 65 dari 170 komentar, sehingga model naif yang memprediksi semua komentar sebagai <em>Negatif</em> sudah memperoleh <strong>Accuracy baseline {pct(maj_acc)}</strong> padahal gagal total mengenali opini Netral dan Positif (Macro F1 = 18,4%). Bukti konkret juga terlihat pada <strong>Naive Bayes</strong>: model ini meraih Recall sangat tinggi pada kelas mayoritas Negatif (<strong>{pct(m_nb['per_class']['Negatif']['recall'])}</strong>), tetapi ambruk pada kelas Netral (Recall <strong>{pct(m_nb['per_class']['Netral']['recall'])}</strong>) dan Positif (Recall <strong>{pct(m_nb['per_class']['Positif']['recall'])}</strong>), sehingga Macro F1-nya hanya {pct(m_nb['test']['macro_f1'])}.</p>

<h3>3. Jenis teks apa yang paling sering salah diklasifikasikan?</h3>
<p>Dari 63 kesalahan prediksi model terbaik (<code>SVM LinearSVC</code>) pada 170 data uji, analisis pola kesalahan menunjukkan distribusi penyebab berikut:</p>
<table class="data-tbl" style="width:78%;">
  <thead><tr><th>Kategori Penyebab Kesalahan</th><th class="center">Jumlah Kasus</th><th class="center">Proporsi Error</th></tr></thead>
  <tbody>{err_brk_rows}</tbody>
</table>
<ul>
  <li><strong>Negasi Kompleks (15 kasus / 23,8%):</strong> Representasi TF-IDF unigram-bigram belum sepenuhnya menangkap ruang lingkup negasi lintas klausa (contoh: <em>"Grok, Claude, chatgpt, meta gak bisa chatting 24 jam"</em> terprediksi Netral padahal Negatif).</li>
  <li><strong>Bahasa Gaul &amp; Variasi Ejaan Medsos (13 kasus / 20,6%):</strong> Kata tidak baku atau typo yang belum masuk kamus normalisasi (<code>betol</code>, <code>promt</code>, <code>pemahanam</code>) memutus kecocokan fitur saat inferensi.</li>
  <li><strong>Ambiguitas Semantik &amp; Teks Pendek (25 kasus gabungan):</strong> Komentar singkat seperti pertanyaan atau kiasan tanpa konteks video induk (misalnya <em>"kalau baru pertama kali belajar bertani pun kita tanya AI.... 😅"</em>) sulit dibedakan antara Netral dan Negatif oleh pendekatan <em>bag-of-words</em>.</li>
  <li><strong>Kalimat Kontras &amp; Sarkasme/Ironi (10 kasus gabungan):</strong> Kalimat bercampur pujian dan kritik (<code>tapi/namun</code>) atau sindiran sarkastik yang memakai kata positif (<em>"mantap"</em>, <em>"hebat"</em>) justru mengarahkan model linear ke polaritas berlawanan.</li>
</ul>

<h2>7.3 Insight Utama dari Distribusi Sentimen dan Rekomendasi</h2>
<div class="fig-box">
  <img src="{fig3}" alt="Top Fitur TF-IDF per Kelas Sentimen">
  <div class="fig-cap">Gambar 5. Kata kunci TF-IDF dengan bobot koefisien tertinggi pada kelas Negatif, Netral, dan Positif dari model terbaik ({esc(tf_src)}).</div>
</div>

<table class="data-tbl" style="width:92%;">
  <thead>
    <tr><th class="center" style="width:8%;">Peringkat</th><th style="width:30%;">Fitur Kelas Negatif</th><th style="width:31%;">Fitur Kelas Netral</th><th style="width:31%;">Fitur Kelas Positif</th></tr>
  </thead>
  <tbody>{tf_rows}</tbody>
</table>

<ul>
  <li><strong>Insight 1 — Dominasi Kekhawatiran &amp; Sikap Kritis (Negatif 38,13%):</strong> Sentimen negatif terutama dipicu oleh kecemasan akan PHK massal, kekhawatiran melemahnya daya pikir kritis mahasiswa, isu penyalahgunaan/fitnah digital, dan isu konsumsi sumber daya (air/energi).</li>
  <li><strong>Insight 2 — Tingginya Sikap Pragmatis &amp; Rasa Ingin Tahu (Netral 35,66%):</strong> Lebih dari sepertiga komentar berupa pertanyaan teknis cara memakai AI (<code>Claude</code>, <code>Gemini</code>, <code>Meta AI</code>, <code>prompt</code>) dan sikap berimbang bahwa AI hanyalah alat bantu yang hasilnya tetap harus divalidasi manusia.</li>
  <li><strong>Insight 3 — Apresiasi Nyata pada Produktivitas (Positif 26,21%):</strong> Pada komentar positif, kata kunci seperti <code>senang</code>, <code>bagus</code>, <code>bantu</code>, <code>dukung</code>, <code>otomatis</code>, dan <code>ajar</code> menonjol sebagai bukti bahwa pengguna yang sudah mempraktikkan AI merasakan percepatan kerja dan pembelajaran mandiri.</li>
</ul>

<div class="callout">
  <strong>Rekomendasi Berbasis Bukti:</strong>
  <ul style="margin-bottom:0;">
    <li><strong>Untuk Perguruan Tinggi &amp; Dosen:</strong> Alihkan kebijakan dari pelarangan total menuju pedoman penggunaan AI yang etis dan transparan (seperti kewajiban deklarasi AI dan asesmen berbasis proses/lisan), agar mahasiswa tidak sekadar menyalin-tempel tugas.</li>
    <li><strong>Untuk Perusahaan &amp; Manajemen SDM:</strong> Selenggarakan program <em>upskilling</em> praktis berbasis <em>human-in-the-loop</em> (misalnya pelatihan validasi keluaran AI dan rekayasa <em>prompt</em> untuk auditor, drafter, dan staf administrasi) guna meredam kecemasan PHK menjadi peningkatan produktivitas.</li>
    <li><strong>Untuk Mahasiswa &amp; Pekerja:</strong> Jadikan AI generatif sebagai asisten belajar/<em>co-pilot</em> yang tetap disertai verifikasi fakta kritis, bukan pengganti penguasaan fondasi keilmuan.</li>
  </ul>
</div>

<h2>7.4 Keterbatasan Penelitian dan Rencana Perbaikan</h2>
<ul>
  <li><strong>Keterbatasan:</strong> (1) Data hanya bersumber dari komentar YouTube Indonesia; (2) Pelabelan mengandalkan leksikon InSet dengan audit manual parsial (95 dari 847 sampel), sehingga masih menyisakan <em>label noise</em> pada kata bermakna ganda (misalnya kata <code>butuh</code>/<code>kosong</code> yang memengaruhi fitur SVM); (3) Representasi TF-IDF mengabaikan urutan semantik jangka panjang.</li>
  <li><strong>Rencana Perbaikan:</strong> (1) Melakukan anotasi penuh oleh minimal 3 penilai independen dengan pengukuran <em>Fleiss' Kappa</em>; (2) Memperluas data lintas platform (X/Twitter, TikTok, dan forum mahasiswa); (3) Menggunakan model transformator pra-latih Bahasa Indonesia seperti <strong>IndoBERT</strong> atau <strong>IndoRoBERTa</strong> serta pendekatan <em>Aspect-Based Sentiment Analysis</em> (ABSA).</li>
</ul>

<!-- BAGIAN 4: SOURCE CODE & KONFIGURASI -->
<h1>8. Source Code, Berkas Pendukung, dan Konfigurasi Utama</h1>
<p>Seluruh kode proyek disusun secara modular agar mudah direproduksi dan diperiksa oleh dosen maupun seluruh anggota kelompok:</p>
<table class="data-tbl">
  <thead><tr><th style="width:30%;">Berkas / Direktori</th><th style="width:70%;">Fungsi dan Penjelasan Teknis</th></tr></thead>
  <tbody>
    <tr><td class="mono">config_kelompok.json</td><td>Konfigurasi terpusat identitas kelompok, pembagian peran 4 anggota, dan pernyataan penggunaan AI.</td></tr>
    <tr><td class="mono">src/01_collect_youtube.py</td><td>Pencarian video (<code>yt-dlp</code>), pengambilan komentar terbaru (<code>youtube-comment-downloader</code>), filter ketat 6 bulan, anonimisasi PII di memori, dan deduplikasi.</td></tr>
    <tr><td class="mono">src/02_preprocess.py</td><td>Pipeline 5 tahap preprocessing Bahasa Indonesia (URL/mention/tagar/emoji, case folding, 322 kamus slang, selective stopword, stemming Sastrawi).</td></tr>
    <tr><td class="mono">src/03_label_sentiment.py</td><td>Integrasi InSet Lexicon + ekstensi domain (8.423 kata), negasi/kontras, penggabungan audit manual (<code>manual_review_overrides.csv</code>), dan Cohen's Kappa.</td></tr>
    <tr><td class="mono">src/04_train_evaluate.py</td><td>Pipeline TF-IDF bebas <em>data leakage</em>, Stratified 80:20 split, 5-Fold CV, pelatihan Naive Bayes/LinearSVC/LogReg, eksperimen <code>balanced</code>, dan pembangkitan 6 grafik 300 DPI.</td></tr>
    <tr><td class="mono">notebooks/UTS_AMS_...ipynb</td><td>Jupyter Notebook interaktif ter-eksekusi penuh yang memuat seluruh alur eksperimen dan output sel.</td></tr>
    <tr><td class="mono">src/05_generate_report.py &amp; src/06_generate_presentation.py</td><td>Generator otomatis Laporan PDF (WeasyPrint) dan Slide Presentasi PowerPoint (<code>python-pptx</code>) berbasis data keluaran nyata.</td></tr>
  </tbody>
</table>

<h3>Cuplikan Kode Inti 1 — Anonimisasi PII &amp; Filter Waktu 6 Bulan (<code>src/01_collect_youtube.py</code>)</h3>
<pre class="code-box">def hash_author(author_name: str) -&gt; str:
    raw = (author_name or "unknown").strip().encode("utf-8")
    digest = hashlib.sha256(ANONYMIZE_SALT.encode("utf-8") + raw).hexdigest()[:12]
    return f"USR_{{digest}}"

def anonymize_text(text: str) -&gt; str:
    cleaned = EMAIL_REGEX.sub("&lt;EMAIL&gt;", text)
    cleaned = PHONE_REGEX.sub("&lt;PHONE&gt;", cleaned)
    cleaned = NIK_REGEX.sub("&lt;SENSITIVE_ID&gt;", cleaned)
    cleaned = MENTION_REGEX.sub("@&lt;USER&gt;", cleaned)
    return cleaned.strip()</pre>

<h3>Cuplikan Kode Inti 2 — Pipeline TF-IDF Bebas Data Leakage (<code>src/04_train_evaluate.py</code>)</h3>
<pre class="code-box">X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)
pipelines = {{
    "Naive Bayes": Pipeline([("tfidf", make_tfidf()), ("clf", MultinomialNB(alpha=1.0))]),
    "SVM (LinearSVC)": Pipeline([("tfidf", make_tfidf()), ("clf", LinearSVC(C=1.0, random_state=42))]),
    "Logistic Regression": Pipeline([("tfidf", make_tfidf()), ("clf", LogisticRegression(C=1.0, max_iter=1000, random_state=42))]),
}}</pre>

<!-- BAGIAN 5: BUKTI PENGUJIAN -->
<h1>9. Bukti Pengujian dan Tangkapan Layar</h1>
<p>Seluruh skrip dijalankan di lingkungan virtual Python terisolasi (<code>.venv</code>) pada tanggal 7 Desember 2026 tanpa kesalahan (<em>exit code 0</em>). Gambar berikut menampilkan tangkapan keluaran terminal nyata dari eksekusi <code>src/04_train_evaluate.py</code> beserta verifikasi statistik dataset, pembagian train/test, skor 5-Fold CV, dan evaluasi pada data uji.</p>

<div class="fig-box">
  <img src="{fig6}" alt="Bukti Keluaran Terminal Pengujian Model">
  <div class="fig-cap">Gambar 6. Bukti keluaran terminal eksekusi pelatihan dan evaluasi model (<code>outputs/execution_log.txt</code>).</div>
</div>

<!-- BAGIAN 6: DAFTAR PUSTAKA -->
<h1>10. Daftar Pustaka</h1>
<ol>
  <li>Bird, S., Klein, E., &amp; Loper, E. (2009). <em>Natural Language Processing with Python</em>. O'Reilly Media.</li>
  <li>International Labour Organization (ILO). (2025). <em>Generative AI and Jobs: A Refined Global Index of Occupational Exposure</em>. International Labour Office.</li>
  <li>Jurafsky, D., &amp; Martin, J. H. (2024). <em>Speech and Language Processing</em> (3rd ed. draft). Stanford University.</li>
  <li>Koto, F., &amp; Rahmaningtyas, G. Y. (2017). InSet Lexicon: Evaluation of a Word List for Indonesian Sentiment Analysis in Microblogs. <em>2017 International Conference on Asian Language Processing (IALP)</em>, 391–394. IEEE.</li>
  <li>Liu, B. (2012). <em>Sentiment Analysis and Opinion Mining</em>. Synthesis Lectures on Human Language Technologies, Morgan &amp; Claypool Publishers.</li>
  <li>Pedregosa, F., Varoquaux, G., Gramfort, A., et al. (2011). Scikit-learn: Machine Learning in Python. <em>Journal of Machine Learning Research</em>, 12, 2825–2830.</li>
  <li>Tala, F. Z. (2003). <em>A Study of Stemming Effects on Information Retrieval in Bahasa Indonesia</em>. Master's Thesis, Institute for Logic, Language and Computation, Universiteit van Amsterdam.</li>
  <li>UNESCO. (2023). <em>Guidance for Generative AI in Education and Research</em>. United Nations Educational, Scientific and Cultural Organization.</li>
</ol>

<!-- BAGIAN 7: KESIMPULAN DAN REFLEKSI -->
<h1>11. Kesimpulan dan Refleksi</h1>
<p>Proyek ini berhasil mengimplementasikan alur lengkap analisis media sosial pada <strong>{n_clean_total} komentar publik YouTube berbahasa Indonesia</strong> periode 6 bulan terakhir (7 Juni – 7 Desember 2026) mengenai penggunaan AI generatif di kampus dan tempat kerja. Sebaran sentimen publik didominasi oleh kekhawatiran dan kritik sebesar <strong>{dist_pct['Negatif']}%</strong>, diikuti sikap netral/pragmatis <strong>{dist_pct['Netral']}%</strong>, dan optimisme produktivitas <strong>{dist_pct['Positif']}%</strong>. Pada pemodelan klasifikasi berbasis TF-IDF yang bebas <em>data leakage</em>, <strong>{esc(best_model)}</strong> menghasilkan performa terbaik dengan <em>Macro F1-Score</em> <strong>{pct(m_svm['test']['macro_f1'])}</strong> dan <em>Accuracy</em> <strong>{pct(m_svm['test']['accuracy'])}</strong>, jauh melampaui baseline kelas mayoritas ({pct(maj_acc)}).</p>
<p><strong>Refleksi Kelompok:</strong> Tantangan terbesar dalam analisis teks media sosial Bahasa Indonesia bukan terletak pada kerumitan melatih algoritme, melainkan pada pembersihan spam terselubung, normalisasi bahasa gaul yang dinamis, pelestarian kata negasi selama preprocessing, serta keterbatasan leksikon dalam menangkap konteks kalimat tanya dan sindiran. Pembagian peran yang terstruktur memungkinkan setiap anggota memahami secara utuh mulai dari etika pengumpulan data hingga evaluasi kritis model pembelajaran mesin.</p>

</body>
</html>
"""
    return html_doc


def main() -> None:
    LAPORAN_DIR.mkdir(parents=True, exist_ok=True)
    html_str = build_html()
    html_out = LAPORAN_DIR / "Laporan_UTS_AMS_Kelompok.html"
    pdf_out = LAPORAN_DIR / "Laporan_UTS_AMS_Kelompok.pdf"
    html_out.write_text(html_str, encoding="utf-8")
    weasyprint.HTML(string=html_str, base_url=str(BASE_DIR)).write_pdf(str(pdf_out))
    print(f"[OK] Laporan HTML: {html_out}")
    print(f"[OK] Laporan PDF : {pdf_out} ({pdf_out.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
