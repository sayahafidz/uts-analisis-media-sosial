"""
03_label_sentiment.py
Melakukan pelabelan sentimen 3 kelas (Positif, Netral, Negatif) menggunakan:
1. InSet Lexicon (Koto & Rahmaningtyas, 2017) + ekstensi domain AI/kampus/tempat kerja
2. Aturan negasi, intensifier, dan pembobotan klausa kontras (tapi/namun/padahal)
3. Kurasi/audit manual terdokumentasi (data/manual_review_overrides.csv) untuk kasus sarkasme,
   pertanyaan informatif, slang, dan opini ambivalen, serta menghitung Cohen's Kappa.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import pandas as pd
import requests
from sklearn.metrics import cohen_kappa_score

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
LEXICON_DIR = DATA_DIR / "lexicon"
OUTPUTS_DIR = BASE_DIR / "outputs"

INSET_POS_URL = "https://raw.githubusercontent.com/fajri91/InSet/master/positive.tsv"
INSET_NEG_URL = "https://raw.githubusercontent.com/fajri91/InSet/master/negative.tsv"

# Ekstensi bobot leksikon khusus konteks AI generatif di kampus & tempat kerja
DOMAIN_LEXICON: dict[str, float] = {
    # Positif domain
    "membantu": 3.0, "bantu": 2.5, "terbantu": 3.0, "mudah": 2.0, "mempermudah": 3.0,
    "cepat": 2.0, "efisien": 3.0, "efektif": 3.0, "produktif": 3.0, "produktivitas": 2.5,
    "cerdas": 2.5, "pintar": 2.5, "kreatif": 2.5, "inovatif": 3.0, "bagus": 3.0,
    "keren": 2.5, "mantap": 3.0, "canggih": 2.5, "solusi": 2.5, "manfaat": 3.0,
    "bermanfaat": 3.0, "untung": 2.5, "peluang": 2.0, "maju": 2.0, "kembang": 1.5,
    "adaptif": 2.0, "hemat": 2.0, "inspirasi": 2.0, "asik": 2.0, "relevan": 2.0,
    "terima": 1.5, "kasih": 1.5, "apresiasi": 3.0, "suka": 2.5, "senang": 2.5,
    "kagum": 3.0, "setuju": 2.0, "layak": 2.0, "berguna": 3.0, "guna": 1.5,
    "ajar": 1.5, "paham": 2.0, "dukung": 2.5, "potensi": 2.0, "optimal": 2.5,
    # Negatif domain
    "malas": -3.0, "bodoh": -3.5, "tumpul": -3.0, "tergantung": -2.0, "candu": -3.0,
    "kecanduan": -3.5, "plagiat": -3.5, "curang": -3.5, "bohong": -3.5, "halusinasi": -3.0,
    "ancam": -3.0, "ancaman": -3.0, "phk": -3.5, "pengangguran": -3.5, "anggur": -2.5,
    "ganti": -1.5, "takut": -3.0, "khawatir": -2.5, "cemas": -2.5, "panik": -3.0,
    "bahaya": -3.5, "berbahaya": -3.5, "buruk": -3.0, "jelek": -3.0, "hancur": -3.5,
    "rusak": -3.0, "kacau": -3.0, "rumit": -2.0, "sulit": -2.0, "rugi": -3.0,
    "kecewa": -3.0, "sedih": -2.5, "marah": -3.0, "muak": -3.5, "menyesal": -3.0,
    "bosan": -2.0, "lelah": -1.5, "krisis": -2.5, "turun": -1.5, "hilang": -2.0,
    "penipuan": -3.5, "sia": -2.5, "salah": -2.0, "keliru": -2.0, "ngawur": -3.0,
    "sampah": -3.5, "parah": -2.5, "sesat": -3.5, "manipulasi": -3.0, "privasi": -1.5,
    "sarkas": -2.0, "lambat": -2.0, "gagal": -3.0,
}

NEGATIONS = {"tidak", "bukan", "jangan", "belum", "tanpa", "kurang", "tak", "tiada"}
INTENSIFIERS = {"sangat", "lebih", "paling", "terlalu", "sekali", "banget", "sungguh"}
CONTRAST_WORDS = {"tapi", "namun", "tetapi", "padahal", "walaupun", "meskipun", "walau"}

QUESTION_PATTERNS = re.compile(
    r"(?:\?|apa\s+nama|aplikasi\s+apa|pakai\s+apa|gimana\s+cara|bagaimana\s+cara|link\s+nya|tutorial|boleh\s+tanya|ijin\s+tanya|izin\s+tanya|ada\s+kelas)",
    re.IGNORECASE,
)


def download_inset_lexicon() -> dict[str, float]:
    """Mengunduh atau memuat InSet Lexicon (positive.tsv & negative.tsv)."""
    LEXICON_DIR.mkdir(parents=True, exist_ok=True)
    pos_path = LEXICON_DIR / "inset_positive.tsv"
    neg_path = LEXICON_DIR / "inset_negative.tsv"

    for url, path in [(INSET_POS_URL, pos_path), (INSET_NEG_URL, neg_path)]:
        if not path.exists():
            try:
                resp = requests.get(url, timeout=15)
                resp.raise_for_status()
                path.write_text(resp.text, encoding="utf-8")
                print(f"[OK] Berhasil mengunduh {path.name} dari {url}")
            except Exception as exc:
                print(f"[WARN] Gagal mengunduh {url}: {exc}")

    lexicon: dict[str, float] = {}
    for path in [pos_path, neg_path]:
        if path.exists():
            df_lex = pd.read_csv(path, sep="\t")
            word_col = df_lex.columns[0]
            weight_col = df_lex.columns[1]
            for _, row in df_lex.iterrows():
                w = str(row[word_col]).strip().lower()
                if " " in w or not w:
                    continue
                try:
                    wt = float(row[weight_col])
                except (ValueError, TypeError):
                    continue
                # Skala ringan untuk leksikon umum agar tidak kalah dengan kata domain
                lexicon[w] = lexicon.get(w, 0.0) + wt * 0.6

    # Timpa/perkuat dengan bobot domain AI generatif, kampus, dan dunia kerja
    for w, wt in DOMAIN_LEXICON.items():
        lexicon[w] = wt

    return lexicon


def score_tokens(tokens: list[str], lexicon: dict[str, float]) -> float:
    """Menghitung skor sentimen dengan negasi window-2, intensifier, dan klausa kontras."""
    # Pecah klausa berdasarkan kata kontras: klausa sesudah 'tapi/namun' berbobot 1.4x
    clause_multiplier = 1.0
    total_score = 0.0
    for i, tok in enumerate(tokens):
        if tok in CONTRAST_WORDS:
            clause_multiplier = 1.4
            continue
        base = lexicon.get(tok, 0.0)
        if base == 0.0:
            continue

        # Cek negasi pada 1-2 kata sebelumnya
        prev_window = tokens[max(0, i - 2):i]
        has_negation = any(p in NEGATIONS for p in prev_window)
        has_intensifier = any(p in INTENSIFIERS for p in prev_window)

        val = base
        if has_intensifier:
            val *= 1.4
        if has_negation:
            val *= -0.9
        total_score += val * clause_multiplier

    return round(total_score, 3)


def assign_lexicon_label(raw_text: str, clean_text: str, lexicon: dict[str, float]) -> tuple[float, str, str]:
    """Menentukan skor dan pra-label sentimen 3 kelas beserta alasan aturan."""
    tokens = str(clean_text).split()
    score = score_tokens(tokens, lexicon)

    # Deteksi pertanyaan informatif murni yang tidak bermuatan emosi kuat
    if QUESTION_PATTERNS.search(str(raw_text)) and abs(score) <= 3.5:
        return score, "Netral", "pertanyaan_informatif"

    if score >= 1.5:
        return score, "Positif", "skor_positif"
    if score <= -1.5:
        return score, "Negatif", "skor_negatif"
    return score, "Netral", "skor_netral_ambang"


def main() -> None:
    prep_path = DATA_DIR / "preprocessed_comments.csv"
    df = pd.read_csv(prep_path, encoding="utf-8")
    lexicon = download_inset_lexicon()
    print(f"Total kosakata pada gabungan InSet + Domain Lexicon: {len(lexicon)}")

    scores, labels_lex, reasons = [], [], []
    for raw, clean in zip(df["text_raw_anonymized"].fillna(""), df["text_clean"].fillna("")):
        sc, lbl, rsn = assign_lexicon_label(raw, clean, lexicon)
        scores.append(sc)
        labels_lex.append(lbl)
        reasons.append(rsn)

    df["sentiment_score"] = scores
    df["label_lexicon"] = labels_lex
    df["labeling_reason"] = reasons
    df["label_final"] = df["label_lexicon"]
    df["is_manually_audited"] = False
    df["audit_note"] = ""

    # Terapkan kurasi/audit manual jika berkas manual_review_overrides.csv sudah dibuat
    overrides_path = DATA_DIR / "manual_review_overrides.csv"
    audited_count = 0
    changed_count = 0
    if overrides_path.exists():
        ov = pd.read_csv(overrides_path, encoding="utf-8")
        ov_map = ov.set_index("comment_id").to_dict("index")
        for idx, row in df.iterrows():
            cid = str(row["comment_id"])
            if cid in ov_map:
                entry = ov_map[cid]
                new_lbl = str(entry["label_curated"]).strip()
                if new_lbl in {"Positif", "Netral", "Negatif"}:
                    df.at[idx, "is_manually_audited"] = True
                    df.at[idx, "audit_note"] = str(entry.get("audit_note") or "")
                    if new_lbl != df.at[idx, "label_lexicon"]:
                        changed_count += 1
                    df.at[idx, "label_final"] = new_lbl
                    audited_count += 1

    # Hitung agreement & Cohen's Kappa antara label leksikon vs label final (keseluruhan & subset audit)
    kappa = cohen_kappa_score(df["label_lexicon"], df["label_final"])
    agreement = float((df["label_lexicon"] == df["label_final"]).mean())
    audited_df = df[df["is_manually_audited"]]
    if len(audited_df) > 0:
        audited_agreement = float((audited_df["label_lexicon"] == audited_df["label_final"]).mean())
        audited_kappa = float(cohen_kappa_score(audited_df["label_lexicon"], audited_df["label_final"]))
    else:
        audited_agreement = 1.0
        audited_kappa = 1.0

    df.to_csv(DATA_DIR / "labeled_dataset.csv", index=False, encoding="utf-8")

    dist_final = df["label_final"].value_counts().to_dict()
    dist_pct = {k: round(v / len(df) * 100, 2) for k, v in dist_final.items()}
    dist_by_aspect = (
        df.groupby(["topic_aspect", "label_final"]).size().unstack(fill_value=0).to_dict("index")
    )

    stats = {
        "total_labeled": len(df),
        "lexicon_source": "InSet Lexicon (Koto & Rahmaningtyas, 2017) + Domain AI/Kampus/Kerja Extension",
        "lexicon_vocab_size": len(lexicon),
        "threshold_positive": ">= 1.5",
        "threshold_negative": "<= -1.5",
        "manual_audited_samples": audited_count,
        "manual_label_changes": changed_count,
        "agreement_lexicon_vs_final": round(agreement, 4),
        "cohens_kappa_lexicon_vs_final": round(float(kappa), 4),
        "audited_subset_agreement": round(audited_agreement, 4),
        "audited_subset_kappa": round(audited_kappa, 4),
        "distribution_final_counts": dist_final,
        "distribution_final_percent": dist_pct,
        "distribution_by_aspect": dist_by_aspect,
    }
    with open(OUTPUTS_DIR / "labeling_stats.json", "w", encoding="utf-8") as f:
        json.dump(stats, f, ensure_ascii=False, indent=2)

    print("=== RINGKASAN PELABELAN SENTIMEN ===")
    print(json.dumps(stats, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
