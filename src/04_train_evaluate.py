"""
04_train_evaluate.py
Melatih dan mengevaluasi tiga model klasifikasi sentimen (Naive Bayes, SVM, Logistic Regression)
menggunakan Pipeline TF-IDF bebas data leakage, Stratified 80:20 split, 5-Fold Stratified CV,
eksperimen pembanding class_weight='balanced', error analysis nyata, dan 6 grafik publikasi (300 DPI).
"""

from __future__ import annotations

import json
import re
import textwrap
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
OUTPUTS_DIR = BASE_DIR / "outputs"
FIGURES_DIR = OUTPUTS_DIR / "figures"

CLASSES = ["Negatif", "Netral", "Positif"]
PALETTE = {"Positif": "#1b9e77", "Netral": "#7570b3", "Negatif": "#d95f02"}
MODEL_COLORS = {"Naive Bayes": "#4c72b0", "SVM (LinearSVC)": "#dd8452", "Logistic Regression": "#55a868"}

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "axes.edgecolor": "#cccccc",
    "axes.linewidth": 0.8,
})


def make_tfidf() -> TfidfVectorizer:
    return TfidfVectorizer(
        ngram_range=(1, 2),
        max_features=5000,
        min_df=2,
        sublinear_tf=True,
    )


def build_pipelines() -> dict[str, Pipeline]:
    return {
        "Naive Bayes": Pipeline([
            ("tfidf", make_tfidf()),
            ("clf", MultinomialNB(alpha=1.0)),
        ]),
        "SVM (LinearSVC)": Pipeline([
            ("tfidf", make_tfidf()),
            ("clf", LinearSVC(C=1.0, random_state=42)),
        ]),
        "Logistic Regression": Pipeline([
            ("tfidf", make_tfidf()),
            ("clf", LogisticRegression(C=1.0, max_iter=1000, random_state=42)),
        ]),
    }


def categorize_error(raw_text: str, actual: str, predicted: str) -> str:
    """Mengelompokkan penyebab kesalahan prediksi untuk bahan error analysis Soal 5."""
    low = str(raw_text).lower()
    words = set(re.findall(r"\b\w+\b", low))
    if any(p in low for p in ["wkwk", "haha", "hehe", "🤡", "🙃", "mantap sekali", "hebat sekali", "bagus sekali"]):
        return "Sarkasme / Ironi"
    if words & {"tapi", "tp", "namun", "padahal", "walaupun", "tergantung"}:
        return "Kalimat Kontras / Ambivalen"
    if words & {"tidak", "gak", "ga", "nggak", "bukan", "jangan", "belum"}:
        return "Negasi Kompleks"
    if words & {"gw", "gue", "yg", "bgt", "mager", "fomo", "cuan", "zonk", "pake", "betol", "gini", "gitu"}:
        return "Bahasa Gaul / Singkatan Medsos"
    if "?" in low or len(words) <= 6:
        return "Teks Pendek / Pertanyaan Minim Konteks"
    return "Ambiguitas Semantik & Konteks Domain"


def extract_top_features(pipe: Pipeline, top_n: int = 12) -> dict[str, list[dict[str, Any]]]:
    """Mengambil fitur TF-IDF dengan koefisien tertinggi per kelas dari model linear."""
    vec: TfidfVectorizer = pipe.named_steps["tfidf"]
    clf = pipe.named_steps["clf"]
    feature_names = np.array(vec.get_feature_names_out())
    classes = list(clf.classes_)
    coefs = clf.coef_
    top_feats: dict[str, list[dict[str, Any]]] = {}
    for idx, cls in enumerate(classes):
        top_idx = np.argsort(coefs[idx])[::-1][:top_n]
        top_feats[cls] = [
            {"term": str(feature_names[j]), "weight": round(float(coefs[idx][j]), 4)}
            for j in top_idx
        ]
    return top_feats


def generate_figures(
    df: pd.DataFrame,
    metrics_dict: dict[str, Any],
    best_model_name: str,
    top_features: dict[str, list[dict[str, Any]]],
    log_text: str,
) -> None:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Distribusi Waktu & Sumber Aspek
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.6), dpi=300)
    df["month"] = df["published_at"].str.slice(0, 7)
    monthly = df["month"].value_counts().sort_index()
    bars = axes[0].bar(monthly.index, monthly.values, color="#2b5c8f", width=0.6)
    axes[0].set_title("Distribusi Bulanan Komentar Publik (Jun–Des 2026)", fontsize=11, fontweight="bold")
    axes[0].set_xlabel("Bulan")
    axes[0].set_ylabel("Jumlah Komentar Unik")
    axes[0].tick_params(axis="x", rotation=25)
    axes[0].grid(axis="y", linestyle="--", alpha=0.35)
    for b in bars:
        axes[0].text(b.get_x() + b.get_width() / 2, b.get_height() + 3, f"{int(b.get_height())}", ha="center", va="bottom", fontsize=9)

    aspect_counts = df["topic_aspect"].value_counts()
    colors_asp = ["#3b7a57", "#d95f02", "#7570b3"][:len(aspect_counts)]
    bars2 = axes[1].bar(aspect_counts.index, aspect_counts.values, color=colors_asp, width=0.52)
    axes[1].set_title("Proporsi Komentar Berdasarkan Aspek Topik", fontsize=11, fontweight="bold")
    axes[1].set_xlabel("Aspek Isu")
    axes[1].set_ylabel("Jumlah Komentar")
    axes[1].grid(axis="y", linestyle="--", alpha=0.35)
    for b in bars2:
        pct = b.get_height() / len(df) * 100
        axes[1].text(b.get_x() + b.get_width() / 2, b.get_height() + 3, f"{int(b.get_height())} ({pct:.1f}%)", ha="center", va="bottom", fontsize=9)
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "fig1_distribusi_waktu_dan_sumber.png", dpi=300)
    plt.close()

    # 2. Distribusi Sentimen Keseluruhan & per Aspek
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.6), dpi=300)
    sent_counts = df["label_final"].value_counts().reindex(["Positif", "Netral", "Negatif"]).fillna(0)
    bars = axes[0].bar(sent_counts.index, sent_counts.values, color=[PALETTE[c] for c in sent_counts.index], width=0.55)
    axes[0].set_title(f"Distribusi Sentimen Keseluruhan (n = {len(df)})", fontsize=11, fontweight="bold")
    axes[0].set_ylabel("Jumlah Komentar")
    axes[0].grid(axis="y", linestyle="--", alpha=0.35)
    for b in bars:
        pct = b.get_height() / len(df) * 100
        axes[0].text(b.get_x() + b.get_width() / 2, b.get_height() + 4, f"{int(b.get_height())} ({pct:.1f}%)", ha="center", va="bottom", fontsize=9.5)

    ct = pd.crosstab(df["topic_aspect"], df["label_final"], normalize="index") * 100
    ct = ct.reindex(columns=["Positif", "Netral", "Negatif"], fill_value=0)
    ct.plot(kind="bar", stacked=True, ax=axes[1], color=[PALETTE[c] for c in ct.columns], width=0.55)
    axes[1].set_title("Proporsi Sentimen per Aspek (Kampus vs Dunia Kerja)", fontsize=11, fontweight="bold")
    axes[1].set_xlabel("Aspek Isu")
    axes[1].set_ylabel("Persentase (%)")
    axes[1].tick_params(axis="x", rotation=0)
    axes[1].legend(title="Sentimen", loc="upper right", fontsize=8.5)
    for c_container in axes[1].containers:
        labels = [f"{v.get_height():.1f}%" if v.get_height() >= 7 else "" for v in c_container]
        axes[1].bar_label(c_container, labels=labels, label_type="center", color="white", fontsize=8.5, fontweight="bold")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "fig2_distribusi_sentimen.png", dpi=300)
    plt.close()

    # 3. Top Kata / Fitur TF-IDF per Sentimen
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.8), dpi=300)
    for ax, cls in zip(axes, ["Positif", "Netral", "Negatif"]):
        feats = top_features.get(cls, [])[:10][::-1]
        terms = [f["term"] for f in feats]
        weights = [f["weight"] for f in feats]
        ax.barh(terms, weights, color=PALETTE[cls], alpha=0.9)
        ax.set_title(f"Top Fitur TF-IDF: {cls}", fontsize=10.5, fontweight="bold")
        ax.set_xlabel(f"Bobot Koefisien ({best_model_name})")
        ax.grid(axis="x", linestyle="--", alpha=0.35)
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "fig3_top_kata_per_sentimen.png", dpi=300)
    plt.close()

    # 4. Perbandingan Metrik Model
    fig, ax = plt.subplots(figsize=(10.5, 4.8), dpi=300)
    metric_keys = ["accuracy", "macro_precision", "macro_recall", "macro_f1"]
    metric_labels = ["Accuracy", "Macro Precision", "Macro Recall", "Macro F1-Score"]
    x = np.arange(len(metric_keys))
    width = 0.25
    model_names = list(metrics_dict["models"].keys())
    for i, mname in enumerate(model_names):
        vals = [metrics_dict["models"][mname]["test"][k] * 100 for k in metric_keys]
        rects = ax.bar(x + (i - 1) * width, vals, width, label=mname, color=MODEL_COLORS[mname])
        for r in rects:
            ax.text(r.get_x() + r.get_width() / 2, r.get_height() + 0.8, f"{r.get_height():.1f}%", ha="center", va="bottom", fontsize=8.2)
    maj_acc = metrics_dict["majority_class_baseline_accuracy"] * 100
    ax.axhline(maj_acc, color="#c0392b", linestyle="--", linewidth=1.2, label=f"Baseline Mayoritas ({maj_acc:.1f}%)")
    ax.set_xticks(x)
    ax.set_xticklabels(metric_labels, fontsize=10)
    ax.set_ylim(0, 100)
    ax.set_ylabel("Skor (%)")
    ax.set_title("Perbandingan Performa Tiga Model Klasifikasi Sentimen pada Data Uji", fontsize=11.5, fontweight="bold")
    ax.legend(loc="lower right", fontsize=9)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "fig4_perbandingan_metrik_model.png", dpi=300)
    plt.close()

    # 5. Confusion Matrix 3 Model Berdampingan
    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.5), dpi=300)
    for ax, mname in zip(axes, model_names):
        cm = np.array(metrics_dict["models"][mname]["confusion_matrix"])
        cm_pct = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1) * 100
        annot = np.array([[f"{cm[r, c]}\n({cm_pct[r, c]:.1f}%)" for c in range(len(CLASSES))] for r in range(len(CLASSES))])
        sns.heatmap(cm, annot=annot, fmt="", cmap="Blues", cbar=False, ax=ax,
                    xticklabels=CLASSES, yticklabels=CLASSES, linewidths=0.6, linecolor="#dddddd")
        ax.set_title(f"{mname}\nAcc: {metrics_dict['models'][mname]['test']['accuracy']*100:.1f}% | F1: {metrics_dict['models'][mname]['test']['macro_f1']*100:.1f}%", fontsize=10, fontweight="bold")
        ax.set_xlabel("Prediksi Model")
        ax.set_ylabel("Label Aktual")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "fig5_confusion_matrices.png", dpi=300)
    plt.close()

    # 6. Bukti Terminal Pengujian
    fig, ax = plt.subplots(figsize=(11.5, 6.2), dpi=300)
    ax.set_facecolor("#11161f")
    fig.patch.set_facecolor("#11161f")
    ax.axis("off")
    wrapped_lines = []
    for line in log_text.splitlines():
        wrapped_lines.extend(textwrap.wrap(line, width=102) or [""])
    display_text = "\n".join(wrapped_lines[:34])
    ax.text(0.02, 0.96, "$ python src/04_train_evaluate.py  # Ringkasan Eksekusi & Evaluasi Model",
            color="#7ee787", fontsize=9.5, fontfamily="DejaVu Sans Mono", fontweight="bold", va="top", transform=ax.transAxes)
    ax.text(0.02, 0.90, display_text,
            color="#e6edf3", fontsize=8.0, fontfamily="DejaVu Sans Mono", va="top", transform=ax.transAxes)
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "fig6_bukti_terminal_pengujian.png", dpi=300, facecolor="#11161f")
    plt.close()


def main() -> None:
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(DATA_DIR / "labeled_dataset.csv", encoding="utf-8")
    df = df.dropna(subset=["text_clean", "label_final"]).reset_index(drop=True)

    X = df["text_clean"].astype(str)
    y = df["label_final"].astype(str)

    # Stratified split 80:20 SETELAH deduplikasi untuk mencegah kebocoran data
    X_train, X_test, y_train, y_test, idx_train, idx_test = train_test_split(
        X, y, df.index, test_size=0.20, random_state=42, stratify=y
    )

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    pipelines = build_pipelines()

    results_models: dict[str, Any] = {}
    pred_df = df.loc[idx_test, [
        "comment_id", "video_id", "topic_aspect", "published_at",
        "text_raw_anonymized", "text_clean", "label_final"
    ]].copy().rename(columns={"label_final": "label_actual"})

    fitted_pipes: dict[str, Pipeline] = {}
    log_lines: list[str] = [
        f"Dataset total (unik): {len(df)} | Train (80%): {len(X_train)} | Test (20%): {len(X_test)}",
        f"Distribusi Test: {y_test.value_counts().to_dict()}",
        "-" * 88,
    ]

    for mname, pipe in pipelines.items():
        # 5-Fold Stratified Cross-Validation hanya pada X_train
        cv_res = cross_validate(
            pipe, X_train, y_train, cv=cv,
            scoring={"acc": "accuracy", "f1_macro": "f1_macro"},
            n_jobs=1,
        )
        # Fit pada seluruh X_train dan evaluasi pada X_test
        pipe.fit(X_train, y_train)
        fitted_pipes[mname] = pipe
        y_pred = pipe.predict(X_test)

        acc = accuracy_score(y_test, y_pred)
        m_prec = precision_score(y_test, y_pred, average="macro", zero_division=0)
        m_rec = recall_score(y_test, y_pred, average="macro", zero_division=0)
        m_f1 = f1_score(y_test, y_pred, average="macro", zero_division=0)
        w_f1 = f1_score(y_test, y_pred, average="weighted", zero_division=0)
        cm = confusion_matrix(y_test, y_pred, labels=CLASSES)
        cls_rep = classification_report(y_test, y_pred, labels=CLASSES, output_dict=True, zero_division=0)

        short_col = mname.split()[0].lower().replace("(", "")
        pred_df[f"pred_{short_col}"] = y_pred
        pred_df[f"correct_{short_col}"] = (y_pred == pred_df["label_actual"])

        results_models[mname] = {
            "cv_5fold": {
                "accuracy_mean": round(float(np.mean(cv_res["test_acc"])), 4),
                "accuracy_std": round(float(np.std(cv_res["test_acc"])), 4),
                "macro_f1_mean": round(float(np.mean(cv_res["test_f1_macro"])), 4),
                "macro_f1_std": round(float(np.std(cv_res["test_f1_macro"])), 4),
            },
            "test": {
                "accuracy": round(float(acc), 4),
                "macro_precision": round(float(m_prec), 4),
                "macro_recall": round(float(m_rec), 4),
                "macro_f1": round(float(m_f1), 4),
                "weighted_f1": round(float(w_f1), 4),
            },
            "per_class": {
                cls: {
                    "precision": round(float(cls_rep[cls]["precision"]), 4),
                    "recall": round(float(cls_rep[cls]["recall"]), 4),
                    "f1_score": round(float(cls_rep[cls]["f1-score"]), 4),
                    "support": int(cls_rep[cls]["support"]),
                }
                for cls in CLASSES
            },
            "confusion_matrix": cm.tolist(),
        }

        log_lines.append(
            f"[{mname}] Test Acc={acc:.4f} | Macro-P={m_prec:.4f} | Macro-R={m_rec:.4f} | Macro-F1={m_f1:.4f} "
            f"| CV-F1={np.mean(cv_res['test_f1_macro']):.4f}+/-{np.std(cv_res['test_f1_macro']):.4f}"
        )

    # Eksperimen pembanding ketidakseimbangan kelas: class_weight='balanced'
    balanced_exp: dict[str, Any] = {}
    for mname, clf in [
        ("SVM (LinearSVC + balanced)", LinearSVC(C=1.0, class_weight="balanced", random_state=42)),
        ("Logistic Regression + balanced", LogisticRegression(C=1.0, max_iter=1000, class_weight="balanced", random_state=42)),
    ]:
        bpipe = Pipeline([("tfidf", make_tfidf()), ("clf", clf)])
        bpipe.fit(X_train, y_train)
        bp = bpipe.predict(X_test)
        balanced_exp[mname] = {
            "accuracy": round(float(accuracy_score(y_test, bp)), 4),
            "macro_recall": round(float(recall_score(y_test, bp, average="macro", zero_division=0)), 4),
            "macro_f1": round(float(f1_score(y_test, bp, average="macro", zero_division=0)), 4),
        }
        log_lines.append(
            f"[{mname}] Acc={balanced_exp[mname]['accuracy']:.4f} | Macro-R={balanced_exp[mname]['macro_recall']:.4f} | Macro-F1={balanced_exp[mname]['macro_f1']:.4f}"
        )

    # Tentukan model terbaik berdasarkan Macro F1 pada test set
    best_model_name = max(results_models.keys(), key=lambda m: results_models[m]["test"]["macro_f1"])
    best_pipe = fitted_pipes[best_model_name]
    if hasattr(best_pipe.named_steps["clf"], "coef_"):
        top_features = extract_top_features(best_pipe, top_n=12)
        feat_source = best_model_name
    else:
        top_features = extract_top_features(fitted_pipes["Logistic Regression"], top_n=12)
        feat_source = "Logistic Regression"

    # Susun contoh prediksi benar dan salah yang bervariasi (tidak duplikat) dari masing-masing model
    error_rows: list[dict[str, Any]] = []
    used_correct_ids: set[str] = set()
    used_wrong_ids: set[str] = set()
    # Prioritaskan contoh substantif yang relevan dengan topik (word_len >= 8 & on-topic)
    pred_sorted = pred_df.copy()
    pred_sorted["char_len_tmp"] = pred_sorted["text_raw_anonymized"].str.len()
    pred_sorted["word_len_tmp"] = pred_sorted["text_raw_anonymized"].str.split().str.len()
    pred_sorted["on_topic"] = pred_sorted["text_raw_anonymized"].str.contains(
        r"\b(?:ai|chatgpt|gpt|gemini|claude|kerja|pekerjaan|kampus|mahasiswa|skripsi|kuliah|phk|belajar|dosen|prompt|manusia|teknologi)\b",
        case=False,
        regex=True,
    )
    pred_sorted["ideal_len"] = pred_sorted["char_len_tmp"].between(45, 220) & (pred_sorted["word_len_tmp"] >= 8)
    pred_sorted = pred_sorted.sort_values(["on_topic", "ideal_len", "char_len_tmp"], ascending=[False, False, True])

    for mname, col_prefix in [
        ("Naive Bayes", "naive"),
        ("SVM (LinearSVC)", "svm"),
        ("Logistic Regression", "logistic"),
    ]:
        correct_pool = pred_sorted[pred_sorted[f"correct_{col_prefix}"] & (~pred_sorted["comment_id"].isin(used_correct_ids))]
        wrong_pool = pred_sorted[(~pred_sorted[f"correct_{col_prefix}"]) & (~pred_sorted["comment_id"].isin(used_wrong_ids))]
        # Upayakan variasi kelas sentimen
        correct_sub = correct_pool.drop_duplicates(subset=["label_actual"]).head(2)
        if len(correct_sub) < 2:
            correct_sub = correct_pool.head(2)
        wrong_sub = wrong_pool.drop_duplicates(subset=["label_actual"]).head(2)
        if len(wrong_sub) < 2:
            wrong_sub = wrong_pool.head(2)

        for status_lbl, sub, used_set in [("Benar", correct_sub, used_correct_ids), ("Salah", wrong_sub, used_wrong_ids)]:
            for _, r in sub.iterrows():
                used_set.add(r["comment_id"])
                pred_val = r[f"pred_{col_prefix}"]
                cat = "Prediksi Tepat" if status_lbl == "Benar" else categorize_error(r["text_raw_anonymized"], r["label_actual"], pred_val)
                error_rows.append({
                    "model": mname,
                    "status": status_lbl,
                    "comment_id": r["comment_id"],
                    "text_raw_anonymized": r["text_raw_anonymized"],
                    "text_clean": r["text_clean"],
                    "label_actual": r["label_actual"],
                    "label_predicted": pred_val,
                    "kategori_analisis": cat,
                })

    error_df = pd.DataFrame(error_rows)
    error_df.to_csv(OUTPUTS_DIR / "error_analysis_samples.csv", index=False, encoding="utf-8")
    pred_df.to_csv(OUTPUTS_DIR / "predictions_test.csv", index=False, encoding="utf-8")

    # Statistik kategori kesalahan pada model terbaik
    best_prefix = best_model_name.split()[0].lower().replace("(", "")
    wrong_best = pred_df[~pred_df[f"correct_{best_prefix}"]].copy()
    wrong_best["kategori_error"] = [
        categorize_error(r["text_raw_anonymized"], r["label_actual"], r[f"pred_{best_prefix}"])
        for _, r in wrong_best.iterrows()
    ]
    error_breakdown = wrong_best["kategori_error"].value_counts().to_dict()

    maj_count = int(y_test.value_counts().max())
    maj_acc = round(maj_count / len(y_test), 4)
    vocab_size = len(best_pipe.named_steps["tfidf"].vocabulary_)

    metrics_summary = {
        "dataset_total": len(df),
        "train_size": len(X_train),
        "test_size": len(X_test),
        "tfidf_vocab_size_train": vocab_size,
        "majority_class_name": str(y_test.value_counts().idxmax()),
        "majority_class_baseline_accuracy": maj_acc,
        "best_model_by_macro_f1": best_model_name,
        "class_labels_order": CLASSES,
        "models": results_models,
        "balanced_weight_experiment": balanced_exp,
        "top_features_source_model": feat_source,
        "top_features_per_class": top_features,
        "best_model_error_breakdown": error_breakdown,
    }

    with open(OUTPUTS_DIR / "metrics_summary.json", "w", encoding="utf-8") as f:
        json.dump(metrics_summary, f, ensure_ascii=False, indent=2)

    log_lines.append("-" * 88)
    log_lines.append(f"Model Terbaik (Macro F1): {best_model_name}")
    log_lines.append(f"Ukuran Kosakata TF-IDF (fit hanya X_train): {vocab_size} fitur")
    log_lines.append(f"Baseline Majority Class ({metrics_summary['majority_class_name']}): {maj_acc:.4f}")
    log_lines.append(f"Breakdown Error Model Terbaik: {error_breakdown}")
    log_text = "\n".join(log_lines)

    (OUTPUTS_DIR / "execution_log.txt").write_text(log_text, encoding="utf-8")
    print(log_text)

    generate_figures(df, metrics_summary, feat_source, top_features, log_text)
    print(f"[OK] Seluruh grafik (6 berkas PNG 300 DPI) tersimpan di {FIGURES_DIR}")


if __name__ == "__main__":
    main()
