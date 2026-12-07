"""
02_preprocess.py
Menerapkan pipeline preprocessing teks Bahasa Indonesia untuk komentar YouTube:
1. Penanganan URL, mention, tagar, dan emoji ekspresif
2. Pembersihan karakter, case folding, dan normalisasi huruf berulang (elongasi)
3. Normalisasi kata tidak baku, singkatan, dan bahasa gaul media sosial
4. Tokenisasi & selective stopword removal (mempertahankan negasi dan pembalik kontras)
5. Stemming Sastrawi dengan proteksi istilah domain AI/kampus/kerja
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import pandas as pd
from Sastrawi.Stemmer.StemmerFactory import StemmerFactory
from Sastrawi.StopWordRemover.StopWordRemoverFactory import StopWordRemoverFactory

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
OUTPUTS_DIR = BASE_DIR / "outputs"

URL_REGEX = re.compile(r"(?:https?://\S+|www\.\S+)", re.IGNORECASE)
MENTION_REGEX = re.compile(r"@<USER>|@[A-Za-z0-9_.\-]+", re.IGNORECASE)
HASHTAG_REGEX = re.compile(r"#([A-Za-z0-9_]+)")
LAUGH_REGEX = re.compile(r"\b(?:wk+w*k*|ha+h+a+|he+h+e+|hi+h+i+|awok+w*k*)\b", re.IGNORECASE)
ELONGATION_REGEX = re.compile(r"(.)\1{2,}")

# Pemetaan emoji ekspresif yang sering muncul di komentar sentimen ke token Bahasa Indonesia
EMOJI_MAP = {
    "👍": " bagus ", "👏": " apresiasi ", "🔥": " keren ", "❤️": " suka ", "❤": " suka ",
    "💯": " setuju ", "🙌": " mantap ", "🤩": " kagum ", "😍": " suka ", "😊": " senang ",
    "🙏": " hormat ", "🚀": " maju ", "💡": " pintar ",
    "😂": " tertawa ", "🤣": " tertawa ", "😅": " canggung ",
    "😢": " sedih ", "😭": " menangis ", "😞": " kecewa ", "😔": " sedih ", "💔": " kecewa ",
    "😡": " marah ", "🤬": " marah ", "👎": " buruk ", "🤢": " muak ", "🤮": " muak ",
    "😱": " takut ", "😨": " takut ", "😰": " cemas ", "😟": " khawatir ",
    "🤔": " bingung ", "🙄": " malas ", "🤡": " sarkas ", "🙃": " sarkas ", "💀": " parah ",
}

# Kamus normalisasi bahasa gaul media sosial, singkatan, dan ejaan tidak baku (>= 180 entri)
SLANG_DICT: dict[str, str] = {
    "yg": "yang", "yng": "yang", "dgn": "dengan", "dg": "dengan", "utk": "untuk", "u/": "untuk",
    "buat": "untuk", "bikin": "buat", "krn": "karena", "karna": "karena", "soalny": "soalnya",
    "tp": "tapi", "tpi": "tapi", "tetapi": "tapi", "klo": "kalau", "kalo": "kalau", "kl": "kalau",
    "klu": "kalau", "ga": "tidak", "gak": "tidak", "gk": "tidak", "nggak": "tidak", "ngga": "tidak",
    "enggak": "tidak", "engga": "tidak", "tdk": "tidak", "ndak": "tidak", "kagak": "tidak",
    "ora": "tidak", "bkn": "bukan", "blm": "belum", "blom": "belum", "udh": "sudah", "udah": "sudah",
    "sdh": "sudah", "dah": "sudah", "bgt": "banget", "bngt": "banget", "bgd": "banget",
    "bener": "benar", "bnr": "benar", "emg": "memang", "emang": "memang", "mmg": "memang",
    "pdhl": "padahal", "pdhal": "padahal", "skrg": "sekarang", "skg": "sekarang", "skrang": "sekarang",
    "nanti": "nanti", "ntar": "nanti", "ntr": "nanti", "dlu": "dulu", "dl": "dulu",
    "kmrn": "kemarin", "bsk": "besok", "hrs": "harus", "hrus": "harus", "msti": "harus",
    "bisa": "bisa", "bs": "bisa", "bsa": "bisa", "gabisa": "tidak bisa", "gbs": "tidak bisa",
    "gabakal": "tidak akan", "bakal": "akan", "bakalan": "akan", "mo": "mau", "mw": "mau",
    "pgn": "ingin", "pengen": "ingin", "pngen": "ingin", "pingin": "ingin",
    "org": "orang", "orng": "orang", "ortu": "orang tua", "mhs": "mahasiswa", "mahaswa": "mahasiswa",
    "dsn": "dosen", "kmpus": "kampus", "krj": "kerja", "kerjaan": "pekerjaan", "gawe": "kerja",
    "ngantor": "kerja", "kantoran": "kantor", "kul": "kuliah", "tgs": "tugas", "skrip": "skripsi",
    "bgtu": "begitu", "gtu": "begitu", "gt": "begitu", "gini": "begini", "gni": "begini",
    "gmn": "bagaimana", "gimana": "bagaimana", "gmna": "bagaimana", "knp": "kenapa", "knapa": "kenapa",
    "napa": "kenapa", "ap": "apa", "apaan": "apa", "dmn": "dimana", "dmna": "dimana",
    "kpn": "kapan", "siap": "siap", "sapa": "siapa", "sp": "siapa",
    "sy": "saya", "sya": "saya", "aku": "saya", "ak": "saya", "gw": "saya", "gue": "saya",
    "gua": "saya", "ane": "saya", "lu": "kamu", "lo": "kamu", "elu": "kamu", "km": "kamu",
    "kmu": "kamu", "ente": "kamu", "klian": "kalian", "kt": "kita", "kta": "kita", "mrk": "mereka",
    "aja": "saja", "aj": "saja", "doang": "saja", "doank": "saja", "cuman": "cuma", "cm": "cuma",
    "cmn": "cuma", "jg": "juga", "jga": "juga", "sm": "sama", "sma": "sama", "ama": "sama",
    "dr": "dari", "dri": "dari", "dpd": "daripada", "drpd": "daripada", "dlm": "dalam",
    "tsb": "tersebut", "dll": "dan lain lain", "dsb": "dan sebagainya", "dkk": "dan kawan kawan",
    "pake": "pakai", "pke": "pakai", "pakek": "pakai", "make": "pakai", "dipake": "dipakai",
    "mikir": "pikir", "mkr": "pikir", "mkir": "pikir", "ngerti": "paham", "mgrti": "paham",
    "tau": "tahu", "tw": "tahu", "gatau": "tidak tahu", "gtw": "tidak tahu", "kepo": "penasaran",
    "mager": "malas", "males": "malas", "gabut": "kosong", "auto": "otomatis",
    "bantu": "bantu", "ngebantu": "membantu", "kbantu": "terbantu", "nambah": "tambah",
    "cepet": "cepat", "cpt": "cepat", "lambat": "lambat", "lemot": "lambat", "lelet": "lambat",
    "gampang": "mudah", "gmpang": "mudah", "ez": "mudah", "susah": "sulit", "ribet": "rumit",
    "ruwet": "rumit", "keren": "bagus", "mantap": "bagus", "mantul": "bagus", "gacor": "bagus",
    "oke": "bagus", "ok": "bagus", "bgs": "bagus", "juara": "bagus", "canggih": "canggih",
    "parah": "buruk", "ancur": "hancur", "hancur": "hancur", "zonk": "buruk", "ampas": "buruk",
    "jelek": "buruk", "jlek": "buruk", "ngaco": "kacau", "ngawur": "kacau", "nyesel": "menyesal",
    "takut": "takut", "nseri": "takut", "ngeri": "takut", "serem": "takut", "khawatir": "khawatir",
    "waswas": "khawatir", "panik": "panik", "bingung": "bingung", "bngung": "bingung",
    "bosen": "bosan", "capek": "lelah", "cape": "lelah", "cuan": "untung", "untung": "untung",
    "rugi": "rugi", "boncos": "rugi", "ketergantungan": "tergantung", "candu": "kecanduan",
    "fomo": "ikut ikutan", "copas": "salin tempel", "copy": "salin", "plagiat": "plagiat",
    "otak": "otak", "tumpul": "tumpul", "bodoh": "bodoh", "bego": "bodoh", "tolol": "bodoh",
    "pinter": "pintar", "cerdas": "cerdas", "kreatif": "kreatif", "produktif": "produktif",
    "efisien": "efisien", "efektif": "efektif", "akurat": "akurat", "ngibul": "bohong",
    "halu": "halusinasi", "halusinasi": "halusinasi", "boong": "bohong", "hoax": "bohong",
    "gpt": "chatgpt", "chatgp": "chatgpt", "ai": "ai", "gen": "generatif",
    "skill": "keahlian", "skil": "keahlian", "job": "pekerjaan", "loker": "lowongan kerja",
    "resign": "berhenti", "phk": "phk", "layoff": "phk", "interview": "wawancara",
    "sih": "", "nih": "", "tuh": "", "deh": "", "dong": "", "kok": "", "lah": "", "kah": "",
    "pun": "", "mah": "", "lho": "", "loh": "", "kan": "", "ya": "", "yah": "", "iya": "setuju",
    "yo": "", "bro": "", "sis": "", "gan": "", "min": "", "bang": "", "mas": "", "mbak": "",
    "kak": "", "om": "", "pak": "", "bu": "", "guys": "", "ges": "", "rek": "", "cuy": "",
    "njir": "", "anjir": "", "bjir": "", "wkwk": "tertawa", "hehe": "tertawa", "haha": "tertawa",
    "huhu": "sedih", "pls": "tolong", "plis": "tolong", "thx": "terima kasih", "makasih": "terima kasih",
    "mksih": "terima kasih", "tq": "terima kasih", "smg": "semoga", "moga": "semoga",
    "bbrp": "beberapa", "bnyk": "banyak", "byk": "banyak", "sdkt": "sedikit", "dikit": "sedikit",
    "stuju": "setuju", "setujuu": "setuju", "spakat": "sepakat", "kpd": "kepada", "thd": "terhadap",
    "ttg": "tentang", "dl": "dulu", "sbnernya": "sebenarnya", "sbnrnya": "sebenarnya",
    "sebenernya": "sebenarnya", "jujurly": "jujur", "literally": "sungguh", "valid": "benar",
    "relate": "sesuai", "worth": "layak", "helpful": "membantu", "useful": "berguna",
    "useless": "sia sia", "scam": "penipuan", "biasa": "biasa", "netral": "netral",
}

# Kata negasi & kontras yang HARUS dipertahankan agar arah sentimen tidak hilang
NEGATION_AND_CONTRAST_KEEP = {
    "tidak", "bukan", "jangan", "belum", "tanpa", "kurang", "tak", "tiada",
    "tapi", "namun", "tetapi", "padahal", "walaupun", "meskipun", "walau",
    "sangat", "lebih", "paling", "terlalu", "sekali", "banget",
}

# Kata istilah domain yang tidak boleh rusak karena over-stemming
PROTECTED_STEM_WORDS = {
    "ai", "chatgpt", "gemini", "claude", "copilot", "llm", "prompt", "phk",
    "skripsi", "kampus", "dosen", "mahasiswa", "kuliah", "karier", "keahlian",
    "teknologi", "otomatis", "produktivitas", "efisien", "efektif", "plagiat",
    "generatif", "digital", "etika", "pekerjaan", "karyawan", "industri",
}


def split_camel_case(text: str) -> str:
    """Memecah tagar CamelCase seperti #AICampus menjadi 'AI Campus'."""
    return re.sub(r"([a-z])([A-Z])", r"\1 \2", text)


def stage1_handle_social_tokens(text: str) -> str:
    """Menghapus URL & mention, mempertahankan kata tagar, dan memetakan emoji ekspresif."""
    s = URL_REGEX.sub(" ", text)
    s = MENTION_REGEX.sub(" ", s)
    s = HASHTAG_REGEX.sub(lambda m: " " + split_camel_case(m.group(1)).replace("_", " ") + " ", s)
    for emoji_char, label in EMOJI_MAP.items():
        if emoji_char in s:
            s = s.replace(emoji_char, f" {label} ")
    # Hapus simbol/emoji sisa non-ASCII setelah pemetaan
    s = re.sub(r"[^\x00-\x7F]+", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def stage2_clean_and_casefold(text: str) -> str:
    """Case folding, normalisasi tawa/elongasi huruf, dan penghapusan angka/tanda baca."""
    s = text.lower()
    s = LAUGH_REGEX.sub(" tertawa ", s)
    # Kurangi pengulangan huruf > 2 menjadi 1 (mis. baguuuusss -> bagus)
    s = ELONGATION_REGEX.sub(r"\1", s)
    # Hapus angka dan tanda baca, pertahankan huruf dan spasi
    s = re.sub(r"[^a-z\s]", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def stage3_normalize_slang(text: str) -> str:
    """Mengubah kata tidak baku, singkatan, dan bahasa gaul media sosial ke bentuk baku."""
    tokens = text.split()
    out: list[str] = []
    for tok in tokens:
        mapped = SLANG_DICT.get(tok, tok)
        if mapped:
            out.extend(mapped.split())
    return " ".join(out)


def build_stopwords() -> set[str]:
    """Membuat himpunan stopword Bahasa Indonesia sambil mengecualikan kata negasi/kontras."""
    base_sw = set(StopWordRemoverFactory().get_stop_words())
    # Tambahkan filler medsos yang tidak membawa sentimen
    extra_sw = {
        "yang", "di", "ke", "dari", "pada", "dalam", "untuk", "dengan", "dan", "atau",
        "ini", "itu", "tersebut", "adalah", "ialah", "yaitu", "yakni", "jadi", "sebagai",
        "ada", "kalau", "jika", "bila", "saat", "ketika", "karena", "sebab", "oleh",
        "akan", "sudah", "telah", "sedang", "masih", "juga", "pun", "lagi", "bisa", "dapat",
        "hal", "cara", "bagian", "orang", "kita", "kami", "saya", "aku", "kamu", "mereka",
        "nya", "kah", "lah", "tah", "sih", "nih", "tuh", "dong", "deh", "kok",
    }
    stopwords = (base_sw | extra_sw) - NEGATION_AND_CONTRAST_KEEP
    return stopwords


def stage4_tokenize_and_filter_stopwords(text: str, stopwords: set[str]) -> list[str]:
    """Tokenisasi berbasis spasi dan selective stopword removal."""
    tokens = [t for t in text.split() if len(t) > 1 or t == "ai"]
    return [t for t in tokens if t not in stopwords]


def stage5_stem_tokens(tokens: list[str], stemmer, cache: dict[str, str]) -> str:
    """Stemming Sastrawi dengan cache dan proteksi kata domain."""
    stemmed: list[str] = []
    for tok in tokens:
        if tok in PROTECTED_STEM_WORDS or tok in NEGATION_AND_CONTRAST_KEEP:
            stemmed.append(tok)
            continue
        if tok not in cache:
            cache[tok] = stemmer.stem(tok)
        res = cache[tok]
        if res and (len(res) > 1 or res == "ai"):
            stemmed.append(res)
    return " ".join(stemmed)


def detect_lost_information(raw_text: str, stage1: str, stage2: str, final_text: str) -> str:
    """Mengidentifikasi informasi penting yang berpotensi hilang selama preprocessing."""
    notes: list[str] = []
    if URL_REGEX.search(raw_text):
        notes.append("Tautan URL rujukan dihapus sehingga konteks sumber eksternal hilang.")
    if MENTION_REGEX.search(raw_text):
        notes.append("Penyebutan akun (@mention) dihapus sehingga arah interaksi balasan (siapa yang dituju) hilang.")
    if any(ch in raw_text for ch in ["!", "?!", "??"]):
        notes.append("Tanda seru/tanya dihapus sehingga penekanan emosi atau nada kalimat tanya berkurang.")
    if sum(1 for c in raw_text if c.isupper()) >= max(5, int(0.3 * len(raw_text))):
        notes.append("Huruf kapital penuh (CAPS LOCK) dinormalisasi menjadi huruf kecil sehingga intensitas emosi/teriakan hilang.")
    if re.search(r"[^\x00-\x7F]", raw_text):
        notes.append("Nuansa ekspresi emoji tertentu (mis. sarkasme/ironi) disederhanakan atau terhapus.")
    if "?" in raw_text and "bagaimana" not in final_text and "apa" not in final_text:
        notes.append("Penanda kalimat tanya tidak lagi eksplisit sehingga pertanyaan netral bisa tampak seperti pernyataan.")
    if not notes:
        notes.append("Akhiran imbuhan atau partikel penegas (sih/dong/lah) dihapus oleh stemming dan stopword, yang sedikit mereduksi nuansa gaya bicara.")
    return " ".join(notes)


def select_diverse_examples(df: pd.DataFrame, n: int = 15) -> pd.DataFrame:
    """Memilih minimal 15 contoh representatif yang mencakup berbagai fenomena medsos."""
    patterns = [
        ("URL / Tautan", lambda s: bool(URL_REGEX.search(s))),
        ("Mention (@USER)", lambda s: "@<USER>" in s or "@" in s),
        ("Tagar (#Hashtag)", lambda s: "#" in s),
        ("Emoji Ekspresif", lambda s: bool(re.search(r"[^\x00-\x7F]", s))),
        ("Huruf Kapital / CAPS", lambda s: sum(1 for c in s if c.isupper()) >= 8),
        ("Bahasa Gaul / Singkatan", lambda s: any(w in s.lower().split() for w in ["yg", "gak", "ga", "bgt", "udah", "udh", "klo", "mager", "pake"])),
        ("Negasi Penting", lambda s: any(w in s.lower().split() for w in ["tidak", "gak", "ga", "nggak", "bukan", "jangan", "belum"])),
        ("Elongasi / Tawa Medsos", lambda s: bool(ELONGATION_REGEX.search(s.lower())) or bool(LAUGH_REGEX.search(s.lower()))),
        ("Tanda Baca Emosional (!/?)", lambda s: "!" in s or "?" in s),
        ("Kontras (tapi/namun/padahal)", lambda s: any(w in s.lower().split() for w in ["tapi", "tp", "namun", "padahal"])),
    ]
    picked_indices: list[int] = []
    picked_categories: dict[int, str] = {}

    for label, cond in patterns:
        matches = df[df["text_raw_anonymized"].apply(cond)]
        for idx in matches.index:
            if idx not in picked_indices and len(df.loc[idx, "text_raw_anonymized"]) <= 240:
                picked_indices.append(idx)
                picked_categories[idx] = label
                break

    # Lengkapi hingga n contoh dari komentar yang cukup panjang dan variatif
    for idx in df.sort_values("word_len", ascending=False).index:
        if len(picked_indices) >= n:
            break
        if idx not in picked_indices and 8 <= df.loc[idx, "word_len"] <= 35:
            picked_indices.append(idx)
            picked_categories[idx] = "Bahasa Sehari-hari / Campuran"

    sample_df = df.loc[picked_indices[:n]].copy()
    sample_df["fenomena_teks"] = [picked_categories[i] for i in sample_df.index]
    cols = [
        "comment_id", "fenomena_teks", "text_raw_anonymized",
        "text_stage1_social", "text_stage2_clean", "text_stage3_slang",
        "text_clean", "info_hilang_catatan",
    ]
    return sample_df[cols]


def main() -> None:
    raw_path = DATA_DIR / "raw_comments_anonymized.csv"
    df = pd.read_csv(raw_path, encoding="utf-8")
    print(f"Membaca {len(df)} komentar dari {raw_path.name}...")

    stopwords = build_stopwords()
    stemmer = StemmerFactory().create_stemmer()
    stem_cache: dict[str, str] = {}

    s1_list, s2_list, s3_list, s4_list, s5_list, lost_list = [], [], [], [], [], []
    for raw in df["text_raw_anonymized"].fillna("").astype(str):
        s1 = stage1_handle_social_tokens(raw)
        s2 = stage2_clean_and_casefold(s1)
        s3 = stage3_normalize_slang(s2)
        toks = stage4_tokenize_and_filter_stopwords(s3, stopwords)
        s4 = " ".join(toks)
        s5 = stage5_stem_tokens(toks, stemmer, stem_cache)

        s1_list.append(s1)
        s2_list.append(s2)
        s3_list.append(s3)
        s4_list.append(s4)
        s5_list.append(s5)
        lost_list.append(detect_lost_information(raw, s1, s2, s5))

    df["text_stage1_social"] = s1_list
    df["text_stage2_clean"] = s2_list
    df["text_stage3_slang"] = s3_list
    df["text_stage4_stopword"] = s4_list
    df["text_clean"] = s5_list
    df["info_hilang_catatan"] = lost_list

    # Hapus baris jika hasil preprocessing menjadi kosong (< 2 token bermakna)
    before_count = len(df)
    df = df[df["text_clean"].str.split().str.len() >= 2].copy()
    # Deduplikasi ulang pada text_clean untuk memastikan tidak ada duplikat semantik identik
    df = df.drop_duplicates(subset=["text_clean"], keep="first").reset_index(drop=True)
    after_count = len(df)

    df.to_csv(DATA_DIR / "preprocessed_comments.csv", index=False, encoding="utf-8")

    examples_df = select_diverse_examples(df, n=15)
    examples_df.to_csv(OUTPUTS_DIR / "preprocessing_examples.csv", index=False, encoding="utf-8")

    prep_stats = {
        "rows_input": before_count,
        "rows_after_clean_and_dedup": after_count,
        "dropped_empty_or_clean_duplicate": before_count - after_count,
        "slang_dictionary_size": len(SLANG_DICT),
        "stopwords_count": len(stopwords),
        "protected_negation_words": sorted(NEGATION_AND_CONTRAST_KEEP),
        "stem_cache_unique_tokens": len(stem_cache),
        "avg_tokens_before": round(float(df["word_len"].mean()), 2),
        "avg_tokens_after": round(float(df["text_clean"].str.split().str.len().mean()), 2),
    }
    with open(OUTPUTS_DIR / "preprocessing_stats.json", "w", encoding="utf-8") as f:
        json.dump(prep_stats, f, ensure_ascii=False, indent=2)

    print("=== RINGKASAN PREPROCESSING ===")
    print(json.dumps(prep_stats, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
