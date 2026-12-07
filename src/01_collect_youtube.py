"""
01_collect_youtube.py
Mengumpulkan komentar publik YouTube berbahasa Indonesia mengenai penggunaan AI generatif
di kampus dan tempat kerja dalam rentang waktu 6 bulan terakhir (7 Juni 2026 - 7 Desember 2026).
Melakukan anonimisasi PII di memori serta deduplikasi sebelum menyimpan ke CSV.
"""

from __future__ import annotations

import hashlib
import json
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd
import yt_dlp
from youtube_comment_downloader import SORT_BY_RECENT, YoutubeCommentDownloader

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
OUTPUTS_DIR = BASE_DIR / "outputs"

# Rentang waktu ketat 6 bulan terakhir dari tanggal pengumpulan (7 Des 2026)
START_DT = datetime(2026, 6, 7, 0, 0, 0, tzinfo=timezone.utc)
END_DT = datetime(2026, 12, 8, 23, 59, 59, tzinfo=timezone.utc)
ANONYMIZE_SALT = "uts_ams_unsia_2026_salt_v1"

# Daftar query pencarian seimbang antara aspek kampus, dunia kerja, pro, kontra, dan netral/edukatif
SEARCH_QUERIES: list[dict[str, str]] = [
    {"query": "AI di kampus mahasiswa skripsi ChatGPT Indonesia", "aspect": "Kampus", "stance": "diskusi"},
    {"query": "bahaya ketergantungan AI mahasiswa tugas kuliah", "aspect": "Kampus", "stance": "kritis"},
    {"query": "cara mahasiswa pakai ChatGPT AI untuk belajar kuliah", "aspect": "Kampus", "stance": "positif"},
    {"query": "AI menggantikan pekerjaan dunia kerja Indonesia", "aspect": "Dunia Kerja", "stance": "kritis"},
    {"query": "manfaat AI untuk produktivitas kerja karyawan Indonesia", "aspect": "Dunia Kerja", "stance": "positif"},
    {"query": "dampak AI generatif bagi pekerja dan mahasiswa Indonesia", "aspect": "Kampus & Kerja", "stance": "diskusi"},
    {"query": "ChatGPT Gemini mahasiswa dosen etika akademik", "aspect": "Kampus", "stance": "diskusi"},
    {"query": "profesi terancam AI PHK dunia kerja Indonesia 2026", "aspect": "Dunia Kerja", "stance": "kritis"},
    {"query": "skill AI yang dibutuhkan dunia kerja Indonesia", "aspect": "Dunia Kerja", "stance": "positif"},
]

# Pola regex untuk anonimisasi PII langsung di memori
PHONE_REGEX = re.compile(r"(?:\+62|62|0)[\s\-]?8[1-9][0-9\s\-]{6,12}[0-9]")
EMAIL_REGEX = re.compile(r"\b[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}\b")
NIK_REGEX = re.compile(r"\b\d{16}\b")
MENTION_REGEX = re.compile(r"(?<![A-Za-z0-9._%+\-])@[A-Za-z0-9_.\-]{2,}")
URL_ONLY_REGEX = re.compile(r"^(?:https?://\S+|www\.\S+|\s)+$", re.IGNORECASE)

# Kata petunjuk dasar Bahasa Indonesia / konteks topik untuk menyaring komentar berbahasa asing murni
ID_MARKERS = {
    "yang", "yg", "dan", "di", "ke", "dari", "ini", "itu", "untuk", "utk", "dengan", "dgn",
    "tidak", "gak", "ga", "nggak", "enggak", "gk", "tdk", "bukan", "bisa", "ada", "sudah",
    "udah", "udh", "kalau", "kalo", "klo", "tapi", "tp", "jadi", "karena", "krn", "saya",
    "aku", "gue", "gw", "kamu", "kita", "mereka", "orang", "org", "kerja", "kuliah",
    "kampus", "mahasiswa", "dosen", "skripsi", "tugas", "kerjaan", "pekerjaan", "banget",
    "bgt", "aja", "saja", "lebih", "kurang", "banyak", "semua", "juga", "jg", "sama",
    "buat", "bikin", "pakai", "pake", "belajar", "otak", "malas", "mager", "bantu",
    "membantu", "ganti", "menggantikan", "takut", "bahaya", "bagus", "keren", "susah",
    "gampang", "mudah", "cepat", "cepet", "paham", "ngerti", "pikir", "mikir", "manusia",
    "teknologi", "zaman", "sekarang", "skrg", "memang", "emang", "emg", "masih", "belum",
    "blm", "harus", "hrs", "perlu", "jangan", "jgn", "padahal", "pdhl", "malah", "cuman",
    "cuma", "hanya", "bakal", "akan", "mau", "punya", "tergantung", "setuju", "sih", "nih",
    "lah", "dong", "kok", "ya", "iya", "apa", "gimana", "gmn", "kenapa", "knp", "siapa",
}

NON_LATIN_REGEX = re.compile(r"[\u0400-\u04FF\u0600-\u06FF\u4E00-\u9FFF\u3040-\u30FF\uAC00-\uD7AF\uFF00-\uFFEF]")
SPAM_PROMO_REGEX = re.compile(
    r"(?:gacor|slot|togel|jackpot|maxwin|judol|zeus|scatter|deposit|withdraw|garuda\s*hoki|hoki)",
    re.IGNORECASE,
)


def hash_author(author_name: str) -> str:
    """Menyamarkan nama akun menjadi hash SHA-256 salted sepanjang 12 karakter."""
    raw = (author_name or "unknown").strip().encode("utf-8")
    digest = hashlib.sha256(ANONYMIZE_SALT.encode("utf-8") + raw).hexdigest()[:12]
    return f"USR_{digest}"


def anonymize_text(text: str) -> str:
    """Menyamarkan email, nomor telepon Indonesia, nomor 16 digit, dan mention akun."""
    cleaned = EMAIL_REGEX.sub("<EMAIL>", text)
    cleaned = PHONE_REGEX.sub("<PHONE>", cleaned)
    cleaned = NIK_REGEX.sub("<SENSITIVE_ID>", cleaned)
    cleaned = MENTION_REGEX.sub("@<USER>", cleaned)
    return cleaned.strip()


def parse_comment_datetime(comment: dict[str, Any]) -> datetime | None:
    """Mengonversi timestamp komentar (UNIX epoch atau teks relatif) menjadi datetime UTC."""
    tp = comment.get("time_parsed")
    if tp is not None:
        try:
            return datetime.fromtimestamp(float(tp), tz=timezone.utc)
        except (ValueError, TypeError, OSError):
            pass

    time_str = str(comment.get("time") or "").lower().strip()
    if not time_str:
        return None
    if any(unit in time_str for unit in ["year", "tahun"]):
        return datetime(2025, 1, 1, tzinfo=timezone.utc)

    match = re.search(r"(\d+)\s+(second|minute|hour|day|week|month|detik|menit|jam|hari|minggu|bulan)", time_str)
    if not match:
        return None
    val = int(match.group(1))
    unit = match.group(2)
    now_ts = END_DT.timestamp()
    seconds_map = {
        "second": 1, "detik": 1,
        "minute": 60, "menit": 60,
        "hour": 3600, "jam": 3600,
        "day": 86400, "hari": 86400,
        "week": 604800, "minggu": 604800,
        "month": 2592000, "bulan": 2592000,
    }
    approx_ts = now_ts - val * seconds_map[unit]
    return datetime.fromtimestamp(approx_ts, tz=timezone.utc)


def is_indonesian_comment(text: str) -> bool:
    """Memastikan komentar berbahasa Indonesia dan bukan bahasa asing murni/spam promosi."""
    if NON_LATIN_REGEX.search(text):
        return False
    if SPAM_PROMO_REGEX.search(text):
        return False
    tokens = re.findall(r"[a-zA-Z0-9]+", text.lower())
    if len(tokens) < 3:
        return False
    hits = sum(1 for t in tokens if t in ID_MARKERS)
    # Minimal 1 kata penanda Indonesia atau frasa AI/kampus/kerja yang jelas
    return hits >= 1


def parse_likes(votes: Any) -> int:
    """Mengubah field votes dari string/int (mis. '1.2K') menjadi integer."""
    if votes is None:
        return 0
    if isinstance(votes, (int, float)):
        return int(votes)
    s = str(votes).strip().upper().replace(",", "")
    if not s:
        return 0
    try:
        if s.endswith("K"):
            return int(float(s[:-1]) * 1000)
        if s.endswith("M"):
            return int(float(s[:-1]) * 1000000)
        return int(float(s))
    except ValueError:
        return 0


def search_candidate_videos(max_per_query: int = 8) -> list[dict[str, Any]]:
    """Mencari video YouTube relevan menggunakan yt-dlp tanpa mengunduh media."""
    ydl_opts = {
        "quiet": True,
        "no_warnings": True,
        "extract_flat": True,
        "skip_download": True,
        "ignoreerrors": True,
    }
    candidates: dict[str, dict[str, Any]] = {}
    with yt_dlp.YoutubeDL(ydl_opts) as ydl:
        for q in SEARCH_QUERIES:
            search_str = f"ytsearch{max_per_query}:{q['query']}"
            try:
                info = ydl.extract_info(search_str, download=False)
            except Exception as exc:
                print(f"[WARN] Gagal search '{q['query']}': {exc}")
                continue
            entries = (info or {}).get("entries") or []
            for entry in entries:
                if not entry:
                    continue
                vid = entry.get("id")
                title = (entry.get("title") or "").strip()
                if not vid or vid in candidates:
                    continue
                # Pastikan judul berbahasa Indonesia atau relevan dengan konteks AI/kampus/kerja
                title_lower = title.lower()
                if not any(kw in title_lower for kw in ["ai", "chatgpt", "gemini", "kuliah", "kampus", "mahasiswa", "kerja", "skripsi", "tugas", "teknologi"]):
                    continue
                candidates[vid] = {
                    "video_id": vid,
                    "title": title,
                    "channel": (entry.get("channel") or entry.get("uploader") or "Unknown").strip(),
                    "url": f"https://www.youtube.com/watch?v={vid}",
                    "query_used": q["query"],
                    "topic_aspect": q["aspect"],
                    "stance_query": q["stance"],
                    "view_count": entry.get("view_count") or 0,
                }
    # Urutkan berdasarkan jumlah penayangan agar komentar aktif lebih tinggi
    sorted_videos = sorted(candidates.values(), key=lambda x: x.get("view_count") or 0, reverse=True)
    return sorted_videos


def collect_comments(
    videos: list[dict[str, Any]],
    target_unique: int = 900,
    max_comments_per_video: int = 120,
    max_videos_to_scrape: int = 24,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Mengambil komentar terbaru, menyaring rentang 6 bulan, menganonimkan, dan menduplikasi."""
    downloader = YoutubeCommentDownloader()
    stats = {
        "collection_date": "2026-12-07",
        "window_start": START_DT.strftime("%Y-%m-%d"),
        "window_end": "2026-12-07",
        "queries_count": len(SEARCH_QUERIES),
        "candidate_videos_found": len(videos),
        "videos_scraped": 0,
        "videos_with_valid_comments": 0,
        "raw_comments_fetched": 0,
        "dropped_out_of_date_range": 0,
        "dropped_empty_or_url_only": 0,
        "dropped_too_short_or_non_id": 0,
        "dropped_duplicate_id": 0,
        "dropped_duplicate_text": 0,
        "final_unique_comments": 0,
    }

    seen_ids: set[str] = set()
    seen_texts: set[str] = set()
    records: list[dict[str, Any]] = []
    used_videos: list[dict[str, Any]] = []

    for vid_info in videos[:max_videos_to_scrape]:
        if len(records) >= target_unique:
            break
        vid = vid_info["video_id"]
        stats["videos_scraped"] += 1
        video_kept = 0
        consecutive_old = 0

        try:
            gen = downloader.get_comments_from_url(vid_info["url"], sort_by=SORT_BY_RECENT)
            fetched_this_video = 0
            for raw_c in gen:
                fetched_this_video += 1
                stats["raw_comments_fetched"] += 1

                dt = parse_comment_datetime(raw_c)
                if dt is None or dt < START_DT or dt > END_DT:
                    stats["dropped_out_of_date_range"] += 1
                    consecutive_old += 1
                    # Karena diurutkan berdasarkan terbaru, hentikan lebih awal jika sudah melewati 6 bulan
                    if consecutive_old >= 25:
                        break
                    if fetched_this_video >= max_comments_per_video * 2:
                        break
                    continue

                consecutive_old = 0
                raw_text = (raw_c.get("text") or "").replace("\r\n", " ").replace("\n", " ").strip()
                if not raw_text or URL_ONLY_REGEX.match(raw_text):
                    stats["dropped_empty_or_url_only"] += 1
                    continue

                # Anonimisasi PII di memori sebelum pemeriksaan dan penyimpanan
                anon_text = anonymize_text(raw_text)
                author_hashed = hash_author(str(raw_c.get("author") or ""))

                # Hitung kata bermakna (minimal 3 kata dan bahasa Indonesia)
                words = re.findall(r"\b\w+\b", anon_text)
                if len(words) < 3 or not is_indonesian_comment(anon_text):
                    stats["dropped_too_short_or_non_id"] += 1
                    continue

                cid = str(raw_c.get("cid") or "")
                if cid and cid in seen_ids:
                    stats["dropped_duplicate_id"] += 1
                    continue

                norm_key = re.sub(r"\s+", " ", anon_text.lower()).strip()
                if norm_key in seen_texts:
                    stats["dropped_duplicate_text"] += 1
                    continue

                if cid:
                    seen_ids.add(cid)
                seen_texts.add(norm_key)

                records.append({
                    "comment_id": cid if cid else f"{vid}_{fetched_this_video}",
                    "video_id": vid,
                    "topic_aspect": vid_info["topic_aspect"],
                    "published_at": dt.strftime("%Y-%m-%d"),
                    "author_hash": author_hashed,
                    "text_raw_anonymized": anon_text,
                    "like_count": parse_likes(raw_c.get("votes")),
                    "is_reply": bool(raw_c.get("reply", False)),
                    "char_len": len(anon_text),
                    "word_len": len(words),
                })
                video_kept += 1

                if video_kept >= max_comments_per_video or len(records) >= target_unique:
                    break
        except Exception as exc:
            print(f"[WARN] Gagal mengambil komentar video {vid}: {exc}")
            continue

        if video_kept > 0:
            stats["videos_with_valid_comments"] += 1
            v_copy = dict(vid_info)
            v_copy["comments_collected"] = video_kept
            used_videos.append(v_copy)
            print(f"[OK] {vid} ({vid_info['topic_aspect']}) -> +{video_kept} komentar | Total: {len(records)} | {vid_info['title'][:55]}")

    stats["final_unique_comments"] = len(records)
    df_comments = pd.DataFrame(records)
    df_videos = pd.DataFrame(used_videos)
    return df_comments, df_videos, stats


def main() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)

    print("Mencari video YouTube Indonesia terkait AI di kampus dan dunia kerja...")
    videos = search_candidate_videos(max_per_query=8)
    print(f"Ditemukan {len(videos)} kandidat video unik.")

    df_comments, df_videos, stats = collect_comments(
        videos=videos,
        target_unique=900,
        max_comments_per_video=110,
        max_videos_to_scrape=35,
    )

    if df_comments.empty or len(df_comments) < 500:
        raise RuntimeError(
            f"Jumlah komentar unik hanya {len(df_comments)} (< 500). Perlu perluasan kata kunci atau sumber."
        )

    # Simpan dataset teranonimkan dan sumber video
    df_comments.to_csv(DATA_DIR / "raw_comments_anonymized.csv", index=False, encoding="utf-8")
    df_videos.to_csv(DATA_DIR / "video_sources.csv", index=False, encoding="utf-8")

    # Ringkasan per bulan dan per aspek untuk laporan
    df_comments["month"] = df_comments["published_at"].str.slice(0, 7)
    stats["monthly_distribution"] = df_comments["month"].value_counts().sort_index().to_dict()
    stats["aspect_distribution"] = df_comments["topic_aspect"].value_counts().to_dict()

    with open(OUTPUTS_DIR / "collection_stats.json", "w", encoding="utf-8") as f:
        json.dump(stats, f, ensure_ascii=False, indent=2)

    print("\n=== RINGKASAN PENGUMPULAN DATA ===")
    print(json.dumps(stats, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
