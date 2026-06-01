#!/usr/bin/env python3
from __future__ import annotations

import argparse
import os
import shutil
import sys
from pathlib import Path

from yt_dlp import YoutubeDL


def _read_urls(urls_path: Path) -> list[str]:
    if not urls_path.exists():
        raise FileNotFoundError(f"Không tìm thấy file: {urls_path}")

    urls: list[str] = []
    for raw in urls_path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        urls.append(line)

    if not urls:
        raise ValueError(
            f"File {urls_path} đang rỗng. Hãy dán link YouTube (mỗi dòng 1 link)."
        )
    return urls


def _build_ydl_opts(out_dir: Path, archive_path: Path) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    archive_path.parent.mkdir(parents=True, exist_ok=True)

    ffmpeg_path = shutil.which("ffmpeg")
    has_ffmpeg = ffmpeg_path is not None

    # If ffmpeg is missing, avoid separate video+audio formats that require merging.
    # We'll fall back to a single-file "best" format (often mp4 with audio) to keep downloads working.
    ydl_format = "bv*+ba/best" if has_ffmpeg else "best[ext=mp4]/best"

    opts = {
        "format": ydl_format,
        "outtmpl": "%(uploader)s/%(title)s [%(id)s].%(ext)s",
        "paths": {"home": str(out_dir)},
        "download_archive": str(archive_path),
        "continue": True,
        "retries": 10,
        "fragment_retries": 10,
        "concurrent_fragment_downloads": 4,
        "ignoreerrors": False,
        "noprogress": False,
        "quiet": False,
        "no_warnings": False,
        # Avoid surprises from huge playlists unless the user explicitly passes a playlist URL.
        "noplaylist": False,
        # More stable filenames across OSes.
        "windowsfilenames": True,
        "restrictfilenames": False,
        # Basic metadata (useful later for dataset bookkeeping).
        "writeinfojson": True,
    }
    if has_ffmpeg:
        opts["merge_output_format"] = "mp4"
    else:
        opts["force_keyframes_at_cuts"] = False
    return opts


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(
        description="Tải video từ danh sách link YouTube trong urls.txt (dùng yt-dlp)."
    )
    parser.add_argument(
        "--urls",
        default="urls.txt",
        help="Đường dẫn file chứa URL (mỗi dòng 1 URL). Mặc định: urls.txt",
    )
    parser.add_argument(
        "--out",
        default="downloads/videos",
        help="Thư mục lưu video. Mặc định: downloads/videos",
    )
    parser.add_argument(
        "--archive",
        default="downloads/ytdlp_archive.txt",
        help="File archive để tránh tải trùng. Mặc định: downloads/ytdlp_archive.txt",
    )
    args = parser.parse_args(argv)

    urls_path = Path(args.urls).expanduser()
    out_dir = Path(args.out).expanduser()
    archive_path = Path(args.archive).expanduser()

    try:
        urls = _read_urls(urls_path)
    except Exception as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        return 2

    ydl_opts = _build_ydl_opts(out_dir=out_dir, archive_path=archive_path)

    # Allow cookies via environment variable if needed for some videos.
    cookies = os.environ.get("YTDLP_COOKIES")
    if cookies:
        ydl_opts["cookiefile"] = cookies

    if shutil.which("ffmpeg") is None:
        print(
            "[WARN] Không tìm thấy `ffmpeg` trong PATH: sẽ tải 1-file format (không merge audio+video). "
            "Để tải chất lượng cao hơn, hãy cài ffmpeg (vd Ubuntu: `sudo apt-get install ffmpeg`).",
            file=sys.stderr,
        )

    with YoutubeDL(ydl_opts) as ydl:
        ydl.download(urls)

    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
