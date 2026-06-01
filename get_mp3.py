#!/usr/bin/env python3
from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from pathlib import Path


VIDEO_EXTS = {".mp4", ".mkv", ".webm", ".mov", ".m4v"}


def _iter_video_files(videos_dir: Path) -> list[Path]:
    files: list[Path] = []
    for p in videos_dir.rglob("*"):
        if p.is_file() and p.suffix.lower() in VIDEO_EXTS:
            files.append(p)
    return sorted(files)


def _run(cmd: list[str]) -> None:
    proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    if proc.returncode != 0:
        raise RuntimeError(proc.stderr.strip() or "ffmpeg failed")


def _extract_one(
    *,
    ffmpeg: str,
    input_path: Path,
    output_path: Path,
    output_format: str,
    force: bool,
) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if output_path.exists() and not force:
        return

    if output_format == "mp3":
        # VBR ~192kbps, good enough for review + dataset staging.
        cmd = [
            ffmpeg,
            "-y" if force else "-n",
            "-i",
            str(input_path),
            "-vn",
            "-acodec",
            "libmp3lame",
            "-q:a",
            "2",
            str(output_path),
        ]
    elif output_format == "wav16k":
        # Common ASR/TTS preprocessing: 16kHz, mono, 16-bit PCM.
        cmd = [
            ffmpeg,
            "-y" if force else "-n",
            "-i",
            str(input_path),
            "-vn",
            "-ac",
            "1",
            "-ar",
            "16000",
            "-c:a",
            "pcm_s16le",
            str(output_path),
        ]
    else:
        raise ValueError(f"Unsupported format: {output_format}")

    _run(cmd)


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(
        description="Tách audio từ video đã tải (ffmpeg). Mặc định xuất MP3."
    )
    parser.add_argument(
        "--videos",
        default="downloads/videos",
        help="Thư mục chứa video đã tải. Mặc định: downloads/videos",
    )
    parser.add_argument(
        "--out",
        default="downloads/audio",
        help="Thư mục lưu audio. Mặc định: downloads/audio",
    )
    parser.add_argument(
        "--format",
        default="mp3",
        choices=["mp3", "wav16k"],
        help="Định dạng audio xuất ra. Mặc định: mp3",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Ghi đè file audio nếu đã tồn tại.",
    )
    args = parser.parse_args(argv)

    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        print(
            "[ERROR] Không tìm thấy `ffmpeg` trong PATH. Cài ffmpeg rồi chạy lại "
            "(vd Ubuntu: `sudo apt-get install ffmpeg`).",
            file=sys.stderr,
        )
        return 2

    videos_dir = Path(args.videos).expanduser()
    out_dir = Path(args.out).expanduser()

    if not videos_dir.exists():
        print(f"[ERROR] Không tìm thấy thư mục video: {videos_dir}", file=sys.stderr)
        return 2

    video_files = _iter_video_files(videos_dir)
    if not video_files:
        print(f"[ERROR] Không tìm thấy video trong: {videos_dir}", file=sys.stderr)
        return 2

    suffix = ".mp3" if args.format == "mp3" else ".wav"

    processed = 0
    skipped = 0
    for input_path in video_files:
        rel = input_path.relative_to(videos_dir)
        output_path = (out_dir / rel).with_suffix(suffix)
        existed = output_path.exists()
        try:
            _extract_one(
                ffmpeg=ffmpeg,
                input_path=input_path,
                output_path=output_path,
                output_format=args.format,
                force=args.force,
            )
        except Exception as exc:
            print(f"[ERROR] {input_path}: {exc}", file=sys.stderr)
            return 1
        if existed and not args.force:
            skipped += 1
        else:
            processed += 1

    print(f"Done. Extracted: {processed}, skipped: {skipped}. Output: {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
