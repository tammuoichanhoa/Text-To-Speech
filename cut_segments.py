#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import math
import random
import re
import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable


def _safe_stem(name: str) -> str:
    s = re.sub(r"[\\/:*?\"<>|]+", "_", name)
    s = re.sub(r"\s+", " ", s).strip()
    return s


def _ensure_parent(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)


def _iter_json_files(root: Path) -> list[Path]:
    files: list[Path] = []
    for p in root.rglob("*.whisperx.json"):
        if p.is_file():
            files.append(p)
    return sorted(files)


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _pick_audio_path(meta: dict[str, Any], *, transcript_path: Path) -> Path:
    # whisperx_transcribe.py stores absolute-ish audio_path; fallback to sibling inference.
    ap = meta.get("audio_path")
    if isinstance(ap, str) and ap.strip():
        return Path(ap).expanduser()
    raise RuntimeError(f"Missing audio_path in {transcript_path}")


@dataclass(frozen=True)
class Segment:
    start: float
    end: float
    text: str
    speaker: str | None

    @property
    def dur(self) -> float:
        return max(0.0, self.end - self.start)


def _iter_segments(meta: dict[str, Any]) -> Iterable[Segment]:
    for seg in meta.get("segments", []) or []:
        try:
            start = float(seg.get("start", 0.0))
            end = float(seg.get("end", 0.0))
        except Exception:
            continue
        text = (seg.get("text") or "").strip()
        speaker = seg.get("speaker")
        speaker_s = str(speaker).strip() if speaker is not None else None
        yield Segment(start=start, end=end, text=text, speaker=speaker_s or None)


@dataclass(frozen=True)
class Clip:
    start: float
    end: float
    text: str
    speaker: str | None

    @property
    def dur(self) -> float:
        return max(0.0, self.end - self.start)


def _merge_segments(
    segments: list[Segment],
    *,
    min_sec: float,
    max_sec: float,
    max_gap_sec: float,
    keep_empty_text: bool,
) -> list[Clip]:
    segs = [s for s in segments if (keep_empty_text or s.text)]
    segs = [s for s in segs if s.end > s.start]
    segs.sort(key=lambda s: (s.start, s.end))

    clips: list[Clip] = []
    cur: list[Segment] = []

    def flush() -> None:
        nonlocal cur
        if not cur:
            return
        start = min(s.start for s in cur)
        end = max(s.end for s in cur)
        text = " ".join(s.text for s in cur if s.text).strip()
        speaker = cur[0].speaker
        if min_sec <= (end - start) <= max_sec:
            clips.append(Clip(start=start, end=end, text=text, speaker=speaker))
        cur = []

    for s in segs:
        if not cur:
            cur = [s]
            continue

        last = cur[-1]
        gap = max(0.0, s.start - last.end)
        same_speaker = (last.speaker == s.speaker) or (last.speaker is None and s.speaker is None)

        # Decide whether to append or flush.
        new_start = cur[0].start
        new_end = max(s.end, last.end)
        new_dur = new_end - new_start
        if gap <= max_gap_sec and same_speaker and new_dur <= max_sec:
            cur.append(s)
            continue

        flush()
        cur = [s]

    flush()

    # If we didn't get enough 5–15s clips, also try a greedy packing pass:
    # combine adjacent clips if gap is tiny and resulting duration <= max_sec.
    if clips:
        packed: list[Clip] = []
        for c in clips:
            if not packed:
                packed.append(c)
                continue
            p = packed[-1]
            gap = max(0.0, c.start - p.end)
            same_speaker = (p.speaker == c.speaker) or (p.speaker is None and c.speaker is None)
            if gap <= max_gap_sec and same_speaker and (c.end - p.start) <= max_sec:
                packed[-1] = Clip(
                    start=p.start,
                    end=c.end,
                    text=(" ".join([p.text, c.text]).strip()),
                    speaker=p.speaker,
                )
            else:
                packed.append(c)
        clips = [c for c in packed if min_sec <= c.dur <= max_sec]

    return clips


def _ffmpeg_extract(
    *,
    ffmpeg: str,
    src: Path,
    dst: Path,
    start: float,
    end: float,
    sample_rate: int,
    channels: int,
    codec: str,
    mp3_quality: int | None = 2,
    pad_start_sec: float = 0.02,
    pad_end_sec: float = 0.08,
) -> None:
    _ensure_parent(dst)
    # WhisperX timestamps are often "tight". Add a tiny padding to avoid cutting
    # off phonemes at boundaries, and clamp start >= 0.
    start_p = max(0.0, float(start) - float(pad_start_sec))
    end_p = float(end) + float(pad_end_sec)
    duration = max(0.0, end_p - start_p)
    if duration <= 0:
        raise RuntimeError("Invalid duration")

    # Put -ss AFTER -i for accurate seeking (esp. MP3/AAC), otherwise you can
    # get slightly shorter/shifted audio compared to transcript timestamps.
    cmd = [
        ffmpeg,
        "-hide_banner",
        "-loglevel",
        "error",
        "-i",
        str(src),
        "-ss",
        f"{start_p:.3f}",
        "-t",
        f"{duration:.3f}",
        "-ac",
        str(channels),
        "-ar",
        str(sample_rate),
        "-c:a",
        codec,
    ]
    # Optional MP3 quality knob (only meaningful for libmp3lame).
    if dst.suffix.lower() == ".mp3" and codec == "libmp3lame" and mp3_quality is not None:
        cmd += ["-q:a", str(int(mp3_quality))]
    cmd += [
        str(dst),
    ]
    proc = subprocess.run(cmd, text=True, capture_output=True)
    if proc.returncode != 0:
        raise RuntimeError(proc.stderr.strip() or "ffmpeg failed")


def _ms(x: float) -> int:
    return int(math.floor(x * 1000.0 + 0.5))


def main(argv: list[str]) -> int:
    p = argparse.ArgumentParser(
        description=(
            "Bước 4: cắt audio thành clip 5–15s dựa trên timestamp từ WhisperX "
            "(.whisperx.json). Tạo manifest TSV để dễ lọc 25 nam/25 nữ/3 miền (label thủ công)."
        )
    )
    p.add_argument(
        "--transcripts-dir",
        default="downloads/transcripts",
        help="Thư mục chứa *.whisperx.json. Mặc định: downloads/transcripts",
    )
    p.add_argument(
        "--out-dir",
        default="downloads/clips",
        help="Thư mục output. Mỗi clip = 1 thư mục đánh số 1,2,3... chứa audio.mp3 + transcript.txt + manifest.tsv. Mặc định: downloads/clips_3",
    )
    p.add_argument("--min-sec", type=float, default=8.0, help="Mặc định: 5.0")
    p.add_argument("--max-sec", type=float, default=15.0, help="Mặc định: 15.0")
    p.add_argument(
        "--max-gap-sec",
        type=float,
        default=0.7,
        help="Ghép các segment kề nhau nếu khoảng lặng <= giá trị này. Mặc định: 0.7",
    )
    p.add_argument(
        "--keep-empty-text",
        action="store_true",
        help="Giữ cả segment không có text (thường không nên).",
    )
    p.add_argument(
        "--sample-rate",
        type=int,
        default=16000,
        help="Sample rate output. Mặc định: 16000",
    )
    p.add_argument(
        "--channels",
        type=int,
        default=1,
        help="Số kênh output. Mặc định: 1",
    )
    p.add_argument(
        "--codec",
        default="libmp3lame",
        help="Codec audio output (ffmpeg -c:a). Mặc định: libmp3lame (MP3).",
    )
    p.add_argument(
        "--mp3-quality",
        type=int,
        default=2,
        help="Chất lượng MP3 (ffmpeg -q:a) khi dùng libmp3lame. 0 tốt nhất, 9 nhỏ nhất. Mặc định: 2.",
    )
    p.add_argument(
        "--pad-start-sec",
        type=float,
        default=0.02,
        help="Đệm thêm ở đầu clip để tránh cắt hụt âm đầu (giây). Mặc định: 0.02",
    )
    p.add_argument(
        "--pad-end-sec",
        type=float,
        default=0.08,
        help="Đệm thêm ở cuối clip để tránh cắt hụt âm cuối (giây). Mặc định: 0.08",
    )
    p.add_argument(
        "--dry-run",
        action="store_true",
        help="Không cắt file, chỉ tạo manifest.",
    )
    p.add_argument(
        "--overwrite",
        action="store_true",
        help="Ghi đè clip nếu đã tồn tại.",
    )
    p.add_argument(
        "--max-clips-per-audio",
        type=int,
        default=None,
        help="Cắt ngẫu nhiên tối đa N clip cho mỗi file audio (sample không lặp). Mặc định: không giới hạn.",
    )
    p.add_argument(
        "--max-total-clips",
        type=int,
        default=None,
        help="Cắt ngẫu nhiên tối đa K clip tổng toàn bộ dataset (sample không lặp). Mặc định: không giới hạn.",
    )
    p.add_argument(
        "--seed",
        type=int,
        default=0,
        help="Seed cho random sampling. Mặc định: 0",
    )
    args = p.parse_args(argv)

    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        print("[ERROR] Không tìm thấy `ffmpeg` trong PATH.", file=sys.stderr)
        return 2

    transcripts_root = Path(args.transcripts_dir).expanduser()
    out_root = Path(args.out_dir).expanduser()
    if not transcripts_root.exists():
        print(f"[ERROR] Không tìm thấy transcripts dir: {transcripts_root}", file=sys.stderr)
        return 2

    json_files = _iter_json_files(transcripts_root)
    if not json_files:
        print(f"[ERROR] Không tìm thấy *.whisperx.json trong: {transcripts_root}", file=sys.stderr)
        return 2

    rng = random.Random(int(args.seed))

    @dataclass(frozen=True)
    class ClipItem:
        transcript_json: Path
        audio_path: Path
        rel_dir: Path
        base_name: str
        clip_index: int  # 1-based index in merged clip list
        clip: Clip

        def out_dir(self, out_root: Path, folder_index: int) -> Path:
            # Each clip is stored in its own numbered directory: 1,2,3,...
            return out_root / str(int(folder_index))

        def audio_out_path(self, out_root: Path, folder_index: int) -> Path:
            return self.out_dir(out_root, folder_index) / "audio.mp3"

        def text_out_path(self, out_root: Path, folder_index: int) -> Path:
            return self.out_dir(out_root, folder_index) / "transcript.txt"

    # Build candidate list first so we can sample globally (--max-total-clips).
    candidates: list[ClipItem] = []
    failures = 0
    for jp in json_files:
        try:
            meta = _read_json(jp)
            audio_path = _pick_audio_path(meta, transcript_path=jp)
            if not audio_path.exists():
                raise RuntimeError(f"Audio not found: {audio_path}")

            segments = list(_iter_segments(meta))
            clips = _merge_segments(
                segments,
                min_sec=float(args.min_sec),
                max_sec=float(args.max_sec),
                max_gap_sec=float(args.max_gap_sec),
                keep_empty_text=bool(args.keep_empty_text),
            )
            if not clips:
                continue

            rel_dir = jp.relative_to(transcripts_root).parent
            base_name = _safe_stem(jp.name.removesuffix(".whisperx.json"))

            items = [
                ClipItem(
                    transcript_json=jp,
                    audio_path=audio_path,
                    rel_dir=rel_dir,
                    base_name=base_name,
                    clip_index=i,
                    clip=c,
                )
                for i, c in enumerate(clips, start=1)
            ]

            if args.max_clips_per_audio is not None:
                n = int(args.max_clips_per_audio)
                if n <= 0:
                    continue
                if n < len(items):
                    items = rng.sample(items, k=n)
            candidates.extend(items)
        except Exception as exc:
            failures += 1
            print(f"[ERROR] {jp}: {exc}", file=sys.stderr)

    if not candidates:
        print("[ERROR] Không có clip candidate nào sau khi lọc/sampling.", file=sys.stderr)
        return 2

    if args.max_total_clips is not None:
        k = int(args.max_total_clips)
        if k <= 0:
            print("[ERROR] --max-total-clips phải > 0", file=sys.stderr)
            return 2
        if k < len(candidates):
            candidates = rng.sample(candidates, k=k)

    _ensure_parent(out_root / "manifest.tsv")
    manifest_path = out_root / "manifest.tsv"
    with manifest_path.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, delimiter="\t")
        w.writerow(
            [
                "clip_path",
                "source_audio",
                "start",
                "end",
                "duration",
                "speaker",
                "text",
                "gender",
                "region",
                "notes",
            ]
        )

        made = 0
        skipped = 0
        for folder_idx, it in enumerate(candidates, start=1):
            try:
                clip_path = it.audio_out_path(out_root, folder_idx)
                txt_path = it.text_out_path(out_root, folder_idx)
                c = it.clip

                # Keep audio + transcript consistent: if either is missing, regenerate BOTH.
                # Otherwise, reruns with a different sampling/order could overwrite only one
                # side and create a big mismatch between audio and text.
                have_audio = clip_path.exists()
                have_txt = txt_path.exists()
                need_regen = bool(args.overwrite) or (not have_audio) or (not have_txt)

                if not need_regen:
                    skipped += 1
                else:
                    if not args.dry_run:
                        it.out_dir(out_root, folder_idx).mkdir(parents=True, exist_ok=True)
                        _ffmpeg_extract(
                            ffmpeg=ffmpeg,
                            src=it.audio_path,
                            dst=clip_path,
                            start=c.start,
                            end=c.end,
                            sample_rate=int(args.sample_rate),
                            channels=int(args.channels),
                            codec=str(args.codec),
                            mp3_quality=int(args.mp3_quality),
                            pad_start_sec=float(args.pad_start_sec),
                            pad_end_sec=float(args.pad_end_sec),
                        )
                        txt_path.write_text((c.text or "").strip() + "\n", encoding="utf-8")
                    made += 1

                w.writerow(
                    [
                        str(clip_path),
                        str(it.audio_path),
                        f"{c.start:.3f}",
                        f"{c.end:.3f}",
                        f"{c.dur:.3f}",
                        c.speaker or "",
                        c.text,
                        "",  # gender (fill manually: M/F)
                        "",  # region (fill manually: Bắc/Trung/Nam)
                        "",
                    ]
                )
            except Exception as exc:
                failures += 1
                print(f"[ERROR] {it.transcript_json}: {exc}", file=sys.stderr)

    print(f"[OK] Manifest: {manifest_path}")
    print(f"Done. Made: {made}, skipped: {skipped}, failures: {failures}.")
    return 0 if failures == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
