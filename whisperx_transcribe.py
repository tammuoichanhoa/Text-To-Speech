#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable


AUDIO_EXTS = {".wav", ".mp3", ".m4a", ".flac", ".ogg", ".opus", ".webm", ".mp4", ".mkv"}


def _iter_audio_files(root: Path) -> list[Path]:
    files: list[Path] = []
    for p in root.rglob("*"):
        if p.is_file() and p.suffix.lower() in AUDIO_EXTS:
            files.append(p)
    return sorted(files)


def _safe_stem(name: str) -> str:
    # Keep filenames readable but safe for most filesystems.
    s = re.sub(r"[\\/:*?\"<>|]+", "_", name)
    s = re.sub(r"\s+", " ", s).strip()
    return s


def _ensure_parent(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)


def _dump_json(path: Path, obj: Any) -> None:
    _ensure_parent(path)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")


def _format_ts(seconds: float) -> str:
    # SRT/VTT-ish HH:MM:SS.mmm
    if seconds < 0:
        seconds = 0.0
    ms = int(round(seconds * 1000))
    hh = ms // 3_600_000
    mm = (ms % 3_600_000) // 60_000
    ss = (ms % 60_000) // 1000
    mmm = ms % 1000
    return f"{hh:02d}:{mm:02d}:{ss:02d}.{mmm:03d}"


def _write_plain_transcript(path: Path, segments: Iterable[dict[str, Any]]) -> None:
    _ensure_parent(path)
    lines: list[str] = []
    for seg in segments:
        text = (seg.get("text") or "").strip()
        if text:
            lines.append(text)
    path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")


def _write_segments_tsv(path: Path, segments: Iterable[dict[str, Any]]) -> None:
    _ensure_parent(path)
    rows = ["start\tend\ttext"]
    for seg in segments:
        start = float(seg.get("start", 0.0))
        end = float(seg.get("end", 0.0))
        text = (seg.get("text") or "").strip().replace("\t", " ").replace("\n", " ")
        rows.append(f"{start:.3f}\t{end:.3f}\t{text}")
    path.write_text("\n".join(rows) + "\n", encoding="utf-8")


def _write_vtt(path: Path, segments: Iterable[dict[str, Any]]) -> None:
    _ensure_parent(path)
    out: list[str] = ["WEBVTT", ""]
    for seg in segments:
        start = float(seg.get("start", 0.0))
        end = float(seg.get("end", 0.0))
        text = (seg.get("text") or "").strip()
        if not text:
            continue
        out.append(f"{_format_ts(start)} --> {_format_ts(end)}")
        out.append(text)
        out.append("")
    path.write_text("\n".join(out), encoding="utf-8")


def _write_srt(path: Path, segments: Iterable[dict[str, Any]]) -> None:
    _ensure_parent(path)
    out: list[str] = []
    idx = 1
    for seg in segments:
        start = float(seg.get("start", 0.0))
        end = float(seg.get("end", 0.0))
        text = (seg.get("text") or "").strip()
        if not text:
            continue
        # SRT uses comma as millisecond separator.
        def srt_ts(x: float) -> str:
            return _format_ts(x).replace(".", ",")

        out.append(str(idx))
        out.append(f"{srt_ts(start)} --> {srt_ts(end)}")
        out.append(text)
        out.append("")
        idx += 1
    path.write_text("\n".join(out), encoding="utf-8")


@dataclass(frozen=True)
class WhisperXConfig:
    model: str
    language: str | None
    device: str
    compute_type: str
    batch_size: int
    vad_onset: float | None
    vad_offset: float | None
    hf_token: str | None
    diarize: bool


def _pick_device(explicit: str | None) -> str:
    if explicit:
        return explicit
    try:
        import torch

        return "cuda" if torch.cuda.is_available() else "cpu"
    except Exception:
        return "cpu"


def _detect_cuda_vram_gb() -> float | None:
    try:
        import torch

        if not torch.cuda.is_available():
            return None
        props = torch.cuda.get_device_properties(0)
        return float(props.total_memory) / (1024**3)
    except Exception:
        return None


def _has_nvidia_gpu() -> bool:
    try:
        import subprocess

        out = subprocess.check_output(["lspci"], text=True, stderr=subprocess.DEVNULL)
        return "nvidia" in out.lower()
    except Exception:
        return False


def _pick_model(model_arg: str, *, device: str, cuda_vram_gb: float | None) -> str:
    m = (model_arg or "").strip().lower()
    if m and m != "auto":
        return model_arg

    if device == "cuda":
        if cuda_vram_gb is not None and cuda_vram_gb < 6.0:
            return "medium"
        return "large-v3"

    return "small"


def _pick_compute_type(
    compute_type_arg: str | None, *, device: str, cuda_vram_gb: float | None
) -> str:
    if compute_type_arg:
        return compute_type_arg
    if device != "cuda":
        return "int8"
    if cuda_vram_gb is not None and cuda_vram_gb < 10.0:
        return "int8_float16"
    return "float16"


def _load_whisperx() -> Any:
    try:
        import whisperx  # type: ignore

        return whisperx
    except Exception as exc:  # pragma: no cover
        raise RuntimeError(
            "Chưa cài WhisperX. Cài bằng pip, ví dụ:\n"
            "  pip install -U whisperx\n"
            "Lưu ý: WhisperX/torch có thể cần CUDA nếu muốn chạy nhanh."
        ) from exc


def _build_out_paths(out_root: Path, audio_root: Path, audio_path: Path) -> dict[str, Path]:
    rel = audio_path.relative_to(audio_root)
    safe_name = _safe_stem(rel.stem)
    rel_dir = rel.parent
    base = out_root / rel_dir / safe_name
    return {
        "json": base.with_suffix(".whisperx.json"),
        "txt": base.with_suffix(".txt"),
        "tsv": base.with_suffix(".segments.tsv"),
        "vtt": base.with_suffix(".vtt"),
        "srt": base.with_suffix(".srt"),
    }


def transcribe_one(
    *,
    whisperx: Any,
    model: Any,
    align_cache: dict[str, tuple[Any, Any]],
    cfg: WhisperXConfig,
    audio_path: Path,
    out_paths: dict[str, Path],
    overwrite: bool,
) -> None:
    json_path = out_paths["json"]
    if json_path.exists() and not overwrite:
        return

    audio = whisperx.load_audio(str(audio_path))
    result: dict[str, Any] = model.transcribe(audio, batch_size=cfg.batch_size)

    # Alignment to get word-level timestamps.
    language_code = (cfg.language or result.get("language") or "en").lower()
    cached = align_cache.get(language_code)
    if cached is None:
        align_cache[language_code] = whisperx.load_align_model(
            language_code=language_code, device=cfg.device
        )
        cached = align_cache[language_code]
    align_model, align_metadata = cached
    result_aligned: dict[str, Any] = whisperx.align(
        result["segments"],
        align_model,
        align_metadata,
        audio,
        cfg.device,
        return_char_alignments=False,
    )

    final: dict[str, Any] = {
        "audio_path": str(audio_path),
        "model": cfg.model,
        "language": language_code,
        "segments": result_aligned.get("segments", []),
    }

    # Optional diarization (speaker labels). Requires HuggingFace token.
    if cfg.diarize:
        if not cfg.hf_token:
            raise RuntimeError(
                "Thiếu HuggingFace token cho diarization. "
                "Set env `HF_TOKEN` hoặc truyền `--hf-token`."
            )
        diarize_pipeline = whisperx.DiarizationPipeline(
            use_auth_token=cfg.hf_token, device=cfg.device
        )
        diarize_segments = diarize_pipeline(audio)
        final["diarization_segments"] = diarize_segments
        final = whisperx.assign_word_speakers(diarize_segments, final)

    _dump_json(json_path, final)
    segments = final.get("segments", [])
    _write_plain_transcript(out_paths["txt"], segments)
    _write_segments_tsv(out_paths["tsv"], segments)
    _write_vtt(out_paths["vtt"], segments)
    _write_srt(out_paths["srt"], segments)


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(
        description="Bước 3: chạy WhisperX để tạo transcript + timestamp cho audio."
    )
    parser.add_argument(
        "--audio-dir",
        default="downloads/audio",
        help="Thư mục chứa audio (wav/mp3/...). Mặc định: downloads/audio",
    )
    parser.add_argument(
        "--out",
        default="downloads/transcripts",
        help="Thư mục output. Mặc định: downloads/transcripts",
    )
    parser.add_argument(
        "--model",
        default="auto",
        help="Whisper model name (vd: tiny/base/small/medium/large-v3) hoặc 'auto'. Mặc định: auto",
    )
    parser.add_argument(
        "--language",
        default="vi",
        help="Ngôn ngữ (vd 'vi'). Dùng 'auto' để tự nhận diện. Mặc định: vi",
    )
    parser.add_argument(
        "--device",
        default=None,
        help="cuda/cpu. Mặc định: auto-detect",
    )
    parser.add_argument(
        "--compute-type",
        default=None,
        help="faster-whisper compute type (vd int8, float16). Mặc định: auto theo device",
    )
    parser.add_argument("--batch-size", type=int, default=16, help="Mặc định: 16")
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Ghi đè nếu output đã tồn tại.",
    )
    parser.add_argument(
        "--diarize",
        action="store_true",
        help="Bật diarization (cần HF token).",
    )
    parser.add_argument(
        "--hf-token",
        default=None,
        help="HuggingFace token cho diarization. Nếu bỏ trống sẽ đọc từ env HF_TOKEN.",
    )
    args = parser.parse_args(argv)

    audio_root = Path(args.audio_dir).expanduser()
    out_root = Path(args.out).expanduser()

    if not audio_root.exists():
        print(f"[ERROR] Không tìm thấy audio dir: {audio_root}", file=sys.stderr)
        return 2

    audio_files = _iter_audio_files(audio_root)
    if not audio_files:
        print(f"[ERROR] Không tìm thấy audio trong: {audio_root}", file=sys.stderr)
        return 2

    device = _pick_device(args.device)
    cuda_vram_gb = _detect_cuda_vram_gb() if device == "cuda" else None
    model_name = _pick_model(args.model, device=device, cuda_vram_gb=cuda_vram_gb)
    compute_type = _pick_compute_type(args.compute_type, device=device, cuda_vram_gb=cuda_vram_gb)

    if device != "cuda" and _has_nvidia_gpu():
        print(
            "[WARN] Phát hiện NVIDIA GPU nhưng torch không thấy CUDA. "
            "WhisperX sẽ chạy CPU (chậm hơn). Cài driver NVIDIA + CUDA/torch CUDA để dùng GPU."
        )

    language = None if str(args.language).strip().lower() == "auto" else args.language

    cfg = WhisperXConfig(
        model=model_name,
        language=language,
        device=device,
        compute_type=compute_type,
        batch_size=args.batch_size,
        vad_onset=None,
        vad_offset=None,
        hf_token=args.hf_token or os.environ.get("HF_TOKEN"),
        diarize=bool(args.diarize),
    )

    whisperx = _load_whisperx()
    if device == "cuda":
        vram_note = f"{cuda_vram_gb:.1f}GB" if cuda_vram_gb is not None else "unknown"
    else:
        vram_note = "n/a"
    print(
        f"[INFO] device={cfg.device} vram={vram_note} model={cfg.model} compute_type={cfg.compute_type} "
        f"language={'auto' if cfg.language is None else cfg.language} batch_size={cfg.batch_size}"
    )
    model = whisperx.load_model(
        cfg.model,
        device=cfg.device,
        compute_type=cfg.compute_type,
        language=cfg.language,
    )
    align_cache: dict[str, tuple[Any, Any]] = {}

    processed = 0
    skipped = 0
    failures = 0
    for audio_path in audio_files:
        out_paths = _build_out_paths(out_root, audio_root, audio_path)
        json_path = out_paths["json"]
        if json_path.exists() and not args.overwrite:
            skipped += 1
            continue

        try:
            transcribe_one(
                whisperx=whisperx,
                model=model,
                align_cache=align_cache,
                cfg=cfg,
                audio_path=audio_path,
                out_paths=out_paths,
                overwrite=args.overwrite,
            )
        except Exception as exc:
            failures += 1
            print(f"[ERROR] {audio_path}: {exc}", file=sys.stderr)
            continue
        processed += 1
        print(f"[OK] {audio_path} -> {json_path}")

    print(
        f"Done. Processed: {processed}, skipped: {skipped}, failures: {failures}. Output: {out_root}"
    )
    return 0 if failures == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
