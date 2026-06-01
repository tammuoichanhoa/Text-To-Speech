#!/usr/bin/env python3
"""
Update `text` column in a TSV manifest by loading transcripts from clip folders.

Expected clip layout (per row `clip_path`):
  downloads/clips_3/<id>/audio.mp3
  downloads/clips_3/<id>/transcript.txt
"""

from __future__ import annotations

import argparse
import csv
import os
from pathlib import Path
from typing import Iterable


def _read_transcript(path: Path) -> str:
    raw = path.read_text(encoding="utf-8", errors="replace")
    raw = raw.lstrip("\ufeff")
    lines = [line.strip() for line in raw.splitlines() if line.strip()]
    if not lines:
        return raw.strip()
    return " ".join(lines).strip()


def _iter_rows(manifest_path: Path) -> tuple[list[str], list[dict[str, str]]]:
    with manifest_path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f, delimiter="\t")
        if reader.fieldnames is None:
            raise ValueError(f"Manifest has no header: {manifest_path}")
        rows = list(reader)
        return list(reader.fieldnames), rows


def _write_rows(manifest_path: Path, fieldnames: list[str], rows: Iterable[dict[str, str]]) -> None:
    tmp_path = manifest_path.with_suffix(manifest_path.suffix + ".tmp")
    with tmp_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, delimiter="\t", lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow(row)
    tmp_path.replace(manifest_path)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Update the `text` column in a TSV manifest from transcript.txt files next to each clip."
    )
    parser.add_argument(
        "--manifest",
        default="downloads/clips_3/manifest.tsv",
        help="Path to manifest TSV (default: downloads/clips_3/manifest.tsv)",
    )
    parser.add_argument(
        "--clip-path-col",
        default="clip_path",
        help="Column name that contains clip audio path (default: clip_path)",
    )
    parser.add_argument(
        "--text-col",
        default="text",
        help="Column name to update (default: text)",
    )
    parser.add_argument(
        "--transcript-name",
        default="transcript.txt",
        help="Transcript filename within each clip folder (default: transcript.txt)",
    )
    parser.add_argument(
        "--backup",
        action="store_true",
        help="Write a .bak copy of the manifest before overwriting",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Do not write changes; only report what would change",
    )
    args = parser.parse_args()

    manifest_path = Path(args.manifest)
    if not manifest_path.exists():
        raise FileNotFoundError(f"Manifest not found: {manifest_path}")

    fieldnames, rows = _iter_rows(manifest_path)
    if args.text_col not in fieldnames:
        fieldnames.append(args.text_col)

    updated = 0
    missing = 0

    for row in rows:
        clip_path = (row.get(args.clip_path_col) or "").strip()
        if not clip_path:
            continue

        transcript_path = (Path(clip_path).parent / args.transcript_name)
        if not transcript_path.is_absolute():
            transcript_path = (Path.cwd() / transcript_path)
        transcript_path = transcript_path.resolve()

        if not transcript_path.exists():
            missing += 1
            continue

        text = _read_transcript(transcript_path)
        if (row.get(args.text_col) or "") != text:
            row[args.text_col] = text
            updated += 1

    print(f"Rows: {len(rows)}")
    print(f"Updated `{args.text_col}`: {updated}")
    print(f"Missing transcripts: {missing}")

    if args.dry_run:
        return 0

    if args.backup:
        backup_path = manifest_path.with_suffix(manifest_path.suffix + ".bak")
        backup_path.write_bytes(manifest_path.read_bytes())
        print(f"Backup written: {backup_path}")

    _write_rows(manifest_path, fieldnames, rows)
    print(f"Manifest updated: {manifest_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
