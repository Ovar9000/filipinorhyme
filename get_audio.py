"""Step 1b: Fetch and/or trim audio to the target verse/wordplay clip.

Works with either:
  - A local audio file (--file) using ffmpeg (already installed)
  - A YouTube URL or search query via yt-dlp (if installed)

Optionally slices a Step 1 lyrics JSON (--lyrics) to the same time window
and re-zeros timestamps to start at 0.0s for the clip. With aligned lyrics,
--lines picks the clip by line number, so it never cuts into a word.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any


CLIP_LEAD_SEC = 0.6
CLIP_TAIL_SEC = 0.8


def parse_timestamp(value: str) -> float:
    """Parse seconds ('75.5') or mm:ss / hh:mm:ss ('1:15.5') into float seconds."""
    value = value.strip()
    if ":" not in value:
        return float(value)
    parts = value.split(":")
    if len(parts) == 2:
        minutes, secs = parts
        return int(minutes) * 60 + float(secs)
    if len(parts) == 3:
        hours, minutes, secs = parts
        return int(hours) * 3600 + int(minutes) * 60 + float(secs)
    raise ValueError(f"Invalid timestamp format: {value!r}")


def slugify(value: str) -> str:
    cleaned = re.sub(r"[^\w\s-]", "", value.lower()).strip()
    return re.sub(r"[-\s]+", "-", cleaned) or "clip"


def download_audio(query_or_url: str, out_path: Path) -> Path:
    """Download best audio as MP3 using yt-dlp."""
    if importlib.util.find_spec("yt_dlp") is not None:
        yt_dlp_cmd = [sys.executable, "-m", "yt_dlp"]
    elif shutil.which("yt-dlp") is not None:
        yt_dlp_cmd = ["yt-dlp"]
    else:
        raise RuntimeError(
            "yt-dlp is not installed. Install it with `pip install yt-dlp` "
            "or pass a local audio file with `--file path/to/audio.mp3`."
        )
    if shutil.which("ffmpeg") is None:
        raise RuntimeError("ffmpeg is required on PATH.")

    target = query_or_url
    if not re.match(r"^https?://", query_or_url, re.IGNORECASE):
        target = f"ytsearch1:{query_or_url} official audio"

    out_path.parent.mkdir(parents=True, exist_ok=True)
    stem = out_path.with_suffix("")
    cmd = [
        *yt_dlp_cmd,
        "-x",
        "--audio-format",
        "mp3",
        "--audio-quality",
        "0",
        "--no-playlist",
        "-o",
        f"{stem}.%(ext)s",
        target,
    ]
    subprocess.run(cmd, check=True)
    mp3_path = stem.with_suffix(".mp3")
    if not mp3_path.exists():
        raise FileNotFoundError(f"Expected downloaded audio at {mp3_path}")
    return mp3_path


def trim_audio(
    src: Path,
    dst: Path,
    start: float | None = None,
    end: float | None = None,
) -> Path:
    """Trim src audio to [start, end] seconds using ffmpeg."""
    if shutil.which("ffmpeg") is None:
        raise RuntimeError("ffmpeg is required on PATH.")
    if not src.exists():
        raise FileNotFoundError(f"Audio file not found: {src}")

    dst.parent.mkdir(parents=True, exist_ok=True)
    cmd = ["ffmpeg", "-y"]
    if start is not None:
        cmd += ["-ss", str(start)]
    if end is not None:
        cmd += ["-to", str(end)]
    cmd += ["-i", str(src), "-vn", "-c:a", "libmp3lame", "-q:a", "2", str(dst)]
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    return dst


def line_range_times(lyrics_path: Path, value: str) -> tuple[float, float]:
    """Turn a 1-based line range such as '27-42' into clip start and end seconds."""
    data = json.loads(lyrics_path.read_text(encoding="utf-8"))
    lines = data["lines"]
    if not data.get("aligned"):
        raise ValueError("--lines needs lyrics from align_lyrics.py, whose times match the audio.")
    match = re.fullmatch(r"(\d+)-(\d+)", value.strip())
    first, last = (int(n) for n in match.groups()) if match else (0, 0)
    if not 1 <= first <= last <= len(lines):
        raise ValueError(f"--lines must look like 1-{len(lines)}, got {value!r}.")

    # Leave some air on both sides without catching the neighbouring lines
    start, end = lines[first - 1]["start_sec"], lines[last - 1]["end_sec"]
    before = lines[first - 2]["end_sec"] if first > 1 else 0.0
    after = lines[last]["start_sec"] if last < len(lines) else data["duration_sec"]
    return (
        round(max(start - CLIP_LEAD_SEC, min(before, start)), 3),
        round(min(end + CLIP_TAIL_SEC, max(after, end)), 3),
    )


def slice_lyrics_json(
    lyrics_path: Path,
    out_path: Path,
    start: float | None = None,
    end: float | None = None,
) -> dict[str, Any]:
    """Filter lyrics lines to [start, end] and shift timestamps so clip starts at 0.0s."""
    data = json.loads(lyrics_path.read_text(encoding="utf-8"))
    offset = start or 0.0
    new_lines: list[dict[str, Any]] = []

    for line in data.get("lines", []):
        l_start = line.get("start_sec")
        l_end = line.get("end_sec")
        if l_start is None:
            continue
        if start is not None and (l_end is not None and l_end <= start):
            continue
        if end is not None and l_start >= end:
            continue

        adj_start = round(max(0.0, l_start - offset), 3)
        if l_end is not None:
            capped_end = min(l_end, end) if end is not None else l_end
            adj_end: float | None = round(max(adj_start, capped_end - offset), 3)
        else:
            adj_end = None

        new_line = {
            "index": len(new_lines),
            "start_sec": adj_start,
            "end_sec": adj_end,
            "text": line["text"],
        }
        if line.get("words"):
            new_line["words"] = [
                {
                    "text": word["text"],
                    "letters": [None if t is None else round(t - offset, 3) for t in word["letters"]],
                    "end_sec": round(word["end_sec"] - offset, 3),
                    **({"audio_syls": word["audio_syls"]} if word.get("audio_syls") is not None else {}),
                }
                for word in line["words"]
            ]
        new_lines.append(new_line)

    clip_end = end if end is not None else data.get("duration_sec")
    clipped = {
        **data,
        "clip_start_sec": offset,
        "clip_end_sec": end,
        "duration_sec": round(clip_end - offset, 3) if clip_end is not None else None,
        "lines": new_lines,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(clipped, indent=2, ensure_ascii=False), encoding="utf-8")
    return clipped


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Step 1b: Fetch/trim audio and optional lyrics JSON to a verse clip."
    )
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--file", type=Path, help="Local audio file (.mp3, .wav, .m4a)")
    source.add_argument("--query", help="YouTube URL or search query (requires yt-dlp)")

    parser.add_argument("--start", help="Clip start time (e.g. 1:15 or 75.5)")
    parser.add_argument("--end", help="Clip end time (e.g. 2:05 or 125)")
    parser.add_argument("--lines", help="Clip by lyric line numbers, e.g. 27-42 (aligned lyrics)")
    parser.add_argument("--lyrics", type=Path, help="Step 1 lyrics JSON to slice to the same clip")
    parser.add_argument("--out", type=Path, help="Output audio path (default: audio/<name>.mp3)")
    args = parser.parse_args()

    if args.lines and (args.start or args.end or not args.lyrics):
        parser.error("--lines needs --lyrics and replaces --start/--end.")
    start_sec = parse_timestamp(args.start) if args.start else None
    end_sec = parse_timestamp(args.end) if args.end else None
    if start_sec is not None and end_sec is not None and end_sec <= start_sec:
        parser.error("--end must be greater than --start.")

    try:
        if args.lines:
            start_sec, end_sec = line_range_times(args.lyrics, args.lines)
        if args.file:
            src_audio = args.file
            default_stem = slugify(src_audio.stem.removesuffix("_full"))
        else:
            default_stem = slugify(args.query)
            full_path = Path("audio") / f"{default_stem}_full.mp3"
            src_audio = download_audio(args.query, full_path)

        out_audio = args.out or (Path("audio") / f"{default_stem}_clip.mp3")
        if start_sec is not None or end_sec is not None:
            trim_audio(src_audio, out_audio, start=start_sec, end=end_sec)
            print(f"Saved trimmed audio -> {out_audio}")
        elif args.file and args.out:
            trim_audio(src_audio, out_audio)
            print(f"Copied audio -> {out_audio}")
        else:
            print(f"Audio ready -> {src_audio}")

        if args.lyrics:
            lyrics_out = args.lyrics.with_name(f"{args.lyrics.stem}_clip.json")
            clipped = slice_lyrics_json(args.lyrics, lyrics_out, start=start_sec, end=end_sec)
            print(f"Saved {len(clipped['lines'])} clipped lines -> {lyrics_out}")
    except (RuntimeError, ValueError, FileNotFoundError, subprocess.CalledProcessError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
