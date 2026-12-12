"""Step 1 of the Filipino Rap Rhyme-Highlight pipeline: fetch & structure lyrics.

Uses LRCLIB (https://lrclib.net) — free, no API key required — to fetch
plain and timestamp-synced (LRC) lyrics and save them as pipeline-ready JSON.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

LRCLIB_BASE = "https://lrclib.net/api"
USER_AGENT = "raprhyme/0.1 (Filipino rap rhyme-highlight pipeline)"
LRC_TAG_RE = re.compile(r"\[(\d{1,2}):(\d{2})(?:\.(\d{1,3}))?\]")


def _request_json(url: str) -> Any:
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=15) as resp:
        return json.loads(resp.read().decode("utf-8"))


def search_lrclib(
    query: str | None = None,
    artist: str | None = None,
    track: str | None = None,
) -> list[dict[str, Any]]:
    """Search LRCLIB for matching tracks."""
    params: dict[str, str] = {}
    if query:
        params["q"] = query
    if artist:
        params["artist_name"] = artist
    if track:
        params["track_name"] = track
    if not params:
        raise ValueError("Provide either query or artist/track.")

    url = f"{LRCLIB_BASE}/search?{urllib.parse.urlencode(params)}"
    results = _request_json(url)
    return results if isinstance(results, list) else []


def parse_lrc(synced_lyrics: str, duration_sec: float | None = None) -> list[dict[str, Any]]:
    """Parse LRC text into sorted line dicts with start_sec and end_sec."""
    entries: list[tuple[float, str]] = []
    for raw_line in synced_lyrics.splitlines():
        tags = list(LRC_TAG_RE.finditer(raw_line))
        if not tags:
            continue
        text = LRC_TAG_RE.sub("", raw_line).strip()
        if not text:
            continue
        for match in tags:
            minutes = int(match.group(1))
            seconds = int(match.group(2))
            frac_str = match.group(3) or "0"
            frac = int(frac_str) / (10 ** len(frac_str))
            timestamp = round(minutes * 60 + seconds + frac, 3)
            entries.append((timestamp, text))

    entries.sort(key=lambda item: item[0])

    lines: list[dict[str, Any]] = []
    for idx, (start, text) in enumerate(entries):
        if idx + 1 < len(entries):
            end: float | None = entries[idx + 1][0]
        elif duration_sec is not None and duration_sec > start:
            end = round(float(duration_sec), 3)
        else:
            end = None
        lines.append(
            {
                "index": idx,
                "start_sec": start,
                "end_sec": end,
                "text": text,
            }
        )
    return lines


def parse_plain(plain_lyrics: str) -> list[dict[str, Any]]:
    """Fallback parser when only unsynced plain lyrics are available."""
    lines: list[dict[str, Any]] = []
    for raw_line in plain_lyrics.splitlines():
        text = raw_line.strip()
        if not text:
            continue
        lines.append(
            {
                "index": len(lines),
                "start_sec": None,
                "end_sec": None,
                "text": text,
            }
        )
    return lines


def pick_best_candidate(
    candidates: list[dict[str, Any]],
    pick: int | None = None,
) -> dict[str, Any]:
    """Select either a user-chosen candidate index or the best synced match."""
    if not candidates:
        raise LookupError("No lyrics found on LRCLIB.")

    if pick is not None:
        if pick < 0 or pick >= len(candidates):
            raise IndexError(f"--pick {pick} out of range (0..{len(candidates) - 1}).")
        return candidates[pick]

    # Prefer entries with syncedLyrics, then plainLyrics.
    for item in candidates:
        if item.get("syncedLyrics"):
            return item
    for item in candidates:
        if item.get("plainLyrics"):
            return item
    raise LookupError("Candidates found, but none contain lyrics.")


def build_lyrics_payload(record: dict[str, Any]) -> dict[str, Any]:
    """Normalize an LRCLIB record into the pipeline's Step 1 JSON schema."""
    duration = record.get("duration")
    synced = record.get("syncedLyrics") or ""
    plain = record.get("plainLyrics") or ""

    if synced:
        lines = parse_lrc(synced, duration_sec=duration)
    else:
        lines = parse_plain(plain)

    return {
        "track": record.get("trackName") or "",
        "artist": record.get("artistName") or "",
        "album": record.get("albumName") or "",
        "duration_sec": duration,
        "has_timestamps": bool(synced),
        "source": "lrclib",
        "lrclib_id": record.get("id"),
        "lines": lines,
        "plain_lyrics": plain,
        "synced_lyrics": synced,
    }


def slugify(value: str) -> str:
    cleaned = re.sub(r"[^\w\s-]", "", value.lower()).strip()
    return re.sub(r"[-\s]+", "-", cleaned) or "untitled"


def fetch_lyrics(
    query: str | None = None,
    artist: str | None = None,
    track: str | None = None,
    pick: int | None = None,
) -> dict[str, Any]:
    """Search LRCLIB and return the normalized Step 1 lyrics payload."""
    candidates = search_lrclib(query=query, artist=artist, track=track)
    chosen = pick_best_candidate(candidates, pick=pick)
    return build_lyrics_payload(chosen)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Step 1: Fetch Filipino rap lyrics (with timestamps when available)."
    )
    parser.add_argument("query", nargs="?", help="Search query, e.g. 'Loonie Tao Lang'")
    parser.add_argument("--artist", help="Artist name")
    parser.add_argument("--track", help="Track title")
    parser.add_argument(
        "--list",
        action="store_true",
        help="List matching candidates and exit without saving",
    )
    parser.add_argument(
        "--pick",
        type=int,
        default=None,
        help="0-based candidate index from --list to download",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Output JSON path (default: lyrics/<artist>-<track>.json)",
    )
    args = parser.parse_args()

    if not args.query and not (args.artist or args.track):
        parser.error("Provide a search query or --artist / --track.")

    try:
        candidates = search_lrclib(query=args.query, artist=args.artist, track=args.track)
    except urllib.error.URLError as exc:
        print(f"Network error contacting LRCLIB: {exc}", file=sys.stderr)
        return 1

    if not candidates:
        print("No matching tracks found on LRCLIB.", file=sys.stderr)
        return 1

    if args.list:
        for i, item in enumerate(candidates):
            synced_flag = "synced" if item.get("syncedLyrics") else "plain"
            dur = item.get("duration") or "?"
            print(
                f"[{i}] {item.get('artistName')} - {item.get('trackName')} "
                f"({dur}s, {synced_flag})"
            )
        return 0

    chosen = pick_best_candidate(candidates, pick=args.pick)
    payload = build_lyrics_payload(chosen)

    out_path = args.out
    if out_path is None:
        filename = f"{slugify(payload['artist'])}-{slugify(payload['track'])}.json"
        out_path = Path("lyrics") / filename

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    print(
        f"Saved {len(payload['lines'])} lines "
        f"({'timestamped' if payload['has_timestamps'] else 'plain'}) -> {out_path}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
