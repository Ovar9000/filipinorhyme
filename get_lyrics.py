"""Step 1 of the Filipino Rap Rhyme-Highlight pipeline: fetch & structure lyrics.

Uses LRCLIB (https://lrclib.net) — free, no API key required — to fetch
plain and timestamp-synced (LRC) lyrics and save them as pipeline-ready JSON.

LRCLIB matches words exactly and holds many uploads of the same song, so this
retries misspelled queries with looser ones, then ranks every result by how well
it matches the request, the audio length, and the other uploads.
"""

from __future__ import annotations

import argparse
import html
import json
import re
import subprocess
import sys
import unicodedata
import urllib.error
import urllib.parse
import urllib.request
from collections import Counter
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any

LRCLIB_BASE = "https://lrclib.net/api"
USER_AGENT = "raprhyme/0.1 (Filipino rap rhyme-highlight pipeline)"
MIN_MATCH = 0.7  # below this, a result is probably a different song
MAX_FALLBACK_SEARCHES = 8
# Versions whose lyrics or timing differ from the studio track
ALT_VERSION_RE = re.compile(
    r"\b(live|remix|karaoke|instrumental|cover|acoustic|sped|slowed|reverb|nightcore|wish)\b"
)
FEAT_RE = re.compile(r"[\(\[]?\b(?:feat|ft|featuring|with)\b\.?.*$", re.IGNORECASE)
# Lines that are labels rather than lyrics: "[Chorus]", "(Verse 2)", "♪"
LABEL_RE = re.compile(
    r"^[\[\(]?\s*(?:intro|outro|verse|chorus|koro|hook|bridge|refrain|interlude|pre-chorus|"
    r"instrumental|repeat)\b[^\]\)]{0,30}[\]\):]?$|^\[[^\]]*\]$|^[\W_]+$",
    re.IGNORECASE,
)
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


def _words(text: str) -> list[str]:
    """Lowercase words without accents: 'Gloc-9 "Upuan"' -> ['gloc', '9', 'upuan']."""
    plain = unicodedata.normalize("NFKD", text.lower())
    plain = "".join(ch for ch in plain if not unicodedata.combining(ch))
    return re.findall(r"[a-z]+|\d+", plain.replace("'", ""))


def _best_ratio(word: str, others: list[str]) -> float:
    # Also compare with joined neighbours, so 'taolang' matches 'tao lang'
    others = others + [a + b for a, b in zip(others, others[1:])]
    best = max((SequenceMatcher(None, word, o).ratio() for o in others), default=0.0)
    return best if best >= 0.6 else 0.0  # less similar than that is another word


def match_score(wanted: str, record: dict[str, Any]) -> float:
    """How well a result's artist and title match the request, 0..1, typos allowed."""
    artist = _words(record.get("artistName") or "")
    track = _words(FEAT_RE.sub("", record.get("trackName") or ""))
    query = _words(wanted)
    if not query or not track:
        return 0.0
    found = sum(_best_ratio(w, artist + track) for w in query) / len(query)
    # Title words nobody asked for suggest another song ('Tao Lang Ako')
    expected = sum(_best_ratio(w, query + artist) for w in track) / len(track)
    return 0.75 * found + 0.25 * expected


def _lyric_words(record: dict[str, Any]) -> Counter[str]:
    text = LRC_TAG_RE.sub("", record.get("syncedLyrics") or record.get("plainLyrics") or "")
    return Counter(_words(text))


def _overlap(a: Counter[str], b: Counter[str]) -> float:
    total = max(sum(a.values()), sum(b.values()))
    return sum((a & b).values()) / total if total else 0.0


def rank_candidates(
    candidates: list[dict[str, Any]], wanted: str, duration: float | None = None
) -> list[dict[str, Any]]:
    """Sort results best first, adding `_match` (0..1) and `_score` to each."""
    usable = [c for c in candidates if c.get("syncedLyrics") or c.get("plainLyrics")]
    for cand in usable:
        cand["_match"] = match_score(wanted, cand)
    words = [_lyric_words(c) for c in usable]
    same_song = [i for i, c in enumerate(usable) if c["_match"] >= MIN_MATCH]
    asked_for_alt = bool(ALT_VERSION_RE.search(wanted.lower()))

    for i, cand in enumerate(usable):
        # Uploads that agree with the others are unlikely to have missing verses
        peers = [_overlap(words[i], words[j]) for j in same_song if j != i]
        agreement = sum(peers) / len(peers) if peers else 0.5
        score = 3.0 * cand["_match"] + agreement
        score += 0.5 if cand.get("syncedLyrics") else 0.0
        if ALT_VERSION_RE.search((cand.get("trackName") or "").lower()) and not asked_for_alt:
            score -= 0.5
        if duration and cand.get("duration"):
            score -= min(1.0, abs(cand["duration"] - duration) / 15.0)
        cand["_score"] = score
    return sorted(usable, key=lambda c: c["_score"], reverse=True)


def _looser_queries(wanted: str) -> list[str]:
    """Variants for when the exact words find nothing: 'gloc9' -> 'gloc 9', one word fewer."""
    words = _words(wanted)
    variants = [" ".join(words)]
    if len(words) > 1:
        # Dropping a word skips the misspelled one; ranking then uses the full request
        variants += [" ".join(words[:i] + words[i + 1 :]) for i in reversed(range(len(words)))]
    variants += sorted((w for w in words if len(w) > 3), key=len, reverse=True)
    return [v for v in dict.fromkeys(variants) if v and v != wanted.lower()]


def find_lyrics(
    query: str | None = None,
    artist: str | None = None,
    track: str | None = None,
    duration: float | None = None,
) -> list[dict[str, Any]]:
    """Search LRCLIB, loosening the query if needed, and return ranked results."""
    wanted = " ".join(part for part in (query, artist, track) if part)
    found: dict[Any, dict[str, Any]] = {}

    def add(results: list[dict[str, Any]]) -> bool:
        found.update({r["id"]: r for r in results})
        return any(
            match_score(wanted, r) >= MIN_MATCH and (r.get("syncedLyrics") or r.get("plainLyrics"))
            for r in results
        )

    if not add(search_lrclib(query=query, artist=artist, track=track)):
        for variant in _looser_queries(wanted)[:MAX_FALLBACK_SEARCHES]:
            if add(search_lrclib(query=variant)):
                break
    return rank_candidates(list(found.values()), wanted, duration)


def audio_duration(path: Path) -> float:
    cmd = ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0"]
    out = subprocess.run([*cmd, str(path)], check=True, capture_output=True, text=True).stdout
    return float(out)


def clean_line(text: str) -> str:
    """Tidy one lyric line; returns '' for labels such as '[Chorus]'."""
    text = re.sub(r"<\d+:\d+(?:\.\d+)?>", "", html.unescape(text))  # word-level LRC tags
    text = text.replace("\u2019", "'").replace("\u2018", "'")
    text = re.sub(r"\s+", " ", text).strip()
    return "" if LABEL_RE.match(text) else text


def parse_lrc(synced_lyrics: str, duration_sec: float | None = None) -> list[dict[str, Any]]:
    """Parse LRC text into sorted line dicts with start_sec and end_sec."""
    entries: list[tuple[float, str]] = []
    for raw_line in synced_lyrics.splitlines():
        tags = list(LRC_TAG_RE.finditer(raw_line))
        if not tags:
            continue
        text = clean_line(LRC_TAG_RE.sub("", raw_line))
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
        text = clean_line(raw_line)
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
        help="List matching candidates, best first, and exit without saving",
    )
    parser.add_argument(
        "--audio",
        type=Path,
        help="Your audio file: prefer the lyrics version with the same length",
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
        duration = audio_duration(args.audio) if args.audio else None
    except (OSError, ValueError, subprocess.CalledProcessError):
        parser.error(f"Cannot read audio file: {args.audio}")

    try:
        candidates = find_lyrics(args.query, args.artist, args.track, duration)
    except (urllib.error.URLError, TimeoutError) as exc:
        print(f"Network error contacting LRCLIB: {exc}", file=sys.stderr)
        return 1

    if not candidates:
        print("No matching tracks found on LRCLIB.", file=sys.stderr)
        return 1

    def describe(i: int) -> str:
        item = candidates[i]
        kind = "synced" if item.get("syncedLyrics") else "plain"
        return (
            f"[{i}] {item['_match']:4.0%}  {item.get('artistName')} - {item.get('trackName')} "
            f"({item.get('duration') or '?'}s, {kind})"
        )

    if args.list:
        for i in range(len(candidates)):
            print(describe(i))
        return 0

    if args.pick is not None:
        if not 0 <= args.pick < len(candidates):
            parser.error(f"--pick {args.pick} is out of range (0 to {len(candidates) - 1}).")
        chosen = candidates[args.pick]
    else:
        chosen = candidates[0]
        if chosen["_match"] < MIN_MATCH:
            print("No confident match. Closest results:", file=sys.stderr)
            for i in range(min(5, len(candidates))):
                print(f"  {describe(i)}", file=sys.stderr)
            print("Re-run with --pick N to use one of these.", file=sys.stderr)
            return 1
    print(f"Using: {chosen.get('artistName')} - {chosen.get('trackName')}")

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
