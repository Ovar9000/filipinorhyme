"""Step 3: Syllable-level Filipino/Tagalog & Taglish rhyme-scheme detector.

Splits words into syllables, detects multi-syllable chains (2-3 syllable multis)
and strong single-syllable rhymes within a sliding bar window, and assigns
Highlighted-style colors per syllable.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import unicodedata
from collections import defaultdict
from pathlib import Path
from typing import Any

from timing import add_syllable_times

# Highlighted-inspired vivid/pastel palette (black text on colored boxes)
PALETTE = [
    "#A6E22E",  # lime green
    "#38BDF8",  # sky blue
    "#FB923C",  # orange
    "#C084FC",  # purple
    "#F472B6",  # pink
    "#FACC15",  # yellow
    "#2DD4BF",  # teal
    "#F87171",  # coral red
    "#818CF8",  # indigo
    "#4ADE80",  # mint green
    "#FBBF24",  # amber
    "#60A5FA",  # blue
]

STOPWORDS = {
    "na", "ng", "nang", "sa", "ang", "mga", "si", "ni", "ko", "mo", "ka", "ba",
    "pa", "bang", "kang", "pang", "tong", "yong", "ay", "at", "o", "kay", "din",
    "rin", "daw", "raw", "lang", "man", "yan", "yon", "to",
    "the", "a", "an", "in", "on", "of", "and", "is", "it", "for",
    "my", "me", "you", "your", "i", "im", "i'm", "we", "he", "she", "they",
    "ah", "eh", "oh", "uh", "ya", "yo",
}

TOKEN_RE = re.compile(r"([A-Za-zÀ-ÿ0-9']+)|([^A-Za-zÀ-ÿ0-9']+)")
VOWELS = set("aeiou")

# Tagalog words whose final 'e' is pronounced (English loans drop it: 'game').
SPOKEN_FINAL_E = {
    "ate", "bente", "kalye", "kape", "kase", "lalake", "mare", "pare", "pwede",
    "puwede", "sige", "siyempre", "syempre", "suwerte", "swerte", "tole", "pre",
}
# Tagalog 'oo' is two syllables ('ma-no-od'); English 'oo' is one ('good').
TAGALOG_OO_RE = re.compile(r"nood|loob|poot|poon|totoo|^[nrd]oon|^oo$|^oo'")

# How many lines apart two line endings may be and still count as a couplet
END_RHYME_REACH = 2


def _fold(word: str) -> str:
    """Lowercase and strip accents, keeping one character per input character."""
    return "".join(unicodedata.normalize("NFD", ch)[0] for ch in word.lower())


def syllabify_word(word: str) -> list[dict[str, str]]:
    """Split a Tagalog/Taglish word into syllables preserving exact text."""
    # Find vowel clusters (nuclei) in the original word
    lower = _fold(word)
    split_oo = bool(TAGALOG_OO_RE.search(lower))
    nuclei: list[tuple[int, int, str]] = []
    i = 0
    while i < len(lower):
        ch = lower[i]
        # Skip silent trailing 'e' in English loanwords (e.g., 'sample', 'game')
        if (
            ch == "e"
            and i == len(lower) - 1
            and len(lower) > 3
            and any(c in VOWELS for c in lower[:-1])
            and not lower.endswith(("ee", "ie", "ye", "ae"))
            and lower not in SPOKEN_FINAL_E
        ):
            i += 1
            continue
        # 'y' between/after consonants is a vowel in English loans ('baby', 'my')
        if (
            ch == "y"
            and i > 0
            and lower[i - 1] not in VOWELS
            and (i + 1 == len(lower) or lower[i + 1] not in VOWELS)
        ):
            # A word whose only vowel is a final 'y' sounds like Tagalog '-ay'
            is_ay = not nuclei and i + 1 == len(lower)
            nuclei.append((i, i + 1, "ay" if is_ay else "i"))
            i += 1
            continue
        if ch in VOWELS:
            start = i
            # Group diphthongs/digraphs like 'oo', 'ou', 'ea', 'ee', 'ie', 'ai'
            v_char = ch
            if i + 1 < len(lower) and lower[i + 1] in VOWELS:
                pair = lower[i : i + 2]
                if pair == "ou" or (pair == "oo" and not split_oo):
                    v_char = "u"
                    i += 1
                elif pair in {"ee", "ea", "ie"}:
                    v_char = "i"
                    i += 1
                elif pair in {"ai"}:
                    v_char = "a"
                    i += 1
            nuclei.append((start, i + 1, v_char))
        i += 1

    if not nuclei:
        return [{"text": word, "vowel": "", "coda": ""}]

    # Determine split boundaries between consecutive vowel nuclei
    splits = [0]
    for idx in range(len(nuclei) - 1):
        _, end1, _ = nuclei[idx]
        start2, _, _ = nuclei[idx + 1]
        cons = lower[end1:start2]
        if len(cons) == 0:
            cut = end1
        elif len(cons) == 1:
            cut = end1  # V-CV -> onset goes to next syllable
        elif cons in {"ng", "ts", "sh", "ch", "th", "ph"}:
            cut = end1  # Digraph onset goes to next syllable
        else:
            # VCCV -> split after first consonant (or digraph 'ng')
            if cons.startswith("ng") and len(cons) > 2:
                cut = end1 + 2
            else:
                cut = end1 + 1
        splits.append(cut)
    splits.append(len(word))

    syllables: list[dict[str, str]] = []
    for idx, (v_start, v_end, v_char) in enumerate(nuclei):
        s_start = splits[idx]
        s_end = splits[idx + 1]
        syl_text = word[s_start:s_end]
        coda = lower[v_end:s_end].strip("'")
        # Normalize common Tagalog/English codas
        coda = re.sub(r"ck$", "k", coda)
        if v_char == "ay":
            v_char, coda = "a", "y"
        syllables.append({"text": syl_text, "vowel": v_char, "coda": coda})
    return syllables


def _rgb(hex_color: str) -> tuple[int, int, int]:
    h = hex_color.lstrip("#")
    return int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)


def _color_distance(a: str, b: str) -> float:
    return sum((x - y) ** 2 for x, y in zip(_rgb(a), _rgb(b))) ** 0.5


def _pick_colors(groups: list[list[dict[str, Any]]], window_lines: int) -> list[str]:
    """Color groups so that rhymes on screen together are easy to tell apart."""
    colors: list[str] = []
    last_line: list[int] = []
    for grp in groups:
        first = grp[0]["line_idx"]
        # Colors of earlier groups that are still nearby, with their latest line
        nearby: dict[str, int] = {}
        for color, last in zip(colors, last_line):
            if last >= first - window_lines:
                nearby[color] = max(last, nearby.get(color, last))
        free = [c for c in PALETTE if c not in nearby]
        if not nearby:
            color = PALETTE[0]
        elif free:
            color = max(free, key=lambda c: min(_color_distance(c, n) for n in nearby))
        else:
            color = min(PALETTE, key=lambda c: nearby[c])
        colors.append(color)
        last_line.append(grp[-1]["line_idx"])
    return colors


def analyze_rhymes(
    payload: dict[str, Any],
    window_lines: int = 6,
) -> dict[str, Any]:
    """Detect syllable-level multi-rhymes and end rhymes across lines."""
    lines = payload.get("lines", [])

    tokenized_lines: list[list[dict[str, Any]]] = []
    # Flat list of syllable occurrences eligible for rhyme matching
    syl_occs: list[dict[str, Any]] = []

    for line_idx, line in enumerate(lines):
        text = line.get("text", "")
        tokens: list[dict[str, Any]] = []
        raw_parts = list(TOKEN_RE.finditer(text))
        word_positions = [i for i, m in enumerate(raw_parts) if m.group(1)]
        last_word_pos = word_positions[-1] if word_positions else -1

        for pos, match in enumerate(raw_parts):
            word_part = match.group(1)
            punct_part = match.group(2)
            if punct_part is not None:
                tokens.append({"text": punct_part, "is_word": False, "syllables": []})
                continue

            clean = word_part.lower().strip("'")
            is_line_end = pos == last_word_pos
            syls = syllabify_word(word_part)
            syl_dicts = [
                {
                    "text": s["text"],
                    "vowel": s["vowel"],
                    "coda": s["coda"],
                    "rhyme_group": None,
                    "color": None,
                }
                for s in syls
            ]
            tok_idx = len(tokens)
            tokens.append({"text": word_part, "is_word": True, "syllables": syl_dicts})

            is_stop = clean in STOPWORDS and not is_line_end
            for s_idx, s in enumerate(syl_dicts):
                if s["vowel"] and not is_stop:
                    syl_occs.append(
                        {
                            "line_idx": line_idx,
                            "tok_idx": tok_idx,
                            "syl_idx": s_idx,
                            "word": clean,
                            "vowel": s["vowel"],
                            "coda": s["coda"],
                            "is_word_end": s_idx == len(syl_dicts) - 1,
                            "is_line_end": is_line_end and s_idx == len(syl_dicts) - 1,
                            "group": None,
                        }
                    )
        tokenized_lines.append(tokens)

    groups: dict[int, list[dict[str, Any]]] = {}

    def add_group(members: list[dict[str, Any]]) -> None:
        group_id = len(groups)
        groups[group_id] = members
        for occ in members:
            occ["group"] = group_id

    def clusters(slices: list[list[dict[str, Any]]]) -> list[list[list[dict[str, Any]]]]:
        """Split matching slices into runs with no gap over `window_lines`.

        Runs that only repeat a single word are dropped: repetition is not rhyme.
        """
        slices = sorted(slices, key=lambda s: (s[0]["line_idx"], s[0]["tok_idx"], s[0]["syl_idx"]))
        runs: list[list[list[dict[str, Any]]]] = []
        for sl in slices:
            if runs and sl[0]["line_idx"] - runs[-1][-1][0]["line_idx"] <= window_lines:
                runs[-1].append(sl)
            else:
                runs.append([sl])
        return [run for run in runs if len({s[0]["word"] for s in run}) >= 2]

    word_syls: dict[tuple[int, int], list[dict[str, Any]]] = defaultdict(list)
    for occ in syl_occs:
        word_syls[(occ["line_idx"], occ["tok_idx"])].append(occ)

    # Passes 1-2: words whose last 3, then 2, syllables share the same vowels
    # ('ma-ta-lo' / 'ma-sya-do'). Each syllable position gets its own group.
    for n_syl in (3, 2):
        tails: dict[tuple[str, ...], list[list[dict[str, Any]]]] = defaultdict(list)
        for syls in word_syls.values():
            tail = syls[-n_syl:]
            if len(tail) == n_syl and all(o["group"] is None for o in tail):
                tails[tuple(o["vowel"] for o in tail)].append(tail)
        for slices in tails.values():
            for run in clusters(slices):
                for pos in range(n_syl):
                    add_group([s[pos] for s in run])

    # Pass 3: single syllables sharing vowel + coda ('-rap' / '-cap')
    singles: dict[tuple[str, str], list[list[dict[str, Any]]]] = defaultdict(list)
    for occ in syl_occs:
        if occ["group"] is None and (occ["coda"] or occ["is_line_end"]):
            singles[(occ["vowel"], occ["coda"])].append([occ])
    for slices in singles.values():
        for run in clusters(slices):
            add_group([s[0] for s in run])

    # Pass 4: the end rhyme of a couplet is the one listeners hear most, so give
    # nearby line endings one color even if earlier passes separated them. Exact
    # matches are merged; a leftover ending may also join on its vowel alone.
    endings = [occ for occ in syl_occs if occ["is_line_end"]]
    for i, occ in enumerate(endings):
        near = [
            prev
            for prev in reversed(endings[:i])
            if occ["line_idx"] - prev["line_idx"] <= END_RHYME_REACH
            and prev["vowel"] == occ["vowel"]
            and prev["word"] != occ["word"]
        ]
        exact = next((p for p in near if p["coda"] == occ["coda"]), None)
        loose = next((p for p in near if None in (p["group"], occ["group"])), None)
        match = exact or loose
        if match is None or (match["group"] is not None and match["group"] == occ["group"]):
            continue
        members = [
            o
            for end in (match, occ)
            for o in (groups.pop(end["group"]) if end["group"] is not None else [end])
        ]
        group_id = max(groups, default=-1) + 1
        groups[group_id] = members
        for o in members:
            o["group"] = group_id

    # Number groups by first appearance and color them
    color_groups = [
        sorted(g, key=lambda o: (o["line_idx"], o["tok_idx"], o["syl_idx"]))
        for g in groups.values()
    ]
    color_groups.sort(key=lambda g: (g[0]["line_idx"], g[0]["tok_idx"], g[0]["syl_idx"]))
    colors = _pick_colors(color_groups, window_lines)
    for group_id, (grp, color) in enumerate(zip(color_groups, colors)):
        for occ in grp:
            syl = tokenized_lines[occ["line_idx"]][occ["tok_idx"]]["syllables"][occ["syl_idx"]]
            syl["rhyme_group"] = group_id
            syl["color"] = color

    out_lines = [{**line, "tokens": tokens} for line, tokens in zip(lines, tokenized_lines)]
    add_syllable_times(out_lines)
    return {
        **payload,
        "rhyme_group_count": len(color_groups),
        "palette": PALETTE,
        "lines": out_lines,
    }


def _hex_to_ansi_bg(hex_color: str, text: str) -> str:
    r, g, b = _rgb(hex_color)
    return f"\033[48;2;{r};{g};{b};30m{text}\033[0m"


def print_preview(rhymes_payload: dict[str, Any], limit: int = 24) -> None:
    for line in rhymes_payload.get("lines", [])[:limit]:
        parts: list[str] = []
        for tok in line.get("tokens", []):
            if not tok.get("is_word"):
                parts.append(tok["text"])
            else:
                for syl in tok.get("syllables", []):
                    if syl.get("color"):
                        parts.append(_hex_to_ansi_bg(syl["color"], syl["text"]))
                    else:
                        parts.append(syl["text"])
        ts = line.get("start_sec")
        prefix = f"{ts:6.2f}s | " if ts is not None else "        | "
        print(prefix + "".join(parts))


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Step 3: Syllable-level Filipino rap rhyme detector."
    )
    parser.add_argument("lyrics_json", type=Path, help="Path to Step 1 lyrics JSON")
    parser.add_argument("--window", type=int, default=6, help="Line window for rhyme grouping")
    parser.add_argument("--out", type=Path, default=None, help="Output JSON path")
    parser.add_argument("--preview", type=int, default=24, help="Lines to preview in terminal")
    args = parser.parse_args()

    if not args.lyrics_json.exists():
        print(f"File not found: {args.lyrics_json}", file=sys.stderr)
        return 1

    payload = json.loads(args.lyrics_json.read_text(encoding="utf-8"))
    result = analyze_rhymes(payload, window_lines=args.window)

    out_path = args.out or args.lyrics_json.with_name(f"{args.lyrics_json.stem}_rhymes.json")
    out_path.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"Detected {result['rhyme_group_count']} syllable rhyme groups -> {out_path}")
    if args.preview > 0:
        print()
        print_preview(result, limit=args.preview)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
