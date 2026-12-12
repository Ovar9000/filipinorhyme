"""Step 3: Analyze the rhymes of a verse in several dimensions at once.

- Sound: every rhyming syllable is colored by what it sounds like. The hue is the
  vowel and the shade is the ending, so 'hang', 'gang' and 'kang' look identical,
  'wag' looks related, and 'li' looks different.
- Length: runs of syllables that echo an earlier run, across words (rhyme_chains.py).
- Position: end rhymes give each line a scheme letter; the rest are internal rhymes
  (rhyme_families.py).
- Wordplay: homophones, mosaic rhymes (one word against several) and verbs rhymed
  through their tense (rhyme_devices.py).
- Time: every syllable remembers which earlier ones it answers, so the video can
  light them up together.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import unicodedata
from pathlib import Path
from typing import Any

from rhyme_chains import Chain, Sound, find_chains, sound_of
from rhyme_devices import Device, find_devices
from rhyme_families import Syllable, Tail, Word, find_families
from timing import add_syllable_times

# One hue range per vowel, one shade per ending, all readable under black text:
# a = warm, i/e = blue to violet, o/u = green.
SOUND_COLORS = {
    Sound("a", "open"): "#FACC15",  # yellow: wala, madapa
    Sound("a", "nasal"): "#FB923C",  # orange: hanggang, alam
    Sound("a", "stop"): "#F87171",  # coral: huwag, lahat
    Sound("a", "glide"): "#F9A8D4",  # pink: buhay, araw
    Sound("a", "liquid"): "#FCD9A0",  # cream: kasal
    Sound("a", "hiss"): "#E8A15B",  # copper: gatas
    Sound("i", "open"): "#38BDF8",  # sky: mali, sabi
    Sound("i", "nasal"): "#A5A6FF",  # periwinkle: akin, aking
    Sound("i", "stop"): "#C084FC",  # violet: langit, gamit
    Sound("i", "glide"): "#93C5FD",  # pale blue: baliw
    Sound("i", "liquid"): "#7DD3FC",  # light sky: baril
    Sound("i", "hiss"): "#D8B4FE",  # lilac: labis
    Sound("u", "open"): "#4ADE80",  # green: gusto, puso
    Sound("u", "nasal"): "#C5E84A",  # lime: bulong, kahon
    Sound("u", "stop"): "#2DD4BF",  # teal: takot, sunod
    Sound("u", "glide"): "#99F6C8",  # mint: apoy
    Sound("u", "liquid"): "#86D9A0",  # sage: pastol
    Sound("u", "hiss"): "#5FD3D3",  # aqua: ayos
}
VOWEL_NAMES = {"a": "a", "i": "i/e", "u": "o/u"}

TOKEN_RE = re.compile(r"([A-Za-zÀ-ÿ0-9']+)|([^A-Za-zÀ-ÿ0-9']+)")
VOWELS = set("aeiou")
DEVICE_KINDS = ("homophone", "tense", "mosaic")  # rarest first: it wins when they overlap
CHAIN_WINDOW = 4  # multisyllabic rhymes are only heard a few lines apart

# Tagalog words whose final 'e' is pronounced (English loans drop it: 'game').
SPOKEN_FINAL_E = {
    "ate", "bente", "kalye", "kape", "kase", "lalake", "mare", "pare", "pwede",
    "puwede", "sige", "siyempre", "syempre", "suwerte", "swerte", "tole", "pre",
}
# Tagalog 'oo' is two syllables ('ma-no-od'); English 'oo' is one ('good').
TAGALOG_OO_RE = re.compile(r"nood|loob|poot|poon|totoo|^[nrd]oon|^oo$|^oo'")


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
            and lower[i - 1] != "'"  # "ako'y" ends in a glide, not a new syllable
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


def _scheme_letter(index: int) -> str:
    """0 -> A, 25 -> Z, 26 -> AA."""
    letters = ""
    index += 1
    while index:
        index, rest = divmod(index - 1, 26)
        letters = chr(65 + rest) + letters
    return letters


def _phrase(run: list[Syllable], texts: dict[Syllable, str]) -> str:
    """'hu-wag kang' from its syllables."""
    out = texts[run[0]]
    for before, syl in zip(run, run[1:]):
        same_word = (before.line, before.token) == (syl.line, syl.token)
        out += ("-" if same_word else " ") + texts[syl]
    return out


def _end_scheme(families: list[list[Tail]], line_count: int) -> list[str | None]:
    """A letter per line: lines whose endings rhyme share one. None = no end rhyme."""
    scheme: list[str | None] = [None] * line_count
    groups = [[t.line for t in family if t.ends_line] for family in families]
    groups = sorted((g for g in groups if len(g) >= 2), key=min)
    for index, group in enumerate(groups):
        for line in group:
            scheme[line] = _scheme_letter(index)
    return scheme


def _link(
    families: list[list[Tail]], chains: list[Chain], devices: list[Device]
) -> tuple[list[list[Syllable]], dict[Syllable, set[Syllable]]]:
    """Merge all kinds of rhyme into drawn phrases, and link syllables to what they answer."""
    runs: list[list[Syllable]] = []
    answers: dict[Syllable, set[Syllable]] = {}
    for family in families:
        previous: Tail | None = None
        for tail in family:
            run = tail.syllables[: tail.length]  # last syllable first
            runs.append(run[::-1])
            if previous is not None:
                for syl, earlier in zip(run, previous.syllables[: previous.length]):
                    answers.setdefault(syl, set()).add(earlier)
            previous = tail
    for pair in [*chains, *devices]:
        runs += [pair.first, pair.second]
        # One verb in two tenses may differ in length: line the endings up
        for syl, earlier in zip(reversed(pair.second), reversed(pair.first)):
            answers.setdefault(syl, set()).add(earlier)

    # Runs that share a syllable become one phrase
    phrases: list[list[Syllable]] = []
    for run in sorted(runs, key=lambda r: (r[0].line, r[0].token, r[0].index)):
        if phrases and set(phrases[-1]) & set(run):
            known = set(phrases[-1])
            phrases[-1] += [s for s in run if s not in known]
        else:
            phrases.append(list(run))
    return phrases, answers


def analyze_rhymes(payload: dict[str, Any], window_lines: int = 6) -> dict[str, Any]:
    """Add syllables, colors and rhyme links to every line, plus a summary per dimension."""
    lines = payload.get("lines", [])
    tokenized: list[list[dict[str, Any]]] = []
    words_by_line: list[list[Word]] = []
    texts: dict[Syllable, str] = {}

    for line_idx, line in enumerate(lines):
        tokens: list[dict[str, Any]] = []
        words: list[Word] = []
        separator = ""
        for match in TOKEN_RE.finditer(line.get("text", "")):
            text = match.group()
            if match.group(1) is None:
                tokens.append({"text": text, "is_word": False, "syllables": []})
                separator = text if text in (" ", "-") else ","
                continue
            syllables = [
                {**syl, "rhyme_span": None, "color": None, "answers": [], "device": None}
                for syl in syllabify_word(text)
            ]
            spoken = [
                Syllable(line_idx, len(tokens), i, syl["vowel"], syl["coda"])
                for i, syl in enumerate(syllables)
            ]
            texts.update({s: syl["text"].lower() for s, syl in zip(spoken, syllables)})
            words.append(Word(text=_fold(text).strip("'"), syllables=spoken, joined=separator))
            tokens.append({"text": text, "is_word": True, "syllables": syllables})
        if words:
            words[-1].ends_line = True
        tokenized.append(tokens)
        words_by_line.append(words)

    families = find_families(words_by_line, window_lines)
    chains = find_chains(words_by_line, texts, min(window_lines, CHAIN_WINDOW))
    devices = find_devices(words_by_line, texts, families)
    phrases, answers = _link(families, chains, devices)

    def entry(syl: Syllable) -> dict[str, Any]:
        return tokenized[syl.line][syl.token]["syllables"][syl.index]

    sounds: dict[Sound, dict[str, None]] = {}
    for span, phrase in enumerate(phrases):
        for syl in phrase:
            sound = sound_of(syl)
            entry(syl).update(rhyme_span=span, color=SOUND_COLORS[sound])
            sounds.setdefault(sound, {})[texts[syl]] = None
    for syl, earlier in answers.items():
        entry(syl)["answers"] = sorted([s.line, s.token, s.index] for s in earlier)

    for kind in reversed(DEVICE_KINDS):
        for device in devices:
            if device.kind == kind:
                for syl in device.first + device.second:
                    entry(syl)["device"] = kind

    scheme = _end_scheme(families, len(lines))
    out_lines = [
        {**line, "tokens": tokens, "end_rhyme": letter}
        for line, tokens, letter in zip(lines, tokenized, scheme)
    ]
    add_syllable_times(out_lines)

    def labels(tails: list[Tail]) -> list[str]:
        return list(dict.fromkeys(t.label for t in tails))

    total = sum(len(tok["syllables"]) for tokens in tokenized for tok in tokens)
    return {
        **payload,
        "rhymes": {
            "end_scheme": scheme,
            "families": [
                {
                    "phrases": labels(family),
                    "end": sum(t.ends_line for t in family),
                    "internal": sum(not t.ends_line for t in family),
                }
                for family in families
            ],
            "multis": [
                {
                    "syllables": len(c.first),
                    "strength": round(c.bits, 1),
                    "lines": [c.first[0].line + 1, c.second[0].line + 1],
                    "phrases": [_phrase(c.first, texts), _phrase(c.second, texts)],
                }
                for c in chains
            ],
            "wordplay": [
                {
                    "kind": d.kind,
                    "lines": [d.first[0].line + 1, d.second[0].line + 1],
                    "phrases": [_phrase(d.first, texts), _phrase(d.second, texts)],
                    "note": d.note,
                    "lands_on": [d.second[-1].line, d.second[-1].token, d.second[-1].index],
                }
                for d in devices
            ],
            "sounds": [
                {
                    "vowel": VOWEL_NAMES[sound.vowel],
                    "ending": sound.ending,
                    "color": color,
                    "syllables": list(sounds[sound]),
                }
                for sound, color in SOUND_COLORS.items()
                if sound in sounds
            ],
            "density": round(sum(len(p) for p in phrases) / total, 3) if total else 0.0,
        },
        "lines": out_lines,
    }


def _hex_to_ansi_bg(hex_color: str, text: str) -> str:
    r, g, b = _rgb(hex_color)
    return f"\033[48;2;{r};{g};{b};30m{text}\033[0m"


def print_report(payload: dict[str, Any], limit: int = 24) -> None:
    """Print the verse in color, then each dimension of its rhymes."""
    rhymes = payload["rhymes"]
    for line in payload["lines"][:limit]:
        parts = [
            _hex_to_ansi_bg(part["color"], part["text"]) if part.get("color") else part["text"]
            for tok in line["tokens"]
            for part in (tok["syllables"] or [tok])
        ]
        print(f" {line['end_rhyme'] or '-':>2} | " + "".join(parts))

    print(f"\nRhyme density: {rhymes['density']:.0%} of syllables")
    print("\nSound (hue = vowel, shade = ending)")
    for s in rhymes["sounds"]:
        swatch = _hex_to_ansi_bg(s["color"], "    ")
        print(f"  {swatch} {s['vowel']:<3} {s['ending']:<6} {', '.join(s['syllables'][:12])}")
    print("\nLength (multisyllabic rhymes, strongest first)")
    for m in rhymes["multis"][:15]:
        first, second = m["phrases"]
        print(f"  {m['syllables']:2d} syllables, lines {m['lines'][0]} and {m['lines'][1]}")
        print(f"      {first}\n      {second}")
    for kind, title in (
        ("homophone", "Homophones (same sound, other words or a possible double meaning)"),
        ("mosaic", "Mosaic rhymes (one word against several)"),
        ("tense", "Tense rhymes (verbs rhymed through their conjugation)"),
    ):
        hits = [w for w in rhymes["wordplay"] if w["kind"] == kind]
        print(f"\n{title}: {len(hits) or 'none'}")
        for w in hits[:15]:
            where = "-".join(str(n) for n in dict.fromkeys(w["lines"]))
            print(f"  line {where:<6} {' ~ '.join(w['phrases'])}  ({w['note']})")
    print("\nPosition (end / internal)")
    for f in rhymes["families"]:
        print(f"  {f['end']:2d} / {f['internal']:<2d}  {', '.join(f['phrases'])}")


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Step 3: Find and color the rhyme families of a Filipino rap."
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

    if args.preview > 0:
        print_report(result, limit=args.preview)
        print()
    print(f"Saved rhyme analysis -> {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
