"""Extract millisecond-accurate syllable & sub-syllable (onset / vowel / coda / rime)
spans from forced-aligned lyrics JSONs, plus clean Tagalog acoustic anchor labels.

Key principle:
  - Every aligned syllable gets exact (start_sec, vowel_start_sec, rime_start_sec, end_sec)
    derived from MMS_FA per-letter timestamps.
  - Only unambiguous, well-aligned Tagalog syllables are flagged `is_clean_anchor=True`
    for supervised contrastive metric learning. English loanwords, slang, and ambiguous
    spellings are retained with `is_clean_anchor=False` so audio models can be evaluated
    on real delivery/cross-lingual generalization without label noise.
"""

from __future__ import annotations

import json
import re
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from typing import Any

VOWELS = set("aeiou")
TOKEN_RE = re.compile(r"([A-Za-zÀ-ÿ0-9']+)|([^A-Za-zÀ-ÿ0-9']+)")

# Known Tagalog contractions & irregular spellings -> phonetic spelling for span/anchor labeling
SPECIAL_WORDS = {
    "ng": "nang",
    "mga": "manga",
    "sya": "siya",
    "nya": "niya",
    "nyo": "niyo",
    "dyan": "diyan",
    "tyan": "tiyan",
    "pwede": "puwede",
    "swerte": "suwerte",
    "syempre": "siyempre",
    "kya": "kaya",
    "bat": "bat",
    "ba't": "bat",
    "wag": "wag",
    "'wag": "wag",
    "di": "di",
    "'di": "di",
    "to": "to",
    "'to": "to",
    "yung": "yung",
    "'yung": "yung",
    "yun": "yun",
    "'yun": "yun",
    "yan": "yan",
    "'yan": "yan",
    "yon": "yon",
    "'yon": "yon",
    "no'ng": "nong",
    "na'ng": "nang",
    "sa'kin": "sakin",
    "sa'yo": "sayo",
    "mayro'n": "meron",
}

# English words or letter patterns that strongly indicate non-Tagalog spelling rules
ENGLISH_CUE_RE = re.compile(
    r"[cfjqvxz]|th|sh|ch|wh|ph|ck|gh|kn|wr|oo|ee|ea|ou|ow$|aw$|ew$|tion$|sion$|ing$|ould$|ight$|ous$|ive$|ble$|ple$|tle$"
)
TAGALOG_OO_RE = re.compile(
    r"nood|loob|poot|poon|totoo|pook|tuod|buod|suot|luok|poong|doon|roon|noon|oo$|^oo'"
)
TAGALOG_FINAL_E_SUFFIXES = (
    "he", "ke", "le", "me", "ne", "pe", "re", "se", "te", "we", "ye", "be", "de", "ge", "ae", "oe", "ie", "ee",
)
# Common English silent-e words that look like CV-e
ENGLISH_SILENT_E = {
    "game", "name", "same", "fame", "came", "lame", "tame", "frame", "blame", "flame", "shame",
    "time", "rhyme", "crime", "prime", "line", "fine", "mine", "nine", "shine", "spine", "wine",
    "life", "wife", "knife", "like", "mike", "bike", "strike", "spike", "live", "give", "five",
    "drive", "vibe", "tribe", "side", "ride", "hide", "wide", "pride", "slide", "guide", "inside",
    "outside", "make", "take", "fake", "wake", "shake", "snake", "break", "cake", "lake", "sake",
    "late", "hate", "fate", "gate", "rate", "mate", "date", "state", "plate", "skate",
    "face", "race", "place", "space", "grace", "trace", "pace", "base", "case", "chase", "taste",
    "waste", "paste", "stage", "page", "rage", "cage", "age", "wage", "change", "range", "strange",
    "love", "above", "move", "prove", "groove", "smoke", "broke", "joke", "choke", "woke", "spoke",
    "hope", "dope", "cope", "rope", "scope", "slope", "note", "vote", "quote", "wrote", "zone",
    "bone", "tone", "phone", "alone", "stone", "throne", "clone", "home", "come", "some", "done",
    "none", "one", "gone", "more", "before", "store", "score", "floor", "door", "core", "ignore",
    "here", "there", "where", "care", "dare", "rare", "share", "stare", "square", "aware",
    "fire", "wire", "tire", "desire", "higher", "entire", "empire", "style", "smile", "while", "mile",
    "rule", "cool", "fool", "use", "fuse", "lose", "choose", "whose", "close", "rose", "nose", "pose",
    "those", "these", "please", "peace", "piece", "scene", "dream", "clean", "mean", "queen",
    "sample", "simple", "people", "couple", "double", "trouble", "hustle", "muscle", "battle", "bottle",
    "title", "little", "middle", "riddle", "circle", "purple", "humble", "rumble", "tumble", "stumble",
    "style", "freestyle", "verse", "curse", "worse", "nurse", "purse", "force", "course", "source",
    "sense", "tense", "hence", "fence", "dense", "prince", "since", "chance", "dance", "glance", "trance",
    "house", "mouse", "bounce", "voice", "choice", "noise", "juice", "sauce", "cause", "pause",
    "leave", "believe", "achieve", "receive", "breathe", "freeze", "breeze", "squeeze", "cheese",
    "true", "blue", "clue", "glue", "due", "value", "issue", "continue", "rescue", "venue",
    "have", "save", "wave", "gave", "brave", "grave", "slave", "cave", "behave", "forgive",
    "write", "white", "bite", "kite", "site", "quite", "spite", "invite", "excite", "ignite",
    "blade", "fade", "made", "paid", "shade", "trade", "grade", "upgrade", "parade", "grenade",
    "code", "mode", "road", "load", "node", "episode", "explode", "chrome", "dome", "syndrome",
    "tube", "cube", "rude", "dude", "mood", "attitude", "gratitude", "solitude", "magnitude",
    "pure", "sure", "cure", "secure", "mature", "future", "nature", "culture", "picture", "pressure",
    "measure", "treasure", "pleasure", "leisure", "feature", "creature", "teacher", "preacher",
    "maybe", "babe", "dude", "mate", "fake", "real", "type", "hype", "pipe", "wipe", "swipe", "stripe",
}

VOWEL_CLASS = {"a": "a", "e": "i", "i": "i", "o": "u", "u": "u"}
CODA_FAMILY_MAP = {
    "": "open",
    **dict.fromkeys("bdgkptcqfvj", "stop"),
    **dict.fromkeys("mn", "nasal"),
    **dict.fromkeys("szx", "hiss"),
    **dict.fromkeys("lr", "liquid"),
    "y": "y_glide",
    "w": "w_glide",
}
HARD_FAMILIES = {"stop", "hiss"}


def fold(text: str) -> str:
    return "".join(unicodedata.normalize("NFD", ch)[0] for ch in text.lower())


def coda_family(coda: str) -> str:
    c = coda.rstrip("h")
    if not c:
        return "open"
    if c.endswith("ng"):
        return "nasal"
    return CODA_FAMILY_MAP.get(c[-1], "stop")


def is_likely_tagalog(word: str) -> bool:
    """Conservative check: True only when spelling follows shallow Tagalog orthography."""
    w = fold(word).strip("'")
    if not w or not w.isalpha():
        return False
    if w in ENGLISH_SILENT_E:
        return False
    if w in SPECIAL_WORDS:
        return True
    if ENGLISH_CUE_RE.search(w) and not TAGALOG_OO_RE.search(w):
        return False
    return True


def syllabify_with_offsets(word: str) -> list[dict[str, Any]]:
    """Syllabify a word while tracking exact character ranges for onset, vowel, and coda."""
    lower = fold(word)
    tagalog = is_likely_tagalog(word)
    split_oo = bool(TAGALOG_OO_RE.search(lower))
    nuclei: list[tuple[int, int, str]] = []

    i = 0
    while i < len(lower):
        ch = lower[i]
        # Only drop trailing 'e' on known/likely English words (not Tagalog 'bumiyahe', 'lalake', 'pare')
        if (
            ch == "e"
            and i == len(lower) - 1
            and len(lower) > 3
            and any(c in VOWELS for c in lower[:-1])
            and not lower.endswith(("ee", "ie", "ye", "ae", "oe"))
            and not tagalog
        ):
            i += 1
            continue
        # 'y' as vowel in English loans ('baby', 'my', 'fly')
        if (
            ch == "y"
            and i > 0
            and lower[i - 1] not in VOWELS
            and lower[i - 1] != "'"
            and (i + 1 == len(lower) or lower[i + 1] not in VOWELS)
        ):
            is_ay = not nuclei and i + 1 == len(lower)
            nuclei.append((i, i + 1, "ay" if is_ay else "i"))
            i += 1
            continue
        if ch in VOWELS:
            start = i
            v_char = ch
            if i + 1 < len(lower) and lower[i + 1] in VOWELS:
                pair = lower[i : i + 2]
                if not tagalog:
                    # English vowel digraphs
                    if pair == "ou" or (pair == "oo" and not split_oo):
                        v_char = "u"
                        i += 1
                    elif pair in {"ee", "ea", "ie"}:
                        v_char = "i"
                        i += 1
                    elif pair == "ai":
                        v_char = "a"
                        i += 1
                else:
                    # In Tagalog, adjacent vowels are hiatus (ka-in, ba-it, ma-no-od, ba-ba-e)
                    # EXCEPT loan digraphs handled above when not tagalog
                    pass
            nuclei.append((start, i + 1, v_char))
        i += 1

    if not nuclei:
        # Handle vowel-less Tagalog contractions ('ng', 'mga')
        if lower == "ng":
            return [{
                "text": word, "char_start": 0, "char_end": len(word),
                "v_start": 0, "v_end": 1, "onset": "n", "vowel": "a", "coda": "ng",
            }]
        if lower == "mga":
            return [{
                "text": word, "char_start": 0, "char_end": len(word),
                "v_start": 1, "v_end": len(word), "onset": "ng", "vowel": "a", "coda": "",
            }]
        return [{
            "text": word, "char_start": 0, "char_end": len(word),
            "v_start": 0, "v_end": len(word), "onset": "", "vowel": "", "coda": "",
        }]

    splits = [0]
    for idx in range(len(nuclei) - 1):
        _, end1, _ = nuclei[idx]
        start2, _, _ = nuclei[idx + 1]
        cons = lower[end1:start2]
        if len(cons) <= 1 or cons in {"ng", "ts", "sh", "ch", "th", "ph"}:
            cut = end1
        elif cons.startswith("ng") and len(cons) > 2:
            cut = end1 + 2
        else:
            cut = end1 + 1
        splits.append(cut)
    splits.append(len(word))

    out = []
    for idx, (v_start, v_end, v_char) in enumerate(nuclei):
        s_start, s_end = splits[idx], splits[idx + 1]
        onset = re.sub(r"[^a-z]", "", lower[s_start:v_start])
        coda = re.sub(r"[^a-z]", "", lower[v_end:s_end])
        coda = re.sub(r"ck$", "k", coda)
        if v_char == "ay":
            v_char, coda = "a", "y"
        out.append({
            "text": word[s_start:s_end],
            "char_start": s_start,
            "char_end": s_end,
            "v_start": v_start,
            "v_end": v_end,
            "onset": onset,
            "vowel": v_char,
            "coda": coda,
        })
    return out


@dataclass
class SyllableRecord:
    song_slug: str
    artist_group: str
    split: str
    line_idx: int
    word_idx: int
    syl_idx: int
    word_text: str
    syl_text: str
    ends_word: bool
    ends_line: bool
    line_conf: float
    # Acoustic time boundaries (seconds)
    start_sec: float
    vowel_start_sec: float
    vowel_end_sec: float
    end_sec: float
    # Phonological annotations (for clean Tagalog anchor supervision & evaluation)
    onset: str
    vowel_5: str
    vowel_3: str
    coda: str
    coda_fam: str
    is_tagalog: bool
    is_clean_anchor: bool

    @property
    def dur_sec(self) -> float:
        return max(0.0, self.end_sec - self.start_sec)

    @property
    def rime_label(self) -> str:
        return f"{self.vowel_3}_{self.coda_fam}"

    @property
    def fine_rime_label(self) -> str:
        return f"{self.vowel_3}_{self.coda.rstrip('h')}"


def _char_time(letters: list[float | None], idx: int, fallback: float) -> float:
    for k in range(idx, len(letters)):
        if letters[k] is not None:
            return float(letters[k])
    for k in range(min(idx, len(letters) - 1), -1, -1):
        if letters[k] is not None:
            return float(letters[k])
    return fallback


def extract_song_syllables(
    aligned_payload: dict[str, Any],
    song_slug: str,
    artist_group: str = "",
    split: str = "test",
) -> list[SyllableRecord]:
    """Extract all timed syllables with exact onset/vowel/coda spans from an aligned song."""
    records: list[SyllableRecord] = []
    for line_idx, line in enumerate(aligned_payload.get("lines", [])):
        words = line.get("words", [])
        if not words:
            continue
        conf = float(line.get("confidence", 1.0))
        for word_idx, w in enumerate(words):
            wtext = w["text"]
            letters = w.get("letters", [])
            w_end = w.get("end_sec")
            if w_end is None or not any(t is not None for t in letters):
                continue
            w_start = next(float(t) for t in letters if t is not None)
            w_end = max(float(w_end), w_start + 0.02)
            syls = syllabify_with_offsets(wtext)
            tagalog = is_likely_tagalog(wtext)
            is_last_word = word_idx == len(words) - 1

            for s_idx, s in enumerate(syls):
                if not s["vowel"]:
                    continue
                t0 = _char_time(letters, s["char_start"], w_start)
                if s["char_end"] < len(letters):
                    t1 = _char_time(letters, s["char_end"], w_end)
                else:
                    t1 = w_end
                # Ensure monotonic non-zero span
                t1 = max(t1, t0 + 0.02)
                tv0 = _char_time(letters, s["v_start"], t0)
                tv0 = max(t0, min(tv0, t1 - 0.01))
                tv1 = _char_time(letters, s["v_end"], t1) if s["v_end"] < s["char_end"] else t1
                tv1 = max(tv0 + 0.01, min(tv1, t1))

                dur = t1 - t0
                v5 = s["vowel"]
                v3 = VOWEL_CLASS.get(v5, v5)
                cfam = coda_family(s["coda"])
                # Clean anchor criteria: confident alignment, clear Tagalog word, sane spoken duration
                clean = (
                    tagalog
                    and conf >= 0.45
                    and 0.045 <= dur <= 0.70
                    and v5 in VOWELS
                    and len(s["coda"]) <= 2
                )
                records.append(
                    SyllableRecord(
                        song_slug=song_slug,
                        artist_group=artist_group,
                        split=split,
                        line_idx=line_idx,
                        word_idx=word_idx,
                        syl_idx=s_idx,
                        word_text=wtext,
                        syl_text=s["text"],
                        ends_word=(s_idx == len(syls) - 1),
                        ends_line=(is_last_word and s_idx == len(syls) - 1),
                        line_conf=conf,
                        start_sec=round(t0, 4),
                        vowel_start_sec=round(tv0, 4),
                        vowel_end_sec=round(tv1, 4),
                        end_sec=round(t1, 4),
                        onset=s["onset"],
                        vowel_5=v5,
                        vowel_3=v3,
                        coda=s["coda"],
                        coda_fam=cfam,
                        is_tagalog=tagalog,
                        is_clean_anchor=clean,
                    )
                )
    return records


def graded_rime_target(a: SyllableRecord, b: SyllableRecord) -> float:
    """Continuous ground-truth Tagalog *tugma* rime similarity in [0, 1] for clean anchors."""
    if a.vowel_3 != b.vowel_3:
        return 0.0
    ca, cb = a.coda.rstrip("h"), b.coda.rstrip("h")
    if ca == cb:
        return 1.0
    if not ca or not cb:
        return 0.15  # same vowel, open vs closed
    if a.coda_fam == b.coda_fam:
        return 0.85  # same tugma family (b/d/g/k/p/t, m/n/ng, l/r, s/z)
    if (a.coda_fam in HARD_FAMILIES) == (b.coda_fam in HARD_FAMILIES):
        # Compatible malakas/mahina, except glides (ay vs aw vs an) are less close
        if a.coda_fam in ("y_glide", "w_glide") or b.coda_fam in ("y_glide", "w_glide"):
            return 0.25
        return 0.45
    return 0.10


def load_corpus_syllables(manifest_path: Path, splits: set[str] | None = None) -> list[SyllableRecord]:
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    root = manifest_path.parent.parent
    all_recs: list[SyllableRecord] = []
    for entry in manifest:
        if splits and entry["split"] not in splits:
            continue
        aligned = json.loads((root / entry["aligned_path"]).read_text(encoding="utf-8"))
        all_recs.extend(
            extract_song_syllables(aligned, entry["slug"], entry["artist_group"], entry["split"])
        )
    return all_recs
