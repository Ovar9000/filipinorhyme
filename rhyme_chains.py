"""Find multisyllabic rhymes: stretches of syllables that echo an earlier stretch.

Unlike rhyme_families.py, this ignores words. It slides every line along the lines
around it and looks for runs where the vowels agree syllable by syllable, so

    hu-wag-kang-ma-ta-kot-mag-ka-ma-li
    hu-wag-kang-mas-ya-dong-mag-ma-da-li

is one ten-syllable rhyme. Agreement is measured in bits of surprise: matching a
rare sound counts for more than matching the 'a' that fills half of all Tagalog.
"""

from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass

from audio_rhyme import acoustic_rarity_bits, rime_sim, vowel_sim
from rhyme_families import CODA_FAMILY, VOWEL_CLASS, Syllable, Word, coda_match

MIN_SYLLABLES = 3
MIN_BITS = 9.0
MIN_NEW_BITS = 4.5  # must come from different syllables: repeating a phrase is not rhyme
AUDIO_CHAIN_VOWEL = 0.71
AUDIO_CHAIN_END_RIME = 0.72


@dataclass(frozen=True)
class Sound:
    """What a syllable sounds like, ignoring how it starts."""

    vowel: str  # a, i (also e), u (also o)
    ending: str  # open, stop, nasal, glide, hiss or liquid


@dataclass
class Chain:
    """Two runs of the same length that rhyme syllable by syllable."""

    first: list[Syllable]
    second: list[Syllable]
    bits: float


@dataclass
class _Unit:
    syllable: Syllable
    sound: Sound
    text: str
    ends_word: bool


def sound_of(syl: Syllable) -> Sound:
    if syl.audio is not None and (syl.audio.v_conf >= 0.55 or not syl.vowel):
        ending = syl.audio.heard_coda if syl.audio.c_conf >= 0.50 else _text_ending(syl.coda)
        return Sound(syl.audio.heard_vowel, ending)
    return Sound(VOWEL_CLASS.get(syl.vowel, syl.vowel), _text_ending(syl.coda))


def _text_ending(raw_coda: str) -> str:
    coda = raw_coda.rstrip("h")
    if not coda:
        return "open"
    if coda.endswith("ng"):
        return "nasal"
    return {"y": "glide", "w": "glide", "": "stop"}.get(
        CODA_FAMILY.get(coda[-1], ""), CODA_FAMILY.get(coda[-1], "stop")
    )


def _units(words: list[Word], texts: dict[Syllable, str]) -> list[_Unit]:
    units = []
    for word in words:
        voiced = [s for s in word.syllables if s.vowel]
        for syl in voiced:
            units.append(_Unit(syl, sound_of(syl), texts[syl], syl is voiced[-1]))
    return units


class _Surprise:
    """Bits gained when two syllables agree, from how common each sound is in the song."""

    def __init__(self, lines: list[list[_Unit]]) -> None:
        all_units = [u for line in lines for u in line]
        sounds = [u.sound for u in all_units]
        self.total = len(sounds) + 10
        self.sounds = Counter(sounds)
        self.vowels = Counter(s.vowel for s in sounds)
        # Precompute continuous acoustic rarity bits whenever audio embeddings are present
        aud_units = [u for u in all_units if u.syllable.audio is not None]
        self.r_bits: dict[Syllable, float] = {}
        self.v_bits: dict[Syllable, float] = {}
        if aud_units:
            rb, vb = acoustic_rarity_bits([u.syllable.audio for u in aud_units])  # type: ignore[misc]
            for u, r_val, v_val in zip(aud_units, rb, vb):
                self.r_bits[u.syllable] = float(r_val)
                self.v_bits[u.syllable] = float(v_val)

    def matches(self, a: _Unit, b: _Unit) -> bool:
        if a.syllable.audio is not None and b.syllable.audio is not None:
            return max(
                vowel_sim(a.syllable.audio, b.syllable.audio),
                rime_sim(a.syllable.audio, b.syllable.audio),
            ) >= AUDIO_CHAIN_VOWEL
        return a.sound.vowel == b.sound.vowel

    def ends_match(self, a: _Unit, b: _Unit) -> bool:
        if a.syllable.audio is not None and b.syllable.audio is not None:
            return rime_sim(a.syllable.audio, b.syllable.audio) >= AUDIO_CHAIN_END_RIME
        return True

    def __call__(self, a: _Unit, b: _Unit) -> float:
        if a.syllable.audio is not None and b.syllable.audio is not None:
            rs = rime_sim(a.syllable.audio, b.syllable.audio)
            rb = 0.5 * (self.r_bits[a.syllable] + self.r_bits[b.syllable])
            vb = 0.5 * (self.v_bits[a.syllable] + self.v_bits[b.syllable])
            if rs >= 0.80:
                return rb
            if rs >= 0.66:
                return vb
            return vb * 0.6

        vowel = math.log2(self.total / (self.vowels[a.sound.vowel] + 1))
        if a.sound == b.sound:
            return math.log2(self.total / (self.sounds[a.sound] + 1))
        # Same vowel, different ending: worth the vowel, less if the endings clash
        loose = coda_match(a.syllable.coda, b.syllable.coda) > 0
        return vowel if loose else vowel * 0.6


def _runs(a: list[_Unit], b: list[_Unit], same_line: bool, bits: _Surprise) -> list[Chain]:
    """All rhyming runs between two lines, longest-scoring first, without overlaps."""
    found: list[tuple[float, int, int, int]] = []
    for shift in range(-(len(a) - 1), len(b)):
        if same_line and shift <= 0:
            continue
        i = max(0, -shift)
        while i < len(a) and i + shift < len(b):
            start = i
            while i < len(a) and i + shift < len(b) and bits.matches(a[i], b[i + shift]):
                i += 1
            end = i
            # A rhyme is heard where words end, so drop what hangs over
            while end > start and not (
                a[end - 1].ends_word
                and b[end - 1 + shift].ends_word
                and bits.ends_match(a[end - 1], b[end - 1 + shift])
            ):
                end -= 1
            if same_line:
                end = min(end, start + shift)  # the two runs must not overlap
            length = end - start
            if (
                length >= MIN_SYLLABLES
                and a[end - 1].ends_word
                and b[end - 1 + shift].ends_word
                and bits.ends_match(a[end - 1], b[end - 1 + shift])
            ):
                pairs = [(a[k], b[k + shift]) for k in range(start, end)]
                gained = [bits(x, y) for x, y in pairs]
                new = sum(g for g, (x, y) in zip(gained, pairs) if x.text != y.text)
                if sum(gained) >= MIN_BITS and new >= MIN_NEW_BITS:
                    found.append((sum(gained), start, start + shift, length))
            i = max(i, start) + 1

    chains = []
    used_a: set[int] = set()
    used_b: set[int] = set()
    for score, i, j, length in sorted(found, reverse=True):
        span_a, span_b = set(range(i, i + length)), set(range(j, j + length))
        if span_a & used_a or span_b & used_b:
            continue
        used_a |= span_a
        used_b |= span_b
        chains.append(
            Chain(
                [u.syllable for u in a[i : i + length]],
                [u.syllable for u in b[j : j + length]],
                score,
            )
        )
    return chains


def find_chains(
    lines: list[list[Word]], texts: dict[Syllable, str], window: int = 4
) -> list[Chain]:
    """Multisyllabic rhymes between lines at most `window` apart, strongest first."""
    units = [_units(words, texts) for words in lines]
    bits = _Surprise(units)
    chains = []
    for later in range(len(units)):
        for earlier in range(max(0, later - window), later + 1):
            chains += _runs(units[earlier], units[later], earlier == later, bits)
    return sorted(chains, key=lambda c: -c.bits)
