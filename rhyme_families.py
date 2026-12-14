"""Find which phrases rhyme with each other, the way a Filipino listener hears it.

A rhyme here is a phrase tail, not a word: 'huwag kang' rhymes with 'humakbang' and
'hanggang' although it spans two words. Sounds are compared by the rules of Tagalog
*tugma*: e/i and o/u count as the same vowel, and final consonants rhyme when they
belong to the same family (b-d-g-k-p-t, m-n-ng, ...) even if they differ.

1. Every word ending becomes a candidate tail, plus content word + enclitic pairs
   such as 'wag kang' and 'alalay lang'.
2. Each pair of tails within a few lines of each other gets a similarity score.
3. Tails are merged into families, strongest rhymes first, as long as the members
   rhyme with each other on average. That keeps one loose match from chaining
   unrelated sounds together.
"""

from __future__ import annotations

import heapq
from collections import defaultdict
from collections.abc import Iterator
from dataclasses import dataclass, field
from typing import Any

from audio_rhyme import AudioSyl, rime_sim, vowel_sim

VOWEL_CLASS = {"e": "i", "o": "u"}
CODA_FAMILY = {
    **dict.fromkeys("bdgkptcqfvj", "stop"),
    **dict.fromkeys("mn", "nasal"),
    **dict.fromkeys("szx", "hiss"),
    **dict.fromkeys("lr", "liquid"),
    "y": "y",
    "w": "w",
}
HARD = {"stop", "hiss"}  # 'malakas' in traditional tugma; the rest are 'mahina'

# One-syllable words that lean on the word before them, so together they can carry
# a rhyme. Linkers such as 'ang' and 'sa' lean on the next word and do not.
ENCLITICS = {
    "kang", "lang", "pang", "bang", "kong", "mong", "tong", "yang", "yong",
    "din", "rin", "daw", "raw", "man",
}  # fmt: skip
FUNCTION_WORDS = ENCLITICS | {
    "na", "ng", "nang", "sa", "ang", "mga", "si", "ni", "ko", "mo", "ka", "ba", "pa", "nga",
    "ay", "at", "o", "kay", "yan", "yon", "yun", "yung", "to", "kung", "di", "may",
    "pag", "kapag", "no'ng", "na'ng", "ba't", "sya", "nya", "ho", "po", "sina", "nina", "e",
    "the", "a", "an", "in", "on", "of", "and", "is", "it", "for", "with", "but",
    "my", "me", "you", "your", "i", "im", "i'm", "we", "he", "she", "they", "so",
    "ah", "eh", "oh", "uh", "uy", "hey", "yeah", "ya", "yo",
}  # fmt: skip
PREFIXES = {"mag", "nag", "pag", "taga", "maka", "naka", "i", "ika", "pang", "mang"}

MAX_TAIL = 5  # syllables
MIN_RHYME = 1.5
COUPLET_LINES = 2
COUPLET_BONUS = 0.5
LOOSE_MIDLINE_PENALTY = 0.3
ENCLITIC_PENALTY = 0.3

# Audio-first cosine thresholds (empirically calibrated on unseen val artists: F1=0.926 rime, F1=0.955 vowel)
AUDIO_RIME_REJECT = 0.62
AUDIO_RIME_LOOSE = 0.70
AUDIO_RIME_FAMILY = 0.80
AUDIO_RIME_EXACT = 0.90
AUDIO_MULTI_VOWEL = 0.70


@dataclass(frozen=True)
class Syllable:
    line: int
    token: int
    index: int  # within its word
    vowel: str
    coda: str
    audio: AudioSyl | None = field(default=None, compare=False, hash=False)


@dataclass
class Word:
    text: str  # lowercase
    syllables: list[Syllable]
    joined: str = ""  # what separates it from the previous word: "", " ", "-" or "," ...
    ends_line: bool = False


@dataclass
class Tail:
    """A rhyming candidate: syllables listed from the last one backwards."""

    syllables: list[Syllable]
    label: str
    ends_line: bool
    crosses_words: bool = False
    needs_multi: bool = False  # too weak to rhyme on one syllable
    length: int = 0  # syllables that really rhyme, filled in at the end

    @property
    def line(self) -> int:
        return self.syllables[0].line

    @property
    def position(self) -> tuple[int, int, int]:
        last = self.syllables[0]
        return last.line, last.token, last.index


@dataclass
class _Cluster:
    tails: list[int]
    links: dict[int, tuple[float, int]] = field(default_factory=dict)  # other -> (sum, count)


def _vowel(syl: Syllable) -> str:
    return VOWEL_CLASS.get(syl.vowel, syl.vowel)


def _coda_family(coda: str) -> str:
    return "nasal" if coda.endswith("ng") else CODA_FAMILY.get(coda[-1], "")


def coda_match(a: str, b: str) -> float:
    """1 = same sound, 0.8 = same family, 0.4 = loose, 0 = none."""
    a, b = (c.rstrip("h") for c in (a, b))
    if a == b:
        return 1.0
    if not a or not b:
        return 0.0
    fam_a, fam_b = (_coda_family(c) for c in (a, b))
    if fam_a and fam_a == fam_b:
        return 0.8
    return 0.4 if (fam_a in HARD) == (fam_b in HARD) else 0.0


def _audio_coda_score(sim: float) -> float:
    """Map spoken rime cosine similarity onto the 0..1.18 coda-match scale.

    Calibrated so true spoken family rhymes (>=0.80) clear MIN_RHYME=1.5 even across
    non-adjacent bars (0.6 + 0.92 = 1.52), while non-rhymes (<0.62) return 0.
    """
    if sim >= AUDIO_RIME_EXACT:
        return 1.06 + 0.12 * min(1.0, (sim - AUDIO_RIME_EXACT) / 0.08)
    if sim >= AUDIO_RIME_FAMILY:
        return 0.92 + 0.14 * (sim - AUDIO_RIME_FAMILY) / (AUDIO_RIME_EXACT - AUDIO_RIME_FAMILY)
    if sim >= AUDIO_RIME_LOOSE:
        return 0.45 + 0.47 * (sim - AUDIO_RIME_LOOSE) / (AUDIO_RIME_FAMILY - AUDIO_RIME_LOOSE)
    if sim >= AUDIO_RIME_REJECT:
        return 0.45 * (sim - AUDIO_RIME_REJECT) / (AUDIO_RIME_LOOSE - AUDIO_RIME_REJECT)
    return 0.0


def _audio_similarity(a: Tail, b: Tail) -> tuple[float, int]:
    """Audio-first tail similarity: hears bent vowels, English loans, and delivery emphasis."""
    last_a, last_b = a.syllables[0], b.syllables[0]
    aud_a, aud_b = last_a.audio, last_b.audio
    assert aud_a is not None and aud_b is not None

    r0 = rime_sim(aud_a, aud_b)
    if r0 < AUDIO_RIME_REJECT:
        return 0.0, 0

    length = 1
    for x, y in zip(a.syllables[1:], b.syllables[1:]):
        if x.audio is not None and y.audio is not None:
            if max(vowel_sim(x.audio, y.audio), rime_sim(x.audio, y.audio)) < AUDIO_MULTI_VOWEL:
                break
        elif _vowel(x) != _vowel(y):
            break
        length += 1

    final = _audio_coda_score(r0)
    counted = length
    # Guard against common monotone 'a-a-a' vowel stretches when the ending itself is loose
    if final < 0.4 and all(
        (x.audio.heard_vowel if x.audio is not None else _vowel(x)) == "a"
        for x in a.syllables[:length]
    ):
        counted = min(length, 2)

    score = 0.6 * counted + final
    if length >= 2:
        x1, y1 = a.syllables[1], b.syllables[1]
        if x1.audio is not None and y1.audio is not None:
            score += 0.2 * max(0.0, rime_sim(x1.audio, y1.audio))
        else:
            score += 0.2 * coda_match(x1.coda, y1.coda)
    elif a.needs_multi or b.needs_multi:
        return 0.0, 0
    elif aud_a.heard_coda == "open" and aud_b.heard_coda == "open":
        # Open lone syllables are common mid-line; keep strong delivered open line-endings!
        if not (a.ends_line and b.ends_line and r0 >= AUDIO_RIME_EXACT):
            score -= 0.55

    if a.ends_line and b.ends_line and 0 < abs(a.line - b.line) <= COUPLET_LINES and r0 >= AUDIO_RIME_LOOSE:
        score += COUPLET_BONUS
    elif not (a.ends_line or b.ends_line) and r0 < AUDIO_RIME_FAMILY and length < 3:
        score -= LOOSE_MIDLINE_PENALTY

    # Damp swallowed / whispered filler syllables so audible delivery pops cleanly
    if min(aud_a.prominence, aud_b.prominence) < -1.15 and not (a.ends_line and b.ends_line):
        score -= 0.25

    return score, length


def similarity(a: Tail, b: Tail) -> tuple[float, int]:
    """How strongly two tails rhyme, and over how many syllables."""
    if a.syllables[0].audio is not None and b.syllables[0].audio is not None:
        return _audio_similarity(a, b)

    length = 0
    for x, y in zip(a.syllables, b.syllables):
        if _vowel(x) != _vowel(y):
            break
        length += 1
    if length == 0:
        return 0.0, 0

    last_a, last_b = a.syllables[0], b.syllables[0]
    final = coda_match(last_a.coda, last_b.coda)
    counted = length
    if final == 0 and all(_vowel(x) == "a" for x in a.syllables[:length]):
        counted = min(length, 2)  # 'a-a-a' is too common in Tagalog to mean anything alone
    score = 0.6 * counted + final
    if length >= 2:
        score += 0.2 * coda_match(a.syllables[1].coda, b.syllables[1].coda)
    elif a.needs_multi or b.needs_multi:
        return 0.0, 0
    elif not last_a.coda.rstrip("h"):
        score -= 0.6  # a lone open vowel is everywhere in Tagalog: not a rhyme by itself
    if a.ends_line and b.ends_line and 0 < abs(a.line - b.line) <= COUPLET_LINES and final >= 0.4:
        score += COUPLET_BONUS
    elif not (a.ends_line or b.ends_line) and final < 0.8 and length < 3:
        score -= LOOSE_MIDLINE_PENALTY  # nobody hears a faint rhyme buried in two lines
    return score, length


def _backwards(words: list[Word], at: int) -> Iterator[Syllable]:
    yield from reversed(words[at].syllables)


def _candidate_tails(words: list[Word]) -> list[Tail]:
    """Rhyming candidates of one line."""
    tails = []
    for i, word in enumerate(words):
        if not word.syllables or not word.syllables[-1].vowel:
            continue
        prev = words[i - 1] if i else None
        attached = prev is not None and word.joined in (" ", "-") and bool(prev.syllables)
        function = word.text in FUNCTION_WORDS
        next_hyphen = i + 1 < len(words) and words[i + 1].joined == "-"
        if next_hyphen and word.text in PREFIXES:
            continue  # 'mag-' belongs to the word after it

        syllables = list(_backwards(words, i))
        label = word.text
        crosses = False
        if function:
            leans = (
                attached
                and len(syllables) == 1
                and prev.text not in FUNCTION_WORDS
                and (word.text in ENCLITICS or word.ends_line)
            )
            if leans:
                syllables += _backwards(words, i - 1)
                label, crosses = f"{prev.text} {word.text}", True
            elif not word.ends_line:
                continue
        elif attached and (word.joined == "-" or (len(syllables) == 1 and prev.text in FUNCTION_WORDS)):
            # 'pag-asa', 'mag-rap', "sa 'kin": the short word in front is part of the sound
            if len(prev.syllables) == 1 or word.joined == "-":
                syllables += _backwards(words, i - 1)
                label = f"{prev.text}{word.joined}{word.text}"
        tails.append(
            Tail(
                syllables=[s for s in syllables if s.vowel][:MAX_TAIL],
                label=label,
                ends_line=word.ends_line,
                crosses_words=crosses,
                needs_multi=function,
            )
        )
    return tails


def _potential(tail: Tail, others: list[Tail]) -> float:
    """How well a tail would rhyme with its surroundings."""
    best: dict[str, float] = {}
    for other in others:
        if other.label != tail.label:
            best[other.label] = max(best.get(other.label, 0.0), similarity(tail, other)[0])
    top = sorted(best.values(), reverse=True)[:2]
    strength = sum(s for s in top if s >= MIN_RHYME)
    return strength - (ENCLITIC_PENALTY if tail.crosses_words else 0.0)


def _resolve_overlaps(tails: list[Tail], window: int) -> list[Tail]:
    """'huwag' and 'huwag kang' share syllables: keep whichever rhymes better here."""
    dropped: set[int] = set()
    by_line: dict[int, list[Tail]] = defaultdict(list)
    for tail in tails:
        by_line[tail.line].append(tail)
    owner = {tail.position: i for i, tail in enumerate(tails)}
    for i, tail in enumerate(tails):
        if not tail.crosses_words:
            continue
        last_word = tail.syllables[1]
        inner = owner.get((last_word.line, last_word.token, last_word.index))
        if inner is None:
            continue
        near = [
            other
            for line in range(tail.line - window, tail.line + window + 1)
            for other in by_line.get(line, [])
            if other is not tail and other is not tails[inner]
        ]
        keep_phrase = _potential(tail, near) > _potential(tails[inner], near)
        dropped.add(inner if keep_phrase else i)
    return [t for i, t in enumerate(tails) if i not in dropped]


def _cluster(tails: list[Tail], window: int) -> list[list[Tail]]:
    """Average-linkage clustering over pairs that are close enough to be heard together."""
    clusters: dict[int, _Cluster] = {i: _Cluster([i]) for i in range(len(tails))}
    heap: list[tuple[float, int, int]] = []
    for i, a in enumerate(tails):
        for j in range(i + 1, len(tails)):
            b = tails[j]
            if b.line - a.line > window:
                break
            score = similarity(a, b)[0]
            clusters[i].links[j] = clusters[j].links[i] = (score, 1)
            if score >= MIN_RHYME:
                heapq.heappush(heap, (-score, i, j))

    next_id = len(tails)
    while heap:
        _, i, j = heapq.heappop(heap)
        if i not in clusters or j not in clusters:
            continue  # one side has been merged since
        a, b = clusters.pop(i), clusters.pop(j)
        merged = _Cluster(a.tails + b.tails)
        for other in (a.links.keys() | b.links.keys()) - {i, j}:
            (sum_a, n_a), (sum_b, n_b) = a.links.get(other, (0.0, 0)), b.links.get(other, (0.0, 0))
            link = (sum_a + sum_b, n_a + n_b)
            merged.links[other] = link
            links = clusters[other].links
            links.pop(i, None)
            links.pop(j, None)
            links[next_id] = link
            average = link[0] / link[1]
            if average >= MIN_RHYME:
                heapq.heappush(heap, (-average, other, next_id))
        clusters[next_id] = merged
        next_id += 1
    return [[tails[i] for i in sorted(c.tails)] for c in clusters.values()]


def find_families(lines: list[list[Word]], window: int = 6) -> list[list[Tail]]:
    """Group the rhyming tails of a song. Families are ordered by first appearance."""
    tails = [tail for words in lines for tail in _candidate_tails(words) if tail.syllables]
    tails = _resolve_overlaps(tails, window)

    families = []
    for family in _cluster(tails, window):
        for tail in family:
            tail.length = max(
                (
                    length
                    for other in family
                    if other.label != tail.label and abs(other.line - tail.line) <= window
                    for score, length in [similarity(tail, other)]
                    if score >= MIN_RHYME
                ),
                default=0,
            )
        rhyming = [t for t in family if t.length]
        # Saying the same word again is repetition, not rhyme
        if len({t.label for t in rhyming}) >= 2:
            families.append(rhyming)
    return sorted(families, key=lambda f: f[0].position)
