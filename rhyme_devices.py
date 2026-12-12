"""Find the wordplay that a plain vowel match cannot see.

- Homophone: the same sound made of different words ('kulang' / 'ku lang'), or a word
  with two meanings coming back in another form ('suka' vinegar / 'naisuka' vomited).
- Mosaic: one word rhymed with several ('hanggang' / 'huwag kang').
- Tense: verbs rhymed through their conjugation, either different verbs in the same
  tense ('tutulungan, tutulugan, tututukan') or one verb in two tenses
  ('madapa' / 'madadapa').
"""

from __future__ import annotations

import math
import re
from collections import Counter, defaultdict
from dataclasses import dataclass

from rhyme_chains import Sound, sound_of
from rhyme_families import (
    FUNCTION_WORDS,
    Syllable,
    Tail,
    Word,
    coda_match,
    similarity,
)
from tagalog_verbs import VerbForm, bare_root, read_verb

MEANING_LINES = 8  # punchlines may take a while to come back
HOMOPHONE_LINES = 3
MOSAIC_LINES = 3
TENSE_LINES = 2
MIN_MOSAIC = 9.0  # bits
MIN_WHOLE_MOSAIC = 7.0
MIN_MELODY = 4  # syllables
VOICELESS = str.maketrans("dgbz", "tkps")
MAX_MOSAIC = 6  # syllables

# Roots whose spelling hides two unrelated meanings
TWO_MEANINGS = {
    "baba": ("chin", "go down"),
    "baka": ("cow", "maybe"),
    "bata": ("child", "endure"),
    "bukas": ("tomorrow", "open"),
    "gabi": ("night", "taro"),
    "hamon": ("ham", "challenge"),
    "hapon": ("afternoon", "Japanese"),
    "kaya": ("so", "able to"),
    "kita": ("see, earnings", "I to you"),
    "labi": ("lips", "remains"),
    "lamang": ("only", "ahead"),
    "ligaw": ("lost", "court someone"),
    "paso": ("flowerpot", "burn"),
    "pala": ("shovel", "it turns out"),
    "pito": ("seven", "whistle"),
    "puno": ("tree", "full"),
    "sama": ("go along", "bad"),
    "sawa": ("python", "fed up"),
    "saya": ("skirt", "joy"),
    "suka": ("vinegar", "vomit"),
    "tala": ("star", "record"),
    "tayo": ("we", "stand"),
    "tubo": ("pipe", "profit, grow"),
    "upo": ("gourd", "sit"),
}
ENGLISH_HOMOPHONES = [
    {"rap", "wrap"}, {"right", "write"}, {"know", "no"}, {"knew", "new"}, {"hear", "here"},
    {"one", "won"}, {"sun", "son"}, {"sea", "see"}, {"peace", "piece"}, {"whole", "hole"},
    {"break", "brake"}, {"steel", "steal"}, {"weak", "week"}, {"wait", "weight"},
    {"soul", "sole"}, {"die", "dye"}, {"cash", "cache"}, {"cents", "sense", "scents"},
    {"night", "knight"}, {"mic", "mike"}, {"pain", "pane"}, {"male", "mail"},
    {"great", "grate"}, {"road", "rode"}, {"flower", "flour"},
]  # fmt: skip
# Derived words: 'pagkabata' is still 'bata'
AFFIX_RE = re.compile(r"(na|ma|ka|pa|pag|nag|mag|pang|mang|nang|taga|tag|in|um|an|i|ni|si|pinaka|maka|naka|pagka|nagka|magka|nakaka|makaka|pinag|ipag|ikina|ipina|kasing|sing)+$")

# Words that keep their meaning inside longer ones: balewala, kababayan, gaano
STILL_THE_SAME = {"ano", "wala", "bayan", "takbo", "lala"}


@dataclass
class Device:
    kind: str  # "homophone", "mosaic" or "tense"
    first: list[Syllable]
    second: list[Syllable]
    note: str = ""


@dataclass(frozen=True)
class _Unit:
    syllable: Syllable
    sound: Sound
    spoken: str  # onset, vowel and coda, spelled the way they sound
    word: int  # index of its word in the line; 'pag-asa' counts as one
    starts_word: bool
    ends_word: bool


def _spoken(text: str, syl: Syllable) -> str:
    letters = text.lower().replace("'", "")
    onset = re.match(r"[^aeiou]*", letters).group()
    if onset == letters:  # 'my', 'mga'
        return letters
    for spelled, sound in (("ph", "f"), ("ck", "k"), ("qu", "kw"), ("c", "k"), ("wh", "w")):
        onset = onset.replace(spelled, sound)
    vowel = {"e": "i", "o": "u"}.get(syl.vowel, syl.vowel)
    return f"{onset}{vowel}{syl.coda}"


def _units(words: list[Word], texts: dict[Syllable, str]) -> list[_Unit]:
    units = []
    start = 0
    for at, word in enumerate(words):
        if word.joined != "-":
            start = at
        continues = at + 1 < len(words) and words[at + 1].joined == "-"
        voiced = [s for s in word.syllables if s.vowel]
        for syl in voiced:
            units.append(
                _Unit(
                    syllable=syl,
                    sound=sound_of(syl),
                    spoken=_spoken(texts[syl], syl),
                    word=start,
                    starts_word=syl is voiced[0] and start == at,
                    ends_word=syl is voiced[-1] and not continues,
                )
            )
    return units


def _is_filler(word: Word) -> bool:
    return word.text in FUNCTION_WORDS or word.text.replace("'", "") in FUNCTION_WORDS


class _Verse:
    def __init__(self, lines: list[list[Word]], texts: dict[Syllable, str]) -> None:
        self.lines = lines
        self.units = [_units(words, texts) for words in lines]
        sounds = [u.sound for line in self.units for u in line]
        self.total = len(sounds) + 10
        self.sounds = Counter(sounds)
        self.vowels = Counter(s.vowel for s in sounds)
        self.verbs = self._read_verbs()

    def _read_verbs(self) -> list[tuple[int, int, VerbForm, list[Syllable], str]]:
        """(line, word index, form, syllables, text). 'nag-aalala' is read as one word."""
        verbs = []
        for line, words in enumerate(self.lines):
            at = 0
            while at < len(words):
                end = at + 1
                while end < len(words) and words[end].joined == "-":
                    end += 1
                group = words[at:end]
                text = "-".join(w.text for w in group)
                if len(group) == 2 and group[0].text == group[1].text:
                    text = group[0].text  # dami-dami
                syllables = [s for w in group for s in w.syllables if s.vowel]
                if len(syllables) >= 2 and (form := read_verb(text)):
                    verbs.append((line, end - 1, form, syllables, text))
                at = end
        return verbs

    def words_of(self, run: list[_Unit]) -> list[Word]:
        line = self.lines[run[0].syllable.line]
        return [line[at] for at in sorted({u.word for u in run})]

    def bits(self, a: _Unit, b: _Unit) -> float:
        """How unlikely it is that two syllables agree this well by chance."""
        if a.sound == b.sound:
            score = math.log2(self.total / (self.sounds[a.sound] + 1))
        else:
            score = 0.6 * math.log2(self.total / (self.vowels[a.sound.vowel] + 1))
            score += 0.8 * coda_match(a.syllable.coda, b.syllable.coda)
        return score + (1.0 if a.spoken[:1] == b.spoken[:1] else 0.0)


def _homophones(verse: _Verse) -> list[Device]:
    """Runs that sound exactly alike but are not the same words."""
    ends: dict[str, list[tuple[int, int]]] = defaultdict(list)
    found = []
    for line, units in enumerate(verse.units):
        for at, unit in enumerate(units):
            if not unit.ends_word:
                continue
            for other_line, other_at in ends[unit.spoken]:
                if line - other_line > HOMOPHONE_LINES:
                    continue
                if pair := _same_sound(verse, (other_line, other_at), (line, at)):
                    found.append(pair)
            ends[unit.spoken].append((line, at))
    return found


def _same_sound(verse: _Verse, a: tuple[int, int], b: tuple[int, int]) -> Device | None:
    """The shortest identical stretch that ends here and is a whole phrase on one side."""
    units_a, units_b = verse.units[a[0]], verse.units[b[0]]
    length = 0
    while length <= min(a[1], b[1]) and length < 6:
        x, y = units_a[a[1] - length], units_b[b[1] - length]
        if x.spoken != y.spoken or (a[0] == b[0] and a[1] >= b[1] - length):
            return None
        length += 1
        if not (x.starts_word or y.starts_word):
            continue
        if x.starts_word and y.starts_word and x.ends_word and y.ends_word and length == 1:
            return None  # the same short word
        run_a = units_a[a[1] - length + 1 : a[1] + 1]
        run_b = units_b[b[1] - length + 1 : b[1] + 1]
        if length >= 2:
            return _different_words(verse, run_a, run_b)
    return None


def _different_words(verse: _Verse, a: list[_Unit], b: list[_Unit]) -> Device | None:
    words_a, words_b = verse.words_of(a), verse.words_of(b)
    for words in (words_a, words_b):
        if all(_is_filler(w) for w in words):
            return None  # 'na lang' / 'nalang'
    plain_a, plain_b = ([w.text.replace("'", "") for w in ws] for ws in (words_a, words_b))
    if plain_a[-1] == plain_b[-1]:
        return None  # the last word is simply repeated
    if len(words_a) == len(words_b) == 1:
        short, long = sorted((plain_a[0], plain_b[0]), key=len)
        if short in STILL_THE_SAME:
            return None
        if bare_root(short) == bare_root(long):
            return None  # one root: tense play or a double meaning, handled elsewhere
        if AFFIX_RE.match(long[: -len(short)] if long.endswith(short) else "") or short == long:
            return None  # 'bata' / 'pagkabata'
    joined = ["".join(w.text.replace("'", "") for w in ws) for ws in (words_a, words_b)]
    if joined[0].endswith(joined[1]) or joined[1].endswith(joined[0]):
        # The same letters split differently only counts if the meaning changes
        if any(_is_filler(w) for w in words_a + words_b) and not _splits_word(words_a, words_b):
            return None
    return Device("homophone", [u.syllable for u in a], [u.syllable for u in b], "same sound")


def _splits_word(a: list[Word], b: list[Word]) -> bool:
    """'kulang' / 'ku lang' is wordplay; 'sakin' / 'sa kin' is just spelling."""
    one, many = sorted((a, b), key=len)
    return len(one) == 1 and len(many) > 1 and not _is_contraction(one[0], many)


def _is_contraction(one: Word, many: list[Word]) -> bool:
    return many[0].text in {"sa", "na", "ka", "pa", "di", "ko", "mo"} and one.text in {
        "sakin", "sayo", "nasan", "nasaan", "satin", "sakanya", "samin", "kona", "mona", "kana", "dipa", "dina",
    }  # fmt: skip


def _double_meanings(verse: _Verse) -> list[Device]:
    """A two-meaning root that comes back in a different form, or an English sound-alike."""
    found = []
    seen: list[tuple[int, Word, str]] = []
    for line, words in enumerate(verse.lines):
        for word in words:
            text = word.text.strip("'")
            root = bare_root(text)
            for other_line, other, other_root in reversed(seen):
                if line - other_line > MEANING_LINES or other.text == word.text:
                    continue
                if any({text, other.text} <= group for group in ENGLISH_HOMOPHONES):
                    found.append(Device("homophone", other.syllables, word.syllables, "same sound"))
                    break
                elif root == other_root and root in TWO_MEANINGS:
                    # Two conjugations share a meaning; a bare word and a verb may not
                    if (read_verb(text) is None) != (read_verb(other.text) is None):
                        size = len(re.findall("[aeiou]", root))
                        note = f"{root}: " + " / ".join(TWO_MEANINGS[root])
                        found.append(
                            Device("homophone", other.syllables[-size:], word.syllables[-size:], note)
                        )
                        break
            seen.append((line, word, root))
    return found


def _mosaics(verse: _Verse) -> list[Device]:
    """One word against several, matching syllable by syllable up to a word ending."""
    found: list[tuple[float, Device]] = []
    for later, units_b in enumerate(verse.units):
        for earlier in range(max(0, later - MOSAIC_LINES), later + 1):
            units_a = verse.units[earlier]
            for i in (n for n, u in enumerate(units_a) if u.ends_word):
                for j in (n for n, u in enumerate(units_b) if u.ends_word):
                    if earlier == later and j <= i:
                        continue
                    limit = min(i + 1, j + 1, MAX_MOSAIC, j - i if earlier == later else MAX_MOSAIC)
                    if best := _best_mosaic(verse, units_a[: i + 1], units_b[: j + 1], limit):
                        found.append(best)
                    elif later - earlier == 1:
                        melody = _vowel_mosaic(units_a[: i + 1], units_b[: j + 1], verse)
                        if melody:
                            found.append((0.0, melody))  # only where nothing firmer fits
    found.sort(key=lambda f: -f[0])
    taken: set[Syllable] = set()
    kept = []
    for _, device in found:
        # A syllable plays one part, but a phrase may be answered more than once
        if set(device.second) & taken:
            continue
        taken |= set(device.second)
        kept.append(device)
    return kept


def _vowel_mosaic(a: list[_Unit], b: list[_Unit], verse: _Verse) -> Device | None:
    """'nga-nga-mus-ta' / 'nang na-roon sa': neighbouring lines that share a vowel melody.

    The endings inside may differ, so it takes four syllables, a tune that changes (a-a-u-a, not
    a-a-a-a), one word on one side and whole words on the other to carry the rhyme.
    """
    if coda_match(a[-1].syllable.coda, b[-1].syllable.coda) < 0.8:
        return None
    best = None
    for length in range(1, min(len(a), len(b), MAX_MOSAIC) + 1):
        x, y = a[-length], b[-length]
        if x.sound.vowel != y.sound.vowel:
            break
        run_a, run_b = a[-length:], b[-length:]
        words_a, words_b = verse.words_of(run_a), verse.words_of(run_b)
        if min(len(words_a), len(words_b)) > 1:
            break
        if length < MIN_MELODY or len(words_a) == len(words_b):
            continue
        many, many_start = (words_b, y) if len(words_a) == 1 else (words_a, x)
        changes = len({u.sound.vowel for u in run_a}) > 1
        if changes and many_start.starts_word and not all(_is_filler(w) for w in many):
            pair = [u.syllable for u in run_a], [u.syllable for u in run_b]
            best = Device("mosaic", *pair, f"{length} syllables, same vowels")
    return best


def _best_mosaic(
    verse: _Verse, a: list[_Unit], b: list[_Unit], limit: int
) -> tuple[float, Device] | None:
    if not _same_ending(a[-1].syllable.coda, b[-1].syllable.coda):
        return None
    score, best = 0.0, None
    opened = False  # reached a looser first syllable
    for length in range(1, limit + 1):
        x, y = a[-length], b[-length]
        if opened:
            break
        if x.sound != y.sound:
            # Every syllable has to line up. Only the first may be looser, when both
            # phrases start there: 'ang gilid' / 'makitid'
            opened = x.sound.vowel == y.sound.vowel and x.starts_word and y.starts_word
            if length < 3 or not opened:
                break
        score += verse.bits(x, y)
        run_a, run_b = a[-length:], b[-length:]
        words_a, words_b = verse.words_of(run_a), verse.words_of(run_b)
        if min(len(words_a), len(words_b)) > 1:
            break  # neither side is a single word any more
        if length < 2 or len(words_a) == len(words_b):
            continue
        one, many = (words_a, words_b) if len(words_a) == 1 else (words_b, words_a)
        one_start, many_start = (x, y) if one is words_a else (y, x)
        if not (one_start.starts_word or many_start.starts_word or length >= 4):
            continue  # cut out of the middle on both sides: nobody hears it as a unit
        if all(_is_filler(w) for w in many) or _is_filler(one[0]):
            continue
        if bare_root(one[0].text) in {bare_root(w.text) for w in many}:
            continue  # 'sa akin' / 'akin'
        if one[0].text.endswith(many[-1].text.strip("'")) and not _is_filler(many[-1]):
            continue
        closed = sum(p.sound.ending != "open" for p in run_a)
        if length == 2 and not (many_start.starts_word and one_start.starts_word and closed == 2):
            continue  # two syllables are only heard when they are whole, closed words
        # Whole words on both sides are easier to hear: 'abalahin' / 'ama namin'
        whole = one_start.starts_word and many_start.starts_word
        if closed and score >= (MIN_WHOLE_MOSAIC if whole else MIN_MOSAIC):
            pair = [u.syllable for u in run_a], [u.syllable for u in run_b]
            best = score, Device("mosaic", *pair, f"{length} syllables")
    return best


def _same_ending(a: str, b: str) -> bool:
    """Same final consonant, or a pair the ear confuses: n/ng, t/d, k/g, p/b."""
    a, b = (re.sub(r"ng$", "n", c.rstrip("h")).translate(VOICELESS) for c in (a, b))
    return a[-1:] == b[-1:]


def _family_mosaics(families: list[list[Tail]]) -> list[Device]:
    """'hanggang' / 'huwag kang': families already cross words for short tags like 'kang'."""
    found = []
    for family in families:
        for a, b in zip(family, family[1:]):
            if a.crosses_words == b.crosses_words or b.line - a.line > MOSAIC_LINES:
                continue
            _, length = similarity(a, b)
            single = b if a.crosses_words else a
            closed = all(s.coda.rstrip("h") for t in (a, b) for s in t.syllables[:length])
            # 'hanggang' / 'wag kang': two syllables need full, closed sounds to be heard
            whole = length >= 3 or (length == len(single.syllables) and closed)
            if length >= 2 and whole and _same_ending(a.syllables[0].coda, b.syllables[0].coda):
                first, second = (t.syllables[:length][::-1] for t in (a, b))
                found.append(Device("mosaic", first, second, f"{length} syllables"))
    return found


ASPECT_NAMES = {"done": "past", "ongoing": "present", "future": "future", "base": "base form"}


def _tenses(verse: _Verse) -> list[Device]:
    """Verbs that rhyme because they are conjugated alike, or one verb in two tenses."""
    found = []
    for at, (line_b, _, b, syl_b, text_b) in enumerate(verse.verbs):
        done: set[str] = set()  # the nearest partner of each kind is enough
        for line_a, _, a, syl_a, text_a in reversed(verse.verbs[:at]):
            if line_b - line_a > TENSE_LINES + 1:
                break
            if a.root == b.root:
                if text_a != text_b and a.aspect != b.aspect and "root" not in done:
                    note = f"{a.root}: {_tense_name(a)} / {_tense_name(b)}"
                    # Show the whole verbs: the changing part is the point
                    found.append(Device("tense", syl_a, syl_b, note))
                    done.add("root")
                continue
            if "tense" in done or "-" not in a.affix + b.affix and a.aspect == "base":
                continue  # a bare '-an' word is often a noun: tambakan, sakyan
            shared = set(a.aspect.split("/")) & set(b.aspect.split("/"))
            if not shared or line_b - line_a > TENSE_LINES:
                continue
            length = 0
            for x, y in zip(reversed(syl_a), reversed(syl_b)):
                if sound_of(x).vowel != sound_of(y).vowel:
                    break
                length += 1
            last = coda_match(syl_a[-1].coda, syl_b[-1].coda)
            alike = a.affix == b.affix
            if last >= 0.8 and length >= (2 if alike else 3):
                tense = " or ".join(ASPECT_NAMES[s] for s in sorted(shared, reverse=True))
                found.append(Device("tense", syl_a[-length:], syl_b[-length:], f"both {tense}"))
                done.add("tense")
    return found


def _tense_name(form: VerbForm) -> str:
    return " or ".join(ASPECT_NAMES[a] for a in form.aspect.split("/"))


def find_devices(
    lines: list[list[Word]], texts: dict[Syllable, str], families: list[list[Tail]]
) -> list[Device]:
    """All the wordplay of a song, in the order it is heard."""
    verse = _Verse(lines, texts)
    devices = _homophones(verse) + _double_meanings(verse) + _tenses(verse)
    devices += _mosaics(verse) + _family_mosaics(families)
    unique: dict[tuple, Device] = {}
    for device in devices:
        unique.setdefault((device.kind, tuple(device.first[-1:]), tuple(device.second[-1:])), device)
    return sorted(
        unique.values(),
        key=lambda d: [(s.line, s.token, s.index) for s in (d.second[0], d.first[0])],
    )
