"""Read the tense (aspect) of a Tagalog verb from its affixes.

    tutulungan -> will happen,  root tulong        (repeated first syllable + -an)
    lumulutang -> happening,    root lutang        (-um- + repeated syllable)
    sinukat    -> happened,     root sukat         (-in-)
    magkamali  -> base form,    root mali          (mag-)

Forms that only a verb can have are read from the affixes alone. The ones that look
like other words ('ma-' also makes adjectives, '-an' also ends nouns) need a root from
ROOTS, so an unknown word is left alone rather than guessed.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

VOWELS = "aeiou"

ROOTS = set(
    """
    abot abala agaw agos ahon akay akyat alaga alala alam alis alok amin amoy angat angkin
    aral arte asa asar asikaso atras awa awit ayos baba babad bagal bago bagsak bahala baka
    balak balik baling balot banat bangga banggit bangon bantay baon basa basag bastos bata bati
    batikos bato bawal bawas bawi bayad benta bigay bigkas bihag bilang bili bilis bingi bira
    biro bisita bitaw bitbit bitin biyahe bomba buga buhat buhay buhos bukas buklat bulag bulong
    buo bura busog buti butas buwis daan dada dagdag dala dalaw dali dama damay damdam dampot
    dapa dapat darang dasal dating dikit dilig dinig diskarte dugo dukot durog galang galaw
    galing galit gamit gamot ganap ganti gapang gastos gawa gising gulat gulo gulong gusto guhit
    gutom habol hagis hakbang halaga halik halo hamon handa hanap hangad hango harang harap hatak hatid
    hati hawak higa higop hila hiling hilo hingi hinto hintay hinga hiram hiya hubad hugas hugot
    huli hulog hulma husga huthot ibig ibon ikot ilag ilang ilaw ingat inom inggit inis init ipon
    isip isa iwan iwas iyak kagat kain kaladkad kalat kalimot kaluwag kamusta kanta kapal kapit
    karga kasa kasal kati katok kaya kilala kilos kita kitil kulang kulay kulong kumbinsi kuha
    kutya laban labas lagay laglag lagpas lahok lakad lakas lala lalim laki lampas lamig landi
    lapit laro lasing laso latag lathala layas layo libang libing libot libre ligaw ligtas ligo
    likha likom limot linaw linis linlang lipad lipat lito loko lubog luha luhod lukso lumpo
    lunok luto lutang luwag mahal mali malay manhid mana masid matay matyag mulat mura nais
    nakaw ngiti ngawa nood pako pahinga palag palakpak paligid palit paniwala pangako pansin para pasa
    pasan pasok paso patay patol patunay payag payo pikit pigil pihit pili pilit piga pirma piyok
    plano praktis puna pundar punas puno punta puri putok putol puyat raos sabay sabi sablay
    sabog sagasa sagot sagupa sakay sakit saksak saksi sali salita salo sama samba sampal sanay
    sara sarap sapak sapit sapul sawa sayang saya sayaw sigaw sikap sikat simba simula sindi singil
    sipa sira sisi siyasat subok sugal sugat sugod suka sukat sukli suko suklam sulat sulong
    sumpa sundo sunod sunog suntok suot supil sustento suyo taas tabi tae tagal tago taguyod
    tahimik takas takbo takip takot tala talab talikod talima talo talon tama tambak tamo tanaw
    tanda tanggal tanggap tanggi tanim tanong tapak tapat tapon tapos taranta tawa tawag tawid
    tayo tigil tikim tikom tiis tindig tingin tipid tira tiwala tiyaga tubo tugma tugon tukoy
    tukso tuktok tulak tulala tulog tulong tuloy tumba tupad tuto tutok turo tuwa ubos udyok
    ulan ulit umpisa unlad upo usap utak utang utos uwi wagi wakas wala walis watak yabang
    yakap yaman yanig yari yaya yuko
    """.split()
)
# Roots that lose a vowel before a suffix: sakay + -an = sakyan
IRREGULAR = {
    "saky": "sakay", "bigy": "bigay", "buks": "bukas", "dalh": "dala", "dinig": "dinig",
    "gaw": "gawa", "hing": "hingi", "kun": "kuha", "lagy": "lagay", "sund": "sunod",
    "tir": "tira", "tirh": "tira", "tign": "tingin", "tingn": "tingin", "takp": "takip",
    "bilh": "bili", "wal": "wala", "kawal": "wala", "kan": "kain", "dakp": "dakip", "gayah": "gaya", "patot": "toto",
}  # fmt: skip
# 'ma-' turns these into adjectives: mataas = tall
ADJECTIVES = set("bagal bilis dali galing ingat lakas laki lalim lamig luwag saya taas tahimik yaman".split())
NOT_VERBS = set(
    """
    umaga numero kumusta minuto ginoo binata binibini hinala sinigang kinabukasan sinuman
    sasakyan babae babaeng lalake lalaki lolo lola nanay tatay naman namin natin nandiyan nandito
    nandoon narito nariyan naroon nasa nasaan nanga sisiw susunod kakampi kakanin titik dede
    kaka mama papa dahan-dahan mamaya mamayang tutong magulang sinta tinapay tinedyer sining
    kababaihan kababayan kababayang sumbrero lumang hininga hiningang sinasakupan sinturon
    hinaharap linggo lalamunan tinta sino sinong kinse walang kailangan kinakailangan
    """.split()
)


@dataclass(frozen=True)
class VerbForm:
    root: str
    aspect: str  # "done", "ongoing", "future", "base", or "base/done" when -um- could be either
    affix: str  # e.g. "-um-", "mag-", "ma-an"


def _fold(text: str) -> str:
    """Spelling that ignores o/u and e/i, which swap before suffixes."""
    return text.replace("o", "u").replace("e", "i")


_KNOWN = {_fold(root): root for root in ROOTS}
_IRREGULAR = {_fold(stem): root for stem, root in IRREGULAR.items()}


def _vowel_count(text: str) -> int:
    return sum(ch in VOWELS for ch in text)


def _lookup(stem: str) -> str | None:
    folded = _fold(stem)
    if folded in _KNOWN:
        return _KNOWN[folded]
    if folded.startswith("r") and "d" + folded[1:] in _KNOWN:  # dating -> da-rating
        return _KNOWN["d" + folded[1:]]
    if folded.endswith("r") and folded[:-1] + "d" in _KNOWN:  # bayad -> bayar-an
        return _KNOWN[folded[:-1] + "d"]
    return None


def _find_root(stem: str) -> tuple[str | None, str]:
    """(dictionary root or None, suffix) of what is left after the prefixes."""
    options = [(stem, "")]
    for suffix in ("in", "an"):
        if stem.endswith(suffix):
            bare = stem[:-2]
            options.append((bare, suffix))
            if bare.endswith("h"):
                options.append((bare[:-1], suffix))
    for inner in ("", "ka", "pa", "pag", "i", "paki"):
        for option, suffix in options:
            if not option.startswith(inner):
                continue
            rest = option[len(inner) :]
            if root := _lookup(rest):
                return root, suffix
            if suffix and (root := _IRREGULAR.get(_fold(rest))):
                return root, suffix
    return None, options[-1][1]


def _strip_repeat(stem: str) -> str | None:
    """'tu-tulungan' -> 'tulungan'. None if the first syllable is not repeated."""
    match = re.match(r"(ng|[^aeiou]?)([aeiou])", stem)
    if not match:
        return None
    first, rest = match.group(), stem[match.end() :]
    again = rest.startswith(first) or (first[0] == "d" and rest.startswith("r" + first[1:]))
    if not again or _vowel_count(rest) < 2:
        return None
    return rest


def _unrepeat(stem: str) -> tuple[str, bool]:
    """Undo the repeated syllable, which may follow pa-, ka-, pag- or i-."""
    if (rest := _strip_repeat(stem)) is not None:
        return rest, True
    for inner in ("pag", "pa", "ka", "i"):
        if stem.startswith(inner) and (rest := _strip_repeat(stem[len(inner) :])) is not None:
            return rest, True
    return stem, False


def _read(word: str) -> VerbForm | None:
    def form(stem: str, affix: str, once: str, repeated: str, sure: bool) -> VerbForm | None:
        base, repeats = _unrepeat(stem)
        root, suffix = _find_root(stem)
        if root and not repeats:
            base = stem
        elif repeats:
            root, suffix = _find_root(base)
        if _vowel_count(base) < 2 or (root is None and not (sure or repeats)):
            return None
        guess = base[: -len(suffix)] if suffix and _vowel_count(base) > 2 else base
        return VerbForm(root or guess, repeated if repeats else once, affix + suffix)

    if match := re.match(r"(pinag|nag|mag)(?:-|(?=[^aeiou-]))(.+)", word):
        once, repeated = {"mag": ("base", "future")}.get(match[1], ("done", "ongoing"))
        return form(match[2].replace("-", ""), match[1] + "-", once, repeated, True)
    word = word.replace("-", "")
    if word.startswith("pinakama"):
        return None  # 'the most ...'
    if match := re.match(r"([^aeiou]?)(um|in)([aeiou].+)", word):
        stem = match[1] + match[3]
        if match[1] or _find_root(stem)[0] or _strip_repeat(stem):
            once = "base/done" if match[2] == "um" else "done"
            return form(stem, f"-{match[2]}-", once, "ongoing", True)
    if match := re.match(r"(na|ma)(.+)", word):
        once, repeated = ("done", "ongoing") if match[1] == "na" else ("base", "future")
        found = form(match[2], match[1] + "-", once, repeated, False)
        # 'mahihina' and 'malalaki' are plural adjectives, not verbs
        adjective = match[1] == "ma" and (found and found.root not in ROOTS - ADJECTIVES)
        if found:
            return None if adjective else found
    rest, repeats = _unrepeat(word)
    if repeats:
        root, suffix = _find_root(rest)
        if root or (suffix and _strip_repeat(word)):
            return VerbForm(root or rest[:-2], "future", suffix)
    root, suffix = _find_root(word)
    if root and suffix:
        return VerbForm(root, "base", suffix)
    return None


def read_verb(word: str) -> VerbForm | None:
    """The tense and root of a verb, or None if the word does not look like one."""
    word = re.sub(r"'(y|t|s)$", "", word.lower()).strip("'")
    options = [word]
    if word.endswith("ng"):  # the linker: susubukan + -g, sinabi + -ng
        options = [word[:-1], word[:-2], word] if word[-3:-2] in tuple(VOWELS) else [word]
    if any(option in NOT_VERBS for option in options):
        return None
    forms = [found for option in options if (found := _read(option))]
    known = [f for f in forms if f.root in ROOTS]
    return (known or forms or [None])[0]


def bare_root(word: str) -> str:
    """The dictionary root inside a word, or the word itself without its linker."""
    word = word.strip("'")
    if word in NOT_VERBS:
        return word
    if found := read_verb(word):
        return found.root
    for option in (word, word[:-2] if word.endswith("ng") else word):
        if root := _lookup(option):
            return root
    return word
