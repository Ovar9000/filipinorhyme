"""Estimate when each syllable is sung.

LRC lyrics only say when a line starts. To make words appear as they are rapped,
this spreads a line's time window over its syllables: longer syllables get a
little more time, punctuation adds a short breath, and a syllable never lasts
longer than MAX_SYLLABLE_SEC, so a line followed by an instrumental gap is not
stretched across the gap.

Syllables that already carry a `start_sec` (hand-tuned or force-aligned) are kept.
"""

from __future__ import annotations

from typing import Any

MAX_SYLLABLE_SEC = 0.28  # slowest delivery assumed for one average syllable
DEFAULT_SYLLABLE_SEC = 0.19  # used when the line has no end time
BREATH_RATIO = 0.94  # share of the window spent rapping; the rest is the breath

CODA_WEIGHT = 0.2
PAUSE_WEIGHT = {",": 0.6, ";": 0.8, ":": 0.8, ".": 1.0, "!": 1.0, "?": 1.0, "…": 1.0}


def _pause_after(text: str) -> float:
    return max((PAUSE_WEIGHT.get(ch, 0.0) for ch in text), default=0.0)


def add_syllable_times(lines: list[dict[str, Any]]) -> None:
    """Write `start_sec` onto every syllable of every timestamped line, in place."""
    for line in lines:
        start = line.get("start_sec")
        if start is None:
            continue

        cursor = 0.0
        offsets: list[tuple[dict[str, Any], float]] = []
        sung_until = 0.0
        for tok in line.get("tokens", []):
            if not tok.get("is_word"):
                cursor += _pause_after(tok["text"]) if offsets else 0.0
                continue
            for syl in tok["syllables"]:
                offsets.append((syl, cursor))
                cursor += 1.0 + (CODA_WEIGHT if syl.get("coda") else 0.0)
                sung_until = cursor
        if not offsets:
            continue

        end = line.get("end_sec")
        if end is None:
            per_unit = DEFAULT_SYLLABLE_SEC
        else:
            window = max(0.0, end - start) * BREATH_RATIO
            per_unit = min(MAX_SYLLABLE_SEC, window / sung_until)

        for syl, offset in offsets:
            if syl.get("start_sec") is None:
                syl["start_sec"] = round(start + offset * per_unit, 3)
