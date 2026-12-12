import json

import pytest

from analyze_rhymes import analyze_rhymes, syllabify_word
from get_audio import slice_lyrics_json
from render_video import Renderer
from timing import MAX_SYLLABLE_SEC, add_syllable_times


def make_lyrics(*texts, seconds=2.0):
    return {
        "artist": "Test",
        "track": "Demo",
        "lines": [
            {"start_sec": i * seconds, "end_sec": (i + 1) * seconds, "text": text}
            for i, text in enumerate(texts)
        ],
    }


def syllables(line):
    return [syl for tok in line["tokens"] for syl in tok["syllables"]]


@pytest.mark.parametrize(
    "word, expected",
    [
        ("pangalan", ["pa", "nga", "lan"]),
        ("manood", ["ma", "no", "od"]),  # Tagalog 'oo' is two syllables
        ("good", ["good"]),  # English 'oo' is one
        ("pare", ["pa", "re"]),  # spoken final e
        ("game", ["game"]),  # silent final e
        ("babae", ["ba", "ba", "e"]),
        ("baby", ["ba", "by"]),
        ("my", ["my"]),
    ],
)
def test_syllabify(word, expected):
    assert [s["text"] for s in syllabify_word(word)] == expected


def test_my_rhymes_like_tagalog_ay():
    syl = syllabify_word("my")[0]
    assert (syl["vowel"], syl["coda"]) == ("a", "y")


def test_couplet_endings_share_a_color():
    result = analyze_rhymes(make_lyrics("gusto kong manood", "hindi ako sumunod"))
    first, second = (syllables(line)[-1] for line in result["lines"])
    assert first["color"] and first["color"] == second["color"]


def test_repeating_one_word_is_not_a_rhyme():
    result = analyze_rhymes(make_lyrics("bukid", "bukid"))
    assert result["rhyme_group_count"] == 0


def test_syllable_times_are_ordered_and_inside_the_line():
    lines = analyze_rhymes(make_lyrics("isa, dalawa, tatlo", "apat, lima, anim"))["lines"]
    for line in lines:
        times = [s["start_sec"] for s in syllables(line)]
        assert times == sorted(set(times))
        assert times[0] == line["start_sec"]
        assert times[-1] < line["end_sec"]


def test_long_gap_does_not_stretch_the_words():
    line = analyze_rhymes(make_lyrics("isa dalawa", seconds=30.0))["lines"][0]
    assert syllables(line)[-1]["start_sec"] < 10 * MAX_SYLLABLE_SEC


def test_existing_syllable_times_are_kept():
    lines = analyze_rhymes(make_lyrics("isa dalawa"))["lines"]
    syllables(lines[0])[1]["start_sec"] = 1.234
    add_syllable_times(lines)
    assert syllables(lines[0])[1]["start_sec"] == 1.234


def test_slicing_without_end_shortens_the_duration(tmp_path):
    src = tmp_path / "song.json"
    src.write_text(json.dumps({**make_lyrics("a", "b", "c"), "duration_sec": 6.0}))
    clip = slice_lyrics_json(src, tmp_path / "clip.json", start=2.0)
    assert clip["duration_sec"] == 4.0
    assert [line["start_sec"] for line in clip["lines"]] == [0.0, 2.0]


def test_words_appear_only_once_rapped():
    data = analyze_rhymes(make_lyrics("isa dalawa tatlo"))
    renderer = Renderer(data)
    line = renderer.lines[0]

    def inked_width(t):
        img = renderer._line_image(line, t)
        box = img.getchannel("A").getbbox() if img else None
        return box[2] if box else 0

    widths = [inked_width(t) for t in (-0.1, 0.2, 0.8, 1.9)]
    assert widths[0] == 0
    assert widths == sorted(set(widths))


def test_untimed_lyrics_are_rejected():
    data = analyze_rhymes({"lines": [{"start_sec": None, "end_sec": None, "text": "isa"}]})
    with pytest.raises(ValueError, match="no timestamps"):
        Renderer(data)
