import json

import pytest
from PIL import ImageChops

from analyze_rhymes import analyze_rhymes, syllabify_word
from get_audio import line_range_times, slice_lyrics_json
from get_lyrics import MIN_MATCH, clean_line, match_score, rank_candidates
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
        ("ako'y", ["a", "ko'y"]),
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


def schemes(*texts):
    """Map each rhyming phrase to its scheme letter."""
    rhymes = analyze_rhymes(make_lyrics(*texts))["rhymes"]
    return {phrase: r["scheme"] for r in rhymes for phrase in r["phrases"]}


def test_rhyme_across_two_words():
    found = schemes("tumalon, humakbang, hanggang dulo", "huwag kang tumigil")
    assert found["humakbang"] == found["hanggang"] == found["huwag kang"]


def test_related_final_consonants_rhyme():
    found = schemes("ang likod", "ang pagod", "ang tulog")  # d and g are the same family
    assert found["likod"] == found["pagod"] == found["tulog"]


def test_common_a_vowels_alone_do_not_rhyme():
    found = schemes("ang mahaba ay dito", "ang kabayan ay doon")
    assert "mahaba" not in found and "kabayan" not in found


def test_linking_words_are_not_highlighted():
    line = analyze_rhymes(make_lyrics("ang bundok ng suntok", "ang tuktok sa bundok"))["lines"][0]
    plain = [t["text"] for t in line["tokens"] if t["is_word"] and not t["syllables"][0]["color"]]
    assert plain == ["ang", "ng"]


def test_nearby_families_get_different_colors():
    rhymes = analyze_rhymes(make_lyrics("mali hanggang", "dati humakbang"))["rhymes"]
    assert len(rhymes) == 2 and rhymes[0]["color"] != rhymes[1]["color"]


def test_phrase_is_drawn_as_one_box():
    renderer = Renderer(analyze_rhymes(make_lyrics("humakbang dito", "huwag kang dito")))
    hu, wag, kang = renderer.rows[1].pieces[:3]
    assert hu.span == wag.span == kang.span is not None
    assert kang.lead > 0 and hu.round_left and kang.round_right
    assert not (hu.round_right or wag.round_left or wag.round_right or kang.round_left)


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
    renderer = Renderer(analyze_rhymes(make_lyrics("isa dalawa tatlo")))
    empty = renderer._background(-1.0)

    def inked_width(t):
        box = ImageChops.difference(renderer.frame(t), empty).getbbox()
        return box[2] if box else 0

    widths = [inked_width(t) for t in (-0.2, 0.3, 0.9, 1.9)]
    assert widths[0] == 0
    assert widths == sorted(set(widths))


def test_finished_row_rolls_up_and_shrinks():
    renderer = Renderer(analyze_rhymes(make_lyrics("isa dalawa", "tatlo apat")))
    (_, y0, scale0, _), *_ = renderer._layout(1.0)
    (_, y1, scale1, _), *_ = renderer._layout(3.5)
    assert y1 < y0 and scale1 < scale0 == 1.0


def aligned_lyrics():
    lines = []
    for i, text in enumerate(["isa", "dalawa", "tatlo"]):
        start = 10.0 + i * 2
        letters = [round(start + 0.1 * k, 3) for k in range(len(text))]
        word = {"text": text, "letters": letters, "end_sec": start + 1.0}
        lines.append({"start_sec": start, "end_sec": start + 1.0, "text": text, "words": [word]})
    return {"aligned": True, "duration_sec": 20.0, "lines": lines}


def test_syllables_use_aligned_letter_times():
    line = analyze_rhymes(aligned_lyrics())["lines"][1]  # da-la-wa
    assert [s["start_sec"] for s in syllables(line)] == [12.0, 12.2, 12.4]


def test_clip_by_lines_keeps_words_and_avoids_neighbours(tmp_path):
    src = tmp_path / "song.json"
    src.write_text(json.dumps(aligned_lyrics()))
    start, end = line_range_times(src, "2-2")
    assert 11.0 <= start < 12.0 and 13.0 < end <= 14.0

    clip = slice_lyrics_json(src, tmp_path / "clip.json", start, end)
    assert [line["text"] for line in clip["lines"]] == ["dalawa"]
    assert clip["lines"][0]["words"][0]["letters"][0] == clip["lines"][0]["start_sec"]
    with pytest.raises(ValueError):
        line_range_times(src, "2-9")


def song(artist, track, lyrics="isa dalawa tatlo", **extra):
    return {"artistName": artist, "trackName": track, "syncedLyrics": lyrics, **extra}


@pytest.mark.parametrize("query", ["Loonie Tao Lng", "loonie taolang", "Tao Lang Loonie"])
def test_typos_still_match(query):
    assert match_score(query, song("Loonie", "Tao Lang (feat. Quest)")) >= MIN_MATCH


def test_other_songs_do_not_match():
    assert match_score("Lonie Taolang", song("Sol7, Lonie & Yuno", "Truong Thanh")) < MIN_MATCH


def test_ranking_prefers_studio_version_and_matching_length():
    live = song("Loonie", "Tao Lang (Live)", duration=255)
    short = song("Loonie", "Tao Lang", duration=200)
    right = song("Loonie", "Tao Lang", duration=254)
    assert rank_candidates([live, short, right], "Loonie Tao Lang", 255)[0] is right


@pytest.mark.parametrize(
    "raw, cleaned",
    [("[Chorus]", ""), ("(Verse 2)", ""), ("♪", ""), ("(Ano ba?)", "(Ano ba?)"), ("sapagka’t", "sapagka't")],
)
def test_clean_line(raw, cleaned):
    assert clean_line(raw) == cleaned


def test_untimed_lyrics_are_rejected():
    data = analyze_rhymes({"lines": [{"start_sec": None, "end_sec": None, "text": "isa"}]})
    with pytest.raises(ValueError, match="no timestamps"):
        Renderer(data)
