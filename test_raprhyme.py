import json

import pytest
from PIL import Image, ImageChops

from analyze_rhymes import analyze_rhymes, syllabify_word
from get_audio import line_range_times, slice_lyrics_json
from get_lyrics import MIN_MATCH, clean_line, match_score, rank_candidates
from render_video import Renderer
from tagalog_verbs import read_verb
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
        ("bumiyahe", ["bu", "mi", "ya", "he"]),  # Tagalog spoken final e
        ("kain", ["ka", "in"]),  # Tagalog ai hiatus
    ],
)
def test_syllabify(word, expected):
    assert [s["text"] for s in syllabify_word(word)] == expected


def test_my_rhymes_like_tagalog_ay():
    syl = syllabify_word("my")[0]
    assert (syl["vowel"], syl["coda"]) == ("a", "y")


def families(*texts):
    return [set(f["phrases"]) for f in analyze_rhymes(make_lyrics(*texts))["rhymes"]["families"]]


def test_end_scheme_gives_couplets_the_same_letter():
    result = analyze_rhymes(
        make_lyrics("gusto kong manood", "hindi ako sumunod", "ang aking inay", "ang iyong itay")
    )
    assert result["rhymes"]["end_scheme"] == ["A", "A", "B", "B"]


def test_rhyme_across_two_words():
    found = families("tumalon, humakbang, hanggang dulo", "huwag kang tumigil")
    assert {"humakbang", "hanggang", "huwag kang"} in found


def test_same_sound_has_the_same_color_and_different_vowels_do_not():
    line = analyze_rhymes(make_lyrics("humakbang, hanggang", "huwag kang"))["lines"][0]
    hu, mak, bang, hang, gang = (s["color"] for s in syllables(line))
    assert bang == hang == gang
    assert len({hu, mak, bang}) == 3


def test_long_multi_is_found_across_words():
    result = analyze_rhymes(
        make_lyrics("huwag kang matakot magkamali", "huwag kang masyadong magmadali")
    )
    best = result["rhymes"]["multis"][0]
    assert best["syllables"] == 10 and best["lines"] == [1, 2]
    # Each syllable of the second line answers the one in the same place above it
    assert all(
        [0, *place] in syl["answers"]
        for place, syl in [
            ((tok_idx, i), syl)
            for tok_idx, tok in enumerate(result["lines"][1]["tokens"])
            for i, syl in enumerate(tok["syllables"])
        ]
    )


def test_repetition_is_not_a_rhyme():
    rhymes = analyze_rhymes(make_lyrics("huwag kang matakot", "huwag kang matakot"))["rhymes"]
    assert rhymes["families"] == rhymes["multis"] == []
    assert rhymes["end_scheme"] == [None, None]


def test_related_final_consonants_rhyme():
    found = families("ang likod", "ang pagod", "ang tulog")  # d and g are the same family
    assert {"likod", "pagod", "tulog"} in found


def test_common_a_vowels_alone_do_not_rhyme():
    phrases = set().union(*families("ang mahaba ay dito", "ang kabayan ay doon"))
    assert "mahaba" not in phrases and "kabayan" not in phrases


def test_phrase_is_drawn_as_one_box():
    renderer = Renderer(analyze_rhymes(make_lyrics("humakbang dito", "huwag kang dito")))
    hu, wag, kang = renderer.rows[1].pieces[:3]
    assert hu.span == wag.span == kang.span is not None
    assert kang.lead > 0 and hu.round_left
    assert not (hu.round_right or wag.round_left or wag.round_right or kang.round_left)


def highlighted(*texts):
    """The colored text of each line, with a space between separate pieces."""
    lines = analyze_rhymes(make_lyrics(*texts))["lines"]
    return [
        " ".join(
            "".join(s["text"] for s in tok["syllables"] if s["color"])
            for tok in line["tokens"]
            if any(s["color"] for s in tok["syllables"])
        )
        for line in lines
    ]


def test_vowel_melody_between_neighbouring_lines_is_a_mosaic():
    lines = "Ba't ako nangangamusta?", "Ilang araw ka nang naroon sa panaginip ko"
    assert ("na-nga-nga-mus-ta", "ka nang na-roon sa") in wordplay("mosaic", *lines)
    first, second = highlighted(*lines)
    assert "nangangamusta" in first and "ka nang naroon sa" in second


def test_loose_mosaics_are_left_out():
    # Other endings, cut out of the middle of a word, or not next to each other
    far = "Ba't ako nangangamusta?", "oo", "oo", "Pero mukhang ayos ka naman"
    assert not wordplay("mosaic", *far)
    assert not wordplay("mosaic", "hindi maniwala", "na ikaw ang")


def test_finished_words_do_not_change_when_a_later_word_rhymes():
    renderer = Renderer(
        analyze_rhymes(make_lyrics("humakbang, ang iba, huwag kang")), unit=1
    )
    first = renderer.rows[0].pieces[:3]
    last = renderer.rows[0].pieces[-1]
    assert first[-1].color and last.color == first[-1].color
    edge = renderer.left + int(first[-1].x + first[-1].width)
    box = (0, renderer.focus_y, edge, renderer.focus_y + renderer.row_h)
    before = renderer.frame(last.start - 0.1).crop(box)
    for t in (last.start, last.start + 0.05, last.start + 0.2):
        assert ImageChops.difference(before, renderer.frame(t).crop(box)).getbbox() is None


def test_raw_frames_match_the_drawn_ones():
    data = analyze_rhymes(make_lyrics("humakbang dito", "huwag kang dito"))
    drawn, raw = Renderer(data, unit=1), Renderer(data, unit=1)
    for i in range(45):
        assert b"".join(raw.frame_chunks(i / 10)) == drawn.frame(i / 10).tobytes()


def test_4k_is_the_default_and_twice_the_1080p_layout():
    data = analyze_rhymes(make_lyrics("humakbang", "huwag kang"))
    large, small = Renderer(data), Renderer(data, unit=1)
    assert large.frame(0.5).size == (3840, 2160) and small.frame(0.5).size == (1920, 1080)
    assert Renderer(data, vertical=True).frame(0.5).size == (2160, 3840)
    assert large.rows[0].width == pytest.approx(2 * small.rows[0].width, rel=0.02)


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


def test_lyrics_are_prewritten_and_current_row_is_centered():
    renderer = Renderer(analyze_rhymes(make_lyrics("isa dalawa", "tatlo apat", "lima anim")))
    box = ImageChops.difference(renderer.frame(-0.5), renderer.bg).getbbox()
    assert box is not None  # visible before anything is rapped
    for t, row in [(1.5, 0), (3.5, 1), (5.9, 2)]:
        top, scale = next((y, s) for r, y, s, _ in renderer._layout(t) if r is renderer.rows[row])
        middle = (renderer.header_h + renderer.height) / 2
        assert scale == pytest.approx(1, abs=0.01)
        assert top + renderer.row_h / 2 == pytest.approx(middle, abs=3)


@pytest.mark.parametrize("vertical", [False, True])
def test_light_theme_is_white_and_rows_share_a_left_edge(vertical):
    renderer = Renderer(
        analyze_rhymes(make_lyrics("isa", "dalawa tatlo apat", "lima")), vertical=vertical
    )
    before = renderer.frame(-0.5)  # nothing rapped yet
    page = renderer.bg.crop((0, renderer.header_h, renderer.width, renderer.height))
    assert page.getextrema() == ((255, 255),) * 3
    edges = []
    for _, y, scale, _ in renderer._layout(-0.5):
        band = before.crop((0, round(y), renderer.width, round(y + renderer.row_h * scale)))
        white = Image.new("RGB", band.size, (255, 255, 255))
        edges.append(ImageChops.difference(band, white).getbbox()[0])
    assert len(edges) == 3
    assert all(abs(edge - renderer.left) <= 8 * renderer.unit for edge in edges)


def test_appear_mode_hides_words_until_rapped():
    renderer = Renderer(analyze_rhymes(make_lyrics("isa dalawa tatlo")), reveal="appear")
    empty = renderer.bg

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


def wordplay(kind, *texts):
    plays = analyze_rhymes(make_lyrics(*texts))["rhymes"]["wordplay"]
    return [tuple(w["phrases"]) for w in plays if w["kind"] == kind]


@pytest.mark.parametrize(
    "word, root, aspect",
    [
        ("tutulungan", "tulong", "future"),
        ("lumulutang", "lutang", "ongoing"),
        ("nag-aalala", "alala", "ongoing"),
        ("sinukat", "sukat", "done"),
        ("hinaluan", "halo", "done"),
        ("madapa", "dapa", "base"),
        ("madadapa", "dapa", "future"),
        ("susubukang", "subok", "future"),
        ("darating", "dating", "future"),
    ],
)
def test_verb_tense_is_read_from_affixes(word, root, aspect):
    form = read_verb(word)
    assert (form.root, form.aspect) == (root, aspect)


@pytest.mark.parametrize(
    "word", ["magulang", "umaga", "bituin", "hanggang", "nanay", "mataas", "malalaki", "walang"]
)
def test_other_words_are_not_read_as_verbs(word):
    assert read_verb(word) is None


def test_mosaic_rhymes_one_word_with_several():
    assert ("hu-mak-bang", "hu-wag kang") in wordplay("mosaic", "humakbang", "huwag kang")
    found = wordplay("mosaic", "laganap, susmariya", "kanilang bus, tamiya")
    assert ("sus-ma-ri-ya", "bus ta-mi-ya") in found


def test_homophones_split_words_differently():
    assert ("tu-lang", "to lang") in wordplay("homophone", "walang tulang", "ganito lang")


def test_two_meanings_of_one_root():
    assert wordplay("homophone", "inumin ang suka", "hindi ko naisuka") == [("su-ka", "su-ka")]


def test_repeats_contractions_and_derived_words_are_not_homophones():
    assert not wordplay("homophone", "sabi sakin", "sabi sa 'kin")
    assert not wordplay("homophone", "ang bayan", "ang kababayan")
    assert not wordplay("homophone", "ang suka", "ang suka")


def test_tense_rhymes():
    same_tense = wordplay("tense", "tutulungan, tutulugan, tututukan")
    assert same_tense == [("tu-tu-lu-ngan", "tu-tu-lu-gan"), ("tu-tu-lu-gan", "tu-tu-tu-kan")]
    assert wordplay("tense", "hanggang madapa", "madadapa ka") == [("ma-da-pa", "ma-da-da-pa")]


def _unit_vec(seed: int, dim: int):
    import numpy as np

    rng = np.random.default_rng(seed)
    v = rng.standard_normal(dim).astype(np.float32)
    return v / np.linalg.norm(v)


def _make_audio_syl(rime_seed: int, vowel_seed: int, onset_seed: int, hv: str = "a", hc: str = "stop", prom: float = 0.2):
    from audio_rhyme import AudioSyl, encode_audio_syl

    return encode_audio_syl(
        AudioSyl(
            rime=_unit_vec(rime_seed, 64),
            vowel=_unit_vec(vowel_seed, 32),
            onset=_unit_vec(onset_seed, 32),
            heard_vowel=hv,
            heard_coda=hc,
            coda_fine=hc,
            v_conf=0.95,
            c_conf=0.95,
            prominence=prom,
        )
    )


def test_audio_syl_quantization_preserves_cosine_similarity():
    from audio_rhyme import AudioSyl, decode_audio_syl, encode_audio_syl, rime_sim

    a = AudioSyl(_unit_vec(1, 64), _unit_vec(2, 32), _unit_vec(3, 32), "a", "stop", "stop", 0.9, 0.9, 0.3)
    b = AudioSyl(_unit_vec(1, 64) * 0.8 + _unit_vec(9, 64) * 0.6, _unit_vec(2, 32), _unit_vec(4, 32), "a", "stop", "stop", 0.9, 0.9, 0.1)
    import numpy as np
    b = AudioSyl(b.rime / np.linalg.norm(b.rime), b.vowel, b.onset, "a", "stop", "stop", 0.9, 0.9, 0.1)

    orig = rime_sim(a, b)
    dec_a = decode_audio_syl(encode_audio_syl(a))
    dec_b = decode_audio_syl(encode_audio_syl(b))
    assert rime_sim(dec_a, dec_b) == pytest.approx(orig, abs=0.005)


def test_audio_first_discovers_bent_rhyme_and_rejects_spelling_mismatch():
    # Line 1 ends in "love" (English spelling -ove), Line 2 ends in "alab" (Tagalog -ab):
    # Audio says they share the EXACT same spoken rime (seed=10), while Line 3 "buhay" has a distinct rime (seed=99).
    payload = {
        "artist": "Test",
        "track": "AudioDemo",
        "lines": [
            {
                "start_sec": 0.0, "end_sec": 2.0, "text": "puso ko love",
                "words": [
                    {"text": "puso", "letters": [0.0, 0.1, 0.2, 0.3], "end_sec": 0.4,
                     "audio_syls": [_make_audio_syl(20, 21, 22, "u", "open"), _make_audio_syl(23, 24, 25, "u", "open")]},
                    {"text": "ko", "letters": [0.5, 0.6], "end_sec": 0.7,
                     "audio_syls": [_make_audio_syl(26, 24, 27, "u", "open")]},
                    {"text": "love", "letters": [1.0, 1.1, 1.2, 1.3], "end_sec": 1.4,
                     "audio_syls": [_make_audio_syl(10, 11, 30, "a", "stop")]},
                ],
            },
            {
                "start_sec": 2.0, "end_sec": 4.0, "text": "parang alab",
                "words": [
                    {"text": "parang", "letters": [2.0, 2.1, 2.2, 2.3, 2.4, 2.5], "end_sec": 2.6,
                     "audio_syls": [_make_audio_syl(40, 41, 42, "a", "open"), _make_audio_syl(43, 41, 44, "a", "nasal")]},
                    {"text": "alab", "letters": [3.0, 3.1, 3.2, 3.3], "end_sec": 3.4,
                     "audio_syls": [_make_audio_syl(45, 41, 46, "a", "open"), _make_audio_syl(10, 11, 31, "a", "stop")]},
                ],
            },
            {
                "start_sec": 4.0, "end_sec": 6.0, "text": "sa buhay",
                "words": [
                    {"text": "sa", "letters": [4.0, 4.1], "end_sec": 4.2,
                     "audio_syls": [_make_audio_syl(50, 41, 51, "a", "open")]},
                    {"text": "buhay", "letters": [4.5, 4.6, 4.7, 4.8, 4.9], "end_sec": 5.0,
                     "audio_syls": [_make_audio_syl(52, 24, 53, "u", "open"), _make_audio_syl(99, 98, 97, "a", "glide")]},
                ],
            },
        ],
    }
    res = analyze_rhymes(payload)
    assert res["rhymes"]["mode"] == "audio"
    assert res["rhymes"]["end_scheme"] == ["A", "A", None]
    # "love" and "alab" share the same consensus highlight color!
    love_color = res["lines"][0]["tokens"][-1]["syllables"][-1]["color"]
    alab_color = res["lines"][1]["tokens"][-1]["syllables"][-1]["color"]
    assert love_color is not None and love_color == alab_color


def test_audio_homophone_and_alliteration_detection():
    # Two lines with spoken homophone ("sign ko" ~ "sain ko" on rime+onset) and 3-word spoken alliteration (onset=77)
    payload = {
        "artist": "Test",
        "track": "WordplayAudio",
        "lines": [
            {
                "start_sec": 0.0, "end_sec": 2.0, "text": "bawat bala buga sign mo",
                "words": [
                    {"text": "bawat", "letters": [0.0]*5, "end_sec": 0.3,
                     "audio_syls": [_make_audio_syl(1, 2, 77), _make_audio_syl(3, 4, 5)]},
                    {"text": "bala", "letters": [0.4]*4, "end_sec": 0.7,
                     "audio_syls": [_make_audio_syl(6, 7, 77), _make_audio_syl(8, 9, 10)]},
                    {"text": "buga", "letters": [0.8]*4, "end_sec": 1.1,
                     "audio_syls": [_make_audio_syl(11, 12, 77), _make_audio_syl(13, 14, 15)]},
                    {"text": "sign", "letters": [1.2]*4, "end_sec": 1.5,
                     "audio_syls": [_make_audio_syl(200, 201, 202, "a", "nasal")]},
                    {"text": "mo", "letters": [1.6]*2, "end_sec": 1.8,
                     "audio_syls": [_make_audio_syl(210, 211, 212, "u", "open")]},
                ],
            },
            {
                "start_sec": 2.0, "end_sec": 4.0, "text": "ang sain ko",
                "words": [
                    {"text": "ang", "letters": [2.0]*3, "end_sec": 2.2,
                     "audio_syls": [_make_audio_syl(31, 32, 33)]},
                    {"text": "sain", "letters": [2.3]*4, "end_sec": 2.7,
                     "audio_syls": [_make_audio_syl(200, 201, 202, "a", "nasal"), _make_audio_syl(210, 211, 212, "u", "open")]},
                    {"text": "ko", "letters": [2.8]*2, "end_sec": 3.0,
                     "audio_syls": [_make_audio_syl(41, 42, 43)]},
                ],
            },
        ],
    }
    res = analyze_rhymes(payload)
    kinds = {w["kind"] for w in res["rhymes"]["wordplay"]}
    assert "alliteration" in kinds
    assert "homophone" in kinds


def test_slice_lyrics_preserves_audio_syls(tmp_path):
    src = tmp_path / "song.json"
    data = {
        "aligned": True,
        "duration_sec": 6.0,
        "lines": [
            {
                "start_sec": 1.0, "end_sec": 2.0, "text": "isa",
                "words": [{"text": "isa", "letters": [1.0, 1.2, 1.4], "end_sec": 2.0,
                           "audio_syls": [_make_audio_syl(1, 2, 3), _make_audio_syl(4, 5, 6)]}],
            }
        ],
    }
    src.write_text(json.dumps(data))
    clip = slice_lyrics_json(src, tmp_path / "clip.json", start=0.5, end=3.0)
    assert len(clip["lines"][0]["words"][0]["audio_syls"]) == 2


@pytest.mark.parametrize("vertical", [False, True])
def test_outro_zoom_shows_every_row_at_full_brightness(vertical):
    lines = [f"linya numero {i} hanggang dulo" for i in range(16)]
    data = analyze_rhymes(make_lyrics(*lines, seconds=1.5))
    renderer = Renderer(data, vertical=vertical, unit=1)
    assert renderer.outro_zoom and renderer.duration > renderer.zoom_start
    # At the end of the video, every row fits inside [header_h, bottom] at uniform scale & full brightness
    end_t = renderer.duration - 0.1
    placed = renderer._layout(end_t)
    assert len(placed) == len(renderer.rows)
    for row, y, scale, done in placed:
        assert y >= renderer.header_h
        assert y + renderer.row_h * scale <= renderer.bottom
        assert scale == pytest.approx(renderer.overview_scale, abs=0.005)
        assert done == pytest.approx(0.0, abs=0.005)
    # Raw chunks match drawn frame byte-for-byte during zoom-out & hold
    for t in (renderer.zoom_start + 0.5, end_t):
        assert b"".join(renderer.frame_chunks(t)) == renderer.frame(t).tobytes()


def test_outro_zoom_can_be_disabled():
    data = analyze_rhymes(make_lyrics("isa dalawa", "tatlo apat"))
    with_zoom = Renderer(data, unit=1, outro_zoom=True)
    no_zoom = Renderer(data, unit=1, outro_zoom=False)
    assert with_zoom.duration > no_zoom.duration
    assert no_zoom._zoom_progress(no_zoom.duration) == 0.0
