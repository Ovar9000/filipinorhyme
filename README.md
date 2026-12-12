# filipinorhyme

Turns a Filipino rap verse into a 4K rhyme-highlight video. The lyrics are already written on a
white page, aligned left, and as each syllable is rapped its rhyme color sweeps over it in the
middle of the screen. Every finished line gets its end-rhyme letter (A, A, B, B...).

## Setup

Needs Python 3.10+ and [ffmpeg](https://ffmpeg.org) on your PATH.

```bash
pip install -r requirements.txt
pip install -r requirements-align.txt   # PyTorch, for syncing lyrics to the vocals
```

The first sync downloads about 1.6 GB of speech models. A GPU makes it faster but is not
required.

## Make a video

```bash
# 1. Download the song and fetch its lyrics from LRCLIB (no API key needed)
python get_audio.py --query "Loonie Tao Lang"
python get_lyrics.py "Loonie Tao Lang" --audio audio/loonie-tao-lang_full.mp3 --out lyrics/tao-lang.json

# 2. Sync every word to the vocals. Prints the numbered lines for the next step
python align_lyrics.py audio/loonie-tao-lang_full.mp3 lyrics/tao-lang.json

# 3. Cut to one verse by line number, then detect and color the rhymes
python get_audio.py --file audio/loonie-tao-lang_full.mp3 --lyrics lyrics/tao-lang_aligned.json --lines 27-42
python analyze_rhymes.py lyrics/tao-lang_aligned_clip.json

# 4. Render
python render_video.py lyrics/tao-lang_aligned_clip_rhymes.json --audio audio/loonie-tao-lang_clip.mp3
```

The video is saved to `output/`. The `audio/`, `lyrics/` and `output/` folders are ignored by
git, because songs and lyrics are copyrighted.

## Options

**`get_lyrics.py`**: tolerates typos and ranks every upload it finds. `--list` shows them best
first and `--pick N` chooses one. `--audio` prefers the version with the same length as your
file. `--artist` and `--track` narrow the search.

**`get_audio.py`**: `--file song.mp3` cuts a file you already have. `--start 1:15 --end 2:05`
cuts by time in place of `--lines`.

**`analyze_rhymes.py`**: `--window N` sets how many lines apart two rhymes can be (default 6).

**`render_video.py`**:

| Option | Effect |
| --- | --- |
| `--vertical` | 2160x3840 for Reels, TikTok and Shorts |
| `--resolution 1080p` | Smaller and faster to render than 4K |
| `--theme dark` | Dark background |
| `--image artist.png` | Portrait beside the lyrics, or below them when vertical |
| `--reveal appear` | Hide the lyrics until each word is rapped |
| `--offset 0.2` | Shift lyrics later by 0.2 s (negative for earlier) |
| `--font`, `--font-size` | Change the lyric font |
| `--fps 30` | Faster render, less smooth (default 60) |
| `--encoder cpu` | Encode without the GPU. By default an NVIDIA GPU is used when there is one |

## How it works

- **Rhymes** are analyzed in five dimensions, and `analyze_rhymes.py` prints a report on each:
  - *Sound*: the hue is the vowel (a = warm, i/e = blue to violet, o/u = green) and the shade is
    the ending. Same color means a full rhyme, same hue means the vowels match.
  - *Length*: multisyllabic rhymes across words, such as "huwag kang matakot magkamali" and
    "huwag kang masyadong magmadali". Rare sounds count for more than the common "a".
  - *Position*: end rhymes form the A/B/C scheme; the others are internal rhymes.
  - *Wordplay*: highlighted like any other rhyme, and listed by kind in the report.
    - Homophones: "tulang" / "'to lang", or a word with two meanings coming back in
      another form, such as "suka" (vinegar) / "naisuka" (vomited).
    - Mosaic rhymes: one word against several, such as "susmariya" / "bus, tamiya". Between
      neighbouring lines the vowel melody is enough: "nangangamusta" / "ka nang naroon sa".
    - Tense rhymes: verbs in the same tense ("tutulungan, tutulugan, tututukan") or one
      verb in two tenses ("madapa" / "madadapa").
  - *Time*: each syllable is linked to the earlier ones it answers.

  Sounds follow Tagalog *tugma*: final consonants rhyme within their family (b, d, g, k, p, t or
  m, n, ng). English is matched by spelling, so English-heavy verses are less accurate.
  Double meanings come from a short list of roots in `rhyme_devices.py`, and verb roots from
  `tagalog_verbs.py`; add words there when a song uses one that is missing.
- **Timing**: online lyrics only say when each line starts, and often belong to a release that
  starts seconds earlier or later than your audio. `align_lyrics.py` isolates the vocals with
  Demucs, then matches the text to them letter by letter. It lists any lines it is unsure
  about, usually sung choruses. To correct a syllable by hand, edit its `start_sec` in the
  `_rhymes.json` file. Without this step word times are only estimates.
- **Licence note**: the alignment model (Meta MMS) is licensed for non-commercial use.

## Tests

```bash
pip install pytest
pytest
```
