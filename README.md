# filipinorhyme

Turns a Filipino rap verse into a rhyme-highlight video. Each syllable pops in as it is
rapped, already colored by its rhyme, and finished lines roll up the screen like a live
transcript. When a line's end rhyme lands, the words it rhymes with light up again.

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
| `--vertical` | 1080x1920 for Reels, TikTok and Shorts |
| `--theme dark` | Dark background |
| `--image artist.png` | Portrait beside the lyrics, or below them when vertical |
| `--reveal sweep` | Show all lyrics up front and sweep the highlight across them |
| `--offset 0.2` | Shift lyrics later by 0.2 s (negative for earlier) |
| `--font`, `--font-size` | Change the lyric font |
| `--fps 30` | Faster render, less smooth (default 60) |

## How it works

- **Rhymes**: phrases are compared, not just words, so "huwag kang" rhymes with "humakbang" and
  "hanggang". Sounds follow Tagalog *tugma*: e/i and o/u count as the same vowel, and final
  consonants rhyme within their family (b, d, g, k, p, t or m, n, ng). Everything that rhymes
  gets one color, and `analyze_rhymes.py` prints the scheme (A, B, C...) with the phrases in
  each. English is matched by spelling, so English-heavy verses are less accurate.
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
