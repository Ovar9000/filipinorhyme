# filipinorhyme

Turns a Filipino rap verse into a rhyme-highlight video. Each syllable appears as it is
rapped, already colored by its rhyme, and finished lines roll up the screen like a live
transcript.

## Setup

Needs Python 3.10+ and [ffmpeg](https://ffmpeg.org) on your PATH.

```bash
pip install -r requirements.txt
```

## Make a video

```bash
# 1. Fetch timestamped lyrics from LRCLIB (no API key needed)
python get_lyrics.py "Loonie Tao Lang"

# 2. Get the audio and cut both audio and lyrics to one verse
python get_audio.py --query "Loonie Tao Lang" --start 1:14 --end 1:52.4 --lyrics lyrics/loonie-tao-lang.json

# 3. Detect and color the rhymes
python analyze_rhymes.py lyrics/loonie-tao-lang_clip.json

# 4. Render
python render_video.py lyrics/loonie-tao-lang_clip_rhymes.json --audio audio/loonie-tao-lang_clip.mp3
```

The video is saved to `output/`. The `audio/`, `lyrics/` and `output/` folders are ignored by
git, because songs and lyrics are copyrighted.

## Options

**`get_lyrics.py`**: use `--list` to see every match and `--pick N` to choose one. Pick a
`synced` result, since plain lyrics have no timestamps to render from. `--artist` and
`--track` narrow the search.

**`get_audio.py`**: use `--file song.mp3` in place of `--query` to cut a file you already have.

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
| `--fps 60` | Smoother motion, slower render |

## How it works

- **Rhymes**: words are split into syllables using Tagalog and Taglish spelling rules. The
  detector matches 3-syllable endings, then 2-syllable endings, then single syllables, and
  finally makes sure the line endings of a couplet share a color.
- **Timing**: LRC lyrics only say when each line starts, so the time of each syllable inside a
  line is an estimate based on syllable length and punctuation. To correct one, edit its
  `start_sec` in the `_rhymes.json` file and render again.

## Tests

```bash
pip install pytest
pytest
```
