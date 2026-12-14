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
| `--no-zoom` | Skip the outro zoom-out overview of the full highlighted verse |
| `--encoder cpu` | Encode without the GPU. By default an NVIDIA GPU is used when there is one |

## How it works

- **Rhymes** are analyzed **audio-first** (when aligned with `align_lyrics.py`) and fall back cleanly
  to Tagalog *tugma* text rules when lyrics have no audio alignment. `analyze_rhymes.py` reports
  every dimension:
  - *Sound*: a compact neural audio-rime encoder (`models/audio_rhyme.pt`, ~5 MB) piggybacks on
    the same Meta MMS forward pass used for forced alignment (zero extra speech model downloads)
    to hear spoken vowels, codas, onsets, and delivery prominence directly from the isolated
    vocals. That means word bending, slang, and English/Taglish loanwords are highlighted by how
    they **actually sound** when rapped, and rhyming families share a consistent color.
  - *Length*: multisyllabic rhymes across words, such as "huwag kang matakot magkamali" and
    "huwag kang masyadong magmadali", scored by acoustic rarity bits.
  - *Position*: end rhymes form the A/B/C scheme; the others are internal rhymes.
  - *Wordplay*: highlighted like any other rhyme, and listed by kind in the report.
    - Homophones: spoken sound-alikes across different words ("tulang" / "'to lang", or English /
      Taglish sound-alikes), plus roots with two meanings ("suka" vinegar / "naisuka" vomited).
    - Holorhymes: full-clause or near full-line phonetic twins heard across neighbouring bars.
    - Mosaic rhymes: one word against several, such as "susmariya" / "bus, tamiya". Between
      neighbouring lines the vowel melody is enough: "nangangamusta" / "ka nang naroon sa".
    - Tense rhymes: verbs in the same tense ("tutulungan, tutulugan, tututukan") or one
      verb in two tenses ("madapa" / "madadapa").
    - Alliteration: runs of 3+ nearby content words sharing a spoken initial onset.
  - *Time*: each syllable is linked to the earlier ones it answers.
- **Timing**: online lyrics only say when each line starts, and often belong to a release that
  starts seconds earlier or later than your audio. `align_lyrics.py` isolates the vocals with
  Demucs (FP16 on CUDA), matches the text letter by letter, and attaches compact quantized
  spoken-sound descriptors to every aligned syllable. It lists any lines it is unsure about,
  usually sung choruses. To correct a syllable by hand, edit its `start_sec` in the
  `_rhymes.json` file. Without this step word times are only estimates.
- **Licence note**: the alignment model (Meta MMS) is licensed for non-commercial use.

## Tests

```bash
pip install pytest
pytest
```
