"""Step 4: Render the rhyme-highlight video from `_rhymes.json`.

The lyrics are already written on the page. As each syllable is rapped, its rhyme
color sweeps over it, always in the middle of the screen, while finished lines roll
up and the next ones roll in. When a syllable answers an earlier rhyme, the earlier
one lights up at the same moment, and each finished line gets its end-rhyme letter.
Wordplay is underlined, and the legend at the top lights up when it lands.

`--reveal appear` hides the lyrics until they are rapped instead.

Every position is computed from the time alone, so motion is the same at any fps.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import shutil
import subprocess
import sys
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from PIL import Image, ImageChops, ImageDraw, ImageFilter, ImageFont

from timing import add_syllable_times

RGB = tuple[int, int, int]

SYNC_LEAD_SEC = 0.04  # show a syllable just before it is heard, so it never feels late

POP_SEC = 0.24  # how long a syllable takes to land when words appear
MIN_SWEEP_SEC, MAX_SWEEP_SEC = 0.08, 0.3  # how long the color takes to cross a syllable
GLOW_SEC = 0.6  # afterglow of a highlighted syllable
ECHO_SEC = 0.8  # how long an earlier rhyme stays lit when it is answered

ROLL_LEAD_SEC = 0.2  # start rolling before the next row's first syllable
ROLL_SPEED = 15.0  # spring stiffness: higher is snappier
ROLL_DAMPING = 0.74  # below 1 overshoots a little
SIDE_SCALE = 0.76  # size of the other rows next to the current one
PAST_ALPHA = 0.62
UNSUNG_ALPHA = 0.5

TINT_SEC = 0.8  # time for the background to take on a new rhyme color
TAIL_SEC = 1.5  # hold after the last line when no duration is known
PAD = 28  # room around a syllable for its overshoot and glyph overhang
GLOW_PAD = 56

FONT_CANDIDATES = {
    "regular": [
        r"C:\Windows\Fonts\seguisb.ttf",
        r"C:\Windows\Fonts\segoeui.ttf",
        r"C:\Windows\Fonts\arial.ttf",
        "/System/Library/Fonts/Supplemental/Arial.ttf",
        "/usr/share/fonts/truetype/noto/NotoSans-Medium.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    ],
    "bold": [
        r"C:\Windows\Fonts\segoeuib.ttf",
        r"C:\Windows\Fonts\arialbd.ttf",
        "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
        "/usr/share/fonts/truetype/noto/NotoSans-Bold.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    ],
}


# Underline pattern and legend label of each kind of wordplay: (drawn px, gap px)
WORDPLAY = {
    "homophone": ((1, 0), "homophone"),
    "mosaic": ((16, 8), "mosaic rhyme"),
    "tense": ((5, 6), "tense rhyme"),
}
UNDERLINE = 5  # px thick
LEGEND_SEC = 1.6  # how long a legend entry stays lit


@dataclass
class Piece:
    """A syllable (or punctuation mark) placed on a row."""

    text: str
    x: float
    width: float
    start: float
    color: str | None = None
    ends_line: bool = False
    round_left: bool = True
    round_right: bool = True
    word_start: bool = True
    word_end: bool = True
    span: int | None = None  # pieces with the same span form one rhyming phrase
    device: str | None = None  # kind of wordplay it belongs to
    lead: float = 0.0  # gap to the left that the box covers, to join two words
    sweep: float = 0.2  # seconds the color takes to cross it
    answered: list[float] = field(default_factory=list)  # when later rhymes answer it
    sprite: Image.Image | None = None
    glow: Image.Image | None = None


@dataclass
class Row:
    """One visual row; a lyric line that wraps becomes several."""

    pieces: list[Piece]
    gap: int  # space below
    start: float
    width: float
    scheme: str | None = None  # end-rhyme letter, on the last row of a line
    settled: Image.Image | None = None  # the row with everything rapped so far
    settled_count: int = 0
    resting: dict[str, Image.Image] = field(default_factory=dict)  # shrunk copies
    badge: Image.Image | None = None


def _spring(elapsed: float) -> float:
    """0 -> 1 with a slight overshoot."""
    if elapsed <= 0:
        return 0.0
    wd = ROLL_SPEED * math.sqrt(1 - ROLL_DAMPING**2)
    decay = math.exp(-ROLL_DAMPING * ROLL_SPEED * elapsed)
    return 1 - decay * (
        math.cos(wd * elapsed) + ROLL_DAMPING * ROLL_SPEED / wd * math.sin(wd * elapsed)
    )


def _ease_out_back(u: float, overshoot: float) -> float:
    """0 -> 1, shooting past 1 before settling."""
    return 1 + (overshoot + 1) * (u - 1) ** 3 + overshoot * (u - 1) ** 2


def _with_alpha(img: Image.Image, k: float) -> Image.Image:
    if k >= 0.999:
        return img
    out = img.copy()
    out.putalpha(img.getchannel("A").point([int(v * max(0.0, k)) for v in range(256)]))
    return out


def _hex_to_rgb(hex_color: str) -> RGB:
    h = hex_color.lstrip("#")
    return int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)


def _load_font(size: int, weight: str, override: Path | None = None) -> ImageFont.FreeTypeFont:
    candidates = [str(override)] if override else FONT_CANDIDATES[weight]
    for path in candidates:
        if Path(path).exists():
            return ImageFont.truetype(path, size=size)
    if override:
        raise FileNotFoundError(f"Font not found: {override}")
    return ImageFont.load_default(size)


def _make_radial_bg(width: int, height: int, center: RGB, edge: RGB) -> Image.Image:
    """Radial gradient with a little grain, which hides 8-bit color banding."""
    if center == edge:
        return Image.new("RGB", (width, height), center)
    mask = Image.radial_gradient("L").resize((width, height), Image.Resampling.BICUBIC)
    # radial_gradient reaches 255 in the corners
    mask = mask.point([int(255 * min(1.0, v / 255) ** 1.6) for v in range(256)])
    bg = Image.composite(
        Image.new("RGB", (width, height), edge), Image.new("RGB", (width, height), center), mask
    )
    grain = Image.effect_noise((width, height), 2).convert("RGB")
    return ImageChops.add(bg, grain, scale=1, offset=-128)


def _split_units(tokens: list[dict[str, Any]]) -> list[list[dict[str, Any]]]:
    """Group tokens into unbreakable units: a word with its punctuation, or a space."""
    units: list[list[dict[str, Any]]] = []
    glue = False
    for tok in tokens:
        parts = [tok] if tok.get("is_word") else [
            {"text": t, "is_word": False} for t in re.split(r"(\s+)", tok["text"]) if t
        ]
        for part in parts:
            is_space = not part["text"].strip()
            if glue and not is_space:
                units[-1].append(part)
            else:
                units.append([part])
            glue = not is_space
    return units


def _layout_line(
    line: dict[str, Any],
    font: ImageFont.FreeTypeFont,
    max_width: int,
    index: dict[tuple[int, int], Piece],
) -> list[list[Piece]]:
    """Place a line's syllables, wrapping between words. Returns rows of pieces.

    Fills `index` with the piece of each (token, syllable).
    """
    token_of = {id(tok): i for i, tok in enumerate(line["tokens"])}
    rows: list[list[Piece]] = [[]]
    x = 0.0
    last_start = line["start_sec"]

    for unit in _split_units(line["tokens"]):
        unit_width = sum(font.getlength(part["text"]) for part in unit)
        if not unit[0]["text"].strip():
            x += unit_width
            continue
        if rows[-1] and x + unit_width > max_width:
            x = 0.0
            rows.append([])

        # Opening punctuation appears together with the word it belongs to
        first_syl = next((p["syllables"][0] for p in unit if p.get("is_word")), None)
        if first_syl is not None:
            last_start = first_syl["start_sec"]

        for part in unit:
            syllables = part["syllables"] if part.get("is_word") else [{"text": part["text"]}]
            last = len(syllables) - 1
            for i, syl in enumerate(syllables):
                last_start = syl.get("start_sec", last_start)
                width = font.getlength(syl["text"])
                piece = Piece(
                    text=syl["text"],
                    x=x,
                    width=width,
                    start=last_start,
                    color=syl.get("color"),
                    span=syl.get("rhyme_span"),
                    device=syl.get("device"),
                    word_start=i == 0,
                    word_end=i == last,
                )
                rows[-1].append(piece)
                if part.get("is_word"):
                    index[token_of[id(part)], i] = piece
                x += width
    if index:
        index[max(index)].ends_line = True
    for row in rows:
        _join_phrases(row)
    return rows


def _join_phrases(row: list[Piece]) -> None:
    """Draw each rhyming phrase as one continuous box, even across words."""
    for before, mark, after in zip(row, row[1:], row[2:]):
        if mark.span is None and before.span is not None and before.span == after.span:
            # The hyphen inside 'pag-asa'
            mark.color, mark.span = before.color, before.span
            mark.device = before.device if before.device == after.device else None
    for left, right in zip(row, row[1:]):
        if left.span is not None and left.span == right.span:
            left.round_right = right.round_left = False
            left.word_end = right.word_start = False
            right.lead = min(float(PAD), right.x - left.x - left.width)


def _draw_pattern(
    draw: ImageDraw.ImageDraw,
    left: int,
    right: int,
    top: int,
    pattern: tuple[int, int],
    ink: tuple[int, int, int, int],
    phase: int = 0,
) -> None:
    """A solid, dashed or dotted line. `phase` keeps it even across neighbouring syllables."""
    on, off = pattern
    for x in range(left, right):
        if (x + phase) % (on + off) < on:
            draw.line([x, top, x, top + UNDERLINE - 1], fill=ink)


class Renderer:
    def __init__(
        self,
        data: dict[str, Any],
        vertical: bool = False,
        dark: bool = False,
        reveal: str = "sweep",
        font_size: int | None = None,
        font_path: Path | None = None,
        image_path: Path | None = None,
        offset: float = 0.0,
    ) -> None:
        raw_lines = data.get("lines", [])
        if not raw_lines:
            raise ValueError("No lines found in rhymes JSON.")
        if any(line.get("start_sec") is None for line in raw_lines):
            raise ValueError(
                "These lyrics have no timestamps, so they cannot be synced. "
                "Use get_lyrics.py --list to pick a 'synced' result."
            )
        if any("end_rhyme" not in line for line in raw_lines):
            raise ValueError("Rhyme data missing or outdated. Run analyze_rhymes.py on the lyrics.")
        add_syllable_times(raw_lines)

        self.width, self.height = (1080, 1920) if vertical else (1920, 1080)
        self.vertical = vertical
        self.header_h = 124 if vertical else 68
        self.prewritten = reveal == "sweep"
        self.offset = offset
        self.dark = dark
        self.text_rgb: RGB = (242, 242, 245) if dark else (16, 16, 18)
        self.font = _load_font(font_size or 60, "regular", font_path)
        self.badge_font = _load_font(30, "bold")
        self.ascent, self.descent = self.font.getmetrics()
        self.row_h = self.ascent + self.descent + 18
        # The area lyrics may use, with the end-rhyme letters in the left margin.
        # A portrait takes its share of it.
        self.left, self.right = (104, self.width - 56) if vertical else (150, self.width - 110)
        self.bg = self._draw_background(data, dark)
        self.bottom = self.height
        self.portrait: Image.Image | None = None
        if image_path:
            self._place_portrait(image_path, vertical)
        self.rows: list[Row] = []
        self._build_rows(raw_lines)
        self._build_legend(data)
        self.endings = [p for row in self.rows for p in row.pieces if p.ends_line and p.color]

        last_end = max(line.get("end_sec") or line["start_sec"] + TAIL_SEC for line in raw_lines)
        self.duration = max(float(data.get("duration_sec") or 0.0), last_end)

        body = self.bottom - self.header_h
        self.focus_y = self.header_h + (body - self.row_h) // 2
        fade_h = int(body * 0.16)
        self.fade_out = Image.linear_gradient("L").resize((self.width, fade_h))
        self.fade_in = self.fade_out.transpose(Image.Transpose.FLIP_TOP_BOTTOM)
        self.header = self.bg.crop((0, 0, self.width, self.header_h))
        self.tint_mask = self._draw_tint_mask(0.34 if dark else 0.26)

    def _build_rows(self, raw_lines: list[dict[str, Any]]) -> None:
        placed: dict[tuple[int, int, int], Piece] = {}
        for line_idx, raw in enumerate(raw_lines):
            index: dict[tuple[int, int], Piece] = {}
            wrapped = [r for r in _layout_line(raw, self.font, self.right - self.left, index) if r]
            placed.update({(line_idx, *key): piece for key, piece in index.items()})
            for i, pieces in enumerate(wrapped):
                last = i + 1 == len(wrapped)
                self.rows.append(
                    Row(
                        pieces=pieces,
                        gap=18 if last else 2,
                        start=pieces[0].start,
                        width=pieces[-1].x + pieces[-1].width,
                        scheme=raw["end_rhyme"] if last else None,
                    )
                )

        pieces = [p for row in self.rows for p in row.pieces]
        for piece, following in zip(pieces, pieces[1:]):
            gap = following.start - piece.start
            piece.sweep = min(MAX_SWEEP_SEC, max(MIN_SWEEP_SEC, gap))

        for line_idx, raw in enumerate(raw_lines):
            for tok_idx, tok in enumerate(raw["tokens"]):
                for syl_idx, syl in enumerate(tok["syllables"]):
                    answer = placed[line_idx, tok_idx, syl_idx]
                    for earlier in syl.get("answers", []):
                        placed[tuple(earlier)].answered.append(answer.start)
        self.placed = placed

    def _build_legend(self, data: dict[str, Any]) -> None:
        """Legend entries for the wordplay in this song: (position, idle, lit, landing times)."""
        self.legend: list[tuple[tuple[int, int], Image.Image, Image.Image, list[float]]] = []
        times: dict[str, list[float]] = {}
        for play in data.get("rhymes", {}).get("wordplay", []):
            piece = self.placed[tuple(play["lands_on"])]
            times.setdefault(play["kind"], []).append(piece.start)
        font = _load_font(24, "bold")
        entries = []
        for kind, (pattern, label) in WORDPLAY.items():
            if kind not in times:
                continue
            width = round(font.getlength(label)) + 78
            idle, lit = (Image.new("RGBA", (width, 38), (*self.text_rgb, 0)) for _ in range(2))
            ImageDraw.Draw(lit).rounded_rectangle([0, 0, width - 1, 37], 19, fill=self.text_rgb)
            paper = (14, 15, 18) if self.dark else (255, 255, 255)
            for img, ink in ((idle, self.text_rgb), (lit, paper)):
                draw = ImageDraw.Draw(img)
                _draw_pattern(draw, 14, 54, 17, pattern, (*ink, 255), phase=-14)
                draw.text((64, 18), label, font=font, fill=(*ink, 255), anchor="lm")
            entries.append((_with_alpha(idle, 0.5), lit, times[kind]))
        if self.vertical:
            x, y = self.left - 14, 74  # its own line, below the title
        else:
            x, y = self.width - 44 - sum(e[0].width + 8 for e in entries), 14
        for idle, lit, landed in entries:
            self.legend.append(((x, y), idle, lit, landed))
            x += idle.width + 8

    def _draw_legend(self, frame: Image.Image, t: float) -> None:
        for pos, idle, lit, times in self.legend:
            frame.paste(idle, pos, idle)
            age = min((t - time for time in times if time <= t), default=LEGEND_SEC)
            if age < LEGEND_SEC:
                strength = min(1.0, age / 0.08, (LEGEND_SEC - age) / 0.5)
                glow = _with_alpha(lit, strength)
                frame.paste(glow, pos, glow)

    def _draw_background(self, data: dict[str, Any], dark: bool) -> Image.Image:
        bg = _make_radial_bg(
            self.width,
            self.height,
            center=(38, 40, 47) if dark else (255, 255, 255),
            edge=(14, 15, 18) if dark else (255, 255, 255),
        )
        draw = ImageDraw.Draw(bg)
        bar, ink, rule = (
            ((0, 0, 0), (245, 245, 245), (0, 0, 0))
            if dark
            else ((255, 255, 255), (16, 16, 18), (222, 223, 226))
        )
        draw.rectangle([0, 0, self.width, self.header_h - 1], fill=bar)
        draw.line([0, self.header_h - 2, self.width, self.header_h - 2], fill=rule, width=2)
        draw.text(
            (self.left, 42 if self.vertical else self.header_h // 2),
            " - ".join(t for t in (data.get("artist"), data.get("track")) if t),
            font=_load_font(28, "bold"),
            fill=ink,
            anchor="lm",
        )
        return bg

    def _draw_tint_mask(self, strength: float) -> Image.Image:
        """Soft light around the current row that takes on the rhyme color."""
        size = (int(self.width * 1.3), int(self.height * 0.95))
        blob = ImageChops.invert(Image.radial_gradient("L")).resize(size, Image.Resampling.BICUBIC)
        # The gradient is 181 at the middle of each edge: be fully dark by then
        blob = blob.point(
            [int(255 * strength * max(0.0, 1 - (255 - v) / 178) ** 1.5) for v in range(256)]
        )
        # Grain inside the light only, so it has no bands and the page stays clean
        grainy = ImageChops.add(blob, Image.effect_noise(size, 4), scale=1, offset=-128)
        blob = Image.composite(grainy, blob, blob.point([255 * (v > 3) for v in range(256)]))
        mask = Image.new("L", (self.width, self.height), 0)
        center_y = self.focus_y + self.row_h // 2
        mask.paste(blob, (int(self.width * 0.35) - size[0] // 2, center_y - size[1] // 2))
        return mask

    def _place_portrait(self, path: Path, vertical: bool) -> None:
        """Fit the portrait where it cannot cover the lyrics."""
        img = Image.open(path).convert("RGBA")
        box_w, box_h = (
            (self.width, int(self.height * 0.26))
            if vertical
            else (int(self.width * 0.3), int(self.height * 0.8))
        )
        ratio = min(box_w / img.width, box_h / img.height)
        size = (max(1, round(img.width * ratio)), max(1, round(img.height * ratio)))
        self.portrait = img.resize(size, Image.Resampling.LANCZOS)
        x = (self.width - size[0]) // 2 if vertical else self.width - size[0]
        self.portrait_pos = (x, self.height - size[1])
        if vertical:
            self.bottom = self.portrait_pos[1]
        else:
            self.right = x - 60

    def _blank(self, row: Row) -> Image.Image:
        size = (math.ceil(row.width) + 2 * PAD + 2, self.row_h + 2 * PAD)
        return Image.new("RGBA", size, (*self.text_rgb, 0))

    def _draw_piece(self, piece: Piece, highlight: bool = True) -> Image.Image:
        """Draw one syllable, on its rhyme color when it has one."""
        # Keep the sub-pixel part of x so letters stay evenly spaced
        frac = piece.x - math.floor(piece.x)
        size = (math.ceil(piece.width + frac) + 2 * PAD, self.row_h + 2 * PAD)
        boxed = highlight and piece.color is not None
        img = Image.new("RGBA", size, (*self.text_rgb, 0))
        if boxed:
            # PIL shapes are not anti-aliased: draw the box large and shrink it
            scale = 4
            mask = Image.new("L", (size[0] * scale, size[1] * scale), 0)
            # Snap edges to whole pixels so neighbouring boxes meet without a seam.
            # Only widen at the edges of a word, or the box would cover letters.
            origin = math.floor(piece.x)
            left = PAD + round(piece.x - piece.lead) - origin - (4 if piece.word_start else 0)
            right = PAD + round(piece.x + piece.width) - origin + (4 if piece.word_end else 0)
            radius = min(10, (right - left - 1) // 2)  # Pillow rejects wider corners
            ImageDraw.Draw(mask).rounded_rectangle(
                [left * scale, (PAD + 4) * scale, right * scale - 1, (PAD + self.row_h - 6) * scale],
                radius=radius * scale,
                fill=255,
                corners=(piece.round_left, piece.round_right, piece.round_right, piece.round_left),
            )
            img.paste(
                (*_hex_to_rgb(piece.color), 255),
                (0, 0),
                mask.resize(size, Image.Resampling.BOX),  # keeps joined edges seamless
            )
            if piece.device:
                _draw_pattern(
                    ImageDraw.Draw(img),
                    left + (3 if piece.round_left else 0),
                    right - (3 if piece.round_right else 0),
                    PAD + self.row_h - 2,
                    WORDPLAY[piece.device][0],
                    (*self.text_rgb, 255),
                    phase=origin - PAD,
                )
        fill = (14, 14, 16, 255) if boxed else (*self.text_rgb, 255)
        ImageDraw.Draw(img).text((PAD + frac, PAD + 8), piece.text, font=self.font, fill=fill)
        return img

    def _draw_glow(self, piece: Piece) -> Image.Image:
        """Blurred halo in the syllable's rhyme color."""
        size = (math.ceil(piece.width) + 2 * GLOW_PAD, self.row_h + 2 * GLOW_PAD)
        mask = Image.new("L", size, 0)
        ImageDraw.Draw(mask).rectangle(
            [GLOW_PAD - 6, GLOW_PAD - 4, size[0] - GLOW_PAD + 6, size[1] - GLOW_PAD + 2], fill=255
        )
        glow = Image.new("RGBA", size, (*_hex_to_rgb(piece.color), 0))
        glow.putalpha(mask.filter(ImageFilter.GaussianBlur(GLOW_PAD / 3)))
        return glow

    def _stamp(self, target: Image.Image, piece: Piece, sprite: Image.Image) -> None:
        target.alpha_composite(sprite, (math.floor(piece.x), 0))

    def _sprite(self, piece: Piece) -> Image.Image:
        if piece.sprite is None:
            piece.sprite = self._draw_piece(piece)
        return piece.sprite

    def _landing_sec(self, piece: Piece) -> float:
        return piece.sweep if self.prewritten else POP_SEC

    def _settle(self, row: Row, t: float) -> None:
        """Bake finished syllables into the row's bitmap."""
        if row.settled is None:
            row.settled = self._blank(row)
            if self.prewritten:
                for piece in row.pieces:
                    self._stamp(row.settled, piece, self._draw_piece(piece, highlight=False))
                row.settled = _with_alpha(row.settled, UNSUNG_ALPHA)
        while row.settled_count < len(row.pieces):
            piece = row.pieces[row.settled_count]
            if t < piece.start + self._landing_sec(piece):
                break
            self._stamp(row.settled, piece, self._sprite(piece))
            row.settled_count += 1

    def _echo(self, piece: Piece, t: float) -> float:
        """How strongly a finished syllable is lit by the one answering it, 0..1."""
        best = 0.0
        for time in piece.answered:
            age = t - time
            if 0 <= age < ECHO_SEC:
                best = max(best, min(1.0, age / 0.06) * (1 - age / ECHO_SEC) ** 1.3)
        return best

    def _background(self, t: float) -> Image.Image:
        """The backdrop, lit by the color of the latest end rhyme."""
        landed = [p for p in self.endings if p.start <= t]
        if not landed:
            return self.bg.copy()
        new = _hex_to_rgb(landed[-1].color)
        old = _hex_to_rgb(landed[-2].color) if len(landed) > 1 else None
        u = min(1.0, (t - landed[-1].start) / TINT_SEC)
        u = u * u * (3 - 2 * u)
        mask = self.tint_mask
        if old is None:
            mask = mask.point([int(v * u) for v in range(256)])
            old = new
        rgb = tuple(round(a + (b - a) * u) for a, b in zip(old, new))
        return Image.composite(Image.new("RGB", self.bg.size, rgb), self.bg, mask)

    def _layout(self, t: float) -> list[tuple[Row, float, float, float]]:
        """(row, top, scale, done) for each row on screen at time t.

        `done` goes 0 -> 1 as a row hands over to the next one.
        """
        done = [_spring(t + ROLL_LEAD_SEC - nxt.start) for nxt in self.rows[1:]] + [0.0]
        arrived = [1.0, *done[:-1]]
        scales = [SIDE_SCALE + (1 - SIDE_SCALE) * (a - d) for a, d in zip(arrived, done)]
        heights = [self.row_h * s + row.gap for s, row in zip(scales, self.rows)]

        y = self.focus_y - sum(d * h for d, h in zip(done, heights))
        placed = []
        for row, height, scale, d in zip(self.rows, heights, scales, done):
            if y + height + PAD > self.header_h and y - PAD < self.bottom:
                placed.append((row, y, scale, d))
            y += height
        return placed

    def _paste_row(self, frame: Image.Image, row: Row, left: float, top: float, scale: float, done: float) -> None:
        """Paste the row's bitmap, whose top left corner is at (left, top)."""
        resting = "past" if done > 0.998 else "next" if done == 0 else None
        finished = row.settled_count == len(row.pieces)
        if abs(scale - 1) < 0.002:
            frame.paste(row.settled, (round(left), round(top)), row.settled)
        elif (
            abs(scale - SIDE_SCALE) < 0.001
            and resting
            and (finished if resting == "past" else row.settled_count == 0)
        ):
            if resting not in row.resting:
                size = tuple(round(v * SIDE_SCALE) for v in row.settled.size)
                small = row.settled.resize(size, Image.Resampling.LANCZOS)
                row.resting[resting] = _with_alpha(small, PAST_ALPHA) if resting == "past" else small
            small = row.resting[resting]
            frame.paste(small, (round(left), round(top)), small)
        else:
            # Moving: resample at the exact sub-pixel position so it glides
            x0, y0 = math.floor(left), math.floor(top)
            size = tuple(math.ceil(v * scale) + 1 for v in row.settled.size)
            inv = 1 / scale
            moving = row.settled.transform(
                size,
                Image.Transform.AFFINE,
                (inv, 0, (x0 - left) * inv, 0, inv, (y0 - top) * inv),
                Image.Resampling.BICUBIC,
            )
            moving = _with_alpha(moving, 1 - (1 - PAST_ALPHA) * min(1.0, done))
            frame.paste(moving, (x0, y0), moving)

    def _paste_glow(
        self, frame: Image.Image, piece: Piece, x: float, y: float, scale: float, alpha: float
    ) -> None:
        if piece.glow is None:
            piece.glow = self._draw_glow(piece)
        glow = piece.glow
        if scale < 0.998:
            size = (round(glow.width * scale), round(glow.height * scale))
            glow = glow.resize(size, Image.Resampling.BILINEAR)
        glow = _with_alpha(glow, alpha)
        corner = (round(x + (piece.x - GLOW_PAD) * scale), round(y - GLOW_PAD * scale))
        frame.paste(glow, corner, glow)

    def _draw_row(
        self, frame: Image.Image, t: float, row: Row, y: float, scale: float, done: float
    ) -> None:
        if t < row.start and not self.prewritten:
            return
        self._settle(row, t)
        x = self.left
        # Top left of the row's bitmap, whose padding shrinks with it
        left, top = x - PAD * scale, y - PAD * scale
        finished = row.pieces[: row.settled_count]
        landing = [p for p in row.pieces[row.settled_count :] if p.start <= t]
        echoes = [(p, e) for p in finished if p.color and (e := self._echo(p, t)) > 0.02]

        for piece in finished + landing:
            age = t - piece.start
            if piece.color and age < GLOW_SEC:
                self._paste_glow(frame, piece, x, y, scale, 0.75 * (1 - age / GLOW_SEC) ** 2)
        for piece, echo in echoes:
            self._paste_glow(frame, piece, x, y, scale, 0.7 * echo)

        self._paste_row(frame, row, left, top, scale, done)
        for piece in landing:
            u = (t - piece.start) / self._landing_sec(piece)
            if self.prewritten:
                self._paste_swept(frame, piece, left, y, scale, u)
            else:
                start, overshoot = (0.5, 1.9) if piece.color else (0.8, 1.0)
                size = start + (1 - start) * _ease_out_back(u, overshoot)
                self._paste_scaled(frame, piece, left, y, scale, size, min(1.0, u / 0.3))
        for piece, echo in echoes:
            self._paste_scaled(frame, piece, left, y, scale, 1 + 0.06 * echo, min(1.0, echo * 1.6))

        if row.scheme:
            self._paste_badge(frame, row, y, scale, t)

    def _paste_swept(
        self, frame: Image.Image, piece: Piece, left: float, y: float, scale: float, u: float
    ) -> None:
        """Draw the part of a syllable the color has crossed so far."""
        sprite = self._sprite(piece)
        # The box starts before the letters when it bridges the gap between two words
        begin = PAD - piece.lead - 4
        edge = begin + (sprite.width - PAD + 4 - begin) * min(1.0, u)
        size = (max(1, round(edge * scale)), max(1, round(sprite.height * scale)))
        part = sprite.resize(size, Image.Resampling.BICUBIC, box=(0, 0, edge, sprite.height))
        pos = (round(left + math.floor(piece.x) * scale), round(y - PAD * scale))
        frame.paste(part, pos, part)

    def _paste_badge(self, frame: Image.Image, row: Row, y: float, scale: float, t: float) -> None:
        """The line's end-rhyme letter, which pops in when the line is finished."""
        ending = next(p for p in reversed(row.pieces) if p.ends_line)
        age = t - ending.start
        if age < 0:
            return
        if row.badge is None:
            side = 52
            row.badge = Image.new("RGBA", (side, side), (0, 0, 0, 0))
            draw = ImageDraw.Draw(row.badge)
            ink = (235, 235, 240, 255) if self.dark else (30, 30, 34, 255)
            draw.ellipse([2, 2, side - 3, side - 3], fill=ink)
            paper = (20, 20, 24) if self.dark else (245, 245, 245)
            draw.text((side / 2, side / 2), row.scheme, font=self.badge_font, fill=paper, anchor="mm")
        echo = self._echo(ending, t)
        size = max(1, round(52 * scale * _ease_out_back(min(1.0, age / 0.3), 1.9) * (1 + 0.2 * echo)))
        badge = row.badge.resize((size, size), Image.Resampling.BICUBIC)
        past = PAST_ALPHA + (1 - PAST_ALPHA) * max(echo, (scale - SIDE_SCALE) / (1 - SIDE_SCALE))
        badge = _with_alpha(badge, min(1.0, past))
        cx, cy = self.left - 50, y + self.row_h * scale / 2
        frame.paste(badge, (round(cx - size / 2), round(cy - size / 2)), badge)

    def _paste_scaled(
        self,
        frame: Image.Image,
        piece: Piece,
        left: float,
        y: float,
        row_scale: float,
        size: float,
        alpha: float,
    ) -> None:
        """Draw one syllable over its row, scaled around its own center."""
        sprite = self._sprite(piece)
        cx = left + (math.floor(piece.x) + sprite.width / 2) * row_scale
        cy = y + self.row_h / 2 * row_scale
        k = row_scale * size
        dims = (max(1, round(sprite.width * k)), max(1, round(sprite.height * k)))
        if dims != sprite.size:
            sprite = sprite.resize(dims, Image.Resampling.BICUBIC)
        sprite = _with_alpha(sprite, alpha)
        frame.paste(sprite, (round(cx - dims[0] / 2), round(cy - dims[1] / 2)), sprite)

    def frame(self, t: float) -> Image.Image:
        """Draw the video at time t. Call with increasing t."""
        t += SYNC_LEAD_SEC - self.offset
        frame = self._background(t)
        fade_h = self.fade_in.height
        top_box = (0, self.header_h, self.width, self.header_h + fade_h)
        bottom_box = (0, self.bottom - fade_h, self.width, self.bottom)
        top, bottom = frame.crop(top_box), frame.crop(bottom_box)
        for row, y, scale, done in self._layout(t):
            self._draw_row(frame, t, row, y, scale, done)
        frame.paste(top, top_box, self.fade_in)
        frame.paste(bottom, bottom_box, self.fade_out)
        if self.bottom < self.height:
            rest = (0, self.bottom, self.width, self.height)
            frame.paste(self._background(t).crop(rest), rest)
        frame.paste(self.header, (0, 0))
        self._draw_legend(frame, t)
        if self.portrait is not None:
            frame.paste(self.portrait, self.portrait_pos, self.portrait)
        return frame


def render_video(
    rhymes_path: Path,
    out_path: Path,
    audio_path: Path | None = None,
    fps: int = 60,
    **options: Any,
) -> None:
    """Render the video. `options` are passed on to `Renderer`."""
    if shutil.which("ffmpeg") is None:
        raise RuntimeError("ffmpeg is required on PATH.")
    for path in (audio_path, options.get("image_path")):
        if path is not None and not path.exists():
            raise FileNotFoundError(f"File not found: {path}")

    data = json.loads(rhymes_path.read_text(encoding="utf-8"))
    if audio_path and not data.get("aligned"):
        print("Note: word times are estimates and may be seconds off. Run align_lyrics.py to fix.")
    renderer = Renderer(data, **options)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cmd = ["ffmpeg", "-y", "-loglevel", "error"]
    cmd += ["-f", "rawvideo", "-pix_fmt", "rgb24"]
    cmd += ["-s", f"{renderer.width}x{renderer.height}", "-r", str(fps), "-i", "-"]
    if audio_path:
        cmd += ["-i", str(audio_path), "-c:a", "aac", "-b:a", "192k", "-shortest"]
        cmd += ["-af", f"afade=t=out:st={max(0.0, renderer.duration - 0.5):.3f}:d=0.5"]
    cmd += ["-c:v", "libx264", "-pix_fmt", "yuv420p", "-preset", "veryfast", "-crf", "18"]
    cmd += ["-movflags", "+faststart", str(out_path)]

    total_frames = math.ceil(renderer.duration * fps)
    with tempfile.TemporaryFile() as stderr_file:
        proc = subprocess.Popen(
            cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=stderr_file
        )
        assert proc.stdin is not None
        try:
            for i in range(total_frames):
                proc.stdin.write(renderer.frame(i / fps).tobytes())
                if i % fps == 0:
                    print(f"\rRendering {i * 100 // total_frames:3d}%", end="", flush=True)
        except OSError:
            pass  # ffmpeg quit early: it may have failed, or -shortest ended the clip
        finally:
            try:
                proc.stdin.close()
            except OSError:
                pass
            code = proc.wait()
            print("\r" + " " * 20 + "\r", end="")
        if code != 0:
            stderr_file.seek(0)
            message = stderr_file.read().decode("utf-8", errors="ignore")
            raise RuntimeError(f"ffmpeg failed (exit {code}):\n{message}")


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Step 4: Render a rolling rhyme-highlight video from _rhymes.json."
    )
    parser.add_argument("rhymes_json", type=Path, help="Path to Step 2 _rhymes.json")
    parser.add_argument("--audio", type=Path, help="Trimmed audio file (.mp3/.wav)")
    parser.add_argument("--image", type=Path, help="Optional artist portrait (.png/.jpg)")
    parser.add_argument("--vertical", action="store_true", help="Render 1080x1920 vertical video")
    parser.add_argument("--theme", choices=["light", "dark"], default="light", help="Color theme")
    parser.add_argument(
        "--reveal",
        choices=["sweep", "appear"],
        default="sweep",
        help="sweep: lyrics are already written and the color sweeps over them (default); "
        "appear: words show up as they are rapped",
    )
    parser.add_argument(
        "--offset",
        type=float,
        default=0.0,
        help="Shift lyrics in seconds: positive = later, negative = earlier",
    )
    parser.add_argument("--font", type=Path, help="Lyric font file (.ttf/.otf)")
    parser.add_argument("--font-size", type=int, help="Lyric font size in pixels")
    parser.add_argument("--fps", type=int, default=60, help="Frames per second (default: 60)")
    parser.add_argument("--out", type=Path, help="Output MP4 path")
    args = parser.parse_args()

    if not args.rhymes_json.exists():
        print(f"File not found: {args.rhymes_json}", file=sys.stderr)
        return 1

    out_path = args.out or Path("output") / f"{args.rhymes_json.stem.removesuffix('_rhymes')}.mp4"
    try:
        render_video(
            args.rhymes_json,
            out_path,
            audio_path=args.audio,
            fps=args.fps,
            image_path=args.image,
            vertical=args.vertical,
            dark=args.theme == "dark",
            reveal=args.reveal,
            font_path=args.font,
            font_size=args.font_size,
            offset=args.offset,
        )
    except (RuntimeError, ValueError, FileNotFoundError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    print(f"Rendered video -> {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
