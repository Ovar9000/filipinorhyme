"""Step 4: Render the rhyme-highlight video from `_rhymes.json`.

The lyrics are already written on the page. As each syllable is rapped, its rhyme
color sweeps over it, always in the middle of the screen, while finished lines roll
up and the next ones roll in. Once colored, a word stays as it is. Each finished line
gets its end-rhyme letter in the margin.

`--reveal appear` hides the lyrics until they are rapped instead.

Every position is computed from the time alone, so motion is the same at any fps.
Sizes are written for 1080p and multiplied by `Renderer.unit`, so 4K is drawn natively.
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

from PIL import Image, ImageChops, ImageDraw, ImageFont

from timing import add_syllable_times

RGB = tuple[int, int, int]

SYNC_LEAD_SEC = 0.04  # show a syllable just before it is heard, so it never feels late

POP_SEC = 0.24  # how long a syllable takes to land when words appear
MIN_SWEEP_SEC, MAX_SWEEP_SEC = 0.08, 0.3  # how long the color takes to cross a syllable
LETTER_SEC = 0.25  # fade-in of the end-rhyme letter

ROLL_LEAD_SEC = 0.2  # start rolling before the next row's first syllable
ROLL_SPEED = 15.0  # spring stiffness: higher is snappier
ROLL_DAMPING = 0.74  # below 1 overshoots a little
SIDE_SCALE = 0.76  # size of the other rows next to the current one
PAST_ALPHA = 0.62
UNSUNG_ALPHA = 0.5

TAIL_SEC = 1.5  # hold after the last line when no duration is known
ZOOM_DELAY_SEC = 0.25  # beat after the final syllable before zooming out
ZOOM_OUT_SEC = 1.25  # smooth camera pull-back to show the whole verse
ZOOM_HOLD_SEC = 2.6  # hold on the full highlighted overview
PAD = 28  # room around a syllable for its overshoot and glyph overhang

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
    lead: float = 0.0  # gap to the left that the box covers, to join two words
    sweep: float = 0.2  # seconds the color takes to cross it
    sprite: Image.Image | None = None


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


def _spring(elapsed: float) -> float:
    """0 -> 1 with a slight overshoot."""
    if elapsed <= 0:
        return 0.0
    wd = ROLL_SPEED * math.sqrt(1 - ROLL_DAMPING**2)
    decay = math.exp(-ROLL_DAMPING * ROLL_SPEED * elapsed)
    if decay < 0.0005:
        return 1.0  # at rest: what is left is far less than a pixel
    return 1 - decay * (
        math.cos(wd * elapsed) + ROLL_DAMPING * ROLL_SPEED / wd * math.sin(wd * elapsed)
    )


def _ease_out_back(u: float, overshoot: float) -> float:
    """0 -> 1, shooting past 1 before settling."""
    return 1 + (overshoot + 1) * (u - 1) ** 3 + overshoot * (u - 1) ** 2


def _ease_in_out_cubic(u: float) -> float:
    """0 -> 1 smooth camera ease for the outro zoom-out."""
    u = max(0.0, min(1.0, u))
    return 4 * u**3 if u < 0.5 else 1 - (-2 * u + 2) ** 3 / 2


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
) -> list[list[Piece]]:
    """Place a line's syllables, wrapping between words. Returns rows of pieces."""
    final: Piece | None = None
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
                    word_start=i == 0,
                    word_end=i == last,
                )
                rows[-1].append(piece)
                if part.get("is_word"):
                    final = piece
                x += width
    if final:
        final.ends_line = True
    for row in rows:
        _join_phrases(row)
    return rows


def _join_phrases(row: list[Piece]) -> None:
    """Draw each rhyming phrase as one continuous box, even across words."""
    for before, mark, after in zip(row, row[1:], row[2:]):
        if mark.span is None and before.span is not None and before.span == after.span:
            # The hyphen inside 'pag-asa'
            mark.color, mark.span = before.color, before.span
    for left, right in zip(row, row[1:]):
        if left.span is not None and left.span == right.span:
            left.round_right = right.round_left = False
            left.word_end = right.word_start = False
            right.lead = right.x - left.x - left.width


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
        unit: int = 2,
        outro_zoom: bool = True,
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

        self.unit = unit  # 1 = 1080p, 2 = 4K
        self.width, self.height = (1080 * unit, 1920 * unit) if vertical else (1920 * unit, 1080 * unit)
        self.header_h = (96 if vertical else 72) * unit
        self.pad = PAD * unit
        self.prewritten = reveal == "sweep"
        self.offset = offset
        self.dark = dark
        self.text_rgb: RGB = (242, 242, 245) if dark else (16, 16, 18)
        self.font = _load_font((font_size or 60) * unit, "regular", font_path)
        self.letter_font = _load_font(34 * unit, "bold")
        self.ascent, self.descent = self.font.getmetrics()
        self.row_h = self.ascent + self.descent + 18 * unit
        # The area lyrics may use, with the end-rhyme letters in the left margin.
        # A portrait takes its share of it.
        left, right = (104, 56) if vertical else (150, 110)
        self.left, self.right = left * unit, self.width - right * unit
        self.bg = self._draw_background(data, dark)
        self.bottom = self.height
        self.portrait: Image.Image | None = None
        if image_path:
            self._place_portrait(image_path, vertical)
        self.rows: list[Row] = []
        self._build_rows(raw_lines)

        last_end = max(line.get("end_sec") or line["start_sec"] + TAIL_SEC for line in raw_lines)
        last_piece = max((p for row in self.rows for p in row.pieces), key=lambda p: p.start)
        last_settled = max(last_end, last_piece.start + self._landing_sec(last_piece))
        self.outro_zoom = outro_zoom and len(self.rows) >= 2
        self.zoom_start = last_settled + ZOOM_DELAY_SEC
        base_duration = max(float(data.get("duration_sec") or 0.0), last_end)
        self.clip_audio_end = base_duration
        if self.outro_zoom:
            self.duration = max(base_duration, self.zoom_start + ZOOM_OUT_SEC + ZOOM_HOLD_SEC)
        else:
            self.duration = base_duration

        body = self.bottom - self.header_h
        self.focus_y = self.header_h + (body - self.row_h) // 2
        self.overview_scale, self.overview_left, self.overview_ys = self._compute_overview()
        self._letter_fonts: dict[int, ImageFont.FreeTypeFont] = {}
        self._overview_rows: dict[int, Image.Image] = {}
        fade_h = int(body * 0.16)
        self.fade_out = Image.linear_gradient("L").resize((self.width, fade_h))
        self.fade_in = self.fade_out.transpose(Image.Transpose.FLIP_TOP_BOTTOM)
        self.header = self.bg.crop((0, 0, self.width, self.header_h))
        self._page: Image.Image | None = None
        self._page_state: tuple | None = None
        self._page_bytes = memoryview(b"")

    def _compute_overview(self) -> tuple[float, float, list[float]]:
        """Uniform scale, centered left margin, and y-positions so every row fits cleanly at once."""
        margin_y = 28 * self.unit
        avail_h = max(1, (self.bottom - self.header_h) - 2 * margin_y)
        avail_w = max(1, self.right - self.left)
        natural_h = sum(self.row_h + row.gap for row in self.rows) - (self.rows[-1].gap if self.rows else 0)
        max_row_w = max((row.width for row in self.rows), default=1.0)
        scale = min(1.0, avail_h / max(1.0, natural_h), avail_w / max(1.0, max_row_w))
        total_h = natural_h * scale
        y = self.header_h + margin_y + (avail_h - total_h) / 2
        ys: list[float] = []
        for row in self.rows:
            ys.append(y)
            y += (self.row_h + row.gap) * scale
        # Center the scaled verse block horizontally (accounting for the left end-rhyme letter column)
        letter_col = 54 * self.unit * max(0.65, scale)
        block_w = max_row_w * scale + letter_col
        canvas_w = self.right + 60 * self.unit if self.portrait is not None and self.bottom == self.height else self.width
        overview_left = max(float(self.left), (canvas_w - block_w) / 2 + letter_col)
        return scale, overview_left, ys

    def _zoom_progress(self, t: float) -> float:
        """0.0 during normal rolling, smoothly 0 -> 1 during the outro zoom-out."""
        if not self.outro_zoom or t <= self.zoom_start:
            return 0.0
        return _ease_in_out_cubic((t - self.zoom_start) / ZOOM_OUT_SEC)

    def _build_rows(self, raw_lines: list[dict[str, Any]]) -> None:
        for raw in raw_lines:
            wrapped = [r for r in _layout_line(raw, self.font, self.right - self.left) if r]
            for i, pieces in enumerate(wrapped):
                last = i + 1 == len(wrapped)
                self.rows.append(
                    Row(
                        pieces=pieces,
                        gap=16 * self.unit if last else 0,
                        start=pieces[0].start,
                        width=pieces[-1].x + pieces[-1].width,
                        scheme=raw["end_rhyme"] if last else None,
                    )
                )

        pieces = [p for row in self.rows for p in row.pieces]
        for piece, following in zip(pieces, pieces[1:]):
            gap = following.start - piece.start
            piece.sweep = min(MAX_SWEEP_SEC, max(MIN_SWEEP_SEC, gap))

    def _draw_background(self, data: dict[str, Any], dark: bool) -> Image.Image:
        bg = _make_radial_bg(
            self.width,
            self.height,
            center=(38, 40, 47) if dark else (255, 255, 255),
            edge=(14, 15, 18) if dark else (255, 255, 255),
        )
        ImageDraw.Draw(bg).text(
            (self.left, self.header_h // 2),
            " - ".join(t for t in (data.get("artist"), data.get("track")) if t),
            font=_load_font(24 * self.unit, "bold"),
            fill=self._mix(0.55),
            anchor="lm",
        )
        return bg

    def _mix(self, strength: float) -> RGB:
        """The text color faded towards the page."""
        page = (14, 15, 18) if self.dark else (255, 255, 255)
        return tuple(round(p + (c - p) * strength) for c, p in zip(self.text_rgb, page))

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
            self.right = x - 60 * self.unit

    def _blank(self, row: Row) -> Image.Image:
        size = (math.ceil(row.width) + 2 * self.pad + 2, self.row_h + 2 * self.pad)
        return Image.new("RGBA", size, (*self.text_rgb, 0))

    def _draw_piece(self, piece: Piece, highlight: bool = True) -> Image.Image:
        """Draw one syllable, on its rhyme color when it has one."""
        # Keep the sub-pixel part of x so letters stay evenly spaced
        frac = piece.x - math.floor(piece.x)
        size = (math.ceil(piece.width + frac) + 2 * self.pad, self.row_h + 2 * self.pad)
        boxed = highlight and piece.color is not None
        img = Image.new("RGBA", size, (*self.text_rgb, 0))
        if boxed:
            # PIL shapes are not anti-aliased: draw the box large and shrink it
            scale = 4
            mask = Image.new("L", (size[0] * scale, size[1] * scale), 0)
            # Snap edges to whole pixels so neighbouring boxes meet without a seam.
            # Only widen at the edges of a word, or the box would cover letters.
            origin = math.floor(piece.x)
            px = self.unit
            left = self.pad + round(piece.x - piece.lead) - origin - 4 * px * piece.word_start
            right = self.pad + round(piece.x + piece.width) - origin + 4 * px * piece.word_end
            radius = min(10 * px, (right - left - 1) // 2)  # Pillow rejects wider corners
            top, bottom = self.pad + 4 * px, self.pad + self.row_h - 6 * px
            ImageDraw.Draw(mask).rounded_rectangle(
                [left * scale, top * scale, right * scale - 1, bottom * scale],
                radius=radius * scale,
                fill=255,
                corners=(piece.round_left, piece.round_right, piece.round_right, piece.round_left),
            )
            img.paste(
                (*_hex_to_rgb(piece.color), 255),
                (0, 0),
                mask.resize(size, Image.Resampling.BOX),  # keeps joined edges seamless
            )
        fill = (14, 14, 16, 255) if boxed else (*self.text_rgb, 255)
        ImageDraw.Draw(img).text((self.pad + frac, self.pad + 8 * self.unit), piece.text, font=self.font, fill=fill)
        return img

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

    def _layout(self, t: float) -> list[tuple[Row, float, float, float]]:
        """(row, top, scale, done) for each row on screen at time t.

        `done` goes 0 -> 1 as a row hands over to the next one. During the outro
        zoom-out, every row smoothly interpolates into the full-verse overview.
        """
        z = self._zoom_progress(t)
        base_t = min(t, self.zoom_start) if z > 0.0 else t
        done = [_spring(base_t + ROLL_LEAD_SEC - nxt.start) for nxt in self.rows[1:]] + [0.0]
        arrived = [1.0, *done[:-1]]
        scales = [SIDE_SCALE + (1 - SIDE_SCALE) * (a - d) for a, d in zip(arrived, done)]
        heights = [self.row_h * s + row.gap for s, row in zip(scales, self.rows)]

        y = self.focus_y - sum(d * h for d, h in zip(done, heights))
        placed = []
        for idx, (row, height, scale, d) in enumerate(zip(self.rows, heights, scales, done)):
            cur_y, cur_scale, cur_done = y, scale, d
            if z > 0.0:
                cur_y = y + (self.overview_ys[idx] - y) * z
                cur_scale = scale + (self.overview_scale - scale) * z
                # Fade all rows back to full brightness (done -> 0) as the overview opens
                cur_done = d * (1.0 - z)
                cur_h = self.row_h * cur_scale + row.gap * cur_scale
            else:
                cur_h = height
            if cur_y + cur_h + self.pad > self.header_h and cur_y - self.pad < self.bottom:
                placed.append((row, cur_y, cur_scale, cur_done))
            y += height
        return placed

    def _paste_row(
        self, frame: Image.Image, row: Row, left: float, top: float, scale: float, done: float, zoom: float = 0.0
    ) -> None:
        """Paste the row's bitmap, whose top left corner is at (left, top)."""
        resting = "past" if done > 0.998 else "next" if done == 0 else None
        finished = row.settled_count == len(row.pieces)
        if zoom >= 0.999 and finished:
            # High-quality cached Lanczos bitmap for the final zoomed-out overview hold
            cached = self._overview_rows.get(id(row))
            if cached is None:
                size = (max(1, round(row.settled.width * scale)), max(1, round(row.settled.height * scale)))
                cached = row.settled if size == row.settled.size else row.settled.resize(size, Image.Resampling.LANCZOS)
                self._overview_rows[id(row)] = cached
            frame.paste(cached, (round(left), round(top)), cached)
        elif abs(scale - 1) < 0.002 and done <= 0.002:
            frame.paste(row.settled, (round(left), round(top)), row.settled)
        elif (
            zoom == 0.0
            and abs(scale - SIDE_SCALE) < 0.001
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
            # Moving: resample at the exact sub-pixel position so it glides. The first
            # fraction of a pixel is skipped, which only trims the empty padding.
            x0, y0 = math.ceil(left), math.ceil(top)
            skip_x, skip_y = (x0 - left) / scale, (y0 - top) / scale
            width, height = row.settled.size
            size = (max(1, int((width - skip_x) * scale)), max(1, int((height - skip_y) * scale)))
            box = (skip_x, skip_y, skip_x + size[0] / scale, skip_y + size[1] / scale)
            moving = row.settled.resize(size, Image.Resampling.BICUBIC, box=box)
            moving = _with_alpha(moving, 1 - (1 - PAST_ALPHA) * min(1.0, done))
            frame.paste(moving, (x0, y0), moving)

    def _row_left(self, zoom: float) -> float:
        return self.left + (self.overview_left - self.left) * zoom

    def _draw_row(
        self, frame: Image.Image, t: float, row: Row, y: float, scale: float, done: float, zoom: float = 0.0
    ) -> None:
        if t < row.start and not self.prewritten:
            return
        # Top left of the row's bitmap, whose padding shrinks with it
        anchor_x = self._row_left(zoom)
        left, top = anchor_x - self.pad * scale, y - self.pad * scale
        self._paste_row(frame, row, left, top, scale, done, zoom=zoom)
        if row.scheme:
            self._draw_letter(frame, row, y, scale, t, zoom=zoom)

    def _draw_landing(self, frame: Image.Image, t: float, row: Row, y: float, scale: float) -> None:
        """Draw the syllables being rapped right now over their row."""
        left = self.left - self.pad * scale
        for piece in row.pieces[row.settled_count :]:
            if piece.start > t:
                break
            u = (t - piece.start) / self._landing_sec(piece)
            if self.prewritten:
                self._paste_swept(frame, piece, left, y, scale, u)
            else:
                start, overshoot = (0.5, 1.9) if piece.color else (0.8, 1.0)
                size = start + (1 - start) * _ease_out_back(u, overshoot)
                self._paste_scaled(frame, piece, left, y, scale, size, min(1.0, u / 0.3))

    def _paste_swept(
        self, frame: Image.Image, piece: Piece, left: float, y: float, scale: float, u: float
    ) -> None:
        """Draw the part of a syllable the color has crossed so far."""
        sprite = self._sprite(piece)
        # The box starts before the letters when it bridges the gap between two words
        margin = 4 * self.unit
        begin = self.pad - piece.lead - margin
        edge = begin + (sprite.width - self.pad + margin - begin) * min(1.0, u)
        size = (max(1, round(edge * scale)), max(1, round(sprite.height * scale)))
        part = sprite.resize(size, Image.Resampling.BICUBIC, box=(0, 0, edge, sprite.height))
        pos = (round(left + math.floor(piece.x) * scale), round(y - self.pad * scale))
        frame.paste(part, pos, part)

    def _letter_strength(self, row: Row, t: float) -> float:
        if not row.scheme:
            return 0.0
        ending = next(p for p in reversed(row.pieces) if p.ends_line)
        return max(0.0, min(1.0, (t - ending.start) / LETTER_SEC))

    def _letter_font_at(self, scale: float) -> ImageFont.FreeTypeFont:
        px = max(12 * self.unit, round(34 * self.unit * min(1.0, scale)))
        if px == 34 * self.unit:
            return self.letter_font
        if px not in self._letter_fonts:
            self._letter_fonts[px] = _load_font(px, "bold")
        return self._letter_fonts[px]

    def _draw_letter(
        self, frame: Image.Image, row: Row, y: float, scale: float, t: float, zoom: float = 0.0
    ) -> None:
        """The line's end-rhyme letter, which fades in when the line is finished."""
        shown = self._letter_strength(row, t)
        if shown > 0:
            font = self._letter_font_at(scale) if zoom > 0.0 else self.letter_font
            # Slightly richer contrast in the zoomed-out overview so the A/B/C scheme pops
            strength = (0.45 + 0.18 * zoom) * shown
            offset_x = 46 * self.unit * (1.0 - 0.35 * zoom * (1.0 - scale))
            ImageDraw.Draw(frame).text(
                (self._row_left(zoom) - offset_x, y + self.row_h * scale / 2),
                row.scheme,
                font=font,
                fill=self._mix(strength),
                anchor="mm",
            )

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
        band, top = self._draw_band(t)
        frame = self._page.copy()
        frame.paste(band, (0, top))
        return frame

    def frame_chunks(self, t: float) -> list[bytes | memoryview]:
        """The same frame as raw RGB, without copying the parts that did not change."""
        before = self._page
        band, top = self._draw_band(t)
        if self._page is not before:
            self._page_bytes = memoryview(self._page.tobytes())
        stride = self.width * 3
        start, end = top * stride, (top + band.height) * stride
        return [self._page_bytes[:start], band.tobytes(), self._page_bytes[end:]]

    def _draw_band(self, t: float) -> tuple[Image.Image, int]:
        """Bring the page up to date, then draw the strip of it where words are landing."""
        t += SYNC_LEAD_SEC - self.offset
        rows = self._layout(t)
        for row, *_ in rows:
            if self.prewritten or t >= row.start:
                self._settle(row, t)

        # Most of the time only one syllable is changing: keep the rest of the page
        zoom = self._zoom_progress(t)
        state = (
            round(zoom, 4),
            tuple(
                (id(row), round(y, 2), round(scale, 4), round(done, 4), row.settled_count, round(self._letter_strength(row, t), 3))
                for row, y, scale, done in rows
            ),
        )
        if state != self._page_state:
            self._page, self._page_state = self._draw_page(t, rows, zoom=zoom), state

        landing = [
            (row, y, scale)
            for row, y, scale, _ in rows
            if row.settled_count < len(row.pieces) and row.pieces[row.settled_count].start <= t
        ]
        if not landing:
            return self._page.crop((0, 0, self.width, 1)), 0
        top = max(0, int(min((y for _, y, _ in landing), default=0)) - self.pad)
        bottom = int(max((y for _, y, _ in landing), default=0)) + self.row_h + 2 * self.pad
        band = self._page.crop((0, top, self.width, min(bottom, self.height)))
        for row, y, scale in landing:
            self._draw_landing(band, t, row, y - top, scale)
        return band, top

    def _draw_page(
        self, t: float, rows: list[tuple[Row, float, float, float]], zoom: float = 0.0
    ) -> Image.Image:
        """Everything except the syllables being rapped."""
        page = self.bg.copy()
        for row, y, scale, done in rows:
            self._draw_row(page, t, row, y, scale, done, zoom=zoom)
        # Smoothly dissolve the top/bottom scroll vignette as the camera pulls out to full view
        fade_strength = max(0.0, 1.0 - zoom * 1.25)
        if fade_strength > 0.01:
            fade_h = self.fade_in.height
            for top, fade in ((self.header_h, self.fade_in), (self.bottom - fade_h, self.fade_out)):
                box = (0, top, self.width, top + fade_h)
                mask = fade if fade_strength >= 0.999 else fade.point([int(v * fade_strength) for v in range(256)])
                page.paste(self.bg.crop(box), box, mask)
        page.paste(self.header, (0, 0))
        if self.bottom < self.height:
            rest = (0, self.bottom, self.width, self.height)
            page.paste(self.bg.crop(rest), rest)
        if self.portrait is not None:
            page.paste(self.portrait, self.portrait_pos, self.portrait)
        return page


def _gpu_encoder_works() -> bool:
    """Try a short encode: ffmpeg lists NVENC even on machines without an NVIDIA GPU."""
    cmd = ["ffmpeg", "-loglevel", "quiet", "-f", "lavfi", "-i", "color=s=640x360:d=0.1"]
    cmd += ["-c:v", "h264_nvenc", "-f", "null", "-"]
    return subprocess.run(cmd, stdin=subprocess.DEVNULL).returncode == 0


def render_video(
    rhymes_path: Path,
    out_path: Path,
    audio_path: Path | None = None,
    fps: int = 60,
    encoder: str = "auto",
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
        fade_end = min(renderer.clip_audio_end, renderer.duration)
        fade_st = max(0.0, fade_end - 0.8)
        cmd += ["-i", str(audio_path), "-c:a", "aac", "-b:a", "192k"]
        cmd += ["-af", f"afade=t=out:st={fade_st:.3f}:d=0.8,apad=whole_dur={renderer.duration:.3f}"]
        cmd += ["-t", f"{renderer.duration:.3f}"]
    # Without these tags players guess the color standard, and the palette shifts
    tags = "setparams=color_primaries=bt709:color_trc=bt709"
    cmd += ["-vf", f"scale=out_color_matrix=bt709:out_range=tv,format=yuv420p,{tags}"]
    cmd += ["-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709"]
    if encoder == "gpu" or (encoder == "auto" and _gpu_encoder_works()):
        cmd += ["-c:v", "h264_nvenc", "-preset", "p5", "-tune", "hq"]
        cmd += ["-rc", "vbr", "-cq", "19", "-b:v", "0"]
    else:
        cmd += ["-c:v", "libx264", "-preset", "veryfast", "-crf", "18"]
    cmd += ["-movflags", "+faststart", str(out_path)]

    total_frames = math.ceil(renderer.duration * fps)
    with tempfile.TemporaryFile() as stderr_file:
        proc = subprocess.Popen(
            cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=stderr_file
        )
        assert proc.stdin is not None
        try:
            for i in range(total_frames):
                for chunk in renderer.frame_chunks(i / fps):
                    proc.stdin.write(chunk)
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
    parser.add_argument("--vertical", action="store_true", help="Render a vertical (9:16) video")
    parser.add_argument(
        "--resolution", choices=["4k", "1080p"], default="4k", help="Video size (default: 4k)"
    )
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
    parser.add_argument("--font-size", type=int, help="Lyric font size in pixels at 1080p (default: 60)")
    parser.add_argument("--fps", type=int, default=60, help="Frames per second (default: 60)")
    parser.add_argument(
        "--encoder",
        choices=["auto", "gpu", "cpu"],
        default="auto",
        help="Video encoder: an NVIDIA GPU when there is one (default), or force either",
    )
    parser.add_argument(
        "--no-zoom",
        action="store_true",
        help="Skip the outro zoom-out overview at the end of the verse",
    )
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
            encoder=args.encoder,
            image_path=args.image,
            vertical=args.vertical,
            dark=args.theme == "dark",
            reveal=args.reveal,
            font_path=args.font,
            font_size=args.font_size,
            offset=args.offset,
            unit=2 if args.resolution == "4k" else 1,
            outro_zoom=not args.no_zoom,
        )
    except (RuntimeError, ValueError, FileNotFoundError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    print(f"Rendered video -> {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
