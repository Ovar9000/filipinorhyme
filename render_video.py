"""Step 4: Render a rolling rhyme-highlight transcript from `_rhymes.json`.

Syllables pop in as they are rapped, already wearing their rhyme color. The row
being rapped is large; finished rows shrink, dim and spring upward. When a line's
end rhyme lands, the earlier syllables it rhymes with light up again.

`--reveal sweep` shows all lyrics up front and highlights them as they are rapped.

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
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from PIL import Image, ImageChops, ImageDraw, ImageFilter, ImageFont

from timing import add_syllable_times

RGB = tuple[int, int, int]

SYNC_LEAD_SEC = 0.04  # show a syllable just before it is heard, so it never feels late

POP_SEC = 0.24  # how long a syllable takes to land
GLOW_SEC = 0.6  # afterglow of a highlighted syllable
ECHO_SEC = 0.7  # how long earlier rhymes stay lit when an end rhyme lands

ROLL_LEAD_SEC = 0.2  # start rolling before the next row's first syllable
ROLL_SPEED = 15.0  # spring stiffness: higher is snappier
ROLL_DAMPING = 0.74  # below 1 overshoots a little
PAST_SCALE = 0.76  # size of finished rows next to the current one
PAST_ALPHA = 0.62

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


@dataclass
class Piece:
    """A syllable (or punctuation mark) placed on a row."""

    text: str
    x: float
    width: float
    start: float
    color: str | None = None
    group: int | None = None
    ends_line: bool = False
    round_left: bool = True
    round_right: bool = True
    word_start: bool = True
    word_end: bool = True
    span: int | None = None  # pieces with the same span form one rhyming phrase
    lead: float = 0.0  # gap to the left that the box covers, to join two words
    sprite: Image.Image | None = None
    glow: Image.Image | None = None


@dataclass
class Row:
    """One visual row; a lyric line that wraps becomes several."""

    pieces: list[Piece]
    gap: int  # space below
    start: float = 0.0
    settled: Image.Image | None = None  # syllables that have finished landing
    settled_count: int = 0
    past: Image.Image | None = None  # shrunk and dimmed copy, once finished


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
    line: dict[str, Any], font: ImageFont.FreeTypeFont, max_width: int
) -> list[list[Piece]]:
    """Place a line's syllables, wrapping between words. Returns rows of pieces."""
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
                rows[-1].append(
                    Piece(
                        text=syl["text"],
                        x=x,
                        width=width,
                        start=last_start,
                        color=syl.get("color"),
                        group=syl.get("rhyme_group"),
                        span=syl.get("rhyme_span"),
                        word_start=i == 0,
                        word_end=i == last,
                    )
                )
                x += width
    sung = [p for p in rows[-1] if p.group is not None or p.text.strip(".,!?;:)\"' ")]
    if sung:
        sung[-1].ends_line = True
    for row in rows:
        _join_phrases(row)
    return rows


def _join_phrases(row: list[Piece]) -> None:
    """Draw each rhyming phrase as one continuous box, even across words."""
    for before, mark, after in zip(row, row[1:], row[2:]):
        if mark.span is None and before.span is not None and before.span == after.span:
            # The hyphen inside 'pag-asa'
            mark.color, mark.group, mark.span = before.color, before.group, before.span
    for left, right in zip(row, row[1:]):
        if left.span is not None and left.span == right.span:
            left.round_right = right.round_left = False
            left.word_end = right.word_start = False
            right.lead = min(float(PAD), right.x - left.x - left.width)


class Renderer:
    def __init__(
        self,
        data: dict[str, Any],
        vertical: bool = False,
        dark: bool = False,
        reveal: str = "appear",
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
        if any(
            "tokens" not in line or any("syllables" not in tok for tok in line["tokens"])
            for line in raw_lines
        ):
            raise ValueError("Rhyme data missing or outdated. Run analyze_rhymes.py on the lyrics.")
        add_syllable_times(raw_lines)

        self.width, self.height = (1080, 1920) if vertical else (1920, 1080)
        self.header_h = 84 if vertical else 68
        self.reveal = reveal
        self.offset = offset
        self.text_rgb: RGB = (242, 242, 245) if dark else (16, 16, 18)
        self.font = _load_font(font_size or 60, "regular", font_path)
        self.ascent, self.descent = self.font.getmetrics()
        self.row_h = self.ascent + self.descent + 18
        self.margin_x = 64 if vertical else 110

        self.bg = _make_radial_bg(
            self.width,
            self.height,
            center=(38, 40, 47) if dark else (222, 224, 226),
            edge=(14, 15, 18) if dark else (160, 163, 168),
        )
        draw = ImageDraw.Draw(self.bg)
        draw.rectangle([0, 0, self.width, self.header_h - 1], fill=(0, 0, 0))
        title = " - ".join(t for t in (data.get("artist"), data.get("track")) if t)
        draw.text(
            (self.margin_x, self.header_h // 2),
            title,
            font=_load_font(28, "bold"),
            fill=(245, 245, 245),
            anchor="lm",
        )

        text_w = self.width - 2 * self.margin_x
        self.portrait: Image.Image | None = None
        if image_path:
            text_w = self._place_portrait(image_path, vertical, text_w)

        self.rows: list[Row] = []
        for raw in raw_lines:
            wrapped = _layout_line(raw, self.font, text_w)
            for i, pieces in enumerate(wrapped):
                if pieces:
                    gap = 14 if i + 1 == len(wrapped) else -2
                    self.rows.append(Row(pieces=pieces, gap=gap, start=pieces[0].start))
        self.plain_rows: list[Image.Image] = []
        self.phrases: dict[int, tuple[int, Piece]] = {}
        if reveal == "sweep":
            for row in self.rows:
                plain = self._blank(row)
                for piece in row.pieces:
                    self._stamp(plain, piece, self._draw_piece(piece, highlight=False))
                self.plain_rows.append(plain)
                # Plain words are already visible; only the boxes get revealed
                row.pieces = [p for p in row.pieces if p.color]

        # When each rhyme group is hit by a line ending, for the echo
        self.endings = sorted(
            (p for row in self.rows for p in row.pieces if p.ends_line and p.color),
            key=lambda p: p.start,
        )

        last_end = max(line.get("end_sec") or line["start_sec"] + TAIL_SEC for line in raw_lines)
        self.duration = max(float(data.get("duration_sec") or 0.0), last_end)

        # The transcript rolls up from a row below the middle; the sheet view
        # keeps the current row higher so upcoming lines can be read.
        body = self.height - self.header_h
        self.focus_y = self.header_h + int(body * (0.6 if reveal == "appear" else 0.34))
        fade_h = int(body * 0.2)
        self.fade = Image.linear_gradient("L").rotate(180).resize((self.width, fade_h))
        self.header = self.bg.crop((0, 0, self.width, self.header_h))

        # Soft light around the current row that takes on the rhyme color
        size = (int(self.width * 1.3), int(self.height * 0.95))
        blob = ImageChops.invert(Image.radial_gradient("L")).resize(size, Image.Resampling.BICUBIC)
        strength = 0.34 if dark else 0.42
        # The gradient is 181 at the middle of each edge: be fully dark by then
        blob = blob.point(
            [int(255 * strength * max(0.0, 1 - (255 - v) / 178) ** 1.5) for v in range(256)]
        )
        self.tint_mask = Image.new("L", (self.width, self.height), 0)
        self.tint_mask.paste(
            blob, (int(self.width * 0.35) - size[0] // 2, self.focus_y + 40 - size[1] // 2)
        )

    def _place_portrait(self, path: Path, vertical: bool, text_w: int) -> int:
        """Fit the portrait where it cannot cover the lyrics; return the text width left."""
        img = Image.open(path).convert("RGBA")
        box_w, box_h = (
            (self.width, int(self.height * 0.26))
            if vertical
            else (int(self.width * 0.34), int(self.height * 0.8))
        )
        ratio = min(box_w / img.width, box_h / img.height)
        size = (max(1, round(img.width * ratio)), max(1, round(img.height * ratio)))
        self.portrait = img.resize(size, Image.Resampling.LANCZOS)
        x = (self.width - size[0]) // 2 if vertical else self.width - size[0]
        self.portrait_pos = (x, self.height - size[1])
        return text_w if vertical else x - 40 - self.margin_x

    def _blank(self, row: Row) -> Image.Image:
        right = max((p.x + p.width for p in row.pieces), default=0)
        size = (math.ceil(right) + 2 * PAD + 2, self.row_h + 2 * PAD)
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

    def _settle(self, index: int, t: float) -> Row:
        """Bake syllables that have finished landing into the row's bitmap."""
        row = self.rows[index]
        if row.settled is None:
            row.settled = self.plain_rows[index] if self.plain_rows else self._blank(row)
        while row.settled_count < len(row.pieces):
            piece = row.pieces[row.settled_count]
            if t < piece.start + POP_SEC:
                break
            self._stamp(row.settled, piece, self._sprite(piece))
            row.settled_count += 1
        return row

    def _echo(self, piece: Piece, t: float) -> float:
        """How strongly a finished syllable is lit by a later end rhyme, 0..1."""
        if piece.group is None:
            return 0.0
        for ending in reversed(self.endings):
            age = t - ending.start
            if age < 0:
                continue
            if age > ECHO_SEC:
                break
            if ending.group == piece.group and ending.start > piece.start + POP_SEC:
                return min(1.0, age / 0.06) * (1 - age / ECHO_SEC) ** 1.5
        return 0.0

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

    def _layout(self, t: float) -> list[tuple[int, float, float, float]]:
        """(row index, top, scale, done) for each row on screen at time t.

        `done` goes 0 -> 1 as a row hands over to the next one.
        """
        done = [_spring(t + ROLL_LEAD_SEC - nxt.start) for nxt in self.rows[1:]] + [0.0]
        scales = []
        for i, d in enumerate(done):
            arrived = 1.0 if self.reveal == "appear" or i == 0 else done[i - 1]
            scales.append(PAST_SCALE + (1 - PAST_SCALE) * (arrived - d))
        heights = [self.row_h * s + row.gap for s, row in zip(scales, self.rows)]

        y = self.focus_y - sum(d * h for d, h in zip(done, heights))
        placed = []
        for i, height in enumerate(heights):
            if y + height + PAD > self.header_h and y - PAD < self.height:
                placed.append((i, y, scales[i], done[i]))
            y += height
        return placed

    def _draw_row(self, frame: Image.Image, t: float, i: int, y: float, scale: float, done: float) -> None:
        row = self.rows[i]
        upcoming = t < row.start
        if upcoming and not self.plain_rows:
            return
        row = self._settle(i, t)
        landing = [p for p in row.pieces[row.settled_count :] if p.start <= t]
        # Top left of the row's bitmap, whose padding shrinks with it
        left, top = self.margin_x - PAD * scale, y - PAD * scale

        for piece in row.pieces:
            age = t - piece.start
            if piece.color and 0 <= age < GLOW_SEC:
                if piece.glow is None:
                    piece.glow = self._draw_glow(piece)
                glow = piece.glow
                if scale < 0.998:
                    size = (round(glow.width * scale), round(glow.height * scale))
                    glow = glow.resize(size, Image.Resampling.BILINEAR)
                glow = _with_alpha(glow, 0.75 * (1 - age / GLOW_SEC) ** 2)
                corner = (
                    round(self.margin_x + (piece.x - GLOW_PAD) * scale),
                    round(y - GLOW_PAD * scale),
                )
                frame.paste(glow, corner, glow)

        if done > 0.998 and abs(scale - PAST_SCALE) < 0.002 and not landing:
            if row.past is None:
                size = (round(row.settled.width * PAST_SCALE), round(row.settled.height * PAST_SCALE))
                small = row.settled.resize(size, Image.Resampling.LANCZOS)
                row.past = _with_alpha(small, PAST_ALPHA)
            frame.paste(row.past, (round(left), round(top)), row.past)
        elif abs(scale - 1) < 0.002 and done == 0:
            frame.paste(row.settled, (round(left), round(top)), row.settled)
        else:
            # Moving: resample at the exact sub-pixel position so it glides
            x0, y0 = math.floor(left), math.floor(top)
            size = (math.ceil(row.settled.width * scale) + 1, math.ceil(row.settled.height * scale) + 1)
            inv = 1 / scale
            moving = row.settled.transform(
                size,
                Image.Transform.AFFINE,
                (inv, 0, (x0 - left) * inv, 0, inv, (y0 - top) * inv),
                Image.Resampling.BICUBIC,
            )
            dim = 1 - (1 - PAST_ALPHA) * (1 - (scale - PAST_SCALE) / (1 - PAST_SCALE))
            moving = _with_alpha(moving, dim)
            frame.paste(moving, (x0, y0), moving)

        for piece in landing:
            u = (t - piece.start) / POP_SEC
            if self.plain_rows:  # the word is already there, so swell from its own size
                size = 1 + 0.14 * math.sin(math.pi * u)
            elif piece.color:
                size = 0.5 + 0.5 * _ease_out_back(u, 3.2 if piece.ends_line else 1.9)
            else:
                size = 0.8 + 0.2 * _ease_out_back(u, 1.0)
            self._paste_scaled(frame, piece, left, y, scale, size, min(1.0, u / 0.3))

        phrases: dict[int, list[Piece]] = {}
        for piece in row.pieces[: row.settled_count]:
            if piece.span is not None:
                phrases.setdefault(piece.span, []).append(piece)
        for span, pieces in phrases.items():
            echo = self._echo(pieces[-1], t)
            if echo > 0.02:
                phrase = self._phrase(span, pieces)
                # Long phrases grow by the same few pixels as short ones
                growth = min(0.16, 22 / phrase.width)
                self._paste_scaled(
                    frame, phrase, left, y, scale, 1 + growth * echo, min(1.0, echo * 1.6)
                )

    def _phrase(self, span: int, pieces: list[Piece]) -> Piece:
        """All syllables of a phrase as one piece, so they move together."""
        cached = self.phrases.get(span)
        if cached is None or cached[0] != len(pieces):
            first, last = pieces[0], pieces[-1]
            x = float(math.floor(first.x))
            whole = Piece(text="", x=x, width=last.x + last.width - x, start=first.start)
            size = (math.ceil(whole.width) + 2 * PAD + 1, self.row_h + 2 * PAD)
            whole.sprite = Image.new("RGBA", size, (*self.text_rgb, 0))
            for piece in pieces:
                whole.sprite.alpha_composite(self._sprite(piece), (math.floor(piece.x - x), 0))
            cached = self.phrases[span] = (len(pieces), whole)
        return cached[1]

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
        fade_box = (0, self.header_h, self.width, self.header_h + self.fade.height)
        backdrop = frame.crop(fade_box)
        for i, y, scale, done in self._layout(t):
            self._draw_row(frame, t, i, y, scale, done)
        frame.paste(backdrop, fade_box, self.fade)
        frame.paste(self.header, (0, 0))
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
        choices=["appear", "sweep"],
        default="appear",
        help="appear: words show up as they are rapped (default); "
        "sweep: all lyrics visible, highlight sweeps across them",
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
