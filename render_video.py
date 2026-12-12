"""Step 3: Render a rolling rhyme-highlight transcript from `_rhymes.json`.

Each syllable appears at the moment it is rapped, already wearing its rhyme
color. Finished lines stay highlighted and roll upward, fading out under the
header, so the verse reads back like a live transcript.

`--reveal sweep` keeps the older look: the whole sheet is visible in plain text
and the highlight sweeps across it.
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

POP_SEC = 0.12  # how long a syllable takes to appear
ROLL_LEAD_SEC = 0.15  # start rolling just before the next line begins
ROLL_SMOOTH_SEC = 0.11  # time constant of the scroll easing
TAIL_SEC = 1.5  # hold after the last line when no duration is known
PAD = 14  # room around a syllable for its box, rise and glyph overhang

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
    """A syllable (or punctuation mark) placed on a line."""

    text: str
    x: float
    row: int
    width: float
    start: float
    color: str | None
    round_left: bool = True
    round_right: bool = True
    word_start: bool = True
    word_end: bool = True


@dataclass
class Line:
    start: float
    y: int
    height: int
    pieces: list[Piece]
    plain: Image.Image | None = None  # full plain text, only for `sweep`
    settled: Image.Image | None = None  # pieces that have finished appearing
    settled_count: int = 0
    sprites: dict[int, Image.Image] = field(default_factory=dict)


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
    # radial_gradient reaches 255 at the edge midpoints; ease it to the corners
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
) -> tuple[list[Piece], int]:
    """Place a line's syllables, wrapping between words. Returns (pieces, rows)."""
    pieces: list[Piece] = []
    x, row = 0.0, 0
    last_start = line["start_sec"]

    for unit in _split_units(line["tokens"]):
        unit_width = sum(font.getlength(part["text"]) for part in unit)
        if not unit[0]["text"].strip():
            x += unit_width
            continue
        if x > 0 and x + unit_width > max_width:
            x, row = 0.0, row + 1

        # Opening punctuation appears together with the word it belongs to
        first_syl = next((p["syllables"][0] for p in unit if p.get("is_word")), None)
        if first_syl is not None:
            last_start = first_syl["start_sec"]

        for part in unit:
            syllables = part["syllables"] if part.get("is_word") else [{"text": part["text"]}]
            for i, syl in enumerate(syllables):
                last_start = syl.get("start_sec", last_start)
                width = font.getlength(syl["text"])
                pieces.append(
                    Piece(
                        text=syl["text"],
                        x=x,
                        row=row,
                        width=width,
                        start=last_start,
                        color=syl.get("color"),
                        # Touching boxes inside a word form one pill
                        round_left=i == 0 or not syllables[i - 1].get("color"),
                        round_right=i + 1 == len(syllables) or not syllables[i + 1].get("color"),
                        word_start=i == 0,
                        word_end=i + 1 == len(syllables),
                    )
                )
                x += width
    return pieces, row + 1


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
        self.font = _load_font(font_size or (54 if vertical else 56), "regular", font_path)
        self.ascent, self.descent = self.font.getmetrics()
        self.row_h = self.ascent + self.descent + 18
        self.line_gap = 12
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

        self.lines: list[Line] = []
        y = 0
        for raw in raw_lines:
            pieces, rows = _layout_line(raw, self.font, text_w)
            line = Line(start=raw["start_sec"], y=y, height=rows * self.row_h, pieces=pieces)
            if reveal == "sweep":
                line.plain = self._blank(line)
                for piece in pieces:
                    self._stamp(line.plain, piece, self._draw_piece(piece, highlight=False))
                # Plain words are already on the sheet; only the boxes get revealed
                line.pieces = [p for p in pieces if p.color]
            self.lines.append(line)
            y += line.height + self.line_gap

        last_end = max(line.get("end_sec") or line["start_sec"] + TAIL_SEC for line in raw_lines)
        self.duration = max(float(data.get("duration_sec") or 0.0), last_end)

        # The transcript rolls up from a line below the middle; the sheet view
        # keeps the current line higher so upcoming lines can be read.
        body = self.height - self.header_h
        self.focus_y = self.header_h + int(body * (0.62 if reveal == "appear" else 0.3))
        fade_h = int(body * 0.2)
        self.fade = Image.linear_gradient("L").rotate(180).resize((self.width, fade_h))
        self.fade_bg = self.bg.crop((0, self.header_h, self.width, self.header_h + fade_h))
        self.header = self.bg.crop((0, 0, self.width, self.header_h))
        self.scroll_y: float | None = None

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

    def _blank(self, line: Line) -> Image.Image:
        size = (self.width - self.margin_x + PAD, line.height + 2 * PAD)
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
            left = PAD + round(piece.x) - origin - (4 if piece.word_start else 0)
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
                mask.resize(size, Image.Resampling.LANCZOS),
            )
        fill = (14, 14, 16, 255) if boxed else (*self.text_rgb, 255)
        ImageDraw.Draw(img).text((PAD + frac, PAD + 8), piece.text, font=self.font, fill=fill)
        return img

    def _stamp(self, target: Image.Image, piece: Piece, sprite: Image.Image) -> None:
        target.alpha_composite(sprite, (math.floor(piece.x), piece.row * self.row_h))

    def _line_image(self, line: Line, t: float) -> Image.Image | None:
        """The line as it looks at time t, or None while nothing is visible."""
        if line.settled is None:
            if not line.pieces or t < line.pieces[0].start:
                return line.plain
            line.settled = line.plain.copy() if line.plain else self._blank(line)

        # Once a syllable has fully appeared it is baked in and never redrawn
        while line.settled_count < len(line.pieces):
            piece = line.pieces[line.settled_count]
            if t < piece.start + POP_SEC:
                break
            sprite = line.sprites.pop(line.settled_count, None) or self._draw_piece(piece)
            self._stamp(line.settled, piece, sprite)
            line.settled_count += 1

        out = line.settled
        for i in range(line.settled_count, len(line.pieces)):
            piece = line.pieces[i]
            if t < piece.start:
                break
            if i not in line.sprites:
                line.sprites[i] = self._draw_piece(piece)
            sprite = line.sprites[i]
            remaining = (1.0 - (t - piece.start) / POP_SEC) ** 3
            alpha = sprite.getchannel("A").point(lambda v, k=1.0 - remaining: int(v * k))
            sprite = sprite.copy()
            sprite.putalpha(alpha)
            if out is line.settled:
                out = line.settled.copy()
            rise = round(remaining * (PAD - 4)) if self.reveal == "appear" else 0
            out.alpha_composite(
                sprite, (math.floor(piece.x), piece.row * self.row_h + rise)
            )
        return out

    def _scroll_target(self, t: float) -> float:
        """Sheet position that puts the row being rapped on the focus line."""
        t += ROLL_LEAD_SEC
        y = float(self.lines[0].y)
        for line in self.lines:
            if line.start > t:
                break
            row = max((p.row for p in line.pieces if p.start <= t), default=0)
            y = line.y + row * self.row_h
        return y - self.focus_y

    def frame(self, t: float, dt: float) -> Image.Image:
        """Draw the next frame. Call with increasing t."""
        t -= self.offset
        target = self._scroll_target(t)
        if self.scroll_y is None:
            self.scroll_y = target
        self.scroll_y += (target - self.scroll_y) * (1.0 - math.exp(-dt / ROLL_SMOOTH_SEC))

        frame = self.bg.copy()
        for line in self.lines:
            y = round(line.y - self.scroll_y) - PAD
            if y > self.height:
                break
            if y + line.height + 2 * PAD < self.header_h:
                # Rolled off the top for good: free its bitmap
                line.settled = line.plain = None
                line.pieces = []
                continue
            img = self._line_image(line, t)
            if img is not None:
                frame.paste(img, (self.margin_x - PAD, y), img)

        frame.paste(self.fade_bg, (0, self.header_h), self.fade)
        frame.paste(self.header, (0, 0))
        if self.portrait is not None:
            frame.paste(self.portrait, self.portrait_pos, self.portrait)
        return frame


def render_video(
    rhymes_path: Path,
    out_path: Path,
    audio_path: Path | None = None,
    fps: int = 30,
    **options: Any,
) -> None:
    """Render the video. `options` are passed on to `Renderer`."""
    if shutil.which("ffmpeg") is None:
        raise RuntimeError("ffmpeg is required on PATH.")
    for path in (audio_path, options.get("image_path")):
        if path is not None and not path.exists():
            raise FileNotFoundError(f"File not found: {path}")

    renderer = Renderer(json.loads(rhymes_path.read_text(encoding="utf-8")), **options)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cmd = ["ffmpeg", "-y", "-loglevel", "error"]
    cmd += ["-f", "rawvideo", "-pix_fmt", "rgb24"]
    cmd += ["-s", f"{renderer.width}x{renderer.height}", "-r", str(fps), "-i", "-"]
    if audio_path:
        cmd += ["-i", str(audio_path), "-c:a", "aac", "-b:a", "192k", "-shortest"]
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
                proc.stdin.write(renderer.frame(i / fps, 1 / fps).tobytes())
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
        description="Step 3: Render a rolling rhyme-highlight video from _rhymes.json."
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
    parser.add_argument("--fps", type=int, default=30, help="Frames per second (default: 30)")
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
