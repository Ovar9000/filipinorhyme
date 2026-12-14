"""Step 2: Sync lyrics to the actual vocals, down to single letters.

LRC timestamps only mark line starts, and they belong to whichever release the
uploader had, which is often a few seconds off from the audio you downloaded.
This step throws those times away: it isolates the vocals, then force-aligns the
lyrics text to them, so lines and words get the times they are really sung.

Runs offline after a one-time model download (about 1.6 GB). A GPU is used when
available. Needs: pip install -r requirements-align.txt
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
import sys
import unicodedata
from pathlib import Path
from typing import Any

SEPARATOR_RATE = 44100
ALIGNER_RATE = 16000
WORD_RE = re.compile(r"[A-Za-zÀ-ÿ0-9']+")  # same words as analyze_rhymes.TOKEN_RE
LOW_CONFIDENCE = 0.25


def _spoken_letters(word: str) -> list[tuple[int, str]]:
    """(position, letter) for each character of `word` the aligner can hear."""
    letters = []
    for pos, ch in enumerate(word):
        base = unicodedata.normalize("NFD", ch.lower())[0]
        if "a" <= base <= "z":
            letters.append((pos, base))
    return letters


def load_audio(path: Path, rate: int, channels: int) -> Any:
    import torch

    cmd = ["ffmpeg", "-v", "error", "-i", str(path), "-ac", str(channels)]
    cmd += ["-ar", str(rate), "-f", "f32le", "-"]
    raw = subprocess.run(cmd, check=True, capture_output=True).stdout
    return torch.frombuffer(bytearray(raw), dtype=torch.float32).view(-1, channels).T


def isolate_vocals(mix: Any, device: str) -> Any:
    """Remove the beat with Demucs. Takes stereo 44.1 kHz, returns the same."""
    import torch
    from torchaudio.pipelines import HDEMUCS_HIGH_MUSDB_PLUS

    model = HDEMUCS_HIGH_MUSDB_PLUS.get_model().to(device).eval()
    vocals = model.sources.index("vocals")
    scale = mix.std() + 1e-8
    mean = mix.mean()

    # Work in overlapping chunks and cross-fade them, so long songs fit in memory
    size, overlap = 10 * SEPARATOR_RATE, SEPARATOR_RATE
    step = size - overlap
    out = torch.zeros_like(mix)
    weight = torch.zeros(mix.shape[1])
    fade = torch.linspace(0, 1, overlap)
    for start in range(0, mix.shape[1], step):
        chunk = mix[:, start : start + size]
        length = chunk.shape[1]
        padded = torch.nn.functional.pad((chunk - mean) / scale, (0, size - length))
        with torch.inference_mode(), torch.amp.autocast("cuda", enabled=(device == "cuda"), dtype=torch.float16):
            stem = model(padded[None].to(device))[0, vocals].float().cpu()[:, :length]
        window = torch.ones(length)
        if start > 0:
            window[: min(overlap, length)] = fade[: min(overlap, length)]
        if start + size < mix.shape[1]:
            window[-overlap:] = torch.minimum(window[-overlap:], fade.flip(0))
        out[:, start : start + length] += stem * window
        weight[start : start + length] += window
    return out / weight.clamp(min=1e-6) * scale


def letter_probabilities(
    wave: Any, device: str, capture_layers: tuple[int, ...] = ()
) -> tuple[Any, float, dict[int, Any]]:
    """Log-probability of each letter over time, plus optional intermediate MMS_FA layers.

    Returns (frames x letters, frame_sec, {layer_idx: [frames, 1024] fp16}).
    Capturing intermediate layers piggybacks on the same forward pass at zero extra model cost.
    """
    import torch
    from torchaudio.pipelines import MMS_FA

    model = MMS_FA.get_model(with_star=False).to(device).eval()
    hop = 320  # the model emits one frame per 20 ms
    size, context = 20 * ALIGNER_RATE, 2 * ALIGNER_RATE
    frames = []
    captured: dict[int, list[Any]] = {li: [] for li in capture_layers}
    for start in range(0, wave.shape[1], size):
        left = max(0, start - context)
        chunk = wave[:, left : start + size + context]
        if chunk.shape[1] < ALIGNER_RATE // 2:
            break
        first = (start - left) // hop
        n_keep = size // hop
        with torch.inference_mode(), torch.amp.autocast("cuda", enabled=(device == "cuda"), dtype=torch.float16):
            if capture_layers:
                feats, _ = model.extract_features(chunk.to(device))
                emission = model.model.aux(feats[-1])[0].float().log_softmax(-1).cpu()
                for li in capture_layers:
                    captured[li].append(feats[li][0, first : first + n_keep].half().cpu())
            else:
                emission = model(chunk.to(device))[0][0].float().log_softmax(-1).cpu()
        # Drop the context frames: they only helped the model hear the edges
        frames.append(emission[first : first + n_keep])
    layer_tensors = {li: torch.cat(chunks, dim=0) for li, chunks in captured.items()}
    return torch.cat(frames), hop / ALIGNER_RATE, layer_tensors


def align_lines(lines: list[dict[str, Any]], log_probs: Any, frame_sec: float) -> list[float]:
    """Set line and word times in place. Returns each line's confidence (0..1)."""
    import torch
    from torchaudio.functional import forced_align, merge_tokens
    from torchaudio.pipelines import MMS_FA

    dictionary = MMS_FA.get_dict()
    star = dictionary["*"]
    # '*' matches anything, so ad-libs and skits missing from the lyrics do not
    # drag the neighbouring words out of place
    best = log_probs[:, 1:].max(-1, keepdim=True).values
    emission = torch.cat([log_probs, best - 1.0], dim=-1)

    targets: list[int] = []
    owners: list[tuple[int, int, int] | None] = []  # (line, word, letter position)
    for line_idx, line in enumerate(lines):
        targets.append(star)
        owners.append(None)
        line["words"] = []
        for match in WORD_RE.finditer(line["text"]):
            word = match.group()
            line["words"].append({"text": word, "letters": [None] * len(word), "end_sec": None})
            letters = _spoken_letters(word)
            for pos, letter in letters:
                targets.append(dictionary[letter])
                owners.append((line_idx, len(line["words"]) - 1, pos))
            if not letters:  # digits: the aligner cannot spell them
                targets.append(star)
                owners.append((line_idx, len(line["words"]) - 1, 0))
    targets.append(star)
    owners.append(None)

    path, scores = forced_align(emission[None], torch.tensor([targets], dtype=torch.int32), blank=0)
    spans = merge_tokens(path[0], scores[0].exp())
    if len(spans) != len(targets):
        raise RuntimeError("The lyrics do not fit this audio. Is it the right song?")

    line_scores: list[list[float]] = [[] for _ in lines]
    for span, owner in zip(spans, owners):
        if owner is None:
            continue
        line_idx, word_idx, pos = owner
        word = lines[line_idx]["words"][word_idx]
        word["letters"][pos] = round(span.start * frame_sec, 3)
        word["end_sec"] = round(span.end * frame_sec, 3)
        line_scores[line_idx].append(span.score)

    for line in lines:
        if line["words"]:
            line["start_sec"] = next(t for t in line["words"][0]["letters"] if t is not None)
            line["end_sec"] = line["words"][-1]["end_sec"]
    return [sum(s) / len(s) if s else 1.0 for s in line_scores]


def align(audio: Path, payload: dict[str, Any]) -> dict[str, Any]:
    import torch
    from torchaudio.functional import resample

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Isolating vocals ({device})...")
    vocals = isolate_vocals(load_audio(audio, SEPARATOR_RATE, 2), device)
    if device == "cuda":
        torch.cuda.empty_cache()
    print("Aligning lyrics to the vocals...")
    voice = resample(vocals.mean(0, keepdim=True), SEPARATOR_RATE, ALIGNER_RATE)
    voice = (voice - voice.mean()) / (voice.std() + 1e-8)

    import audio_rhyme

    capture = (12, 15, 16, 17, 18, 19, 20) if audio_rhyme.MODEL_PATH.exists() else ()
    log_probs, frame_sec, mms_layers = letter_probabilities(voice, device, capture_layers=capture)

    old_starts = [line.get("start_sec") for line in payload["lines"]]
    confidence = align_lines(payload["lines"], log_probs, frame_sec)
    for line, score in zip(payload["lines"], confidence):
        line["confidence"] = round(score, 3)

    if mms_layers:
        print("Extracting spoken rhyme features from vocal delivery...")
        audio_rhyme.attach_audio_features(payload, voice, mms_layers, device=device)

    shifts = sorted(
        line["start_sec"] - old
        for line, old in zip(payload["lines"], old_starts)
        if old is not None and line["confidence"] >= LOW_CONFIDENCE
    )
    if shifts:
        print(f"The original timestamps were off by {shifts[len(shifts) // 2]:+.2f}s (median).")
    return {
        **payload,
        "duration_sec": round(vocals.shape[1] / SEPARATOR_RATE, 3),
        "has_timestamps": True,
        "aligned": True,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Step 2: Sync lyrics to the actual vocals.")
    parser.add_argument("audio", type=Path, help="Full song audio (.mp3/.wav)")
    parser.add_argument("lyrics_json", type=Path, help="Path to Step 1 lyrics JSON")
    parser.add_argument("--out", type=Path, help="Output path (default: <name>_aligned.json)")
    args = parser.parse_args()

    for path in (args.audio, args.lyrics_json):
        if not path.exists():
            print(f"File not found: {path}", file=sys.stderr)
            return 1
    if shutil.which("ffmpeg") is None:
        print("ffmpeg is required on PATH.", file=sys.stderr)
        return 1

    payload = json.loads(args.lyrics_json.read_text(encoding="utf-8"))
    try:
        result = align(args.audio, payload)
    except ImportError as exc:
        print(f"{exc}. Run: pip install -r requirements-align.txt", file=sys.stderr)
        return 1
    except RuntimeError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    unsure = [line for line in result["lines"] if line["confidence"] < LOW_CONFIDENCE]
    if unsure:
        print(f"{len(unsure)} of {len(result['lines'])} lines are uncertain; check these by ear:")
        for line in unsure:
            print(f"  {line['start_sec']:7.2f}s  {line['text']}")

    print("\nLine numbers, for get_audio.py --lines:")
    for number, line in enumerate(result["lines"], start=1):
        print(f"  {number:3d}  {line['start_sec']:7.2f}s  {line['text']}")

    out_path = args.out or args.lyrics_json.with_name(f"{args.lyrics_json.stem}_aligned.json")
    out_path.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved aligned lyrics -> {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
