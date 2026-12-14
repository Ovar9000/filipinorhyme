"""Build a diverse, artist-disjoint Filipino rap audio + alignment corpus.

Optimized for local RTX 3060 + multi-core CPU:
  1. Searches LRCLIB and downloads audio in parallel (CPU thread pool).
  2. Runs HDEMUCS vocal separation in FP16 in a single GPU pass across all tracks,
     saving 16 kHz mono vocal stems as lossless FLAC in train_data/vocals/.
  3. Runs MMS_FA forced alignment in FP16 in a single GPU pass across all tracks,
     saving aligned lyrics JSON in train_data/aligned/.
  4. Writes train_data/manifest.json with strict artist-disjoint train/val/test splits.
"""

from __future__ import annotations

import concurrent.futures
import json
import os
import re
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import align_lyrics as al
import get_audio as ga
import get_lyrics as gl

DATA_DIR = ROOT / "train_data"
RAW_AUDIO_DIR = DATA_DIR / "audio"
RAW_LYRICS_DIR = DATA_DIR / "raw_lyrics"
VOCALS_DIR = DATA_DIR / "vocals"
ALIGNED_DIR = DATA_DIR / "aligned"
MANIFEST_PATH = DATA_DIR / "manifest.json"

YTDLP_CMD = [r"C:\ProgramData\anaconda3\python.exe", "-m", "yt_dlp"]


@dataclass(frozen=True)
class TrackSpec:
    slug: str
    query: str
    artist_group: str
    split: str  # "train", "val", "test"
    existing_audio: str | None = None
    existing_lyrics: str | None = None


# Strict artist-disjoint splits (zero artist overlap across train / val / test)
CORPUS: list[TrackSpec] = [
    # --- TEST SET (unseen flagship voices: Loonie, Abra, Gloc-9, Shanti Dope) ---
    TrackSpec("loonie-tao-lang", "Loonie Tao Lang", "loonie", "test",
              "audio/loonie-tao-lang_full.mp3", "lyrics/loonie-tao-lang_aligned.json"),
    TrackSpec("abra-cerberus", "Abra Cerberus", "abra", "test",
              "audio/abra-cerberus_full.mp3", "lyrics/abra-cerberus_aligned.json"),
    TrackSpec("abra-ilusyon", "Abra Ilusyon", "abra", "test",
              "audio/abra-ilusyon_full.mp3", "lyrics/abra-ilusyon_aligned.json"),
    TrackSpec("gloc-9-upuan", "Gloc-9 Upuan", "gloc9", "test",
              "audio/gloc-9-upuan_full.mp3", "lyrics/gloc-9-upuan_aligned.json"),
    TrackSpec("shanti-dope-nadarang", "Shanti Dope Nadarang", "shanti_dope", "test",
              "audio/shanti-dope-nadarang_full.mp3", "lyrics/shanti-dope-nadarang_aligned.json"),

    # --- VAL SET (unseen voices: Flow G, Al James, Ron Henley) ---
    TrackSpec("flow-g-rapstar", "Flow G Rapstar", "flow_g", "val"),
    TrackSpec("flow-g-high-scores", "Flow G High Scores", "flow_g", "val"),
    TrackSpec("al-james-pahinga", "Al James Pahinga", "al_james", "val"),
    TrackSpec("al-james-repeat", "Al James Repeat", "al_james", "val"),
    TrackSpec("ron-henley-biglang-liko", "Ron Henley Biglang Liko", "ron_henley", "val"),
    TrackSpec("ron-henley-hagdan", "Ron Henley Hagdan", "ron_henley", "val"),

    # --- TRAIN SET (diverse Filipino rap voices, tempos, Tagalog + Taglish + slang) ---
    TrackSpec("smugglaz-walking-distance", "Smugglaz Walking Distance", "smugglaz", "train"),
    TrackSpec("smugglaz-nakakamiss", "Smugglaz Nakakamiss", "smugglaz", "train"),
    TrackSpec("hev-abi-welcome2dtq", "Hev Abi Welcome2DTQ", "hev_abi", "train"),
    TrackSpec("hev-abi-alam-mo-ba-girl", "Hev Abi Alam Mo Ba Girl", "hev_abi", "train"),
    TrackSpec("hev-abi-babaero", "Hev Abi Babaero", "hev_abi", "train"),
    TrackSpec("because-marlboro-black", "Because Marlboro Black", "because", "train"),
    TrackSpec("because-sandali", "Because Sandali", "because", "train"),
    TrackSpec("kiyo-ikaw-lang", "Kiyo Ikaw Lang", "kiyo", "train"),
    TrackSpec("kiyo-urong-sulong", "Kiyo Urong Sulong", "kiyo", "train"),
    TrackSpec("francis-m-kaleidoscope-world", "Francis M Kaleidoscope World", "francis_m", "train"),
    TrackSpec("francis-m-mga-kababayan", "Francis M Mga Kababayan", "francis_m", "train"),
    TrackSpec("andrew-e-humanap-ka-ng-panget", "Andrew E Humanap Ka Ng Panget", "andrew_e", "train"),
    TrackSpec("ex-battalion-hayaan-mo-sila", "Ex Battalion Hayaan Mo Sila", "ex_battalion", "train"),
    TrackSpec("skusta-clee-zebbiana", "Skusta Clee Zebbiana", "skusta_clee", "train"),
    TrackSpec("skusta-clee-lagi", "Skusta Clee Lagi", "skusta_clee", "train"),
    TrackSpec("allmost-dalaga", "ALLMOST Dalaga", "allmost", "train"),
    TrackSpec("ez-mil-panalo", "Ez Mil Panalo", "ez_mil", "train"),
    TrackSpec("stick-figgas-lamanloob", "Stick Figgas Lamanloob", "stick_figgas", "train"),
    TrackSpec("blkd-gatilyo", "BLKD Gatilyo", "blkd", "train"),
    TrackSpec("blkd-bente", "BLKD Bente", "blkd", "train"),
    TrackSpec("dello-sana-di-na-lang", "Dello Sana Di Na Lang", "dello", "train"),
    TrackSpec("nik-makino-neneng-b", "Nik Makino Neneng B", "nik_makino", "train"),
    TrackSpec("nik-makino-lexi", "Nik Makino Lexi", "nik_makino", "train"),
    TrackSpec("pricetagg-kontrabida", "Pricetagg Kontrabida", "pricetagg", "train"),
    TrackSpec("omar-baliw-kb", "Omar Baliw K&B", "omar_baliw", "train"),
    TrackSpec("waiian-solo-mission", "Waiian Solo Mission", "waiian", "train"),
    TrackSpec("quest-sige-lang", "Quest Sige Lang", "quest", "train"),
    TrackSpec("salbakuta-s2pid-luv", "Salbakuta S2pid Luv", "salbakuta", "train"),
    TrackSpec("matthaios-catriona", "Matthaios Catriona", "matthaios", "train"),
    TrackSpec("matthaios-binibini", "Matthaios Binibini", "matthaios", "train"),
    TrackSpec("nateman-ghetto", "Nateman Ghetto", "nateman", "train"),
    TrackSpec("o-side-mafia-kriminal", "O Side Mafia Kriminal", "o_side_mafia", "train"),
    TrackSpec("illest-morena-faded", "Illest Morena Faded", "illest_morena", "train"),
    TrackSpec("ruby-ibarra-us", "Ruby Ibarra Us", "ruby_ibarra", "train"),
]


def _probe_duration(path: Path) -> float | None:
    cmd = [
        "ffprobe", "-v", "error", "-show_entries", "format=duration",
        "-of", "default=noprint_wrappers=1:nokey=1", str(path),
    ]
    try:
        out = subprocess.run(cmd, check=True, capture_output=True, text=True).stdout.strip()
        return float(out)
    except Exception:
        return None


def _fetch_lyrics(spec: TrackSpec, duration: float | None = None) -> dict[str, Any] | None:
    try:
        ranked = gl.find_lyrics(spec.query, duration=duration)
        if not ranked:
            return None
        best = ranked[0]
        if best.get("_match", 0.0) < 0.65:
            return None
        payload = gl.build_lyrics_payload(best)
        if len(payload.get("lines", [])) < 18:
            return None
        return payload
    except Exception as exc:
        print(f"  [lyrics-err] {spec.slug}: {exc}")
        return None


def _download_audio(spec: TrackSpec, dst: Path) -> bool:
    if dst.exists() and dst.stat().st_size > 100_000:
        return True
    dst.parent.mkdir(parents=True, exist_ok=True)
    stem = dst.with_suffix("")
    cmd = [
        *YTDLP_CMD,
        "-x", "--audio-format", "mp3", "--audio-quality", "4",
        "--no-playlist", "--socket-timeout", "20", "--retries", "2",
        "--match-filter", "duration > 90 & duration < 420",
        "-o", f"{stem}.%(ext)s",
        f"ytsearch1:{spec.query} official audio",
    ]
    try:
        subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, timeout=90)
        return dst.exists() and dst.stat().st_size > 100_000
    except Exception as exc:
        print(f"  [audio-err] {spec.slug}: {exc}")
        return False


def _prepare_one(spec: TrackSpec) -> tuple[TrackSpec, Path | None, Path | None, str]:
    """Fetch lyrics first (cheap), then audio if lyrics look solid."""
    if spec.existing_audio and (ROOT / spec.existing_audio).exists():
        audio_path = ROOT / spec.existing_audio
        lyrics_path = ROOT / spec.existing_lyrics if spec.existing_lyrics else None
        if lyrics_path and lyrics_path.exists():
            return spec, audio_path, lyrics_path, "existing"

    raw_lyrics_path = RAW_LYRICS_DIR / f"{spec.slug}.json"
    audio_path = RAW_AUDIO_DIR / f"{spec.slug}.mp3"

    # Quick lyrics check before spending bandwidth on audio
    if not raw_lyrics_path.exists():
        payload = _fetch_lyrics(spec)
        if payload is None:
            return spec, None, None, "no_lyrics"
        raw_lyrics_path.parent.mkdir(parents=True, exist_ok=True)
        raw_lyrics_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    if not _download_audio(spec, audio_path):
        return spec, None, None, "no_audio"

    # Re-rank lyrics with actual audio duration to pick the best studio match
    dur = _probe_duration(audio_path)
    if dur is not None:
        better = _fetch_lyrics(spec, duration=dur)
        if better is not None:
            raw_lyrics_path.write_text(json.dumps(better, indent=2, ensure_ascii=False), encoding="utf-8")

    return spec, audio_path, raw_lyrics_path, "ready"


def _save_flac_16k(wave_16k_mono: Any, dst: Path) -> None:
    """Save 1D float32 16kHz waveform as lossless FLAC via ffmpeg (tiny & fast)."""
    import numpy as np
    dst.parent.mkdir(parents=True, exist_ok=True)
    pcm = (wave_16k_mono.clamp(-1.0, 1.0).numpy() * 32767.0).astype(np.int16).tobytes()
    cmd = [
        "ffmpeg", "-y", "-v", "error",
        "-f", "s16le", "-ar", "16000", "-ac", "1", "-i", "-",
        "-c:a", "flac", "-compression_level", "5", str(dst),
    ]
    subprocess.run(cmd, input=pcm, check=True)


def _isolate_vocals_fast(model: Any, vocals_idx: int, mix: Any, device: str) -> Any:
    """FP16 Demucs vocal separation (2x faster than FP32 on RTX 3060)."""
    import torch

    sr = al.SEPARATOR_RATE
    scale = mix.std() + 1e-8
    mean = mix.mean()
    size, overlap = 10 * sr, sr
    step = size - overlap
    out = torch.zeros_like(mix)
    weight = torch.zeros(mix.shape[1])
    fade = torch.linspace(0, 1, overlap)

    for start in range(0, mix.shape[1], step):
        chunk = mix[:, start : start + size]
        length = chunk.shape[1]
        padded = torch.nn.functional.pad((chunk - mean) / scale, (0, size - length))
        with torch.inference_mode(), torch.amp.autocast("cuda", enabled=(device == "cuda"), dtype=torch.float16):
            stem = model(padded[None].to(device))[0, vocals_idx].float().cpu()[:, :length]
        window = torch.ones(length)
        if start > 0:
            window[: min(overlap, length)] = fade[: min(overlap, length)]
        if start + size < mix.shape[1]:
            window[-overlap:] = torch.minimum(window[-overlap:], fade.flip(0))
        out[:, start : start + length] += stem * window
        weight[start : start + length] += window
    return out / weight.clamp(min=1e-6) * scale


def _letter_probs_fast(model: Any, wave_16k: Any, device: str) -> tuple[Any, float]:
    """FP16 MMS_FA emission computation."""
    import torch

    hop = 320
    size, context = 20 * al.ALIGNER_RATE, 2 * al.ALIGNER_RATE
    frames = []
    for start in range(0, wave_16k.shape[1], size):
        left = max(0, start - context)
        chunk = wave_16k[:, left : start + size + context]
        if chunk.shape[1] < al.ALIGNER_RATE // 2:
            break
        with torch.inference_mode(), torch.amp.autocast("cuda", enabled=(device == "cuda"), dtype=torch.float16):
            emission = model(chunk.to(device))[0][0].float().log_softmax(-1).cpu()
        first = (start - left) // hop
        frames.append(emission[first : first + size // hop])
    return torch.cat(frames), hop / al.ALIGNER_RATE


def main() -> int:
    for d in (RAW_AUDIO_DIR, RAW_LYRICS_DIR, VOCALS_DIR, ALIGNED_DIR):
        d.mkdir(parents=True, exist_ok=True)

    print(f"=== Stage 1: Fetching lyrics & audio for {len(CORPUS)} tracks (6 threads) ===")
    t0 = time.perf_counter()
    prepared: list[tuple[TrackSpec, Path, Path]] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as pool:
        futs = [pool.submit(_prepare_one, spec) for spec in CORPUS]
        for fut in concurrent.futures.as_completed(futs):
            spec, audio_p, lyrics_p, status = fut.result()
            print(f"  [{status:<8}] {spec.split:<5} | {spec.slug}")
            if audio_p and lyrics_p:
                prepared.append((spec, audio_p, lyrics_p))
    prepared.sort(key=lambda item: (item[0].split, item[0].slug))
    print(f"Prepared {len(prepared)}/{len(CORPUS)} tracks in {time.perf_counter()-t0:.1f}s\n")

    import torch
    from torchaudio.functional import resample
    from torchaudio.pipelines import HDEMUCS_HIGH_MUSDB_PLUS, MMS_FA

    device = "cuda" if torch.cuda.is_available() else "cpu"

    # Stage 2: Vocal separation (single Demucs load, FP16)
    need_vocals = [(s, a, l) for s, a, l in prepared if not (VOCALS_DIR / f"{s.slug}.flac").exists()]
    if need_vocals:
        print(f"=== Stage 2: Separating vocals for {len(need_vocals)} tracks on {device} (FP16) ===")
        t1 = time.perf_counter()
        demucs = HDEMUCS_HIGH_MUSDB_PLUS.get_model().to(device).eval()
        vocals_idx = demucs.sources.index("vocals")
        for idx, (spec, audio_p, _) in enumerate(need_vocals, 1):
            ts = time.perf_counter()
            mix = al.load_audio(audio_p, al.SEPARATOR_RATE, 2)
            vocals_44k = _isolate_vocals_fast(demucs, vocals_idx, mix, device)
            voice_16k = resample(vocals_44k.mean(0), al.SEPARATOR_RATE, al.ALIGNER_RATE)
            _save_flac_16k(voice_16k, VOCALS_DIR / f"{spec.slug}.flac")
            print(f"  [{idx:2d}/{len(need_vocals)}] {spec.slug:<32} {vocals_44k.shape[1]/al.SEPARATOR_RATE:5.1f}s audio -> {time.perf_counter()-ts:4.1f}s")
        del demucs
        if device == "cuda":
            torch.cuda.empty_cache()
        print(f"Vocal separation complete in {time.perf_counter()-t1:.1f}s\n")

    # Stage 3: Forced alignment (single MMS_FA load, FP16)
    need_align = []
    for spec, audio_p, lyrics_p in prepared:
        out_aligned = ALIGNED_DIR / f"{spec.slug}.json"
        if out_aligned.exists():
            continue
        if spec.existing_lyrics and (ROOT / spec.existing_lyrics).exists():
            shutil.copyfile(ROOT / spec.existing_lyrics, out_aligned)
            continue
        need_align.append((spec, lyrics_p, out_aligned))

    if need_align:
        print(f"=== Stage 3: Forced-aligning {len(need_align)} tracks on {device} (FP16) ===")
        t2 = time.perf_counter()
        mms = MMS_FA.get_model(with_star=False).to(device).eval()
        for idx, (spec, lyrics_p, out_aligned) in enumerate(need_align, 1):
            ts = time.perf_counter()
            vocal_p = VOCALS_DIR / f"{spec.slug}.flac"
            voice = al.load_audio(vocal_p, al.ALIGNER_RATE, 1)
            dur = round(voice.shape[1] / al.ALIGNER_RATE, 3)
            voice_norm = (voice - voice.mean()) / (voice.std() + 1e-8)
            payload = json.loads(lyrics_p.read_text(encoding="utf-8"))
            try:
                log_probs, frame_sec = _letter_probs_fast(mms, voice_norm, device)
                conf = al.align_lines(payload["lines"], log_probs, frame_sec)
                for line, score in zip(payload["lines"], conf):
                    line["confidence"] = round(score, 3)
                payload["duration_sec"] = dur
                payload["has_timestamps"] = True
                payload["aligned"] = True
                out_aligned.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
                avg_c = sum(conf) / max(len(conf), 1)
                print(f"  [{idx:2d}/{len(need_align)}] {spec.slug:<32} conf={avg_c:.3f} lines={len(conf):3d} ({time.perf_counter()-ts:4.1f}s)")
            except Exception as exc:
                print(f"  [align-err] {spec.slug}: {exc}")
        del mms
        if device == "cuda":
            torch.cuda.empty_cache()
        print(f"Alignment complete in {time.perf_counter()-t2:.1f}s\n")

    # Stage 4: Build clean manifest with quality stats
    entries = []
    for spec, _, _ in prepared:
        vocal_p = VOCALS_DIR / f"{spec.slug}.flac"
        aligned_p = ALIGNED_DIR / f"{spec.slug}.json"
        if not (vocal_p.exists() and aligned_p.exists()):
            continue
        data = json.loads(aligned_p.read_text(encoding="utf-8"))
        lines = data.get("lines", [])
        confs = [line.get("confidence", 0.0) for line in lines]
        good_lines = sum(1 for c in confs if c >= 0.30)
        avg_conf = sum(confs) / max(len(confs), 1)
        words = sum(len(l.get("words", [])) for l in lines)
        if good_lines < 12 or avg_conf < 0.25:
            print(f"  [drop-low-conf] {spec.slug}: avg_conf={avg_conf:.3f}, good_lines={good_lines}")
            continue
        entries.append({
            "slug": spec.slug,
            "artist_group": spec.artist_group,
            "split": spec.split,
            "artist": data.get("artist", ""),
            "track": data.get("track", ""),
            "vocal_path": str(vocal_p.relative_to(ROOT)),
            "aligned_path": str(aligned_p.relative_to(ROOT)),
            "duration_sec": data.get("duration_sec", 0.0),
            "lines": len(lines),
            "good_lines": good_lines,
            "words": words,
            "avg_confidence": round(avg_conf, 3),
        })

    MANIFEST_PATH.write_text(json.dumps(entries, indent=2, ensure_ascii=False), encoding="utf-8")
    by_split = {}
    for e in entries:
        by_split.setdefault(e["split"], []).append(e)
    print("=== CORPUS SUMMARY ===")
    for sp in ("train", "val", "test"):
        xs = by_split.get(sp, [])
        print(f"  {sp:<5}: {len(xs):2d} songs | {sum(x['lines'] for x in xs):4d} lines | {sum(x['words'] for x in xs):5d} words | avg_conf={sum(x['avg_confidence'] for x in xs)/max(len(xs),1):.3f}")
    print(f"Saved manifest -> {MANIFEST_PATH}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
