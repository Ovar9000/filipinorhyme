"""Backfill our winning trained audio-rime model onto the 5 flagship clips + val tracks
and run a side-by-side Text-Only vs Audio-First comparison!

Uses the cached isolated vocal FLACs + MMS_FA in FP16 (~2s per song on RTX 3060)
so we verify the EXACT production `align_lyrics.py -> get_audio.py -> analyze_rhymes.py`
pipeline end-to-end.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import align_lyrics as al
import analyze_rhymes as ar
import audio_rhyme
import get_audio as ga


FLAGSHIPS = [
    ("loonie-tao-lang", "lyrics/loonie-tao-lang_aligned.json", "lyrics/loonie-tao-lang_aligned_clip.json"),
    ("abra-cerberus", "lyrics/abra-cerberus_aligned.json", "lyrics/abra-cerberus_aligned_clip.json"),
    ("abra-ilusyon", "lyrics/abra-ilusyon_aligned.json", "lyrics/abra-ilusyon_aligned_clip.json"),
    ("gloc-9-upuan", "lyrics/gloc-9-upuan_aligned.json", "lyrics/gloc-9-upuan_aligned_clip.json"),
    ("shanti-dope-nadarang", "lyrics/shanti-dope-nadarang_aligned.json", "lyrics/shanti-dope-nadarang_aligned_clip.json"),
]


def attach_from_cached_vocals(slug: str, aligned_path: Path, device: str) -> dict:
    vocal_p = ROOT / "train_data" / "vocals" / f"{slug}.flac"
    voice = al.load_audio(vocal_p, al.ALIGNER_RATE, 1)
    voice = (voice - voice.mean()) / (voice.std() + 1e-8)
    payload = json.loads(aligned_path.read_text(encoding="utf-8"))
    capture = (12, 15, 16, 17, 18, 19, 20)
    _, _, mms_layers = al.letter_probabilities(voice, device, capture_layers=capture)
    ok = audio_rhyme.attach_audio_features(payload, voice, mms_layers, device=device)
    assert ok, f"Failed to attach audio features for {slug}"
    return payload


def compare_clip(name: str, text_payload: dict, audio_payload: dict) -> dict:
    t_res = ar.analyze_rhymes(text_payload)
    a_res = ar.analyze_rhymes(audio_payload)
    tr, ar_ = t_res["rhymes"], a_res["rhymes"]

    print("\n" + "=" * 78)
    print(f"FLAGSHIP: {name}")
    print(
        f"  TEXT-ONLY  | density={tr['density']:.1%} | fam={len(tr['families']):2d} | "
        f"multis={len(tr['multis']):2d} | wp={len(tr['wordplay']):2d} | scheme={tr['end_scheme']}"
    )
    print(
        f"  AUDIO-FIRST| density={ar_['density']:.1%} | fam={len(ar_['families']):2d} | "
        f"multis={len(ar_['multis']):2d} | wp={len(ar_['wordplay']):2d} | scheme={ar_['end_scheme']}"
    )
    print("  Line-by-line end-rhyme scheme (Text -> Audio):")
    for i, (lt, la) in enumerate(zip(t_res["lines"], a_res["lines"]), 1):
        st = lt["end_rhyme"] or "-"
        sa = la["end_rhyme"] or "-"
        diff = "  <-- CHANGED" if st != sa else ""
        print(f"    {i:2d} [{st:>2} -> {sa:>2}] {la['text']}{diff}")
    print("  Audio-First Wordplay:")
    for w in ar_["wordplay"]:
        print(f"    [{w['kind']:<12}] L{w['lines']} {' ~ '.join(w['phrases'])} ({w['note']})")
    print("  Top Audio-First Multis:")
    for m in ar_["multis"][:5]:
        print(f"    [{m['syllables']:2d} syl, {m['strength']:4.1f}b] L{m['lines']} {m['phrases'][0]}  //  {m['phrases'][1]}")
    return {"name": name, "text": tr, "audio": ar_, "audio_full_result": a_res}


def main() -> int:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    assert audio_rhyme.MODEL_PATH.exists(), f"Missing {audio_rhyme.MODEL_PATH}"
    out_summary = []
    t0 = time.perf_counter()

    for slug, full_rel, clip_rel in FLAGSHIPS:
        full_p = ROOT / full_rel
        clip_p = ROOT / clip_rel
        text_clip = json.loads(clip_p.read_text(encoding="utf-8"))
        # Strip any pre-existing audio_syls for clean text-only baseline
        for l in text_clip["lines"]:
            for w in l.get("words") or []:
                w.pop("audio_syls", None)

        # Attach real audio features to full aligned song, then slice the EXACT same clip window!
        full_with_audio = attach_from_cached_vocals(slug, full_p, device)
        full_p.write_text(json.dumps(full_with_audio, indent=2, ensure_ascii=False), encoding="utf-8")

        c_start = text_clip.get("clip_start_sec")
        c_end = text_clip.get("clip_end_sec")
        audio_clip = ga.slice_lyrics_json(full_p, clip_p, start=c_start, end=c_end)
        comp = compare_clip(slug, text_clip, audio_clip)
        # Also write updated `_rhymes.json` for immediate 4K video rendering!
        rhymes_out = clip_p.with_name(f"{clip_p.stem}_rhymes.json")
        rhymes_out.write_text(json.dumps(comp["audio_full_result"], indent=2, ensure_ascii=False), encoding="utf-8")
        out_summary.append({
            "slug": slug,
            "text_density": comp["text"]["density"],
            "audio_density": comp["audio"]["density"],
            "text_scheme": comp["text"]["end_scheme"],
            "audio_scheme": comp["audio"]["end_scheme"],
            "text_multis": len(comp["text"]["multis"]),
            "audio_multis": len(comp["audio"]["multis"]),
            "text_wordplay": len(comp["text"]["wordplay"]),
            "audio_wordplay": len(comp["audio"]["wordplay"]),
        })

    print(f"\nCompleted all 5 flagship clips in {time.perf_counter()-t0:.1f}s")
    (ROOT / "train_data" / "flagship_comparison.json").write_text(
        json.dumps(out_summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
