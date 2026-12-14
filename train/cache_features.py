"""Extract and cache compact FP16 acoustic syllable tensors for rapid GPU experimentation.

Runs each selected speech backbone ONCE over all corpus vocal stems in FP16 on CUDA,
producing:
  - train_data/cache/meta.json            : syllable metadata & split assignments
  - train_data/cache/classical.pt         : span_meta [N,T,6], mask [N,T], mel [N,T,40], prosody [N,8]
  - train_data/cache/<backbone>.pt        : pooled_{rime,vowel,onset} [N,L,D] + seq [N,T,L_seq,D] (fp16)

Once cached, training 50 epochs on RTX 3060 takes seconds per experiment.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "train"))

import align_lyrics as al
from syllable_spans import SyllableRecord, extract_song_syllables

MANIFEST_PATH = ROOT / "train_data" / "manifest.json"
CACHE_DIR = ROOT / "train_data" / "cache"
FRAME_SEC = 0.02  # 50 Hz (hop=320 at 16kHz)
T_MAX = 14        # up to 280 ms window around each syllable (captures onset + vowel + coda)


def _extract_selected_layers(
    model: Any, wave_16k: torch.Tensor, layer_ids: list[int], device: str
) -> list[torch.Tensor]:
    """Run Wav2Vec2/WavLM/HuBERT/MMS in 20s FP16 chunks keeping only `layer_ids`."""
    sr, hop = 16000, 320
    size, context = 20 * sr, 2 * sr
    chunks: list[list[torch.Tensor]] = [[] for _ in layer_ids]
    max_layer = max(layer_ids) + 1

    for start in range(0, wave_16k.shape[1], size):
        left = max(0, start - context)
        chunk = wave_16k[:, left : start + size + context]
        if chunk.shape[1] < sr // 2:
            break
        with torch.inference_mode(), torch.amp.autocast("cuda", enabled=(device == "cuda"), dtype=torch.float16):
            feats, _ = model.extract_features(chunk.to(device), num_layers=max_layer)
        first = (start - left) // hop
        n_keep = size // hop
        for out_i, li in enumerate(layer_ids):
            chunks[out_i].append(feats[li][0, first : first + n_keep].half().cpu())
    return [torch.cat(c, dim=0) for c in chunks]


def _extract_mel_energy(wave_16k: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return per-song z-normalized (mel [T,40], rms [T], zcr [T]) at 50 Hz."""
    import torchaudio.transforms as T

    w = wave_16k.float()
    mel_tf = T.MelSpectrogram(sample_rate=16000, n_fft=512, hop_length=320, n_mels=40, f_min=80.0, f_max=5000.0)
    mel = torch.log(mel_tf(w).clamp(min=1e-6))[0].T  # [T, 40]
    n_frames = mel.shape[0]
    pad_w = F.pad(w[0], (160, 160))
    frames = pad_w.unfold(0, 320, 320)[:n_frames]
    rms = torch.log(frames.pow(2).mean(dim=-1).sqrt().clamp(min=1e-6))
    zcr = ((frames[:, 1:] * frames[:, :-1]) < 0).float().mean(dim=-1)
    mel = (mel - mel.mean(0, keepdim=True)) / (mel.std(0, keepdim=True) + 1e-6)
    rms = (rms - rms.mean()) / (rms.std() + 1e-6)
    zcr = (zcr - zcr.mean()) / (zcr.std() + 1e-6)
    return mel, rms, zcr


def _frame_window(rec: SyllableRecord, t_len: int) -> tuple[int, int, int, int, int, int]:
    """Compute (win_start, win_end, s0, v0, v1, s1) frame indices for a syllable."""
    s0 = max(0, min(t_len - 1, int(round(rec.start_sec / FRAME_SEC))))
    s1 = max(s0 + 1, min(t_len, int(round(rec.end_sec / FRAME_SEC))))
    v0 = max(s0, min(s1 - 1, int(round(rec.vowel_start_sec / FRAME_SEC))))
    v1 = max(v0 + 1, min(s1, int(round(rec.vowel_end_sec / FRAME_SEC))))

    # Add ±1 frame (20ms) context around syllable, centered on rime if syllable > T_MAX
    w0 = max(0, s0 - 1)
    w1 = min(t_len, s1 + 1)
    if w1 - w0 > T_MAX:
        # Keep the end (rime) prioritized since rhymes live in vowel + coda
        w0 = max(0, w1 - T_MAX)
    return w0, w1, s0, v0, v1, s1


def _extract_song_classical(
    wave_16k: torch.Tensor, recs: list[SyllableRecord]
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    mel, rms, zcr = _extract_mel_energy(wave_16k)
    t_len = mel.shape[0]
    n = len(recs)
    span_meta = torch.zeros((n, T_MAX, 6), dtype=torch.float32)
    mask = torch.zeros((n, T_MAX), dtype=torch.bool)
    seq_mel = torch.zeros((n, T_MAX, 40), dtype=torch.float16)
    prosody = torch.zeros((n, 8), dtype=torch.float32)

    # Precompute per-line median duration and rms for relative delivery prominence
    line_durs: dict[int, list[float]] = {}
    line_rms: dict[int, list[float]] = {}
    raw_rms_means = []
    for r in recs:
        _, _, s0, _, _, s1 = _frame_window(r, t_len)
        rm = float(rms[s0:s1].mean().item())
        raw_rms_means.append(rm)
        line_durs.setdefault(r.line_idx, []).append(r.dur_sec)
        line_rms.setdefault(r.line_idx, []).append(rm)
    med_dur = {li: float(np.median(v)) for li, v in line_durs.items()}
    med_rms = {li: float(np.median(v)) for li, v in line_rms.items()}

    for i, r in enumerate(recs):
        w0, w1, s0, v0, v1, s1 = _frame_window(r, t_len)
        L = w1 - w0
        mask[i, :L] = True
        seq_mel[i, :L] = mel[w0:w1].half()
        for k in range(L):
            f = w0 + k
            in_on = 1.0 if s0 <= f < v0 else 0.0
            in_vw = 1.0 if v0 <= f < v1 else 0.0
            in_cd = 1.0 if v1 <= f < s1 else 0.0
            rel = (f - s0) / max(1.0, float(s1 - s0))
            span_meta[i, k] = torch.tensor([in_on, in_vw, in_cd, rel, rms[f].item(), zcr[f].item()])

        dur = r.dur_sec
        v_ratio = max(0.0, r.vowel_end_sec - r.vowel_start_sec) / max(0.02, dur)
        c_ratio = max(0.0, r.end_sec - r.vowel_end_sec) / max(0.02, dur)
        rm = raw_rms_means[i]
        rp = float(rms[s0:s1].max().item())
        zm = float(zcr[s0:s1].mean().item())
        prosody[i] = torch.tensor([
            min(dur, 1.0),
            np.clip(dur / max(0.04, med_dur[r.line_idx]), 0.2, 3.0),
            v_ratio,
            c_ratio,
            rm,
            rp,
            rm - med_rms[r.line_idx],  # local loudness prominence (delivery emphasis!)
            zm,
        ])
    return span_meta, mask, seq_mel, prosody


def _extract_song_backbone_tensors(
    layers: list[torch.Tensor],
    seq_indices: list[int],
    recs: list[SyllableRecord],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Pool [N, L, D] for rime/vowel/onset + extract [N, T_MAX, L_seq, D] frame sequences."""
    n = len(recs)
    n_layers = len(layers)
    D = layers[0].shape[-1]
    t_len = layers[0].shape[0]
    n_seq = len(seq_indices)

    p_rime = torch.zeros((n, n_layers, D), dtype=torch.float16)
    p_vowel = torch.zeros((n, n_layers, D), dtype=torch.float16)
    p_onset = torch.zeros((n, n_layers, D), dtype=torch.float16)
    seq = torch.zeros((n, T_MAX, n_seq, D), dtype=torch.float16)

    for i, r in enumerate(recs):
        w0, w1, s0, v0, v1, s1 = _frame_window(r, t_len)
        o1 = max(s0 + 1, v0)
        L = w1 - w0
        for li, feat in enumerate(layers):
            p_rime[i, li] = feat[v0:s1].float().mean(dim=0).half()
            p_vowel[i, li] = feat[v0:v1].float().mean(dim=0).half()
            p_onset[i, li] = feat[s0:o1].float().mean(dim=0).half()
        for si, li in enumerate(seq_indices):
            seq[i, :L, si] = layers[li][w0:w1]
    return p_rime, p_vowel, p_onset, seq


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mms-layers", default="6,10,13,16,19,22", help="MMS_FA layer indices to pool")
    parser.add_argument("--mms-seq", default="10,16,20", help="Subset of MMS layers for frame seq (indices into mms-layers or raw)")
    parser.add_argument("--wavlm-layers", default="4,6,7,8,9,11", help="WavLM layer indices to pool")
    parser.add_argument("--wavlm-seq", default="6,8,10", help="WavLM layers for frame seq")
    parser.add_argument("--skip-wavlm", action="store_true")
    parser.add_argument("--include-hubert", action="store_true")
    parser.add_argument("--hubert-layers", default="4,6,7,8,9,11")
    parser.add_argument("--hubert-seq", default="6,8,10")
    args = parser.parse_args()

    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    print(f"Caching features for {len(manifest)} songs...")

    # Load all song syllables + waveforms
    songs: list[tuple[dict[str, Any], list[SyllableRecord], torch.Tensor]] = []
    all_recs: list[SyllableRecord] = []
    for entry in manifest:
        aligned = json.loads((ROOT / entry["aligned_path"]).read_text(encoding="utf-8"))
        recs = extract_song_syllables(aligned, entry["slug"], entry["artist_group"], entry["split"])
        wave = al.load_audio(ROOT / entry["vocal_path"], 16000, 1)
        wave = (wave - wave.mean()) / (wave.std() + 1e-8)
        songs.append((entry, recs, wave))
        all_recs.extend(recs)

    print(f"Total syllables: {len(all_recs)} (clean anchors: {sum(r.is_clean_anchor for r in all_recs)})")
    meta_path = CACHE_DIR / "meta.json"
    meta_path.write_text(
        json.dumps([dataclasses.asdict(r) for r in all_recs], ensure_ascii=False),
        encoding="utf-8",
    )

    # Classical + prosody cache
    t0 = time.perf_counter()
    c_meta, c_mask, c_mel, c_pros = [], [], [], []
    for _, recs, wave in songs:
        sm, mk, ml, pr = _extract_song_classical(wave, recs)
        c_meta.append(sm)
        c_mask.append(mk)
        c_mel.append(ml)
        c_pros.append(pr)
    torch.save(
        {
            "span_meta": torch.cat(c_meta, dim=0),
            "mask": torch.cat(c_mask, dim=0),
            "seq_mel": torch.cat(c_mel, dim=0),
            "prosody": torch.cat(c_pros, dim=0),
        },
        CACHE_DIR / "classical.pt",
    )
    print(f"Saved classical.pt in {time.perf_counter()-t0:.1f}s")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    from torchaudio.pipelines import HUBERT_BASE, MMS_FA, WAVLM_BASE_PLUS

    def cache_backbone(name: str, loader, layer_str: str, seq_str: str) -> None:
        raw_layers = sorted({int(x) for x in layer_str.split(",") if x.strip()})
        seq_raw = sorted({int(x) for x in seq_str.split(",") if x.strip()})
        all_needed = sorted(set(raw_layers) | set(seq_raw))
        seq_pos = [all_needed.index(x) for x in seq_raw]
        print(f"\nExtracting {name} (layers={all_needed}, seq={seq_raw}) on {device}...")
        t1 = time.perf_counter()
        model = loader().to(device).eval()
        pr_all, pv_all, po_all, sq_all = [], [], [], []
        for idx, (entry, recs, wave) in enumerate(songs, 1):
            feats = _extract_selected_layers(model, wave, all_needed, device)
            pr, pv, po, sq = _extract_song_backbone_tensors(feats, seq_pos, recs)
            pr_all.append(pr)
            pv_all.append(pv)
            po_all.append(po)
            sq_all.append(sq)
            if idx % 10 == 0 or idx == len(songs):
                print(f"  [{idx:2d}/{len(songs)}] {entry['slug']} ({time.perf_counter()-t1:.1f}s)")
        del model
        if device == "cuda":
            torch.cuda.empty_cache()
        out_p = CACHE_DIR / f"{name}.pt"
        torch.save(
            {
                "layer_ids": all_needed,
                "seq_layer_ids": seq_raw,
                "pooled_rime": torch.cat(pr_all, dim=0),
                "pooled_vowel": torch.cat(pv_all, dim=0),
                "pooled_onset": torch.cat(po_all, dim=0),
                "seq": torch.cat(sq_all, dim=0),
            },
            out_p,
        )
        mb = out_p.stat().st_size / 1e6
        print(f"Saved {out_p} ({mb:.1f} MB) in {time.perf_counter()-t1:.1f}s")

    cache_backbone("mms_fa", lambda: MMS_FA.get_model(with_star=False), args.mms_layers, args.mms_seq)
    if not args.skip_wavlm:
        cache_backbone("wavlm_base_plus", lambda: WAVLM_BASE_PLUS.get_model(), args.wavlm_layers, args.wavlm_seq)
    if args.include_hubert:
        cache_backbone("hubert_base", lambda: HUBERT_BASE.get_model(), args.hubert_layers, args.hubert_seq)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
