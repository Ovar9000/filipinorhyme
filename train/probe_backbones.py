"""Stage A: Systematic Multi-Backbone & Layer Discovery Probe.

Empirically compares four distinct acoustic paradigms on unseen validation rap tracks:
  1. MMS_FA (all 24 transformer layers + CTC posteriors) — already loaded during alignment!
  2. WAVLM_BASE_PLUS (all 12 transformer layers) — noisy/multi-speaker SSL speech model
  3. HUBERT_BASE (all 12 transformer layers) — acoustic unit discovery SSL model
  4. Classical Acoustic Features (Log-Mel + MFCC + Deltas + Prosody) — zero-neural baseline

For EVERY backbone and EVERY layer, evaluates BOTH:
  - Full-syllable frame pooling vs. Rime-span (vowel + coda) frame pooling!
  - Zero-shot cosine ROC-AUC & Average Precision on:
      (a) Overall rime retrieval (same rime vs different rime, different words/artists)
      (b) Hard-negative rime retrieval (same vowel, clashing coda vs matching coda)
      (c) Onset-invariance ratio (same-rime diff-onset sim minus diff-rime same-onset sim — HIGHER = cleaner rime representation!)
      (d) Cross-speaker generalization (pairs across DIFFERENT artists only!)
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import average_precision_score, roc_auc_score

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "train"))

import align_lyrics as al
from syllable_spans import SyllableRecord, extract_song_syllables

MANIFEST_PATH = ROOT / "train_data" / "manifest.json"
OUT_PATH = ROOT / "train_data" / "backbone_probe_results.json"


def _extract_wav2vec_layers(model: Any, wave_16k: torch.Tensor, device: str) -> list[torch.Tensor]:
    """Run any torchaudio Wav2Vec2/HuBERT/WavLM/MMS model in 20s FP16 chunks, returning list of [T, D] fp16."""
    sr = 16000
    hop = 320
    size, context = 20 * sr, 2 * sr
    layer_chunks: list[list[torch.Tensor]] | None = None

    for start in range(0, wave_16k.shape[1], size):
        left = max(0, start - context)
        chunk = wave_16k[:, left : start + size + context]
        if chunk.shape[1] < sr // 2:
            break
        with torch.inference_mode(), torch.amp.autocast("cuda", enabled=(device == "cuda"), dtype=torch.float16):
            feats, _ = model.extract_features(chunk.to(device))
        first = (start - left) // hop
        n_keep = size // hop
        if layer_chunks is None:
            layer_chunks = [[] for _ in range(len(feats))]
        for li, f in enumerate(feats):
            layer_chunks[li].append(f[0, first : first + n_keep].half().cpu())
    assert layer_chunks is not None
    return [torch.cat(chunks, dim=0) for chunks in layer_chunks]


def _extract_classical_frames(wave_16k: torch.Tensor) -> torch.Tensor:
    """50 Hz (hop=320) Log-Mel(40) + MFCC(20) + Delta(20) + Energy/ZCR -> [T, 82] float32."""
    import torchaudio.transforms as T

    w = wave_16k.float()
    mel_tf = T.MelSpectrogram(sample_rate=16000, n_fft=512, hop_length=320, n_mels=40, f_min=80.0, f_max=5000.0)
    mel = torch.log(mel_tf(w).clamp(min=1e-6))[0].T  # [T, 40]
    mfcc_tf = T.MFCC(
        sample_rate=16000, n_mfcc=20,
        melkwargs={"n_fft": 512, "hop_length": 320, "n_mels": 40, "f_min": 80.0, "f_max": 5000.0},
    )
    mfcc = mfcc_tf(w)[0]  # [20, T]
    delta = T.ComputeDeltas()(mfcc).T  # [T, 20]
    mfcc = mfcc.T  # [T, 20]
    # Frame RMS energy & zero-crossing rate at hop=320
    n_frames = mel.shape[0]
    pad_w = F.pad(w[0], (160, 160))
    frames = pad_w.unfold(0, 320, 320)[:n_frames]
    rms = torch.log(frames.pow(2).mean(dim=-1, keepdim=True).sqrt().clamp(min=1e-6))
    zcr = ((frames[:, 1:] * frames[:, :-1]) < 0).float().mean(dim=-1, keepdim=True)
    # Match lengths safely
    t_len = min(mel.shape[0], mfcc.shape[0], rms.shape[0])
    feat = torch.cat([mel[:t_len], mfcc[:t_len], delta[:t_len], rms[:t_len], zcr[:t_len]], dim=-1)
    # Per-song z-norm (removes channel/mic EQ bias!)
    feat = (feat - feat.mean(dim=0, keepdim=True)) / (feat.std(dim=0, keepdim=True) + 1e-6)
    return feat


def _pool_syllables(
    frames: torch.Tensor, recs: list[SyllableRecord], mode: str, frame_sec: float = 0.02
) -> torch.Tensor:
    """Pool frame tensor [T, D] over each syllable's full or rime span -> [N, D] L2-normalized."""
    T_len, D = frames.shape
    out = torch.zeros((len(recs), D), dtype=torch.float32)
    frames_f = frames.float()
    for i, r in enumerate(recs):
        if mode == "rime":
            t0, t1 = r.vowel_start_sec, r.end_sec
        elif mode == "vowel":
            t0, t1 = r.vowel_start_sec, r.vowel_end_sec
        else:
            t0, t1 = r.start_sec, r.end_sec
        f0 = max(0, min(T_len - 1, int(round(t0 / frame_sec))))
        f1 = max(f0 + 1, min(T_len, int(round(t1 / frame_sec))))
        out[i] = frames_f[f0:f1].mean(dim=0)
    return F.normalize(out, dim=-1)


def _build_eval_pairs(recs: list[SyllableRecord], max_per_bucket: int = 8000, seed: int = 42) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Build reproducible cross-word / cross-artist evaluation pairs from clean anchors."""
    rng = np.random.default_rng(seed)
    clean_idx = [i for i, r in enumerate(recs) if r.is_clean_anchor]

    by_fine: dict[str, list[int]] = {}
    by_tugma: dict[str, list[int]] = {}
    by_vowel: dict[str, list[int]] = {}
    by_onset: dict[str, list[int]] = {}
    for i in clean_idx:
        r = recs[i]
        by_fine.setdefault(r.fine_rime_label, []).append(i)
        by_tugma.setdefault(r.rime_label, []).append(i)
        by_vowel.setdefault(r.vowel_3, []).append(i)
        if r.onset:
            by_onset.setdefault(r.onset, []).append(i)

    def sample_pos(groups: dict[str, list[int]], diff_artist: bool = False, diff_onset: bool = False) -> list[tuple[int, int]]:
        pairs = []
        keys = [k for k, v in groups.items() if len(v) >= 2]
        for _ in range(max_per_bucket * 4):
            if len(pairs) >= max_per_bucket:
                break
            k = keys[rng.integers(len(keys))]
            g = groups[k]
            i, j = g[rng.integers(len(g))], g[rng.integers(len(g))]
            if i == j:
                continue
            ri, rj = recs[i], recs[j]
            if ri.word_text.lower() == rj.word_text.lower():
                continue
            if diff_artist and ri.artist_group == rj.artist_group:
                continue
            if diff_onset and ri.onset == rj.onset:
                continue
            pairs.append((i, j))
        return pairs

    # Positives
    pos_exact = sample_pos(by_fine, diff_artist=False, diff_onset=True)
    pos_xspk = sample_pos(by_fine, diff_artist=True, diff_onset=True)
    pos_tugma = []
    for k, g in by_tugma.items():
        if len(g) < 2:
            continue
        for _ in range(min(400, len(g) * 2)):
            i, j = g[rng.integers(len(g))], g[rng.integers(len(g))]
            if recs[i].coda != recs[j].coda and recs[i].onset != recs[j].onset:
                pos_tugma.append((i, j))
    rng.shuffle(pos_tugma)
    pos_tugma = pos_tugma[:max_per_bucket]

    # Negatives: random diff-vowel, hard same-vowel diff-coda-family, hard same-onset diff-vowel
    neg_rand = []
    while len(neg_rand) < max_per_bucket:
        i, j = clean_idx[rng.integers(len(clean_idx))], clean_idx[rng.integers(len(clean_idx))]
        if recs[i].vowel_3 != recs[j].vowel_3:
            neg_rand.append((i, j))

    neg_same_vowel = []
    v_keys = list(by_vowel.keys())
    while len(neg_same_vowel) < max_per_bucket:
        g = by_vowel[v_keys[rng.integers(len(v_keys))]]
        i, j = g[rng.integers(len(g))], g[rng.integers(len(g))]
        if recs[i].coda_fam != recs[j].coda_fam and (recs[i].coda_fam == "open") != (recs[j].coda_fam == "open"):
            neg_same_vowel.append((i, j))

    neg_same_onset = []
    o_keys = [k for k, v in by_onset.items() if len(v) >= 2]
    while len(neg_same_onset) < max_per_bucket:
        g = by_onset[o_keys[rng.integers(len(o_keys))]]
        i, j = g[rng.integers(len(g))], g[rng.integers(len(g))]
        if recs[i].vowel_3 != recs[j].vowel_3:
            neg_same_onset.append((i, j))

    return {
        "pos_exact": (np.array([p[0] for p in pos_exact]), np.array([p[1] for p in pos_exact])),
        "pos_xspk": (np.array([p[0] for p in pos_xspk]), np.array([p[1] for p in pos_xspk])),
        "pos_tugma": (np.array([p[0] for p in pos_tugma]), np.array([p[1] for p in pos_tugma])),
        "neg_rand": (np.array([p[0] for p in neg_rand]), np.array([p[1] for p in neg_rand])),
        "neg_same_vowel": (np.array([p[0] for p in neg_same_vowel]), np.array([p[1] for p in neg_same_vowel])),
        "neg_same_onset": (np.array([p[0] for p in neg_same_onset]), np.array([p[1] for p in neg_same_onset])),
    }


def _score_embeddings(emb: torch.Tensor, pairs: dict[str, tuple[np.ndarray, np.ndarray]]) -> dict[str, float]:
    e = emb.numpy()

    def cos(name: str) -> np.ndarray:
        a, b = pairs[name]
        return (e[a] * e[b]).sum(axis=-1)

    p_ex = cos("pos_exact")
    p_xs = cos("pos_xspk")
    p_tg = cos("pos_tugma")
    n_rd = cos("neg_rand")
    n_sv = cos("neg_same_vowel")
    n_so = cos("neg_same_onset")

    def auc(pos: np.ndarray, neg: np.ndarray) -> float:
        y = np.concatenate([np.ones(len(pos)), np.zeros(len(neg))])
        s = np.concatenate([pos, neg])
        return float(roc_auc_score(y, s))

    return {
        "auc_exact_vs_rand": round(auc(p_ex, n_rd), 4),
        "auc_xspk_vs_rand": round(auc(p_xs, n_rd), 4),
        "auc_tugma_vs_rand": round(auc(p_tg, n_rd), 4),
        "auc_exact_vs_same_vowel": round(auc(p_ex, n_sv), 4),
        "auc_exact_vs_same_onset": round(auc(p_ex, n_so), 4),
        "onset_invariance_gap": round(float(p_ex.mean() - n_so.mean()), 4),
    }


def main() -> int:
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    # Probe on ALL val songs (unseen artists!) + 4 diverse train songs for broad coverage
    probe_entries = [e for e in manifest if e["split"] == "val"]
    train_sample = [e for e in manifest if e["split"] == "train"][:4]
    probe_entries = probe_entries + train_sample
    print(f"Probing {len(probe_entries)} songs ({sum(e['split']=='val' for e in probe_entries)} val + {len(train_sample)} train)...")

    recs_by_song: list[tuple[dict[str, Any], list[SyllableRecord], torch.Tensor]] = []
    all_recs: list[SyllableRecord] = []
    for entry in probe_entries:
        aligned = json.loads((ROOT / entry["aligned_path"]).read_text(encoding="utf-8"))
        recs = extract_song_syllables(aligned, entry["slug"], entry["artist_group"], entry["split"])
        wave = al.load_audio(ROOT / entry["vocal_path"], 16000, 1)
        wave = (wave - wave.mean()) / (wave.std() + 1e-8)
        recs_by_song.append((entry, recs, wave))
        all_recs.extend(recs)

    print(f"Total probe syllables: {len(all_recs)} (clean anchors: {sum(r.is_clean_anchor for r in all_recs)})")
    pairs = _build_eval_pairs(all_recs)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    results: dict[str, Any] = {}

    # 1. Classical acoustic baseline (Log-Mel + MFCC + Deltas + Prosody)
    print("\n=== Backbone 1: Classical Log-Mel + MFCC + Prosody ===")
    t0 = time.perf_counter()
    for mode in ("full", "rime", "vowel"):
        embs = []
        for _, recs, wave in recs_by_song:
            frames = _extract_classical_frames(wave)
            embs.append(_pool_syllables(frames, recs, mode))
        metrics = _score_embeddings(torch.cat(embs), pairs)
        results[f"classical_{mode}"] = metrics
        print(f"  classical ({mode:<5}): {metrics}")
    print(f"  elapsed: {time.perf_counter()-t0:.1f}s")

    # 2. Neural speech SSL backbones
    from torchaudio.pipelines import HUBERT_BASE, MMS_FA, WAVLM_BASE_PLUS

    backbones = [
        ("mms_fa", lambda: MMS_FA.get_model(with_star=False)),
        ("wavlm_base_plus", lambda: WAVLM_BASE_PLUS.get_model()),
        ("hubert_base", lambda: HUBERT_BASE.get_model()),
    ]

    for bname, loader in backbones:
        print(f"\n=== Backbone: {bname} ===")
        t0 = time.perf_counter()
        model = loader().to(device).eval()
        song_layers = [_extract_wav2vec_layers(model, wave, device) for _, _, wave in recs_by_song]
        n_layers = len(song_layers[0])
        del model
        if device == "cuda":
            torch.cuda.empty_cache()

        best_layer, best_score = -1, -1.0
        for li in range(n_layers):
            for mode in ("full", "rime"):
                embs = [_pool_syllables(song_layers[si][li], recs, mode) for si, (_, recs, _) in enumerate(recs_by_song)]
                metrics = _score_embeddings(torch.cat(embs), pairs)
                key = f"{bname}_L{li:02d}_{mode}"
                results[key] = metrics
                combo = (
                    metrics["auc_xspk_vs_rand"]
                    + metrics["auc_exact_vs_same_vowel"]
                    + metrics["auc_exact_vs_same_onset"]
                ) / 3.0
                if mode == "rime" and combo > best_score:
                    best_score, best_layer = combo, li
                if mode == "rime" and (li % 2 == 0 or li == n_layers - 1):
                    print(f"  L{li:02d} (rime): xspk={metrics['auc_xspk_vs_rand']:.4f} | sameV={metrics['auc_exact_vs_same_vowel']:.4f} | sameO={metrics['auc_exact_vs_same_onset']:.4f} | tugma={metrics['auc_tugma_vs_rand']:.4f} | gap={metrics['onset_invariance_gap']:.4f}")
        print(f"  BEST {bname} (rime): Layer {best_layer:02d} (combo={best_score:.4f}) -> {results[f'{bname}_L{best_layer:02d}_rime']} ({time.perf_counter()-t0:.1f}s)")

    OUT_PATH.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nSaved probe results -> {OUT_PATH}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
