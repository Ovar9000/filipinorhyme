"""Audio-first syllable sound representation and neural rime inference for Filipino rap.

Captures what is *actually heard* in the isolated vocal delivery — vowel coloring,
word bending, Taglish/English pronunciations, slant codas, spoken onsets, and
delivery prominence — without relying on an LLM or English spelling dictionaries.

Two modes:
  1. Extraction (called by align_lyrics.py during MMS_FA alignment, zero extra speech
     model download): runs our compact trained neural head (`models/audio_rhyme.pt`)
     over MMS_FA intermediate layers + 40-band formant Log-Mel + prosody, attaching
     compact int8-quantized embeddings to each aligned word (`word["audio_syls"]`).
  2. Analysis (called by analyze_rhymes.py / rhyme_families.py / rhyme_chains.py /
     rhyme_devices.py): pure NumPy + standard library — zero PyTorch import required!
"""

from __future__ import annotations

import base64
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

MODEL_PATH = Path(__file__).resolve().parent / "models" / "audio_rhyme.pt"

VOWEL5_TO_3 = ("a", "i", "i", "u", "u")  # a, e->i, i, o->u, u
CODA7_TO_ENDING = ("open", "stop", "nasal", "hiss", "liquid", "glide", "glide")
CODA7_NAMES = ("open", "stop", "nasal", "hiss", "liquid", "y_glide", "w_glide")
FRAME_SEC = 0.02
T_MAX = 14


@dataclass(frozen=True)
class AudioSyl:
    """Heard acoustic representation of a single spoken syllable."""

    rime: np.ndarray     # 64-d unit vector (vowel + coda, onset- & speaker-invariant)
    vowel: np.ndarray    # 32-d unit vector (vowel nucleus, distinguishes diphthongs)
    onset: np.ndarray    # 32-d unit vector (spoken onset, vowel-invariant)
    heard_vowel: str     # "a", "i", or "u"
    heard_coda: str      # "open", "stop", "nasal", "hiss", "liquid", "glide"
    coda_fine: str       # distinguishes "y_glide" vs "w_glide"
    v_conf: float        # 0..1
    c_conf: float        # 0..1
    prominence: float    # local acoustic loudness/duration stress (z-score-like)


def _quantize_unit(vec: np.ndarray) -> bytes:
    # Unit vectors in 32-64d have max abs < 0.7 typically; scale by max abs for near-lossless int8
    v = np.asarray(vec, dtype=np.float32)
    scale = float(np.max(np.abs(v))) + 1e-8
    q = np.clip(np.round(v / scale * 127.0), -127, 127).astype(np.int8)
    return q.tobytes()


def _dequantize_unit(raw: bytes) -> np.ndarray:
    v = np.frombuffer(raw, dtype=np.int8).astype(np.float32)
    norm = float(np.linalg.norm(v))
    return v / norm if norm > 1e-8 else v


def encode_audio_syl(syl: AudioSyl) -> dict[str, Any]:
    """Serialize AudioSyl into a tiny JSON-friendly dict (~175 bytes base64)."""
    blob = _quantize_unit(syl.rime) + _quantize_unit(syl.vowel) + _quantize_unit(syl.onset)
    return {
        "v": syl.heard_vowel,
        "c": syl.heard_coda,
        "cf": syl.coda_fine,
        "vc": round(float(syl.v_conf), 3),
        "cc": round(float(syl.c_conf), 3),
        "p": round(float(syl.prominence), 3),
        "e": base64.b64encode(blob).decode("ascii"),
    }


def decode_audio_syl(data: dict[str, Any]) -> AudioSyl:
    """Restore AudioSyl from its compact JSON dict."""
    raw = base64.b64decode(data["e"])
    rime = _dequantize_unit(raw[:64])
    vowel = _dequantize_unit(raw[64:96])
    onset = _dequantize_unit(raw[96:128])
    return AudioSyl(
        rime=rime,
        vowel=vowel,
        onset=onset,
        heard_vowel=data["v"],
        heard_coda=data["c"],
        coda_fine=data.get("cf", data["c"]),
        v_conf=float(data.get("vc", 0.5)),
        c_conf=float(data.get("cc", 0.5)),
        prominence=float(data.get("p", 0.0)),
    )


def rime_sim(a: AudioSyl, b: AudioSyl) -> float:
    return float(np.dot(a.rime, b.rime))


def vowel_sim(a: AudioSyl, b: AudioSyl) -> float:
    return float(np.dot(a.vowel, b.vowel))


def onset_sim(a: AudioSyl, b: AudioSyl) -> float:
    return float(np.dot(a.onset, b.onset))


def acoustic_rarity_bits(
    syls: list[AudioSyl], rime_thresh: float = 0.76, vowel_thresh: float = 0.72
) -> tuple[np.ndarray, np.ndarray]:
    """Information-theoretic surprise (bits) of each syllable's rime and vowel in a song.

    Rare spoken sounds (e.g. -oy, -il, -ups) get high bits (~5-6); ubiquitous open -a
    gets low bits (~1.5), computed purely from continuous acoustic embeddings!
    """
    n = len(syls)
    if n == 0:
        return np.array([], dtype=np.float32), np.array([], dtype=np.float32)
    R = np.stack([s.rime for s in syls], axis=0)
    V = np.stack([s.vowel for s in syls], axis=0)
    total = float(n + 10)
    r_counts = (R @ R.T >= rime_thresh).sum(axis=1).astype(np.float32)
    v_counts = (V @ V.T >= vowel_thresh).sum(axis=1).astype(np.float32)
    r_bits = np.log2(total / (r_counts + 1.0))
    v_bits = np.log2(total / (v_counts + 1.0))
    return r_bits, v_bits


# ---------------------------------------------------------------------------
# Lazy-imported PyTorch inference (only used by align_lyrics.py / extraction)
# ---------------------------------------------------------------------------

def _build_inference_model(cfg: dict[str, Any], state_dict: dict[str, Any]) -> Any:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    class LayerMixer(nn.Module):
        def __init__(self, n: int) -> None:
            super().__init__()
            self.logits = nn.Parameter(torch.zeros(n))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            w = torch.softmax(self.logits, dim=0)
            return (x * w.view(*([1] * (x.ndim - 2)), -1, 1)).sum(dim=-2)

    class AttentiveStatsPool(nn.Module):
        def __init__(self, dim: int, hidden: int = 128) -> None:
            super().__init__()
            self.attn = nn.Sequential(nn.Linear(dim, hidden), nn.Tanh(), nn.Linear(hidden, 1))

        def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
            scores = self.attn(x).squeeze(-1).masked_fill(~mask, -1e4)
            w = torch.softmax(scores, dim=-1).unsqueeze(-1)
            mean = (x * w).sum(dim=1)
            std = ((x - mean.unsqueeze(1)).pow(2) * w).sum(dim=1).clamp(min=1e-6).sqrt()
            return torch.cat([mean, std], dim=-1)

    class DisentangledHeads(nn.Module):
        def __init__(self, in_r: int, in_v: int, in_o: int, hidden: int = 256, dropout: float = 0.0) -> None:
            super().__init__()
            self.rime_head = nn.Sequential(nn.LayerNorm(in_r), nn.Linear(in_r, hidden), nn.GELU(), nn.Dropout(dropout), nn.Linear(hidden, 64))
            self.vowel_head = nn.Sequential(nn.LayerNorm(in_v), nn.Linear(in_v, hidden // 2), nn.GELU(), nn.Dropout(dropout), nn.Linear(hidden // 2, 32))
            self.onset_head = nn.Sequential(nn.LayerNorm(in_o), nn.Linear(in_o, hidden // 2), nn.GELU(), nn.Dropout(dropout), nn.Linear(hidden // 2, 32))
            self.vowel_cls = nn.Linear(32, 5)
            self.coda_cls = nn.Linear(64, 7)

        def forward(self, hr: torch.Tensor, hv: torch.Tensor, ho: torch.Tensor) -> dict[str, torch.Tensor]:
            zr = F.normalize(self.rime_head(hr), dim=-1)
            zv = F.normalize(self.vowel_head(hv), dim=-1)
            zo = F.normalize(self.onset_head(ho), dim=-1)
            return {
                "rime": zr, "vowel": zv, "onset": zo,
                "vowel_logits": self.vowel_cls(zv), "coda_logits": self.coda_cls(zr),
            }

    class ResBlock(nn.Module):
        def __init__(self, dim: int, dropout: float = 0.0) -> None:
            super().__init__()
            self.net = nn.Sequential(
                nn.LayerNorm(dim), nn.Linear(dim, dim), nn.GELU(), nn.Dropout(dropout),
                nn.Linear(dim, dim), nn.Dropout(dropout),
            )

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x + self.net(x)

    arch = cfg["arch"]
    la_p = len(cfg["layer_ids_a"])
    la_s = len(cfg["seq_layer_ids_a"])
    da = 1024
    pros_dim = int(cfg.get("prosody_dim", 8))
    meta_dim = int(cfg.get("meta_dim", 6))

    if arch == "pooled_res":
        class PooledRes(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                h = 320
                self.rime_mixer = LayerMixer(la_p)
                self.vowel_mixer = LayerMixer(la_p)
                self.onset_mixer = LayerMixer(la_p)
                self.feat_drop = nn.Dropout(0.0)
                self.rime_enc = nn.Sequential(nn.LayerNorm(da * 2 + pros_dim), nn.Linear(da * 2 + pros_dim, h), nn.GELU(), ResBlock(h))
                self.vowel_enc = nn.Sequential(nn.LayerNorm(da + pros_dim), nn.Linear(da + pros_dim, h // 2), nn.GELU(), ResBlock(h // 2))
                self.onset_enc = nn.Sequential(nn.LayerNorm(da + pros_dim), nn.Linear(da + pros_dim, h // 2), nn.GELU(), ResBlock(h // 2))
                self.heads = DisentangledHeads(h, h // 2, h // 2, hidden=256)

            def forward(self, batch: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
                r, v, o = self.rime_mixer(batch["pr"]), self.vowel_mixer(batch["pv"]), self.onset_mixer(batch["po"])
                pros = batch["prosody"]
                return self.heads(
                    self.rime_enc(torch.cat([r, v, pros], dim=-1)),
                    self.vowel_enc(torch.cat([v, pros], dim=-1)),
                    self.onset_enc(torch.cat([o, pros], dim=-1)),
                )

        model: nn.Module = PooledRes()
    elif arch in ("dualpath_conv", "dualpath_conv_pure", "dualpath_bigru_pure"):
        seq_type = "bigru" if "bigru" in arch else "conv"
        pure = "pure" in arch

        class DualPath(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                h = 256
                self.rime_mixer = LayerMixer(la_p)
                self.vowel_mixer = LayerMixer(la_p)
                self.onset_mixer = LayerMixer(la_p)
                self.feat_drop = nn.Dropout(0.0)
                self.pool_r = nn.Sequential(nn.LayerNorm(da * 2), nn.Linear(da * 2, h), nn.GELU())
                self.pool_v = nn.Sequential(nn.LayerNorm(da), nn.Linear(da, h // 2), nn.GELU())
                self.pool_o = nn.Sequential(nn.LayerNorm(da), nn.Linear(da, h // 2), nn.GELU())
                self.seq_mixer = LayerMixer(la_s)
                eff_meta = 3 if pure else meta_dim
                self.seq_in = nn.Sequential(nn.LayerNorm(da + 40 + eff_meta), nn.Linear(da + 40 + eff_meta, h), nn.GELU())
                if seq_type == "bigru":
                    self.seq_core = nn.GRU(h, h // 2, num_layers=2, batch_first=True, bidirectional=True)
                    self.seq_norm = nn.LayerNorm(h)
                else:
                    self.conv1 = nn.Conv1d(h, h, kernel_size=3, padding=1)
                    self.norm1 = nn.LayerNorm(h)
                    self.conv2 = nn.Conv1d(h, h, kernel_size=5, padding=2)
                    self.norm2 = nn.LayerNorm(h)
                    self.drop = nn.Dropout(0.0)
                self.rime_pool = AttentiveStatsPool(h, 128)
                self.vowel_pool = AttentiveStatsPool(h, 128)
                self.onset_pool = AttentiveStatsPool(h, 128)
                self.seq_r_proj = nn.Sequential(nn.LayerNorm(h * 2), nn.Linear(h * 2, h), nn.GELU())
                self.seq_v_proj = nn.Sequential(nn.LayerNorm(h * 2), nn.Linear(h * 2, h // 2), nn.GELU())
                self.seq_o_proj = nn.Sequential(nn.LayerNorm(h * 2), nn.Linear(h * 2, h // 2), nn.GELU())
                self.gate_r = nn.Sequential(nn.Linear(h * 2, h), nn.Sigmoid())
                self.gate_v = nn.Sequential(nn.Linear(h, h // 2), nn.Sigmoid())
                self.gate_o = nn.Sequential(nn.Linear(h, h // 2), nn.Sigmoid())
                self.heads = DisentangledHeads(h * 2 + pros_dim, h + pros_dim, h + pros_dim, hidden=256)

            def forward(self, batch: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
                r, v, o = self.rime_mixer(batch["pr"]), self.vowel_mixer(batch["pv"]), self.onset_mixer(batch["po"])
                pa_r, pa_v, pa_o = self.pool_r(torch.cat([r, v], dim=-1)), self.pool_v(v), self.pool_o(o)
                sx = self.seq_mixer(batch["seq_a"])
                meta = batch["span_meta"][:, :, 3:] if pure else batch["span_meta"]
                x = self.seq_in(torch.cat([sx, meta, batch["mel"]], dim=-1))
                mask = batch["mask"]
                m_f = mask.unsqueeze(-1).float()
                x = x * m_f
                if seq_type == "bigru":
                    h, _ = self.seq_core(x)
                    x = self.seq_norm(x + h) * m_f
                else:
                    x = x + F.gelu(self.norm1(self.conv1(x.transpose(1, 2)).transpose(1, 2))) * m_f
                    x = x + F.gelu(self.norm2(self.conv2(x.transpose(1, 2)).transpose(1, 2))) * m_f
                pb_r = self.seq_r_proj(self.rime_pool(x, mask))
                pb_v = self.seq_v_proj(self.vowel_pool(x, mask))
                pb_o = self.seq_o_proj(self.onset_pool(x, mask))
                gr = self.gate_r(torch.cat([pa_r, pb_r], dim=-1))
                gv = self.gate_v(torch.cat([pa_v, pb_v], dim=-1))
                go = self.gate_o(torch.cat([pa_o, pb_o], dim=-1))
                pros = batch["prosody"]
                return self.heads(
                    torch.cat([pa_r * gr, pb_r * (1.0 - gr), pros], dim=-1),
                    torch.cat([pa_v * gv, pb_v * (1.0 - gv), pros], dim=-1),
                    torch.cat([pa_o * go, pb_o * (1.0 - go), pros], dim=-1),
                )

        model = DualPath()
    else:
        raise ValueError(f"Unsupported audio_rhyme checkpoint arch: {arch}")

    model.load_state_dict(state_dict)
    return model.eval()


def _char_time(letters: list[float | None], idx: int, fallback: float) -> float:
    for k in range(idx, len(letters)):
        if letters[k] is not None:
            return float(letters[k])
    for k in range(min(idx, len(letters) - 1), -1, -1):
        if letters[k] is not None:
            return float(letters[k])
    return fallback


def attach_audio_features(
    payload: dict[str, Any],
    voice_16k: Any,
    mms_layers: dict[int, Any],
    *,
    model_path: Path = MODEL_PATH,
    device: str = "cpu",
) -> bool:
    """Run trained audio-rime model over aligned syllables and attach `word["audio_syls"]` in place.

    `mms_layers` maps MMS_FA layer index -> `[T, 1024]` CPU tensor from the alignment forward pass.
    Returns True if features were attached, False if model checkpoint is unavailable.
    """
    if not model_path.exists():
        return False

    import torch
    import torch.nn.functional as F
    import torchaudio.transforms as T

    from analyze_rhymes import syllabify_word_offsets

    ckpt = torch.load(model_path, map_location="cpu", weights_only=False)
    cfg = ckpt["config"]
    layer_ids: list[int] = list(cfg["layer_ids_a"])
    seq_ids: list[int] = list(cfg["seq_layer_ids_a"])
    if not all(li in mms_layers for li in layer_ids):
        return False

    # Compute 50 Hz formant-focused Mel + RMS + ZCR from isolated vocals
    w = voice_16k.float()
    if w.ndim == 1:
        w = w.unsqueeze(0)
    mel_tf = T.MelSpectrogram(sample_rate=16000, n_fft=512, hop_length=320, n_mels=40, f_min=80.0, f_max=5000.0)
    mel = torch.log(mel_tf(w).clamp(min=1e-6))[0].T
    t_len = min(mel.shape[0], min(mms_layers[li].shape[0] for li in layer_ids))
    mel = mel[:t_len]
    pad_w = F.pad(w[0], (160, 160))
    raw_frames = pad_w.unfold(0, 320, 320)[:t_len]
    rms = torch.log(raw_frames.pow(2).mean(dim=-1).sqrt().clamp(min=1e-6))
    zcr = ((raw_frames[:, 1:] * raw_frames[:, :-1]) < 0).float().mean(dim=-1)
    mel = (mel - mel.mean(0, keepdim=True)) / (mel.std(0, keepdim=True) + 1e-6)
    rms = (rms - rms.mean()) / (rms.std() + 1e-6)
    zcr = (zcr - zcr.mean()) / (zcr.std() + 1e-6)

    # Gather every aligned syllable span matching analyze_rhymes.syllabify_word()
    spans: list[tuple[int, int, int, float, float, float, float]] = []  # (line_i, word_i, syl_i, t0, tv0, tv1, t1)
    line_durs: dict[int, list[float]] = {}
    line_rms: dict[int, list[float]] = {}

    for li, line in enumerate(payload.get("lines", [])):
        words = line.get("words") or []
        for wi, word in enumerate(words):
            letters = word.get("letters") or []
            w_end = word.get("end_sec")
            syls = syllabify_word_offsets(word["text"])
            word["audio_syls"] = [None] * len(syls)
            if w_end is None or not any(t is not None for t in letters):
                continue
            w_start = next(float(t) for t in letters if t is not None)
            w_end = max(float(w_end), w_start + 0.02)
            for si, s in enumerate(syls):
                if not s["vowel"]:
                    continue
                t0 = _char_time(letters, s["char_start"], w_start)
                t1 = _char_time(letters, s["char_end"], w_end) if s["char_end"] < len(letters) else w_end
                t1 = max(t1, t0 + 0.02)
                tv0 = max(t0, min(_char_time(letters, s["v_start"], t0), t1 - 0.01))
                tv1 = _char_time(letters, s["v_end"], t1) if s["v_end"] < s["char_end"] else t1
                tv1 = max(tv0 + 0.01, min(tv1, t1))
                s0 = max(0, min(t_len - 1, int(round(t0 / FRAME_SEC))))
                s1 = max(s0 + 1, min(t_len, int(round(t1 / FRAME_SEC))))
                line_durs.setdefault(li, []).append(t1 - t0)
                line_rms.setdefault(li, []).append(float(rms[s0:s1].mean().item()))
                spans.append((li, wi, si, t0, tv0, tv1, t1))

    if not spans:
        return False

    med_dur = {li: float(np.median(v)) for li, v in line_durs.items()}
    med_rms = {li: float(np.median(v)) for li, v in line_rms.items()}

    n = len(spans)
    n_pool = len(layer_ids)
    n_seq = len(seq_ids)
    D = mms_layers[layer_ids[0]].shape[-1]

    pr = torch.zeros((n, n_pool, D), dtype=torch.float32)
    pv = torch.zeros((n, n_pool, D), dtype=torch.float32)
    po = torch.zeros((n, n_pool, D), dtype=torch.float32)
    seq_a = torch.zeros((n, T_MAX, n_seq, D), dtype=torch.float32)
    span_meta = torch.zeros((n, T_MAX, 6), dtype=torch.float32)
    mask = torch.zeros((n, T_MAX), dtype=torch.bool)
    seq_mel = torch.zeros((n, T_MAX, 40), dtype=torch.float32)
    prosody = torch.zeros((n, 8), dtype=torch.float32)

    pool_feats = [mms_layers[li][:t_len].float() for li in layer_ids]
    seq_feats = [mms_layers[li][:t_len].float() for li in seq_ids]

    for idx, (li, wi, si, t0, tv0, tv1, t1) in enumerate(spans):
        s0 = max(0, min(t_len - 1, int(round(t0 / FRAME_SEC))))
        s1 = max(s0 + 1, min(t_len, int(round(t1 / FRAME_SEC))))
        v0 = max(s0, min(s1 - 1, int(round(tv0 / FRAME_SEC))))
        v1 = max(v0 + 1, min(s1, int(round(tv1 / FRAME_SEC))))
        o1 = max(s0 + 1, v0)
        w0 = max(0, s0 - 1)
        w1 = min(t_len, s1 + 1)
        if w1 - w0 > T_MAX:
            w0 = max(0, w1 - T_MAX)
        L = w1 - w0

        for k_l, feat in enumerate(pool_feats):
            pr[idx, k_l] = feat[v0:s1].mean(dim=0)
            pv[idx, k_l] = feat[v0:v1].mean(dim=0)
            po[idx, k_l] = feat[s0:o1].mean(dim=0)
        for k_s, feat in enumerate(seq_feats):
            seq_a[idx, :L, k_s] = feat[w0:w1]

        mask[idx, :L] = True
        seq_mel[idx, :L] = mel[w0:w1]
        for k in range(L):
            f = w0 + k
            span_meta[idx, k] = torch.tensor([
                1.0 if s0 <= f < v0 else 0.0,
                1.0 if v0 <= f < v1 else 0.0,
                1.0 if v1 <= f < s1 else 0.0,
                (f - s0) / max(1.0, float(s1 - s0)),
                rms[f].item(),
                zcr[f].item(),
            ])

        dur = t1 - t0
        rm = float(rms[s0:s1].mean().item())
        prosody[idx] = torch.tensor([
            min(dur, 1.0),
            float(np.clip(dur / max(0.04, med_dur[li]), 0.2, 3.0)),
            max(0.0, tv1 - tv0) / max(0.02, dur),
            max(0.0, t1 - tv1) / max(0.02, dur),
            rm,
            float(rms[s0:s1].max().item()),
            rm - med_rms[li],
            float(zcr[s0:s1].mean().item()),
        ])

    model = _build_inference_model(cfg, {k: (v.float() if v.is_floating_point() else v) for k, v in ckpt["state_dict"].items()}).to(device)
    probes = ckpt.get("probes")
    with torch.inference_mode():
        out = model({
            "pr": pr.to(device),
            "pv": pv.to(device),
            "po": po.to(device),
            "seq_a": seq_a.to(device),
            "span_meta": span_meta.to(device),
            "mask": mask.to(device),
            "mel": seq_mel.to(device),
            "prosody": prosody.to(device),
        })
        rimes = out["rime"].cpu().numpy()
        vowels = out["vowel"].cpu().numpy()
        onsets = out["onset"].cpu().numpy()
        if probes is not None:
            rv = torch.cat([out["rime"], out["vowel"]], dim=-1).cpu()
            v3_logits = rv @ probes["vowel_weight"].T + probes["vowel_bias"]
            c7_logits = rv @ probes["coda_weight"].T + probes["coda_bias"]
            v3_mat = torch.softmax(v3_logits, dim=-1).numpy()
            c_probs = torch.softmax(c7_logits, dim=-1).numpy()
        else:
            vp5 = torch.softmax(out["vowel_logits"], dim=-1).cpu().numpy()
            v3_mat = np.stack([vp5[:, 0], vp5[:, 1] + vp5[:, 2], vp5[:, 3] + vp5[:, 4]], axis=-1)
            c_probs = torch.softmax(out["coda_logits"], dim=-1).cpu().numpy()

    v3_names = ("a", "i", "u")
    for idx, (li, wi, si, *_rest) in enumerate(spans):
        vp = v3_mat[idx]
        cp = c_probs[idx]
        v_idx = int(np.argmax(vp))
        hv = v3_names[v_idx]
        v_conf = float(vp[v_idx])
        c_idx = int(np.argmax(cp))
        hc = CODA7_TO_ENDING[c_idx]
        cf = CODA7_NAMES[c_idx]
        c_conf = float(cp[c_idx])
        # Prominence combines local loudness delta + relative syllable duration
        prom = float(0.6 * prosody[idx, 6].item() + 0.4 * (prosody[idx, 1].item() - 1.0))

        syl = AudioSyl(
            rime=rimes[idx],
            vowel=vowels[idx],
            onset=onsets[idx],
            heard_vowel=hv,
            heard_coda=hc,
            coda_fine=cf,
            v_conf=v_conf,
            c_conf=c_conf,
            prominence=prom,
        )
        payload["lines"][li]["words"][wi]["audio_syls"][si] = encode_audio_syl(syl)

    payload["audio_rhyme_model"] = cfg.get("name", "audio_rhyme")
    return True
