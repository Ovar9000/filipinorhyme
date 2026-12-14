"""Neural audio-rime architectures and metric-learning losses for Filipino rap.

All models take ONLY acoustic features (no text/spelling input!) so the learned
embedding space reflects *what is actually heard* — generalizing seamlessly to
word bending, Taglish/English loanwords, slang, and fast delivery.

Architectures:
  - PooledRimeMLP: Layer-weighted sum over pooled sub-span features -> disentangled heads.
  - AttentiveRimeNet: Frame-level 1D Conv + Multi-Head Attentive Statistics Pooling over
    variable-length syllable frames (handles timestamp jitter & learns vowel/coda focus).
  - TransformerRimeNet: Frame-level lightweight Transformer encoder + attentive pooling.
  - FusionRimeNet: Multi-backbone gated fusion (e.g. MMS_FA + WavLM + Classical Mel/Prosody).
"""

from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F


class LayerMixer(nn.Module):
    """Learnable softmax weighted average across L transformer layers (SUPERB-style)."""

    def __init__(self, num_layers: int) -> None:
        super().__init__()
        self.logits = nn.Parameter(torch.zeros(num_layers))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [..., L, D] -> [..., D]
        w = torch.softmax(self.logits, dim=0)
        return (x * w.view(*([1] * (x.ndim - 2)), -1, 1)).sum(dim=-2)

    def weights(self) -> list[float]:
        with torch.no_grad():
            return [round(float(v), 4) for v in torch.softmax(self.logits, dim=0).cpu()]


class AttentiveStatsPool(nn.Module):
    """Attention-weighted mean + std pooling over variable-length frames [B, T, D]."""

    def __init__(self, dim: int, hidden: int = 128) -> None:
        super().__init__()
        self.attn = nn.Sequential(
            nn.Linear(dim, hidden),
            nn.Tanh(),
            nn.Linear(hidden, 1),
        )

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        # x: [B, T, D], mask: [B, T] bool (True = valid)
        scores = self.attn(x).squeeze(-1)  # [B, T]
        scores = scores.masked_fill(~mask, -1e4)
        w = torch.softmax(scores, dim=-1).unsqueeze(-1)  # [B, T, 1]
        mean = (x * w).sum(dim=1)
        var = ((x - mean.unsqueeze(1)).pow(2) * w).sum(dim=1).clamp(min=1e-6)
        std = var.sqrt()
        return torch.cat([mean, std], dim=-1)


class DisentangledHeads(nn.Module):
    """Produces L2-normalized (z_rime, z_vowel, z_onset) + auxiliary phonetic logits."""

    def __init__(
        self,
        in_rime: int,
        in_vowel: int,
        in_onset: int,
        rime_dim: int = 64,
        vowel_dim: int = 32,
        onset_dim: int = 32,
        hidden: int = 256,
        dropout: float = 0.15,
        n_vowels: int = 5,
        n_codas: int = 7,
    ) -> None:
        super().__init__()
        self.rime_head = nn.Sequential(
            nn.LayerNorm(in_rime),
            nn.Linear(in_rime, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, rime_dim),
        )
        self.vowel_head = nn.Sequential(
            nn.LayerNorm(in_vowel),
            nn.Linear(in_vowel, hidden // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden // 2, vowel_dim),
        )
        self.onset_head = nn.Sequential(
            nn.LayerNorm(in_onset),
            nn.Linear(in_onset, hidden // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden // 2, onset_dim),
        )
        self.vowel_cls = nn.Linear(vowel_dim, n_vowels)
        self.coda_cls = nn.Linear(rime_dim, n_codas)

    def forward(
        self, h_rime: torch.Tensor, h_vowel: torch.Tensor, h_onset: torch.Tensor
    ) -> dict[str, torch.Tensor]:
        z_rime = F.normalize(self.rime_head(h_rime), dim=-1)
        z_vowel = F.normalize(self.vowel_head(h_vowel), dim=-1)
        z_onset = F.normalize(self.onset_head(h_onset), dim=-1)
        return {
            "rime": z_rime,
            "vowel": z_vowel,
            "onset": z_onset,
            "vowel_logits": self.vowel_cls(z_vowel),
            "coda_logits": self.coda_cls(z_rime),
        }


class PooledRimeMLP(nn.Module):
    """Fast baseline operating on pre-pooled multi-layer [rime, vowel, onset] + prosody vectors."""

    def __init__(
        self,
        num_layers: int,
        feat_dim: int,
        prosody_dim: int = 0,
        hidden: int = 256,
        dropout: float = 0.15,
    ) -> None:
        super().__init__()
        self.rime_mixer = LayerMixer(num_layers)
        self.vowel_mixer = LayerMixer(num_layers)
        self.onset_mixer = LayerMixer(num_layers)
        in_r = feat_dim * 2 + prosody_dim  # rime + vowel context + prosody
        in_v = feat_dim + prosody_dim
        in_o = feat_dim + prosody_dim
        self.heads = DisentangledHeads(in_r, in_v, in_o, hidden=hidden, dropout=dropout)

    def forward(
        self,
        pooled_rime: torch.Tensor,
        pooled_vowel: torch.Tensor,
        pooled_onset: torch.Tensor,
        prosody: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        r = self.rime_mixer(pooled_rime)
        v = self.vowel_mixer(pooled_vowel)
        o = self.onset_mixer(pooled_onset)
        if prosody is not None:
            hr = torch.cat([r, v, prosody], dim=-1)
            hv = torch.cat([v, prosody], dim=-1)
            ho = torch.cat([o, prosody], dim=-1)
        else:
            hr = torch.cat([r, v], dim=-1)
            hv = v
            ho = o
        return self.heads(hr, hv, ho)


class AttentiveRimeNet(nn.Module):
    """Frame-level 1D-Conv + Multi-Head Attentive Statistics Pooling over syllable frames.

    Inputs:
      frames: [B, T, L, D] (or [B, T, D] if single-layer / pre-mixed)
      span_meta: [B, T, M] (onset/vowel/coda flags + relative position + frame energy/zcr)
      mask: [B, T] bool
      prosody: optional [B, P] syllable-level prosody summary
      classical: optional [B, T, C] frame-level Mel spectrogram features
    """

    def __init__(
        self,
        num_layers: int,
        feat_dim: int,
        meta_dim: int = 6,
        classical_dim: int = 0,
        prosody_dim: int = 0,
        conv_dim: int = 256,
        dropout: float = 0.15,
        jitter_prob: float = 0.35,
    ) -> None:
        super().__init__()
        self.mixer = LayerMixer(num_layers) if num_layers > 1 else None
        self.jitter_prob = jitter_prob
        self.feat_drop = nn.Dropout(0.10)
        self.in_proj = nn.Sequential(
            nn.LayerNorm(feat_dim + classical_dim + meta_dim),
            nn.Linear(feat_dim + classical_dim + meta_dim, conv_dim),
            nn.GELU(),
        )
        # Residual 1D convolutions (kernel 3 & 5) capture formant transitions + coda release
        self.conv1 = nn.Conv1d(conv_dim, conv_dim, kernel_size=3, padding=1)
        self.norm1 = nn.LayerNorm(conv_dim)
        self.conv2 = nn.Conv1d(conv_dim, conv_dim, kernel_size=5, padding=2)
        self.norm2 = nn.LayerNorm(conv_dim)
        self.drop = nn.Dropout(dropout)

        self.rime_pool = AttentiveStatsPool(conv_dim, hidden=128)
        self.vowel_pool = AttentiveStatsPool(conv_dim, hidden=128)
        self.onset_pool = AttentiveStatsPool(conv_dim, hidden=128)

        pool_out = conv_dim * 2 + prosody_dim
        self.heads = DisentangledHeads(pool_out, pool_out, pool_out, hidden=256, dropout=dropout)

    def _augment_meta(self, span_meta: torch.Tensor) -> torch.Tensor:
        if not self.training or self.jitter_prob <= 0:
            return span_meta
        # Randomly shift alignment boundary cues by ±1 frame so model learns acoustic focus, not blind trust in timestamps
        if torch.rand(1).item() < self.jitter_prob:
            shift = 1 if torch.rand(1).item() < 0.5 else -1
            m = span_meta.clone()
            m[:, :, :3] = torch.roll(m[:, :, :3], shifts=shift, dims=1)
            return m
        return span_meta

    def forward(
        self,
        frames: torch.Tensor,
        span_meta: torch.Tensor,
        mask: torch.Tensor,
        prosody: torch.Tensor | None = None,
        classical: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        x = self.mixer(frames) if self.mixer is not None else frames
        if self.training:
            x = self.feat_drop(x)
        meta = self._augment_meta(span_meta)
        parts = [x, meta]
        if classical is not None:
            parts.append(classical)
        x = self.in_proj(torch.cat(parts, dim=-1))
        m_f = mask.unsqueeze(-1).float()
        x = x * m_f

        h = self.conv1(x.transpose(1, 2)).transpose(1, 2)
        h = self.drop(F.gelu(self.norm1(h))) * m_f
        x = x + h

        h2 = self.conv2(x.transpose(1, 2)).transpose(1, 2)
        h2 = self.drop(F.gelu(self.norm2(h2))) * m_f
        x = x + h2

        hr = self.rime_pool(x, mask)
        hv = self.vowel_pool(x, mask)
        ho = self.onset_pool(x, mask)
        if prosody is not None:
            hr = torch.cat([hr, prosody], dim=-1)
            hv = torch.cat([hv, prosody], dim=-1)
            ho = torch.cat([ho, prosody], dim=-1)
        return self.heads(hr, hv, ho)


class TransformerRimeNet(nn.Module):
    """Frame-level 2-layer Transformer Encoder + Attentive Statistics Pooling."""

    def __init__(
        self,
        num_layers: int,
        feat_dim: int,
        meta_dim: int = 6,
        prosody_dim: int = 0,
        d_model: int = 256,
        nhead: int = 4,
        dropout: float = 0.15,
    ) -> None:
        super().__init__()
        self.mixer = LayerMixer(num_layers) if num_layers > 1 else None
        self.in_proj = nn.Sequential(
            nn.LayerNorm(feat_dim + meta_dim),
            nn.Linear(feat_dim + meta_dim, d_model),
            nn.GELU(),
        )
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=d_model * 2,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=2)
        self.rime_pool = AttentiveStatsPool(d_model, hidden=128)
        self.vowel_pool = AttentiveStatsPool(d_model, hidden=128)
        self.onset_pool = AttentiveStatsPool(d_model, hidden=128)
        pool_out = d_model * 2 + prosody_dim
        self.heads = DisentangledHeads(pool_out, pool_out, pool_out, hidden=256, dropout=dropout)

    def forward(
        self,
        frames: torch.Tensor,
        span_meta: torch.Tensor,
        mask: torch.Tensor,
        prosody: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        x = self.mixer(frames) if self.mixer is not None else frames
        x = self.in_proj(torch.cat([x, span_meta], dim=-1))
        x = self.encoder(x, src_key_padding_mask=~mask)
        hr = self.rime_pool(x, mask)
        hv = self.vowel_pool(x, mask)
        ho = self.onset_pool(x, mask)
        if prosody is not None:
            hr = torch.cat([hr, prosody], dim=-1)
            hv = torch.cat([hv, prosody], dim=-1)
            ho = torch.cat([ho, prosody], dim=-1)
        return self.heads(hr, hv, ho)


class FusionAttentiveRimeNet(nn.Module):
    """Multi-backbone gated frame-level fusion (e.g. MMS_FA + WavLM + Classical Mel/MFCC)."""

    def __init__(
        self,
        dim_a: int,
        layers_a: int,
        dim_b: int,
        layers_b: int,
        classical_dim: int = 0,
        meta_dim: int = 6,
        prosody_dim: int = 0,
        conv_dim: int = 256,
        dropout: float = 0.15,
    ) -> None:
        super().__init__()
        self.mixer_a = LayerMixer(layers_a) if layers_a > 1 else None
        self.mixer_b = LayerMixer(layers_b) if layers_b > 1 else None
        self.proj_a = nn.Sequential(nn.LayerNorm(dim_a), nn.Linear(dim_a, conv_dim // 2), nn.GELU())
        self.proj_b = nn.Sequential(nn.LayerNorm(dim_b), nn.Linear(dim_b, conv_dim // 2), nn.GELU())
        self.gate = nn.Sequential(nn.Linear(conv_dim, conv_dim), nn.Sigmoid())
        in_c = conv_dim + classical_dim + meta_dim
        self.fuse = nn.Sequential(nn.LayerNorm(in_c), nn.Linear(in_c, conv_dim), nn.GELU())
        self.conv1 = nn.Conv1d(conv_dim, conv_dim, kernel_size=3, padding=1)
        self.norm1 = nn.LayerNorm(conv_dim)
        self.conv2 = nn.Conv1d(conv_dim, conv_dim, kernel_size=3, padding=1)
        self.norm2 = nn.LayerNorm(conv_dim)
        self.drop = nn.Dropout(dropout)
        self.rime_pool = AttentiveStatsPool(conv_dim, hidden=128)
        self.vowel_pool = AttentiveStatsPool(conv_dim, hidden=128)
        self.onset_pool = AttentiveStatsPool(conv_dim, hidden=128)
        pool_out = conv_dim * 2 + prosody_dim
        self.heads = DisentangledHeads(pool_out, pool_out, pool_out, hidden=256, dropout=dropout)

    def forward(
        self,
        frames_a: torch.Tensor,
        frames_b: torch.Tensor,
        span_meta: torch.Tensor,
        mask: torch.Tensor,
        classical: torch.Tensor | None = None,
        prosody: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        fa = self.proj_a(self.mixer_a(frames_a) if self.mixer_a is not None else frames_a)
        fb = self.proj_b(self.mixer_b(frames_b) if self.mixer_b is not None else frames_b)
        ab = torch.cat([fa, fb], dim=-1)
        ab = ab * self.gate(ab)
        parts = [ab, span_meta]
        if classical is not None:
            parts.append(classical)
        x = self.fuse(torch.cat(parts, dim=-1))
        m_f = mask.unsqueeze(-1).float()
        x = x * m_f
        x = x + self.drop(F.gelu(self.norm1(self.conv1(x.transpose(1, 2)).transpose(1, 2)))) * m_f
        x = x + self.drop(F.gelu(self.norm2(self.conv2(x.transpose(1, 2)).transpose(1, 2)))) * m_f
        hr = self.rime_pool(x, mask)
        hv = self.vowel_pool(x, mask)
        ho = self.onset_pool(x, mask)
        if prosody is not None:
            hr = torch.cat([hr, prosody], dim=-1)
            hv = torch.cat([hv, prosody], dim=-1)
            ho = torch.cat([ho, prosody], dim=-1)
        return self.heads(hr, hv, ho)


def multi_task_rhyme_loss(
    out: dict[str, torch.Tensor],
    vowel3: torch.Tensor,
    vowel5: torch.Tensor,
    coda_fam: torch.Tensor,
    coda_exact: torch.Tensor,
    onset_id: torch.Tensor,
    word_id: torch.Tensor,
    artist_id: torch.Tensor,
    *,
    temp: float = 0.09,
    loss_mode: str = "hybrid",  # "supcon", "graded", "hybrid"
    sample_weight: torch.Tensor | None = None,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Vectorized all-pairs GPU loss over a batch of B syllables.

    Computes continuous Tagalog *tugma* targets across all B*B pairs in milliseconds on GPU:
      - Exact same rime (same vowel3 + exact coda, diff word): target = 1.0
      - Same tugma family (same vowel3 + same coda_fam, diff coda): target = 0.85
      - Hard negatives (same onset diff vowel, same vowel clashing coda, open -a vs -ay/-aw)
        receive 2.5x gradient weight so the model becomes strictly onset-invariant and coda-sharp!
    """
    B = vowel3.shape[0]
    device = vowel3.device
    eye = torch.eye(B, dtype=torch.bool, device=device)

    same_v3 = vowel3[:, None] == vowel3[None, :]
    same_cf = coda_fam[:, None] == coda_fam[None, :]
    same_ce = coda_exact[:, None] == coda_exact[None, :]
    same_on = (onset_id[:, None] == onset_id[None, :]) & (onset_id[:, None] > 0)
    diff_word = word_id[:, None] != word_id[None, :]
    diff_artist = artist_id[:, None] != artist_id[None, :]

    # Coda family IDs: 0=open, 1=stop, 2=nasal, 3=hiss, 4=liquid, 5=y_glide, 6=w_glide
    is_open = coda_fam == 0
    is_hard = (coda_fam == 1) | (coda_fam == 3)
    is_glide = (coda_fam == 5) | (coda_fam == 6)

    # Continuous rime target matrix T in [0, 1]
    target = torch.zeros((B, B), dtype=torch.float32, device=device)
    compat_hard_soft = (is_hard[:, None] == is_hard[None, :]) & (~is_open[:, None]) & (~is_open[None, :])
    no_glide = (~is_glide[:, None]) & (~is_glide[None, :])

    target = torch.where(same_v3, torch.full_like(target, 0.12), target)
    target = torch.where(same_v3 & compat_hard_soft & no_glide, torch.full_like(target, 0.45), target)
    target = torch.where(same_v3 & same_cf, torch.full_like(target, 0.85), target)
    target = torch.where(same_v3 & same_ce, torch.full_like(target, 1.00), target)

    valid_pair = ~eye
    # Emphasize cross-word, cross-artist positives and hard negatives
    pos_mask = valid_pair & diff_word & (target >= 0.80)
    hard_neg_coda = valid_pair & same_v3 & (target <= 0.20)
    hard_neg_onset = valid_pair & (~same_v3) & same_on

    sim_rime = out["rime"] @ out["rime"].T  # [B, B]
    sim_vowel = out["vowel"] @ out["vowel"].T
    sim_onset = out["onset"] @ out["onset"].T

    # 1. Soft Multi-Positive Supervised Contrastive Loss on z_rime
    logits = sim_rime / temp
    logits = logits.masked_fill(eye, -1e4)
    log_prob = logits - torch.logsumexp(logits, dim=-1, keepdim=True)
    # Weight cross-artist positives 1.5x to enforce speaker invariance
    pos_w = pos_mask.float() * torch.where(diff_artist, 1.5, 1.0) * target
    has_pos = pos_w.sum(dim=-1) > 0
    if sample_weight is not None:
        sw = sample_weight
    else:
        sw = torch.ones(B, device=device)
    supcon_per_row = -(pos_w * log_prob).sum(dim=-1) / pos_w.sum(dim=-1).clamp(min=1e-6)
    loss_supcon = (supcon_per_row[has_pos] * sw[has_pos]).mean() if has_pos.any() else torch.tensor(0.0, device=device)

    # 2. Graded Cosine Regression Loss with Hard-Negative Upweighting
    pair_w = torch.ones((B, B), dtype=torch.float32, device=device)
    pair_w = torch.where(pos_mask & diff_artist, pair_w * 2.5, pair_w)
    pair_w = torch.where(hard_neg_coda, pair_w * 3.0, pair_w)
    pair_w = torch.where(hard_neg_onset, pair_w * 3.0, pair_w)
    pair_w = pair_w * valid_pair.float() * (sw[:, None] * sw[None, :]).sqrt()
    # Map target [0, 1] -> desired cosine [-0.15, 0.92] so negatives spread cleanly
    cos_target = target * 1.07 - 0.15
    loss_graded = ((sim_rime - cos_target).pow(2) * pair_w).sum() / pair_w.sum().clamp(min=1.0)

    # 3. Vowel Head Contrastive Loss (separates vowels + keeps glides distinct from open vowels)
    v_pos = valid_pair & diff_word & same_v3 & (is_glide[:, None] == is_glide[None, :])
    v_logits = (sim_vowel / temp).masked_fill(eye, -1e4)
    v_lp = v_logits - torch.logsumexp(v_logits, dim=-1, keepdim=True)
    v_has = v_pos.any(dim=-1)
    loss_vowel = (-(v_pos.float() * v_lp).sum(dim=-1)[v_has] / v_pos.float().sum(dim=-1)[v_has]).mean() if v_has.any() else torch.tensor(0.0, device=device)

    # 4. Onset Head Contrastive Loss (pulls same onset across DIFFERENT vowels -> forces vowel invariance!)
    o_pos = valid_pair & diff_word & same_on & (~same_v3)
    o_logits = (sim_onset / temp).masked_fill(eye, -1e4)
    o_lp = o_logits - torch.logsumexp(o_logits, dim=-1, keepdim=True)
    o_has = o_pos.any(dim=-1)
    loss_onset = (-(o_pos.float() * o_lp).sum(dim=-1)[o_has] / o_pos.float().sum(dim=-1)[o_has]).mean() if o_has.any() else torch.tensor(0.0, device=device)

    # 5. Auxiliary classification losses (prevents collapse + calibrates interpretable probes)
    loss_aux = (
        F.cross_entropy(out["vowel_logits"], vowel5)
        + F.cross_entropy(out["coda_logits"], coda_fam)
    ) * 0.5

    if loss_mode == "supcon":
        total = loss_supcon + 0.3 * loss_vowel + 0.3 * loss_onset + 0.25 * loss_aux
    elif loss_mode == "graded":
        total = 4.0 * loss_graded + 0.3 * loss_vowel + 0.3 * loss_onset + 0.25 * loss_aux
    else:  # hybrid
        total = 0.7 * loss_supcon + 2.5 * loss_graded + 0.35 * loss_vowel + 0.35 * loss_onset + 0.25 * loss_aux

    stats = {
        "total": float(total.detach()),
        "supcon": float(loss_supcon.detach()),
        "graded": float(loss_graded.detach()),
        "vowel": float(loss_vowel.detach()),
        "onset": float(loss_onset.detach()),
        "aux": float(loss_aux.detach()),
    }
    return total, stats
