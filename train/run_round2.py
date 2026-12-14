"""Round 2 Experimental Horizon — Driven Directly by Round 1 Empirical Findings.

Round 1 proved two critical things:
  1. Pure multi-positive SupCon outperformed SupCon+MSE on unseen-artist mAP (+2.0%).
  2. Multi-layer PooledRimeMLP (7 MMS_FA layers, separate LayerMixer per head) crushed
     mAP (0.9515) & homophone AUC (0.938), while Frame-level AttentiveRimeNet crushed
     real-world English/delivery spot checks (7/8 vs 5/8) by tolerating boundary drift!

Round 2 tests the synthesis + wider-horizon ideas:
  r2_01_mms_pooled_res_supcon      : Deeper Residual PooledMLP (7 MMS layers, separate mixers, SupCon, Song+Rime batching)
  r2_02_mms_dualpath_conv_supcon   : DualPath (7-layer Pooled + Frame AttentiveConv + Mel) — best of BOTH worlds!
  r2_03_mms_dualpath_bigru_supcon  : DualPath (7-layer Pooled + 2-layer Frame BiGRU + Mel, pure-audio frame path!)
  r2_04_mms_dualpath_temp07        : Sharper SupCon temperature (0.07) + higher dropout/weight decay regularization
  r2_05_fusion_pooled_supcon       : Multi-backbone Pooled Fusion (MMS 7 layers + WavLM 6 layers, SupCon)
  r2_06_fusion_dualpath_supcon     : Multi-backbone DualPath Fusion (MMS + WavLM + Mel, SupCon)
"""

from __future__ import annotations

import json
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "train"))

from eval_benchmark import build_split_benchmark, evaluate_embeddings, spot_check_delivery_cases
from models import AttentiveStatsPool, DisentangledHeads, LayerMixer, multi_task_rhyme_loss
from syllable_spans import SyllableRecord
from train_experiments import (
    CKPT_DIR,
    RimeBalancedSampler,
    load_cached_data,
    seed_everything,
)

ROUND2_LOG = ROOT / "train_data" / "experiments_round2_log.json"


class ResBlock(nn.Module):
    def __init__(self, dim: int, dropout: float = 0.2) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim, dim),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.net(x)


class PooledResRimeNet(nn.Module):
    """Deeper residual multi-layer span-pooled network (separate LayerMixers + feature dropout)."""

    def __init__(
        self,
        num_layers: int,
        feat_dim: int,
        prosody_dim: int = 8,
        hidden: int = 320,
        dropout: float = 0.20,
    ) -> None:
        super().__init__()
        self.rime_mixer = LayerMixer(num_layers)
        self.vowel_mixer = LayerMixer(num_layers)
        self.onset_mixer = LayerMixer(num_layers)
        self.feat_drop = nn.Dropout(0.15)
        self.rime_enc = nn.Sequential(nn.LayerNorm(feat_dim * 2 + prosody_dim), nn.Linear(feat_dim * 2 + prosody_dim, hidden), nn.GELU(), ResBlock(hidden, dropout))
        self.vowel_enc = nn.Sequential(nn.LayerNorm(feat_dim + prosody_dim), nn.Linear(feat_dim + prosody_dim, hidden // 2), nn.GELU(), ResBlock(hidden // 2, dropout))
        self.onset_enc = nn.Sequential(nn.LayerNorm(feat_dim + prosody_dim), nn.Linear(feat_dim + prosody_dim, hidden // 2), nn.GELU(), ResBlock(hidden // 2, dropout))
        self.heads = DisentangledHeads(hidden, hidden // 2, hidden // 2, hidden=256, dropout=dropout)

    def forward(self, batch: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        r = self.rime_mixer(batch["pr"])
        v = self.vowel_mixer(batch["pv"])
        o = self.onset_mixer(batch["po"])
        if self.training:
            r, v, o = self.feat_drop(r), self.feat_drop(v), self.feat_drop(o)
        pros = batch["prosody"]
        hr = self.rime_enc(torch.cat([r, v, pros], dim=-1))
        hv = self.vowel_enc(torch.cat([v, pros], dim=-1))
        ho = self.onset_enc(torch.cat([o, pros], dim=-1))
        return self.heads(hr, hv, ho)


class DualPathRimeNet(nn.Module):
    """Best-of-both-worlds single-backbone MMS_FA + Mel architecture!

    Path A: 7-layer pooled sub-spans (separate LayerMixer for rime, vowel, onset) -> high Tagalog precision.
    Path B: Frame-level Conv1D or BiGRU + AttentiveStatsPool over full syllable + Mel
            with pure-audio mode / boundary-flag dropout -> rescues English/Taglish/bent delivery!
    """

    def __init__(
        self,
        num_pool_layers: int,
        num_seq_layers: int,
        feat_dim: int,
        classical_dim: int = 40,
        meta_dim: int = 6,
        prosody_dim: int = 8,
        seq_type: str = "conv",  # "conv" or "bigru"
        pure_audio_seq: bool = False,
        hidden: int = 256,
        dropout: float = 0.20,
    ) -> None:
        super().__init__()
        self.seq_type = seq_type
        self.pure_audio_seq = pure_audio_seq
        # Path A: Multi-layer pooled
        self.rime_mixer = LayerMixer(num_pool_layers)
        self.vowel_mixer = LayerMixer(num_pool_layers)
        self.onset_mixer = LayerMixer(num_pool_layers)
        self.feat_drop = nn.Dropout(0.15)
        self.pool_r = nn.Sequential(nn.LayerNorm(feat_dim * 2), nn.Linear(feat_dim * 2, hidden), nn.GELU())
        self.pool_v = nn.Sequential(nn.LayerNorm(feat_dim), nn.Linear(feat_dim, hidden // 2), nn.GELU())
        self.pool_o = nn.Sequential(nn.LayerNorm(feat_dim), nn.Linear(feat_dim, hidden // 2), nn.GELU())

        # Path B: Frame-level attentive encoder
        self.seq_mixer = LayerMixer(num_seq_layers)
        eff_meta = 3 if pure_audio_seq else meta_dim
        self.seq_in = nn.Sequential(
            nn.LayerNorm(feat_dim + classical_dim + eff_meta),
            nn.Linear(feat_dim + classical_dim + eff_meta, hidden),
            nn.GELU(),
        )
        if seq_type == "bigru":
            self.seq_core = nn.GRU(hidden, hidden // 2, num_layers=2, batch_first=True, bidirectional=True, dropout=dropout)
            self.seq_norm = nn.LayerNorm(hidden)
        else:
            self.conv1 = nn.Conv1d(hidden, hidden, kernel_size=3, padding=1)
            self.norm1 = nn.LayerNorm(hidden)
            self.conv2 = nn.Conv1d(hidden, hidden, kernel_size=5, padding=2)
            self.norm2 = nn.LayerNorm(hidden)
            self.drop = nn.Dropout(dropout)

        self.rime_pool = AttentiveStatsPool(hidden, hidden=128)
        self.vowel_pool = AttentiveStatsPool(hidden, hidden=128)
        self.onset_pool = AttentiveStatsPool(hidden, hidden=128)

        # Learned per-sample gating between Path A (span-pooled) and Path B (frame-attentive)
        self.seq_r_proj = nn.Sequential(nn.LayerNorm(hidden * 2), nn.Linear(hidden * 2, hidden), nn.GELU())
        self.seq_v_proj = nn.Sequential(nn.LayerNorm(hidden * 2), nn.Linear(hidden * 2, hidden // 2), nn.GELU())
        self.seq_o_proj = nn.Sequential(nn.LayerNorm(hidden * 2), nn.Linear(hidden * 2, hidden // 2), nn.GELU())

        self.gate_r = nn.Sequential(nn.Linear(hidden * 2, hidden), nn.Sigmoid())
        self.gate_v = nn.Sequential(nn.Linear(hidden, hidden // 2), nn.Sigmoid())
        self.gate_o = nn.Sequential(nn.Linear(hidden, hidden // 2), nn.Sigmoid())

        self.heads = DisentangledHeads(
            hidden * 2 + prosody_dim,
            hidden + prosody_dim,
            hidden + prosody_dim,
            hidden=256,
            dropout=dropout,
        )

    def forward(self, batch: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        # Path A
        r = self.rime_mixer(batch["pr"])
        v = self.vowel_mixer(batch["pv"])
        o = self.onset_mixer(batch["po"])
        if self.training:
            r, v, o = self.feat_drop(r), self.feat_drop(v), self.feat_drop(o)
        pa_r = self.pool_r(torch.cat([r, v], dim=-1))
        pa_v = self.pool_v(v)
        pa_o = self.pool_o(o)

        # Path B
        sx = self.seq_mixer(batch["seq_a"])
        if self.training:
            sx = self.feat_drop(sx)
        meta = batch["span_meta"]
        if self.pure_audio_seq:
            meta = meta[:, :, 3:]
        elif self.training and torch.rand(1).item() < 0.45:
            # Drop or jitter text sub-span flags during training so frame path stays purely acoustic!
            meta = meta.clone()
            if torch.rand(1).item() < 0.5:
                meta[:, :, :3] = 0.0
            else:
                shift = 1 if torch.rand(1).item() < 0.5 else -1
                meta[:, :, :3] = torch.roll(meta[:, :, :3], shifts=shift, dims=1)
        x = self.seq_in(torch.cat([sx, meta, batch["mel"]], dim=-1))
        mask = batch["mask"]
        m_f = mask.unsqueeze(-1).float()
        x = x * m_f
        if self.seq_type == "bigru":
            h, _ = self.seq_core(x)
            x = self.seq_norm(x + h) * m_f
        else:
            x = x + self.drop(F.gelu(self.norm1(self.conv1(x.transpose(1, 2)).transpose(1, 2)))) * m_f
            x = x + self.drop(F.gelu(self.norm2(self.conv2(x.transpose(1, 2)).transpose(1, 2)))) * m_f

        pb_r = self.seq_r_proj(self.rime_pool(x, mask))
        pb_v = self.seq_v_proj(self.vowel_pool(x, mask))
        pb_o = self.seq_o_proj(self.onset_pool(x, mask))

        # Gated fusion: concatenate gated A + B + prosody
        gr = self.gate_r(torch.cat([pa_r, pb_r], dim=-1))
        gv = self.gate_v(torch.cat([pa_v, pb_v], dim=-1))
        go = self.gate_o(torch.cat([pa_o, pb_o], dim=-1))

        pros = batch["prosody"]
        hr = torch.cat([pa_r * gr, pb_r * (1.0 - gr), pros], dim=-1)
        hv = torch.cat([pa_v * gv, pb_v * (1.0 - gv), pros], dim=-1)
        ho = torch.cat([pa_o * go, pb_o * (1.0 - go), pros], dim=-1)
        return self.heads(hr, hv, ho)


class FusionPooledRimeNet(nn.Module):
    """Multi-backbone Pooled Fusion: MMS_FA (7 layers) + WavLM (6 layers) + Prosody."""

    def __init__(
        self,
        la: int,
        da: int,
        lb: int,
        db: int,
        prosody_dim: int = 8,
        hidden: int = 320,
        dropout: float = 0.20,
    ) -> None:
        super().__init__()
        self.ra, self.va, self.oa = LayerMixer(la), LayerMixer(la), LayerMixer(la)
        self.rb, self.vb, self.ob = LayerMixer(lb), LayerMixer(lb), LayerMixer(lb)
        self.feat_drop = nn.Dropout(0.15)
        in_r = (da + db) * 2 + prosody_dim
        in_v = (da + db) + prosody_dim
        self.rime_enc = nn.Sequential(nn.LayerNorm(in_r), nn.Linear(in_r, hidden), nn.GELU(), ResBlock(hidden, dropout))
        self.vowel_enc = nn.Sequential(nn.LayerNorm(in_v), nn.Linear(in_v, hidden // 2), nn.GELU(), ResBlock(hidden // 2, dropout))
        self.onset_enc = nn.Sequential(nn.LayerNorm(in_v), nn.Linear(in_v, hidden // 2), nn.GELU(), ResBlock(hidden // 2, dropout))
        self.heads = DisentangledHeads(hidden, hidden // 2, hidden // 2, hidden=256, dropout=dropout)

    def forward(self, batch: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        ra, va, oa = self.ra(batch["pr"]), self.va(batch["pv"]), self.oa(batch["po"])
        rb, vb, ob = self.rb(batch["pr_b"]), self.vb(batch["pv_b"]), self.ob(batch["po_b"])
        if self.training:
            ra, va, oa = self.feat_drop(ra), self.feat_drop(va), self.feat_drop(oa)
            rb, vb, ob = self.feat_drop(rb), self.feat_drop(vb), self.feat_drop(ob)
        pros = batch["prosody"]
        hr = self.rime_enc(torch.cat([ra, rb, va, vb, pros], dim=-1))
        hv = self.vowel_enc(torch.cat([va, vb, pros], dim=-1))
        ho = self.onset_enc(torch.cat([oa, ob, pros], dim=-1))
        return self.heads(hr, hv, ho)


class HybridSongRimeSampler:
    """50% song-clustered (dense same-speaker hard negatives!) + 50% rime-balanced cross-speaker."""

    def __init__(self, recs: list[SyllableRecord], indices: list[int], batch_size: int = 384, seed: int = 42) -> None:
        self.rime_sampler = RimeBalancedSampler(recs, indices, batch_size=batch_size // 2, seed=seed)
        self.batch_size = batch_size
        self.rng = np.random.default_rng(seed + 1)
        self.by_song: dict[str, np.ndarray] = {}
        tmp: dict[str, list[int]] = defaultdict(list)
        for i in indices:
            tmp[recs[i].song_slug].append(i)
        self.songs = [k for k, v in tmp.items() if len(v) >= 40]
        for k in self.songs:
            self.by_song[k] = np.array(tmp[k], dtype=np.int64)

    def iter_batches(self, steps_per_epoch: int) -> list[np.ndarray]:
        rime_halves = self.rime_sampler.iter_batches(steps_per_epoch)
        half = self.batch_size - len(rime_halves[0])
        per_song = half // 4
        out = []
        for rh in rime_halves:
            picked = self.rng.choice(self.songs, size=min(4, len(self.songs)), replace=False)
            parts = [rh]
            for s in picked:
                pool = self.by_song[s]
                parts.append(self.rng.choice(pool, size=per_song, replace=(len(pool) < per_song)))
            b = np.concatenate(parts)
            self.rng.shuffle(b)
            out.append(b[: self.batch_size])
        return out


@torch.inference_mode()
def infer_r2(
    model: nn.Module, needs: set[str], data: dict[str, Any], indices: np.ndarray, device: str
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    model.eval()
    cl = data["classical"]
    ba = data["backbones"]["mms_fa"]
    bb = data["backbones"].get("wavlm_base_plus")
    rimes, vowels, onsets = [], [], []
    for s in range(0, len(indices), 1024):
        idx = indices[s : s + 1024]
        batch: dict[str, torch.Tensor] = {"prosody": cl["prosody"][idx].to(device)}
        if "pool_a" in needs:
            batch["pr"] = ba["pooled_rime"][idx].to(device).float()
            batch["pv"] = ba["pooled_vowel"][idx].to(device).float()
            batch["po"] = ba["pooled_onset"][idx].to(device).float()
        if "pool_b" in needs and bb is not None:
            batch["pr_b"] = bb["pooled_rime"][idx].to(device).float()
            batch["pv_b"] = bb["pooled_vowel"][idx].to(device).float()
            batch["po_b"] = bb["pooled_onset"][idx].to(device).float()
        if "seq_a" in needs:
            batch["seq_a"] = ba["seq"][idx].to(device).float()
            batch["span_meta"] = cl["span_meta"][idx].to(device)
            batch["mask"] = cl["mask"][idx].to(device)
            batch["mel"] = cl["seq_mel"][idx].to(device).float()
        with torch.amp.autocast("cuda", enabled=(device == "cuda"), dtype=torch.float16):
            out = model(batch)
        rimes.append(out["rime"].float().cpu().numpy())
        vowels.append(out["vowel"].float().cpu().numpy())
        onsets.append(out["onset"].float().cpu().numpy())
    return np.concatenate(rimes), np.concatenate(vowels), np.concatenate(onsets)


def run_r2_exp(
    name: str,
    model: nn.Module,
    arch_tag: str,
    needs: set[str],
    song_sampler: bool,
    data: dict[str, Any],
    val_indices: np.ndarray,
    val_bench: dict[str, Any],
    test_indices: np.ndarray,
    test_bench: dict[str, Any],
    test_recs: list[SyllableRecord],
    *,
    temp: float = 0.08,
    loss_mode: str = "supcon",
    epochs: int = 35,
    lr: float = 1.0e-3,
    device: str = "cuda",
) -> dict[str, Any]:
    seed_everything(42)
    recs: list[SyllableRecord] = data["recs"]
    cl = data["classical"]
    ba = data["backbones"]["mms_fa"]
    bb = data["backbones"].get("wavlm_base_plus")
    labels = data["labels"]

    train_clean = [i for i, r in enumerate(recs) if r.split == "train" and r.is_clean_anchor]
    sampler = (
        HybridSongRimeSampler(recs, train_clean, batch_size=384, seed=42)
        if song_sampler
        else RimeBalancedSampler(recs, train_clean, batch_size=384, seed=42)
    )
    steps_per_epoch = max(35, len(train_clean) // 384)

    all_active = np.unique(np.concatenate([np.array(train_clean, dtype=np.int64), val_indices]))
    active_map = np.full(len(recs), -1, dtype=np.int64)
    active_map[all_active] = np.arange(len(all_active), dtype=np.int64)

    gpu_cache: dict[str, torch.Tensor] = {}
    if device == "cuda":
        gpu_cache["prosody"] = cl["prosody"][all_active].to(device)
        for k in ("vowel3", "vowel5", "coda_fam", "coda_exact", "onset_id", "word_id", "artist_id"):
            gpu_cache[k] = labels[k][all_active].to(device)
        if "pool_a" in needs:
            gpu_cache["pr"] = ba["pooled_rime"][all_active].to(device)
            gpu_cache["pv"] = ba["pooled_vowel"][all_active].to(device)
            gpu_cache["po"] = ba["pooled_onset"][all_active].to(device)
        if "pool_b" in needs and bb is not None:
            gpu_cache["pr_b"] = bb["pooled_rime"][all_active].to(device)
            gpu_cache["pv_b"] = bb["pooled_vowel"][all_active].to(device)
            gpu_cache["po_b"] = bb["pooled_onset"][all_active].to(device)
        if "seq_a" in needs:
            gpu_cache["span_meta"] = cl["span_meta"][all_active].to(device)
            gpu_cache["mask"] = cl["mask"][all_active].to(device)
            gpu_cache["mel"] = cl["seq_mel"][all_active].to(device)
            sa = ba["seq"][all_active]
            if sa.numel() * sa.element_size() / 1e6 < 2000:
                gpu_cache["seq_a"] = sa.to(device)

    model = model.to(device)
    n_params = sum(p.numel() for p in model.parameters())
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=2e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=lr * 0.04)
    scaler = torch.amp.GradScaler("cuda", enabled=(device == "cuda"))

    print(f"\n=== Round 2: {name} | params={n_params/1e6:.2f}M | loss={loss_mode} | song_sampler={song_sampler} | temp={temp} ===")
    t0 = time.perf_counter()
    best_val, bad = -1.0, 0
    best_metrics: dict[str, Any] = {}
    best_state: dict[str, Any] | None = None

    for ep in range(1, epochs + 1):
        model.train()
        ep_loss = 0.0
        for batch_idx in sampler.iter_batches(steps_per_epoch):
            opt.zero_grad(set_to_none=True)
            loc = torch.from_numpy(active_map[batch_idx]).to(device)
            batch: dict[str, torch.Tensor] = {"prosody": gpu_cache["prosody"][loc]}
            if "pool_a" in needs:
                batch["pr"] = gpu_cache["pr"][loc].float()
                batch["pv"] = gpu_cache["pv"][loc].float()
                batch["po"] = gpu_cache["po"][loc].float()
            if "pool_b" in needs:
                batch["pr_b"] = gpu_cache["pr_b"][loc].float()
                batch["pv_b"] = gpu_cache["pv_b"][loc].float()
                batch["po_b"] = gpu_cache["po_b"][loc].float()
            if "seq_a" in needs:
                batch["seq_a"] = gpu_cache["seq_a"][loc].float() if "seq_a" in gpu_cache else ba["seq"][batch_idx].to(device).float()
                batch["span_meta"] = gpu_cache["span_meta"][loc]
                batch["mask"] = gpu_cache["mask"][loc]
                batch["mel"] = gpu_cache["mel"][loc].float()
            with torch.amp.autocast("cuda", enabled=(device == "cuda"), dtype=torch.float16):
                out = model(batch)
                loss, _ = multi_task_rhyme_loss(
                    out,
                    gpu_cache["vowel3"][loc],
                    gpu_cache["vowel5"][loc],
                    gpu_cache["coda_fam"][loc],
                    gpu_cache["coda_exact"][loc],
                    gpu_cache["onset_id"][loc],
                    gpu_cache["word_id"][loc],
                    gpu_cache["artist_id"][loc],
                    temp=temp,
                    loss_mode=loss_mode,
                )
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            scaler.step(opt)
            scaler.update()
            ep_loss += float(loss.detach())
        sched.step()

        vr, vv, vo = infer_r2(model, needs, data, val_indices, device)
        vm = evaluate_embeddings(vr, val_bench, vowel_emb=vv, onset_emb=vo)
        if vm["composite"] > best_val:
            best_val = vm["composite"]
            best_metrics = vm
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            bad = 0
        else:
            bad += 1
        if ep == 1 or ep % 5 == 0 or bad == 0:
            print(
                f"  ep {ep:2d}/{epochs} | loss={ep_loss/steps_per_epoch:.4f} | "
                f"val_comp={vm['composite']:.4f} (best={best_val:.4f}) | mAP={vm['verse_mAP']:.4f} "
                f"R@3={vm['verse_R@3']:.4f} coda={vm['auc_hard_coda']:.4f} homo={vm.get('homophone_auc',0):.4f}"
            )
        if bad >= 9:
            print(f"  Early stopping at epoch {ep}.")
            break

    elapsed = round(time.perf_counter() - t0, 1)
    gpu_cache.clear()
    torch.cuda.empty_cache()
    assert best_state is not None
    model.load_state_dict(best_state)
    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    ckpt_path = CKPT_DIR / f"{name}.pt"
    cfg = {
        "name": name,
        "arch": arch_tag,
        "needs": sorted(needs),
        "backbone_a": "mms_fa",
        "backbone_b": "wavlm_base_plus" if "pool_b" in needs else None,
        "song_sampler": song_sampler,
        "loss_mode": loss_mode,
        "temp": temp,
        "layer_ids_a": ba["layer_ids"],
        "seq_layer_ids_a": ba["seq_layer_ids"],
        "layer_ids_b": bb["layer_ids"] if ("pool_b" in needs and bb) else None,
        "prosody_dim": cl["prosody"].shape[-1],
        "meta_dim": cl["span_meta"].shape[-1],
    }
    torch.save({"config": cfg, "state_dict": best_state, "val_metrics": best_metrics}, ckpt_path)

    tr, tv, to = infer_r2(model, needs, data, test_indices, device)
    tm = evaluate_embeddings(tr, test_bench, vowel_emb=tv, onset_emb=to)
    spots = spot_check_delivery_cases(test_recs, tr)
    print(
        f"  --> BEST TEST ({elapsed}s): comp={tm['composite']:.4f} | mAP={tm['verse_mAP']:.4f} "
        f"R@3={tm['verse_R@3']:.4f} xspk={tm['auc_xspk_exact']:.4f} coda={tm['auc_hard_coda']:.4f} "
        f"tugma={tm['auc_tugma_slant']:.4f} diph={tm['auc_diph_guard']:.4f} homo={tm.get('homophone_auc',0):.4f} "
        f"| spots={sum(s['passed'] for s in spots)}/{len(spots)}"
    )
    for sp in spots:
        mark = "PASS" if sp["passed"] else "FAIL"
        print(f"      [{mark}] margin={sp['margin']:+.3f} | {sp['case']} | pos={sp['pos_sims']} neg={sp['neg_sims']}")

    return {
        "name": name,
        "config": cfg,
        "n_params": n_params,
        "elapsed_sec": elapsed,
        "val": best_metrics,
        "test": tm,
        "spots": spots,
        "ckpt_path": str(ckpt_path.relative_to(ROOT)),
    }


def main() -> int:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    data = load_cached_data(["mms_fa", "wavlm_base_plus"])
    recs: list[SyllableRecord] = data["recs"]
    ba = data["backbones"]["mms_fa"]
    bb = data["backbones"]["wavlm_base_plus"]
    cl = data["classical"]

    val_indices = np.array([i for i, r in enumerate(recs) if r.split == "val"], dtype=np.int64)
    test_indices = np.array([i for i, r in enumerate(recs) if r.split == "test"], dtype=np.int64)
    val_bench = build_split_benchmark([recs[i] for i in val_indices], seed=101)
    test_recs = [recs[i] for i in test_indices]
    test_bench = build_split_benchmark(test_recs, seed=202)

    la_p, da = ba["pooled_rime"].shape[1], ba["pooled_rime"].shape[2]
    la_s = ba["seq"].shape[2]
    lb_p, db = bb["pooled_rime"].shape[1], bb["pooled_rime"].shape[2]
    mel_dim = cl["seq_mel"].shape[-1]
    meta_dim = cl["span_meta"].shape[-1]
    pros_dim = cl["prosody"].shape[-1]

    exps = [
        (
            "r2_01_mms_pooled_res_supcon",
            PooledResRimeNet(la_p, da, pros_dim),
            "pooled_res",
            {"pool_a"},
            True,
            0.09,
        ),
        (
            "r2_02_mms_dualpath_conv_supcon",
            DualPathRimeNet(la_p, la_s, da, mel_dim, meta_dim, pros_dim, seq_type="conv", pure_audio_seq=False),
            "dualpath_conv",
            {"pool_a", "seq_a"},
            True,
            0.09,
        ),
        (
            "r2_03_mms_dualpath_bigru_pure",
            DualPathRimeNet(la_p, la_s, da, mel_dim, meta_dim, pros_dim, seq_type="bigru", pure_audio_seq=True),
            "dualpath_bigru_pure",
            {"pool_a", "seq_a"},
            True,
            0.09,
        ),
        (
            "r2_04_mms_dualpath_conv_t07",
            DualPathRimeNet(la_p, la_s, da, mel_dim, meta_dim, pros_dim, seq_type="conv", pure_audio_seq=True),
            "dualpath_conv_pure",
            {"pool_a", "seq_a"},
            True,
            0.07,
        ),
        (
            "r2_05_fusion_pooled_supcon",
            FusionPooledRimeNet(la_p, da, lb_p, db, pros_dim),
            "fusion_pooled",
            {"pool_a", "pool_b"},
            True,
            0.09,
        ),
    ]

    results = []
    for name, model, tag, needs, song_b, temp in exps:
        res = run_r2_exp(
            name, model, tag, needs, song_b, data,
            val_indices, val_bench, test_indices, test_bench, test_recs,
            temp=temp, loss_mode="supcon", epochs=35, device=device,
        )
        results.append(res)
        ROUND2_LOG.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")

    print("\n" + "=" * 90)
    print("ROUND 2 LEADERBOARD (sorted by unseen VAL composite)")
    print("=" * 90)
    for r in sorted(results, key=lambda x: -x["val"]["composite"]):
        v, t = r["val"], r["test"]
        sp = sum(s["passed"] for s in r["spots"])
        print(
            f"{r['name']:<32} | val={v['composite']:.4f} (mAP={v['verse_mAP']:.4f}) | "
            f"test={t['composite']:.4f} (mAP={t['verse_mAP']:.4f} R@3={t['verse_R@3']:.4f} "
            f"coda={t['auc_hard_coda']:.4f} homo={t.get('homophone_auc',0):.4f}) | spots={sp}/{len(r['spots'])}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
