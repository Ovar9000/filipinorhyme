"""Rapid GPU training & systematic experiment runner for Audio-First Filipino Rap Rhyme Detection.

Runs a controlled matrix of architectures, backbones, and loss functions on cached
FP16 syllable tensors, logging all unseen-artist `val` metrics and saving best checkpoints.
"""

from __future__ import annotations

import argparse
import json
import math
import random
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
from models import (
    AttentiveRimeNet,
    FusionAttentiveRimeNet,
    PooledRimeMLP,
    TransformerRimeNet,
    multi_task_rhyme_loss,
)
from syllable_spans import SyllableRecord

CACHE_DIR = ROOT / "train_data" / "cache"
CKPT_DIR = ROOT / "train_data" / "checkpoints"
EXP_LOG = ROOT / "train_data" / "experiments_log.json"

VOWEL5_MAP = {"a": 0, "e": 1, "i": 2, "o": 3, "u": 4}
VOWEL3_MAP = {"a": 0, "i": 1, "u": 2}
CODAFAM_MAP = {"open": 0, "stop": 1, "nasal": 2, "hiss": 3, "liquid": 4, "y_glide": 5, "w_glide": 6}


def seed_everything(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_cached_data(backbones: list[str]) -> dict[str, Any]:
    meta_raw = json.loads((CACHE_DIR / "meta.json").read_text(encoding="utf-8"))
    recs = [SyllableRecord(**m) for m in meta_raw]
    classical = torch.load(CACHE_DIR / "classical.pt", map_location="cpu", weights_only=True, mmap=True)
    bb_data = {
        b: torch.load(CACHE_DIR / f"{b}.pt", map_location="cpu", weights_only=True, mmap=True)
        for b in backbones
    }

    # Integer label tensors for fast vectorized GPU loss
    coda_vocab: dict[str, int] = {}
    onset_vocab: dict[str, int] = {"": 0}
    word_vocab: dict[str, int] = {}
    artist_vocab: dict[str, int] = {}

    n = len(recs)
    vowel3 = torch.zeros(n, dtype=torch.long)
    vowel5 = torch.zeros(n, dtype=torch.long)
    coda_fam = torch.zeros(n, dtype=torch.long)
    coda_exact = torch.zeros(n, dtype=torch.long)
    onset_id = torch.zeros(n, dtype=torch.long)
    word_id = torch.zeros(n, dtype=torch.long)
    artist_id = torch.zeros(n, dtype=torch.long)

    for i, r in enumerate(recs):
        vowel3[i] = VOWEL3_MAP.get(r.vowel_3, 0)
        vowel5[i] = VOWEL5_MAP.get(r.vowel_5, 0)
        coda_fam[i] = CODAFAM_MAP.get(r.coda_fam, 0)
        ce = r.coda.rstrip("h")
        coda_exact[i] = coda_vocab.setdefault(ce, len(coda_vocab))
        onset_id[i] = onset_vocab.setdefault(r.onset, len(onset_vocab))
        word_id[i] = word_vocab.setdefault(r.word_text.lower().strip("'"), len(word_vocab))
        artist_id[i] = artist_vocab.setdefault(r.artist_group, len(artist_vocab))

    return {
        "recs": recs,
        "classical": classical,
        "backbones": bb_data,
        "labels": {
            "vowel3": vowel3,
            "vowel5": vowel5,
            "coda_fam": coda_fam,
            "coda_exact": coda_exact,
            "onset_id": onset_id,
            "word_id": word_id,
            "artist_id": artist_id,
        },
    }


class RimeBalancedSampler:
    """Samples batches balanced across Tagalog rime groups (prevents open -a dominance)."""

    def __init__(self, recs: list[SyllableRecord], indices: list[int], batch_size: int = 384, seed: int = 42) -> None:
        self.indices = np.array(indices, dtype=np.int64)
        self.batch_size = batch_size
        self.rng = np.random.default_rng(seed)
        self.by_group: dict[str, np.ndarray] = {}
        tmp: dict[str, list[int]] = defaultdict(list)
        for i in indices:
            tmp[recs[i].rime_label].append(i)
        self.groups = []
        for k, v in tmp.items():
            if len(v) >= 6:
                self.by_group[k] = np.array(v, dtype=np.int64)
                self.groups.append(k)
        # Tempered sampling probabilities (p_g proportional to count^0.5)
        counts = np.array([len(self.by_group[g]) for g in self.groups], dtype=np.float64)
        probs = np.sqrt(counts)
        self.group_probs = probs / probs.sum()

    def iter_batches(self, steps_per_epoch: int) -> list[np.ndarray]:
        batches = []
        per_group = max(8, self.batch_size // min(len(self.groups), 24))
        n_groups = max(4, self.batch_size // per_group)
        for _ in range(steps_per_epoch):
            chosen = self.rng.choice(self.groups, size=min(n_groups, len(self.groups)), replace=False, p=self.group_probs)
            idxs = []
            for g in chosen:
                pool = self.by_group[g]
                idxs.append(self.rng.choice(pool, size=per_group, replace=(len(pool) < per_group)))
            # Add 25% uniform random anchors so natural frequencies & hard negatives are represented
            extra = self.batch_size - sum(len(x) for x in idxs)
            if extra > 0:
                idxs.append(self.rng.choice(self.indices, size=extra, replace=False))
            batch = np.concatenate(idxs)
            self.rng.shuffle(batch)
            batches.append(batch[: self.batch_size])
        return batches


@torch.inference_mode()
def infer_split(
    model: nn.Module,
    arch: str,
    data: dict[str, Any],
    indices: np.ndarray,
    backbone_a: str,
    backbone_b: str | None,
    use_mel: bool,
    device: str,
    batch_size: int = 1024,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    model.eval()
    rimes, vowels, onsets = [], [], []
    cl = data["classical"]
    ba = data["backbones"][backbone_a]
    bb = data["backbones"][backbone_b] if backbone_b else None

    for s in range(0, len(indices), batch_size):
        idx = indices[s : s + batch_size]
        pros = cl["prosody"][idx].to(device, non_blocking=True)
        with torch.amp.autocast("cuda", enabled=(device == "cuda"), dtype=torch.float16):
            if arch == "pooled_mlp":
                out = model(
                    ba["pooled_rime"][idx].to(device, non_blocking=True).float(),
                    ba["pooled_vowel"][idx].to(device, non_blocking=True).float(),
                    ba["pooled_onset"][idx].to(device, non_blocking=True).float(),
                    pros,
                )
            elif arch == "attentive_conv":
                mel = cl["seq_mel"][idx].to(device, non_blocking=True).float() if use_mel else None
                out = model(
                    ba["seq"][idx].to(device, non_blocking=True).float(),
                    cl["span_meta"][idx].to(device, non_blocking=True),
                    cl["mask"][idx].to(device, non_blocking=True),
                    pros,
                    classical=mel,
                )
            elif arch == "transformer":
                out = model(
                    ba["seq"][idx].to(device, non_blocking=True).float(),
                    cl["span_meta"][idx].to(device, non_blocking=True),
                    cl["mask"][idx].to(device, non_blocking=True),
                    pros,
                )
            elif arch == "fusion":
                assert bb is not None
                mel = cl["seq_mel"][idx].to(device, non_blocking=True).float() if use_mel else None
                out = model(
                    ba["seq"][idx].to(device, non_blocking=True).float(),
                    bb["seq"][idx].to(device, non_blocking=True).float(),
                    cl["span_meta"][idx].to(device, non_blocking=True),
                    cl["mask"][idx].to(device, non_blocking=True),
                    classical=mel,
                    prosody=pros,
                )
            else:
                raise ValueError(arch)
        rimes.append(out["rime"].float().cpu().numpy())
        vowels.append(out["vowel"].float().cpu().numpy())
        onsets.append(out["onset"].float().cpu().numpy())
    return np.concatenate(rimes), np.concatenate(vowels), np.concatenate(onsets)


def run_experiment(
    name: str,
    arch: str,
    backbone_a: str,
    data: dict[str, Any],
    val_indices: np.ndarray,
    val_bench: dict[str, Any],
    test_indices: np.ndarray,
    test_bench: dict[str, Any],
    test_recs: list[SyllableRecord],
    *,
    backbone_b: str | None = None,
    use_mel: bool = True,
    loss_mode: str = "hybrid",
    temp: float = 0.09,
    epochs: int = 35,
    batch_size: int = 384,
    lr: float = 1.2e-3,
    weight_decay: float = 1e-2,
    dropout: float = 0.15,
    conv_dim: int = 256,
    seed: int = 42,
    device: str = "cuda",
) -> dict[str, Any]:
    seed_everything(seed)
    recs: list[SyllableRecord] = data["recs"]
    cl = data["classical"]
    ba = data["backbones"][backbone_a]
    bb = data["backbones"][backbone_b] if backbone_b else None
    labels = data["labels"]

    train_clean = [i for i, r in enumerate(recs) if r.split == "train" and r.is_clean_anchor]
    sampler = RimeBalancedSampler(recs, train_clean, batch_size=batch_size, seed=seed)
    steps_per_epoch = max(30, len(train_clean) // batch_size)

    pros_dim = cl["prosody"].shape[-1]
    meta_dim = cl["span_meta"].shape[-1]

    if arch == "pooled_mlp":
        n_layers, feat_dim = ba["pooled_rime"].shape[1], ba["pooled_rime"].shape[2]
        model: nn.Module = PooledRimeMLP(n_layers, feat_dim, prosody_dim=pros_dim, hidden=conv_dim, dropout=dropout)
    elif arch == "attentive_conv":
        n_seq, feat_dim = ba["seq"].shape[2], ba["seq"].shape[3]
        mel_dim = cl["seq_mel"].shape[-1] if use_mel else 0
        model = AttentiveRimeNet(
            n_seq, feat_dim, meta_dim=meta_dim, classical_dim=mel_dim,
            prosody_dim=pros_dim, conv_dim=conv_dim, dropout=dropout,
        )
    elif arch == "transformer":
        n_seq, feat_dim = ba["seq"].shape[2], ba["seq"].shape[3]
        model = TransformerRimeNet(n_seq, feat_dim, meta_dim=meta_dim, prosody_dim=pros_dim, d_model=conv_dim, dropout=dropout)
    elif arch == "fusion":
        assert bb is not None
        la, da = ba["seq"].shape[2], ba["seq"].shape[3]
        lb, db = bb["seq"].shape[2], bb["seq"].shape[3]
        mel_dim = cl["seq_mel"].shape[-1] if use_mel else 0
        model = FusionAttentiveRimeNet(
            da, la, db, lb, classical_dim=mel_dim, meta_dim=meta_dim,
            prosody_dim=pros_dim, conv_dim=conv_dim, dropout=dropout,
        )
    else:
        raise ValueError(arch)

    model = model.to(device)
    n_params = sum(p.numel() for p in model.parameters())
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=lr * 0.05)
    scaler = torch.amp.GradScaler("cuda", enabled=(device == "cuda"))

    print(f"\n=== Experiment: {name} | arch={arch} | bb={backbone_a}+{backbone_b} | params={n_params/1e6:.2f}M | loss={loss_mode} ===")
    t0 = time.perf_counter()
    best_val = -1.0
    best_metrics: dict[str, Any] = {}
    best_state: dict[str, Any] | None = None
    patience = 8
    bad_epochs = 0

    # GPU-resident fast cache for train_clean + val when tensor fits comfortably in 6 GB VRAM
    def _maybe_gpu(tensor: torch.Tensor, keep_idx: np.ndarray, max_mb: float = 2200.0) -> tuple[torch.Tensor, dict[int, int] | None]:
        sub = tensor[keep_idx]
        mb = sub.numel() * sub.element_size() / 1e6
        if device == "cuda" and mb <= max_mb:
            return sub.to(device), {int(g): i for i, g in enumerate(keep_idx)}
        return tensor, None

    all_active = np.unique(np.concatenate([np.array(train_clean, dtype=np.int64), val_indices]))
    # Map global index -> compact active index if GPU-resident
    active_map = np.full(len(recs), -1, dtype=np.int64)
    active_map[all_active] = np.arange(len(all_active), dtype=np.int64)

    gpu_cache: dict[str, torch.Tensor] = {}
    if device == "cuda":
        gpu_cache["prosody"] = cl["prosody"][all_active].to(device)
        gpu_cache["span_meta"] = cl["span_meta"][all_active].to(device)
        gpu_cache["mask"] = cl["mask"][all_active].to(device)
        gpu_cache["vowel3"] = labels["vowel3"][all_active].to(device)
        gpu_cache["vowel5"] = labels["vowel5"][all_active].to(device)
        gpu_cache["coda_fam"] = labels["coda_fam"][all_active].to(device)
        gpu_cache["coda_exact"] = labels["coda_exact"][all_active].to(device)
        gpu_cache["onset_id"] = labels["onset_id"][all_active].to(device)
        gpu_cache["word_id"] = labels["word_id"][all_active].to(device)
        gpu_cache["artist_id"] = labels["artist_id"][all_active].to(device)
        if arch == "pooled_mlp":
            gpu_cache["pr"] = ba["pooled_rime"][all_active].to(device)
            gpu_cache["pv"] = ba["pooled_vowel"][all_active].to(device)
            gpu_cache["po"] = ba["pooled_onset"][all_active].to(device)
        elif arch in ("attentive_conv", "transformer"):
            seq_sub = ba["seq"][all_active]
            if seq_sub.numel() * seq_sub.element_size() / 1e6 < 2200:
                gpu_cache["seq_a"] = seq_sub.to(device)
            if use_mel:
                gpu_cache["mel"] = cl["seq_mel"][all_active].to(device)
        elif arch == "fusion":
            assert bb is not None
            sa = ba["seq"][all_active]
            sb = bb["seq"][all_active]
            tot_mb = (sa.numel() * sa.element_size() + sb.numel() * sb.element_size()) / 1e6
            if tot_mb < 2900:
                gpu_cache["seq_a"] = sa.to(device)
                gpu_cache["seq_b"] = sb.to(device)
            if use_mel:
                gpu_cache["mel"] = cl["seq_mel"][all_active].to(device)

    for ep in range(1, epochs + 1):
        model.train()
        ep_loss = 0.0
        for batch_idx in sampler.iter_batches(steps_per_epoch):
            opt.zero_grad(set_to_none=True)
            loc = torch.from_numpy(active_map[batch_idx]).to(device) if device == "cuda" else None
            pros = gpu_cache["prosody"][loc] if loc is not None else cl["prosody"][batch_idx].to(device)
            with torch.amp.autocast("cuda", enabled=(device == "cuda"), dtype=torch.float16):
                if arch == "pooled_mlp":
                    pr = gpu_cache["pr"][loc].float() if "pr" in gpu_cache else ba["pooled_rime"][batch_idx].to(device).float()
                    pv = gpu_cache["pv"][loc].float() if "pv" in gpu_cache else ba["pooled_vowel"][batch_idx].to(device).float()
                    po = gpu_cache["po"][loc].float() if "po" in gpu_cache else ba["pooled_onset"][batch_idx].to(device).float()
                    out = model(pr, pv, po, pros)
                elif arch == "attentive_conv":
                    sa = gpu_cache["seq_a"][loc].float() if "seq_a" in gpu_cache else ba["seq"][batch_idx].to(device).float()
                    sm = gpu_cache["span_meta"][loc] if loc is not None else cl["span_meta"][batch_idx].to(device)
                    mk = gpu_cache["mask"][loc] if loc is not None else cl["mask"][batch_idx].to(device)
                    mel = (gpu_cache["mel"][loc].float() if "mel" in gpu_cache else cl["seq_mel"][batch_idx].to(device).float()) if use_mel else None
                    out = model(sa, sm, mk, pros, classical=mel)
                elif arch == "transformer":
                    sa = gpu_cache["seq_a"][loc].float() if "seq_a" in gpu_cache else ba["seq"][batch_idx].to(device).float()
                    sm = gpu_cache["span_meta"][loc] if loc is not None else cl["span_meta"][batch_idx].to(device)
                    mk = gpu_cache["mask"][loc] if loc is not None else cl["mask"][batch_idx].to(device)
                    out = model(sa, sm, mk, pros)
                else:
                    assert bb is not None
                    sa = gpu_cache["seq_a"][loc].float() if "seq_a" in gpu_cache else ba["seq"][batch_idx].to(device).float()
                    sb = gpu_cache["seq_b"][loc].float() if "seq_b" in gpu_cache else bb["seq"][batch_idx].to(device).float()
                    sm = gpu_cache["span_meta"][loc] if loc is not None else cl["span_meta"][batch_idx].to(device)
                    mk = gpu_cache["mask"][loc] if loc is not None else cl["mask"][batch_idx].to(device)
                    mel = (gpu_cache["mel"][loc].float() if "mel" in gpu_cache else cl["seq_mel"][batch_idx].to(device).float()) if use_mel else None
                    out = model(sa, sb, sm, mk, classical=mel, prosody=pros)
                loss, _ = multi_task_rhyme_loss(
                    out,
                    gpu_cache["vowel3"][loc] if loc is not None else labels["vowel3"][batch_idx].to(device),
                    gpu_cache["vowel5"][loc] if loc is not None else labels["vowel5"][batch_idx].to(device),
                    gpu_cache["coda_fam"][loc] if loc is not None else labels["coda_fam"][batch_idx].to(device),
                    gpu_cache["coda_exact"][loc] if loc is not None else labels["coda_exact"][batch_idx].to(device),
                    gpu_cache["onset_id"][loc] if loc is not None else labels["onset_id"][batch_idx].to(device),
                    gpu_cache["word_id"][loc] if loc is not None else labels["word_id"][batch_idx].to(device),
                    gpu_cache["artist_id"][loc] if loc is not None else labels["artist_id"][batch_idx].to(device),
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

        # Evaluate on unseen validation artists every epoch
        vr, vv, vo = infer_split(model, arch, data, val_indices, backbone_a, backbone_b, use_mel, device)
        vm = evaluate_embeddings(vr, val_bench, vowel_emb=vv, onset_emb=vo)
        if vm["composite"] > best_val:
            best_val = vm["composite"]
            best_metrics = vm
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            bad_epochs = 0
        else:
            bad_epochs += 1

        if ep == 1 or ep % 5 == 0 or bad_epochs == 0:
            print(
                f"  ep {ep:2d}/{epochs} | loss={ep_loss/steps_per_epoch:.4f} | "
                f"val_comp={vm['composite']:.4f} (best={best_val:.4f}) | "
                f"mAP={vm['verse_mAP']:.4f} R@3={vm['verse_R@3']:.4f} "
                f"xspk={vm['auc_xspk_exact']:.4f} coda={vm['auc_hard_coda']:.4f} "
                f"diph={vm['auc_diph_guard']:.4f} homo={vm.get('homophone_auc',0):.4f}"
            )
        if bad_epochs >= patience:
            print(f"  Early stopping at epoch {ep}.")
            break

    elapsed = round(time.perf_counter() - t0, 1)
    gpu_cache.clear()
    if device == "cuda":
        torch.cuda.empty_cache()
    assert best_state is not None
    model.load_state_dict(best_state)
    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    ckpt_path = CKPT_DIR / f"{name}.pt"
    config = {
        "name": name,
        "arch": arch,
        "backbone_a": backbone_a,
        "backbone_b": backbone_b,
        "use_mel": use_mel,
        "loss_mode": loss_mode,
        "temp": temp,
        "conv_dim": conv_dim,
        "dropout": dropout,
        "layer_ids_a": ba["layer_ids"],
        "seq_layer_ids_a": ba["seq_layer_ids"],
        "layer_ids_b": bb["layer_ids"] if bb else None,
        "seq_layer_ids_b": bb["seq_layer_ids"] if bb else None,
        "prosody_dim": pros_dim,
        "meta_dim": meta_dim,
    }
    torch.save({"config": config, "state_dict": best_state, "val_metrics": best_metrics}, ckpt_path)

    # Evaluate best checkpoint on unseen TEST artists + delivery spot checks
    tr, tv, to = infer_split(model, arch, data, test_indices, backbone_a, backbone_b, use_mel, device)
    tm = evaluate_embeddings(tr, test_bench, vowel_emb=tv, onset_emb=to)
    spots = spot_check_delivery_cases(test_recs, tr)
    passed = sum(1 for s in spots if s["passed"])
    print(
        f"  --> BEST TEST ({elapsed}s): comp={tm['composite']:.4f} | mAP={tm['verse_mAP']:.4f} "
        f"R@3={tm['verse_R@3']:.4f} xspk={tm['auc_xspk_exact']:.4f} coda={tm['auc_hard_coda']:.4f} "
        f"tugma={tm['auc_tugma_slant']:.4f} diph={tm['auc_diph_guard']:.4f} homo={tm.get('homophone_auc',0):.4f} "
        f"| spots={passed}/{len(spots)}"
    )
    for sp in spots:
        mark = "PASS" if sp["passed"] else "FAIL"
        print(f"      [{mark}] margin={sp['margin']:+.3f} | {sp['case']} | pos={sp['pos_sims']} neg={sp['neg_sims']}")

    return {
        "name": name,
        "config": config,
        "n_params": n_params,
        "elapsed_sec": elapsed,
        "val": best_metrics,
        "test": tm,
        "spots": spots,
        "ckpt_path": str(ckpt_path.relative_to(ROOT)),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--backbones", nargs="+", default=["mms_fa", "wavlm_base_plus"])
    parser.add_argument("--epochs", type=int, default=35)
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Loading cached data for {args.backbones} on {device}...")
    data = load_cached_data(args.backbones)
    recs: list[SyllableRecord] = data["recs"]

    val_indices = np.array([i for i, r in enumerate(recs) if r.split == "val"], dtype=np.int64)
    test_indices = np.array([i for i, r in enumerate(recs) if r.split == "test"], dtype=np.int64)
    val_recs = [recs[i] for i in val_indices]
    test_recs = [recs[i] for i in test_indices]

    val_bench = build_split_benchmark(val_recs, seed=101)
    test_bench = build_split_benchmark(test_recs, seed=202)
    print(f"Split sizes: train_clean={sum(r.split=='train' and r.is_clean_anchor for r in recs)} | val={len(val_recs)} ({len(val_bench['verse_queries'])} queries) | test={len(test_recs)} ({len(test_bench['verse_queries'])} queries)")

    # Zero-shot baseline (best raw pooled layer cosine) for fair reference
    all_results: list[dict[str, Any]] = []
    for bb_name in args.backbones:
        ba = data["backbones"][bb_name]
        best_l, best_vc = -1, -1.0
        for li in range(ba["pooled_rime"].shape[1]):
            vr = F.normalize(ba["pooled_rime"][val_indices, li].float(), dim=-1).numpy()
            vm = evaluate_embeddings(vr, val_bench)
            if vm["composite"] > best_vc:
                best_vc, best_l = vm["composite"], li
        vr = F.normalize(ba["pooled_rime"][val_indices, best_l].float(), dim=-1).numpy()
        tr = F.normalize(ba["pooled_rime"][test_indices, best_l].float(), dim=-1).numpy()
        vm = evaluate_embeddings(vr, val_bench)
        tm = evaluate_embeddings(tr, test_bench)
        spots = spot_check_delivery_cases(test_recs, tr)
        print(f"\n[ZERO-SHOT] {bb_name} L{ba['layer_ids'][best_l]}: val_comp={vm['composite']:.4f} | test_comp={tm['composite']:.4f} mAP={tm['verse_mAP']:.4f} R@3={tm['verse_R@3']:.4f} spots={sum(s['passed'] for s in spots)}/{len(spots)}")
        all_results.append({
            "name": f"zeroshot_{bb_name}_L{ba['layer_ids'][best_l]}",
            "config": {"arch": "zeroshot", "backbone_a": bb_name, "layer": ba["layer_ids"][best_l]},
            "n_params": 0,
            "elapsed_sec": 0.0,
            "val": vm,
            "test": tm,
            "spots": spots,
        })

    # Structured experiment matrix
    plan: list[tuple[str, str, str, dict[str, Any]]] = [
        ("exp01_mms_pooled_supcon", "pooled_mlp", "mms_fa", {"loss_mode": "supcon", "use_mel": False, "epochs": args.epochs}),
        ("exp02_mms_pooled_hybrid", "pooled_mlp", "mms_fa", {"loss_mode": "hybrid", "use_mel": False, "epochs": args.epochs}),
        ("exp03_mms_attentive_hybrid", "attentive_conv", "mms_fa", {"loss_mode": "hybrid", "use_mel": False, "epochs": args.epochs}),
        ("exp03b_mms_mel_attentive", "attentive_conv", "mms_fa", {"loss_mode": "hybrid", "use_mel": True, "epochs": args.epochs}),
        ("exp04_mms_transformer_hybrid", "transformer", "mms_fa", {"loss_mode": "hybrid", "use_mel": False, "epochs": args.epochs, "lr": 8e-4}),
    ]
    if "wavlm_base_plus" in args.backbones:
        plan += [
            ("exp05_wavlm_pooled_hybrid", "pooled_mlp", "wavlm_base_plus", {"loss_mode": "hybrid", "use_mel": False, "epochs": args.epochs}),
            ("exp06_wavlm_attentive_hybrid", "attentive_conv", "wavlm_base_plus", {"loss_mode": "hybrid", "use_mel": True, "epochs": args.epochs}),
            ("exp07_fusion_mms_wavlm_mel", "fusion", "mms_fa", {"backbone_b": "wavlm_base_plus", "use_mel": True, "loss_mode": "hybrid", "epochs": args.epochs}),
            ("exp08_fusion_mms_wavlm_nomel", "fusion", "mms_fa", {"backbone_b": "wavlm_base_plus", "use_mel": False, "loss_mode": "hybrid", "epochs": args.epochs}),
        ]

    for name, arch, bb_a, kwargs in plan:
        res = run_experiment(
            name, arch, bb_a, data, val_indices, val_bench, test_indices, test_bench, test_recs,
            device=device, **kwargs,
        )
        all_results.append(res)
        EXP_LOG.write_text(json.dumps(all_results, indent=2, ensure_ascii=False), encoding="utf-8")

    # Print ranked leaderboard
    print("\n" + "=" * 90)
    print("EXPERIMENT LEADERBOARD (sorted by unseen VAL composite)")
    print("=" * 90)
    for r in sorted(all_results, key=lambda x: -x["val"]["composite"]):
        v, t = r["val"], r["test"]
        sp = sum(s["passed"] for s in r.get("spots", []))
        sp_n = len(r.get("spots", []))
        print(
            f"{r['name']:<32} | val={v['composite']:.4f} (mAP={v['verse_mAP']:.4f}) | "
            f"test={t['composite']:.4f} (mAP={t['verse_mAP']:.4f} R@3={t['verse_R@3']:.4f} "
            f"coda={t['auc_hard_coda']:.4f} homo={t.get('homophone_auc',0):.4f}) | spots={sp}/{sp_n}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
