"""Stage 2: Delivery-Aware Self-Training & Cross-Lingual Audio Mining.

Starting from the best Stage-1 audio-rime checkpoint (trained on clean Tagalog anchors),
this script adapts the encoder to real delivered rap acoustics across ALL syllables
(including English/Taglish words, street slang, word-bending, and dropped codas):

  1. Downweights noisy anchors whose spoken audio strongly disagrees with spelling
     (e.g. rapper bent a vowel or alignment drifted).
  2. Mines high-confidence audio-only rhyme pairs within ±4 lines on UNLABELED /
     non-Tagalog / delivery-bent syllables (different words, strong acoustic rime cosine,
     high vocal loudness prominence), especially line-ending couplet pairs!
  3. Fine-tunes with a low cosine learning rate, combining clean anchor loss +
     delivery-mined self-supervised contrastive loss, validated strictly on unseen artists.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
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
from train_experiments import (
    CKPT_DIR,
    RimeBalancedSampler,
    infer_split,
    load_cached_data,
    seed_everything,
)


def build_model_from_config(cfg: dict[str, Any], data: dict[str, Any]) -> nn.Module:
    arch = cfg["arch"]
    ba = data["backbones"][cfg["backbone_a"]]
    bb = data["backbones"][cfg["backbone_b"]] if cfg.get("backbone_b") else None
    pros_dim = cfg["prosody_dim"]
    meta_dim = cfg["meta_dim"]
    conv_dim = cfg["conv_dim"]
    dropout = cfg["dropout"]
    use_mel = cfg.get("use_mel", True)

    if arch == "pooled_mlp":
        return PooledRimeMLP(ba["pooled_rime"].shape[1], ba["pooled_rime"].shape[2], prosody_dim=pros_dim, hidden=conv_dim, dropout=dropout)
    if arch == "attentive_conv":
        mel_dim = data["classical"]["seq_mel"].shape[-1] if use_mel else 0
        return AttentiveRimeNet(
            ba["seq"].shape[2], ba["seq"].shape[3], meta_dim=meta_dim,
            classical_dim=mel_dim, prosody_dim=pros_dim, conv_dim=conv_dim, dropout=dropout,
        )
    if arch == "transformer":
        return TransformerRimeNet(ba["seq"].shape[2], ba["seq"].shape[3], meta_dim=meta_dim, prosody_dim=pros_dim, d_model=conv_dim, dropout=dropout)
    if arch == "fusion":
        assert bb is not None
        mel_dim = data["classical"]["seq_mel"].shape[-1] if use_mel else 0
        return FusionAttentiveRimeNet(
            ba["seq"].shape[3], ba["seq"].shape[2],
            bb["seq"].shape[3], bb["seq"].shape[2],
            classical_dim=mel_dim, meta_dim=meta_dim, prosody_dim=pros_dim, conv_dim=conv_dim, dropout=dropout,
        )
    raise ValueError(arch)


def mine_delivery_pairs(
    recs: list[SyllableRecord],
    train_indices: np.ndarray,
    rime_emb: np.ndarray,
    prosody: np.ndarray,
    sim_thresh: float = 0.78,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Mine high-confidence audio-only rhyme pairs (including Taglish/bent vowels) within ±4 lines."""
    by_song: dict[str, list[int]] = {}
    for local_i, global_i in enumerate(train_indices):
        by_song.setdefault(recs[global_i].song_slug, []).append(local_i)

    pos_a, pos_b, weights = [], [], []
    cross_spell = 0
    for slug, locals_in_song in by_song.items():
        # Focus on word-ending syllables with audible prominence & decent alignment
        end_locs = [
            li for li in locals_in_song
            if recs[train_indices[li]].ends_word
            and recs[train_indices[li]].line_conf >= 0.40
            and recs[train_indices[li]].dur_sec >= 0.055
        ]
        if len(end_locs) < 4:
            continue
        E = rime_emb[end_locs]
        S = E @ E.T
        for a_k in range(len(end_locs)):
            gi = int(train_indices[end_locs[a_k]])
            ri = recs[gi]
            for b_k in range(a_k + 1, len(end_locs)):
                gj = int(train_indices[end_locs[b_k]])
                rj = recs[gj]
                line_gap = abs(ri.line_idx - rj.line_idx)
                if line_gap > 4:
                    continue
                if ri.word_text.lower() == rj.word_text.lower():
                    continue
                sim = float(S[a_k, b_k])
                # Slightly lower threshold for adjacent line ends (couplets!) where delivery rhyme prior is strong
                eff_thresh = sim_thresh - (0.06 if (ri.ends_line and rj.ends_line and line_gap <= 2) else 0.0)
                if sim >= eff_thresh:
                    # Extra weight for non-Tagalog / bent-spelling pairs where audio discovered the rhyme!
                    diff_spell = (ri.vowel_3 != rj.vowel_3) or (not ri.is_tagalog) or (not rj.is_tagalog)
                    if diff_spell:
                        cross_spell += 1
                    w = sim * (1.3 if diff_spell else 0.8)
                    pos_a.append(gi)
                    pos_b.append(gj)
                    weights.append(w)

    print(f"Mined {len(pos_a)} audio-delivery pairs ({cross_spell} cross-spelling / Taglish / bent-delivery pairs!)")
    return np.array(pos_a, dtype=np.int64), np.array(pos_b, dtype=np.int64), np.array(weights, dtype=np.float32)


def compute_anchor_trust_weights(
    recs: list[SyllableRecord],
    train_clean: np.ndarray,
    rime_emb: np.ndarray,
) -> dict[int, float]:
    """Compute per-anchor acoustic consistency weight in [0.25, 1.0].

    If a rapper bent a vowel so strongly that its acoustic embedding is far from its
    spelling class centroid, downweight it instead of forcing the model to memorize spelling!
    """
    by_class: dict[str, list[int]] = {}
    for loc, gi in enumerate(train_clean):
        by_class.setdefault(recs[gi].rime_label, []).append(loc)

    centroids: dict[str, np.ndarray] = {}
    for k, locs in by_class.items():
        if len(locs) >= 5:
            c = rime_emb[locs].mean(axis=0)
            centroids[k] = c / (np.linalg.norm(c) + 1e-8)

    trust: dict[int, float] = {}
    downweighted = 0
    for loc, gi in enumerate(train_clean):
        c = centroids.get(recs[gi].rime_label)
        if c is None:
            trust[int(gi)] = 1.0
            continue
        sim = float(rime_emb[loc] @ c)
        # Smooth sigmoid trust weight: sim < 0.25 -> downweighted to ~0.25 (bent/misaligned!)
        w = float(np.clip(0.25 + 0.75 * ((sim - 0.15) / 0.45), 0.25, 1.0))
        if w < 0.6:
            downweighted += 1
        trust[int(gi)] = w
    print(f"Anchor acoustic trust: {downweighted}/{len(train_clean)} ({downweighted/len(train_clean):.1%}) downweighted as bent/noisy delivery")
    return trust


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", type=Path, required=True, help="Path to best Stage-1 checkpoint")
    parser.add_argument("--out-name", type=str, default=None)
    parser.add_argument("--epochs", type=int, default=18)
    parser.add_argument("--lr", type=float, default=2.5e-4)
    parser.add_argument("--sim-thresh", type=float, default=0.78)
    args = parser.parse_args()

    seed_everything(77)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    cfg = ckpt["config"]
    backbones = [cfg["backbone_a"]] + ([cfg["backbone_b"]] if cfg.get("backbone_b") else [])
    data = load_cached_data(backbones)
    recs: list[SyllableRecord] = data["recs"]

    model = build_model_from_config(cfg, data).to(device)
    model.load_state_dict(ckpt["state_dict"])

    train_all = np.array([i for i, r in enumerate(recs) if r.split == "train"], dtype=np.int64)
    train_clean = np.array([i for i, r in enumerate(recs) if r.split == "train" and r.is_clean_anchor], dtype=np.int64)
    val_indices = np.array([i for i, r in enumerate(recs) if r.split == "val"], dtype=np.int64)
    test_indices = np.array([i for i, r in enumerate(recs) if r.split == "test"], dtype=np.int64)
    val_bench = build_split_benchmark([recs[i] for i in val_indices], seed=101)
    test_recs = [recs[i] for i in test_indices]
    test_bench = build_split_benchmark(test_recs, seed=202)

    arch = cfg["arch"]
    bb_a = cfg["backbone_a"]
    bb_b = cfg.get("backbone_b")
    use_mel = cfg.get("use_mel", True)

    # Step 1: Infer Stage-1 model on all train syllables
    tr_all_r, _, _ = infer_split(model, arch, data, train_all, bb_a, bb_b, use_mel, device)
    tr_clean_r, _, _ = infer_split(model, arch, data, train_clean, bb_a, bb_b, use_mel, device)

    pos_a, pos_b, pos_w = mine_delivery_pairs(
        recs, train_all, tr_all_r, data["classical"]["prosody"][train_all].numpy(), sim_thresh=args.sim_thresh
    )
    trust_map = compute_anchor_trust_weights(recs, train_clean, tr_clean_r)
    trust_tensor = torch.ones(len(recs), dtype=torch.float32)
    for gi, w in trust_map.items():
        trust_tensor[gi] = w

    # Baseline before self-training
    vr, vv, vo = infer_split(model, arch, data, val_indices, bb_a, bb_b, use_mel, device)
    base_vm = evaluate_embeddings(vr, val_bench, vowel_emb=vv, onset_emb=vo)
    print(f"Stage-1 baseline VAL: comp={base_vm['composite']:.4f} mAP={base_vm['verse_mAP']:.4f} R@3={base_vm['verse_R@3']:.4f}")

    # Step 2: Fine-tune with clean-trusted anchors + audio-mined delivery pair InfoNCE
    cl = data["classical"]
    ba = data["backbones"][bb_a]
    bb = data["backbones"][bb_b] if bb_b else None
    labels = data["labels"]

    sampler = RimeBalancedSampler(recs, train_clean.tolist(), batch_size=384, seed=77)
    steps_per_epoch = max(30, len(train_clean) // 384)
    rng = np.random.default_rng(77)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs, eta_min=args.lr * 0.05)
    scaler = torch.amp.GradScaler("cuda", enabled=(device == "cuda"))

    def forward_batch(idx: np.ndarray) -> dict[str, torch.Tensor]:
        pros = cl["prosody"][idx].to(device, non_blocking=True)
        if arch == "pooled_mlp":
            return model(
                ba["pooled_rime"][idx].to(device, non_blocking=True).float(),
                ba["pooled_vowel"][idx].to(device, non_blocking=True).float(),
                ba["pooled_onset"][idx].to(device, non_blocking=True).float(),
                pros,
            )
        if arch == "attentive_conv":
            mel = cl["seq_mel"][idx].to(device, non_blocking=True).float() if use_mel else None
            return model(
                ba["seq"][idx].to(device, non_blocking=True).float(),
                cl["span_meta"][idx].to(device, non_blocking=True),
                cl["mask"][idx].to(device, non_blocking=True),
                pros,
                classical=mel,
            )
        if arch == "transformer":
            return model(
                ba["seq"][idx].to(device, non_blocking=True).float(),
                cl["span_meta"][idx].to(device, non_blocking=True),
                cl["mask"][idx].to(device, non_blocking=True),
                pros,
            )
        assert bb is not None
        mel = cl["seq_mel"][idx].to(device, non_blocking=True).float() if use_mel else None
        return model(
            ba["seq"][idx].to(device, non_blocking=True).float(),
            bb["seq"][idx].to(device, non_blocking=True).float(),
            cl["span_meta"][idx].to(device, non_blocking=True),
            cl["mask"][idx].to(device, non_blocking=True),
            classical=mel,
            prosody=pros,
        )

    best_val = base_vm["composite"]
    best_metrics = base_vm
    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    for ep in range(1, args.epochs + 1):
        model.train()
        ep_loss = 0.0
        for batch_idx in sampler.iter_batches(steps_per_epoch):
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=(device == "cuda"), dtype=torch.float16):
                out = forward_batch(batch_idx)
                loss_anchor, _ = multi_task_rhyme_loss(
                    out,
                    labels["vowel3"][batch_idx].to(device, non_blocking=True),
                    labels["vowel5"][batch_idx].to(device, non_blocking=True),
                    labels["coda_fam"][batch_idx].to(device, non_blocking=True),
                    labels["coda_exact"][batch_idx].to(device, non_blocking=True),
                    labels["onset_id"][batch_idx].to(device, non_blocking=True),
                    labels["word_id"][batch_idx].to(device, non_blocking=True),
                    labels["artist_id"][batch_idx].to(device, non_blocking=True),
                    temp=cfg.get("temp", 0.09),
                    loss_mode=cfg.get("loss_mode", "hybrid"),
                    sample_weight=trust_tensor[batch_idx].to(device, non_blocking=True),
                )
                # Delivery-mined symmetric InfoNCE loss on 96 mined pairs per step
                if len(pos_a) >= 96:
                    pick = rng.integers(0, len(pos_a), size=96)
                    oa = forward_batch(pos_a[pick])["rime"]
                    ob = forward_batch(pos_b[pick])["rime"]
                    pw = torch.tensor(pos_w[pick], device=device)
                    logits_ab = (oa @ ob.T) / 0.10
                    tgt = torch.arange(len(pick), device=device)
                    l_del = 0.5 * (
                        (F.cross_entropy(logits_ab, tgt, reduction="none") * pw).mean()
                        + (F.cross_entropy(logits_ab.T, tgt, reduction="none") * pw).mean()
                    )
                    loss = loss_anchor + 0.20 * l_del
                else:
                    loss = loss_anchor
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.5)
            scaler.step(opt)
            scaler.update()
            ep_loss += float(loss.detach())
        sched.step()

        vr, vv, vo = infer_split(model, arch, data, val_indices, bb_a, bb_b, use_mel, device)
        vm = evaluate_embeddings(vr, val_bench, vowel_emb=vv, onset_emb=vo)
        if vm["composite"] > best_val:
            best_val = vm["composite"]
            best_metrics = vm
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        if ep == 1 or ep % 3 == 0 or vm["composite"] >= best_val:
            print(
                f"  [selftrain ep {ep:2d}/{args.epochs}] loss={ep_loss/steps_per_epoch:.4f} | "
                f"val_comp={vm['composite']:.4f} (best={best_val:.4f}) | mAP={vm['verse_mAP']:.4f} R@3={vm['verse_R@3']:.4f}"
            )

    model.load_state_dict(best_state)
    out_name = args.out_name or f"{cfg['name']}_selftrain"
    out_ckpt = CKPT_DIR / f"{out_name}.pt"
    new_cfg = {**cfg, "name": out_name, "self_trained": True}
    torch.save({"config": new_cfg, "state_dict": best_state, "val_metrics": best_metrics}, out_ckpt)

    tr, tv, to = infer_split(model, arch, data, test_indices, bb_a, bb_b, use_mel, device)
    tm = evaluate_embeddings(tr, test_bench, vowel_emb=tv, onset_emb=to)
    spots = spot_check_delivery_cases(test_recs, tr)
    print(
        f"\n--> SELF-TRAINED TEST ({out_name}): comp={tm['composite']:.4f} | mAP={tm['verse_mAP']:.4f} "
        f"R@3={tm['verse_R@3']:.4f} xspk={tm['auc_xspk_exact']:.4f} coda={tm['auc_hard_coda']:.4f} "
        f"tugma={tm['auc_tugma_slant']:.4f} diph={tm['auc_diph_guard']:.4f} homo={tm.get('homophone_auc',0):.4f} "
        f"| spots={sum(s['passed'] for s in spots)}/{len(spots)}"
    )
    for sp in spots:
        mark = "PASS" if sp["passed"] else "FAIL"
        print(f"    [{mark}] margin={sp['margin']:+.3f} | {sp['case']} | pos={sp['pos_sims']} neg={sp['neg_sims']}")
    print(f"Saved -> {out_ckpt}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
