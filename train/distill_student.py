"""Stage 3: Cross-Backbone Knowledge Distillation (Fusion Teacher -> Zero-Overhead MMS Student).

Why?
  - A multi-backbone teacher (MMS_FA + WavLM-Base-Plus + Mel) hears both multilingual
    phonetics AND noisy/music-robust speech features.
  - At production inference time in `align_lyrics.py`, `MMS_FA` is ALREADY loaded and
    running for forced alignment! Adding WavLM would require downloading 360 MB extra
    and running a second transformer per song.
  - By distilling the Fusion teacher's (z_rime, z_vowel, z_onset) embeddings into a
    single-backbone `MMS_FA + Mel` student across ALL 24,529 training syllables
    (including non-Tagalog / English / slang / bent-delivery syllables where no text
    label exists!), we test if we can capture Fusion accuracy at ZERO extra inference cost!
"""

from __future__ import annotations

import argparse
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
from models import AttentiveRimeNet, multi_task_rhyme_loss
from self_train import build_model_from_config
from syllable_spans import SyllableRecord
from train_experiments import (
    CKPT_DIR,
    RimeBalancedSampler,
    infer_split,
    load_cached_data,
    seed_everything,
)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--teacher", type=Path, required=True, help="Fusion teacher checkpoint")
    parser.add_argument("--student-init", type=Path, default=None, help="Optional MMS student init checkpoint")
    parser.add_argument("--out-name", type=str, default="exp09_mms_mel_distilled")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--lr", type=float, default=6e-4)
    parser.add_argument("--distill-weight", type=float, default=2.5)
    args = parser.parse_args()

    seed_everything(99)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    t_ckpt = torch.load(args.teacher, map_location="cpu", weights_only=False)
    t_cfg = t_ckpt["config"]
    backbones = [t_cfg["backbone_a"]] + ([t_cfg["backbone_b"]] if t_cfg.get("backbone_b") else [])
    data = load_cached_data(backbones)
    recs: list[SyllableRecord] = data["recs"]

    teacher = build_model_from_config(t_cfg, data).to(device)
    teacher.load_state_dict(t_ckpt["state_dict"])
    teacher.eval()

    train_all = np.array([i for i, r in enumerate(recs) if r.split == "train"], dtype=np.int64)
    train_clean = np.array([i for i, r in enumerate(recs) if r.split == "train" and r.is_clean_anchor], dtype=np.int64)
    val_indices = np.array([i for i, r in enumerate(recs) if r.split == "val"], dtype=np.int64)
    test_indices = np.array([i for i, r in enumerate(recs) if r.split == "test"], dtype=np.int64)
    val_bench = build_split_benchmark([recs[i] for i in val_indices], seed=101)
    test_recs = [recs[i] for i in test_indices]
    test_bench = build_split_benchmark(test_recs, seed=202)

    print("Precomputing Fusion teacher targets across ALL train syllables (including Taglish/slang/bent)...")
    tr_r, tr_v, tr_o = infer_split(
        teacher, t_cfg["arch"], data, train_all, t_cfg["backbone_a"], t_cfg.get("backbone_b"),
        t_cfg.get("use_mel", True), device,
    )
    # Full-corpus indexed teacher tensors on CPU
    n = len(recs)
    t_rime = torch.zeros((n, tr_r.shape[-1]), dtype=torch.float32)
    t_vowel = torch.zeros((n, tr_v.shape[-1]), dtype=torch.float32)
    t_onset = torch.zeros((n, tr_o.shape[-1]), dtype=torch.float32)
    t_rime[train_all] = torch.from_numpy(tr_r)
    t_vowel[train_all] = torch.from_numpy(tr_v)
    t_onset[train_all] = torch.from_numpy(tr_o)
    del teacher
    if device == "cuda":
        torch.cuda.empty_cache()

    cl = data["classical"]
    ba = data["backbones"]["mms_fa"]
    labels = data["labels"]

    student = AttentiveRimeNet(
        ba["seq"].shape[2],
        ba["seq"].shape[3],
        meta_dim=cl["span_meta"].shape[-1],
        classical_dim=cl["seq_mel"].shape[-1],
        prosody_dim=cl["prosody"].shape[-1],
        conv_dim=256,
        dropout=0.15,
    ).to(device)
    if args.student_init and args.student_init.exists():
        s_ckpt = torch.load(args.student_init, map_location="cpu", weights_only=False)
        student.load_state_dict(s_ckpt["state_dict"])
        print(f"Initialized student from {args.student_init}")

    sampler = RimeBalancedSampler(recs, train_clean.tolist(), batch_size=384, seed=99)
    steps_per_epoch = max(35, len(train_clean) // 384)
    rng = np.random.default_rng(99)

    opt = torch.optim.AdamW(student.parameters(), lr=args.lr, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs, eta_min=args.lr * 0.05)
    scaler = torch.amp.GradScaler("cuda", enabled=(device == "cuda"))

    best_val = -1.0
    best_metrics: dict[str, Any] = {}
    best_state: dict[str, Any] | None = None
    t0 = time.perf_counter()

    for ep in range(1, args.epochs + 1):
        student.train()
        ep_loss = 0.0
        for batch_idx in sampler.iter_batches(steps_per_epoch):
            # Mix 384 clean anchors + 128 ALL-train (including English/slang/bent) for pure distillation!
            unlabeled = rng.choice(train_all, size=128, replace=False)
            both = np.concatenate([batch_idx, unlabeled])
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=(device == "cuda"), dtype=torch.float16):
                out = student(
                    ba["seq"][both].to(device, non_blocking=True).float(),
                    cl["span_meta"][both].to(device, non_blocking=True),
                    cl["mask"][both].to(device, non_blocking=True),
                    cl["prosody"][both].to(device, non_blocking=True),
                    classical=cl["seq_mel"][both].to(device, non_blocking=True).float(),
                )
                n_clean = len(batch_idx)
                clean_out = {k: v[:n_clean] for k, v in out.items()}
                l_task, _ = multi_task_rhyme_loss(
                    clean_out,
                    labels["vowel3"][batch_idx].to(device, non_blocking=True),
                    labels["vowel5"][batch_idx].to(device, non_blocking=True),
                    labels["coda_fam"][batch_idx].to(device, non_blocking=True),
                    labels["coda_exact"][batch_idx].to(device, non_blocking=True),
                    labels["onset_id"][batch_idx].to(device, non_blocking=True),
                    labels["word_id"][batch_idx].to(device, non_blocking=True),
                    labels["artist_id"][batch_idx].to(device, non_blocking=True),
                    loss_mode="hybrid",
                )
                # Embedding cosine distillation + relational similarity-matrix distillation!
                tr_b = t_rime[both].to(device, non_blocking=True)
                tv_b = t_vowel[both].to(device, non_blocking=True)
                to_b = t_onset[both].to(device, non_blocking=True)
                l_cos = (
                    (1.0 - (out["rime"] * tr_b).sum(dim=-1)).mean()
                    + 0.4 * (1.0 - (out["vowel"] * tv_b).sum(dim=-1)).mean()
                    + 0.4 * (1.0 - (out["onset"] * to_b).sum(dim=-1)).mean()
                )
                # Relational geometry preservation across the whole batch (including non-Tagalog!)
                s_mat = out["rime"] @ out["rime"].T
                t_mat = tr_b @ tr_b.T
                l_rel = F.mse_loss(s_mat, t_mat)
                loss = l_task + args.distill_weight * (l_cos + 2.0 * l_rel)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(student.parameters(), 2.0)
            scaler.step(opt)
            scaler.update()
            ep_loss += float(loss.detach())
        sched.step()

        vr, vv, vo = infer_split(student, "attentive_conv", data, val_indices, "mms_fa", None, True, device)
        vm = evaluate_embeddings(vr, val_bench, vowel_emb=vv, onset_emb=vo)
        if vm["composite"] > best_val:
            best_val = vm["composite"]
            best_metrics = vm
            best_state = {k: v.detach().cpu().clone() for k, v in student.state_dict().items()}
        if ep == 1 or ep % 5 == 0 or vm["composite"] >= best_val:
            print(
                f"  [distill ep {ep:2d}/{args.epochs}] loss={ep_loss/steps_per_epoch:.4f} | "
                f"val_comp={vm['composite']:.4f} (best={best_val:.4f}) | mAP={vm['verse_mAP']:.4f} R@3={vm['verse_R@3']:.4f} "
                f"coda={vm['auc_hard_coda']:.4f} homo={vm.get('homophone_auc',0):.4f}"
            )

    assert best_state is not None
    student.load_state_dict(best_state)
    out_ckpt = CKPT_DIR / f"{args.out_name}.pt"
    cfg = {
        "name": args.out_name,
        "arch": "attentive_conv",
        "backbone_a": "mms_fa",
        "backbone_b": None,
        "use_mel": True,
        "loss_mode": "distilled",
        "conv_dim": 256,
        "dropout": 0.15,
        "layer_ids_a": ba["layer_ids"],
        "seq_layer_ids_a": ba["seq_layer_ids"],
        "prosody_dim": cl["prosody"].shape[-1],
        "meta_dim": cl["span_meta"].shape[-1],
        "distilled_from": t_cfg["name"],
    }
    torch.save({"config": cfg, "state_dict": best_state, "val_metrics": best_metrics}, out_ckpt)

    tr, tv, to = infer_split(student, "attentive_conv", data, test_indices, "mms_fa", None, True, device)
    tm = evaluate_embeddings(tr, test_bench, vowel_emb=tv, onset_emb=to)
    spots = spot_check_delivery_cases(test_recs, tr)
    print(
        f"\n--> DISTILLED STUDENT TEST ({time.perf_counter()-t0:.1f}s): comp={tm['composite']:.4f} | "
        f"mAP={tm['verse_mAP']:.4f} R@3={tm['verse_R@3']:.4f} xspk={tm['auc_xspk_exact']:.4f} "
        f"coda={tm['auc_hard_coda']:.4f} tugma={tm['auc_tugma_slant']:.4f} diph={tm['auc_diph_guard']:.4f} "
        f"homo={tm.get('homophone_auc',0):.4f} | spots={sum(s['passed'] for s in spots)}/{len(spots)}"
    )
    for sp in spots:
        mark = "PASS" if sp["passed"] else "FAIL"
        print(f"    [{mark}] margin={sp['margin']:+.3f} | {sp['case']} | pos={sp['pos_sims']} neg={sp['neg_sims']}")
    print(f"Saved -> {out_ckpt}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
