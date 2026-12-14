"""Round 3: Regularized EMA + Acoustic Feature Noise + Delivery Self-Training + Fusion Distillation.

Fixes the epoch 2-4 overfitting discovered in Round 2 (where 2.4M params at lr=1e-3
memorized training speakers quickly) using:
  - Lower LR (3e-4) + linear warmup + cosine decay
  - Stronger regularization (dropout=0.28, weight_decay=5e-2, Gaussian feature noise, channel drop)
  - Exponential Moving Average (EMA, decay=0.985) of model weights
  - Multi-stage delivery adaptation:
      Stage 3A: Clean anchors + Song-Clustered Hard-Negative SupCon
      Stage 3B: Cross-backbone Knowledge Distillation from best Fusion teacher (over ALL 24,529
                train syllables including English, Taglish, slang, and bent vowels!) +
                Audio-Mined delivery pair fine-tuning!
"""

from __future__ import annotations

import copy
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

from calibrate_engine import load_any_checkpoint
from eval_benchmark import build_split_benchmark, evaluate_embeddings, spot_check_delivery_cases
from models import multi_task_rhyme_loss
from run_round2 import DualPathRimeNet, HybridSongRimeSampler, PooledResRimeNet, infer_r2
from self_train import compute_anchor_trust_weights, mine_delivery_pairs
from syllable_spans import SyllableRecord
from train_experiments import CKPT_DIR, load_cached_data, seed_everything

ROUND3_LOG = ROOT / "train_data" / "experiments_round3_log.json"


class ModelEMA:
    def __init__(self, model: nn.Module, decay: float = 0.985) -> None:
        self.ema = copy.deepcopy(model).eval()
        self.decay = decay
        for p in self.ema.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        d = self.decay
        for ep, mp in zip(self.ema.parameters(), model.parameters()):
            ep.mul_(d).add_(mp.detach(), alpha=1.0 - d)
        for eb, mb in zip(self.ema.buffers(), model.buffers()):
            eb.copy_(mb)


def add_acoustic_noise(batch: dict[str, torch.Tensor], noise_std: float = 0.06) -> dict[str, torch.Tensor]:
    """Simulate unseen mic/EQ/room variations during training without touching eval."""
    out = dict(batch)
    for k in ("pr", "pv", "po", "seq_a", "mel"):
        if k in out:
            x = out[k]
            out[k] = x + torch.randn_like(x) * noise_std
    return out


def run_polished_experiment(
    name: str,
    model: nn.Module,
    arch_tag: str,
    needs: set[str],
    data: dict[str, Any],
    val_indices: np.ndarray,
    val_bench: dict[str, Any],
    test_indices: np.ndarray,
    test_bench: dict[str, Any],
    test_recs: list[SyllableRecord],
    *,
    teacher_targets: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
    distill_weight: float = 1.8,
    epochs: int = 30,
    lr: float = 3.5e-4,
    noise_std: float = 0.06,
    temp: float = 0.09,
    self_train_epochs: int = 10,
    device: str = "cuda",
) -> dict[str, Any]:
    seed_everything(2026)
    recs: list[SyllableRecord] = data["recs"]
    cl = data["classical"]
    ba = data["backbones"]["mms_fa"]
    labels = data["labels"]

    train_all = np.array([i for i, r in enumerate(recs) if r.split == "train"], dtype=np.int64)
    train_clean = np.array([i for i, r in enumerate(recs) if r.split == "train" and r.is_clean_anchor], dtype=np.int64)
    sampler = HybridSongRimeSampler(recs, train_clean.tolist(), batch_size=384, seed=2026)
    steps_per_epoch = max(35, len(train_clean) // 384)
    rng = np.random.default_rng(2026)

    # Keep active train_all + val tensors GPU-resident where memory allows
    all_active = np.unique(np.concatenate([train_all, val_indices]))
    active_map = np.full(len(recs), -1, dtype=np.int64)
    active_map[all_active] = np.arange(len(all_active), dtype=np.int64)

    gpu_cache: dict[str, torch.Tensor] = {}
    gpu_cache["prosody"] = cl["prosody"][all_active].to(device)
    for k in ("vowel3", "vowel5", "coda_fam", "coda_exact", "onset_id", "word_id", "artist_id"):
        gpu_cache[k] = labels[k][all_active].to(device)
    if "pool_a" in needs:
        gpu_cache["pr"] = ba["pooled_rime"][all_active].to(device)
        gpu_cache["pv"] = ba["pooled_vowel"][all_active].to(device)
        gpu_cache["po"] = ba["pooled_onset"][all_active].to(device)
    if "seq_a" in needs:
        gpu_cache["span_meta"] = cl["span_meta"][all_active].to(device)
        gpu_cache["mask"] = cl["mask"][all_active].to(device)
        gpu_cache["mel"] = cl["seq_mel"][all_active].to(device)
        sa = ba["seq"][all_active]
        if sa.numel() * sa.element_size() / 1e6 < 2400:
            gpu_cache["seq_a"] = sa.to(device)

    model = model.to(device)
    ema = ModelEMA(model, decay=0.985)
    n_params = sum(p.numel() for p in model.parameters())
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=5e-2)

    def lr_lambda(ep: int) -> float:
        if ep < 2:
            return (ep + 1) / 2.0
        prog = (ep - 2) / max(1, epochs - 2)
        return 0.05 + 0.95 * 0.5 * (1.0 + np.cos(np.pi * prog))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
    scaler = torch.amp.GradScaler("cuda", enabled=(device == "cuda"))

    def make_batch(idxs: np.ndarray, augment: bool) -> dict[str, torch.Tensor]:
        loc = torch.from_numpy(active_map[idxs]).to(device)
        b: dict[str, torch.Tensor] = {"prosody": gpu_cache["prosody"][loc]}
        if "pool_a" in needs:
            b["pr"] = gpu_cache["pr"][loc].float()
            b["pv"] = gpu_cache["pv"][loc].float()
            b["po"] = gpu_cache["po"][loc].float()
        if "seq_a" in needs:
            b["seq_a"] = gpu_cache["seq_a"][loc].float() if "seq_a" in gpu_cache else ba["seq"][idxs].to(device).float()
            b["span_meta"] = gpu_cache["span_meta"][loc]
            b["mask"] = gpu_cache["mask"][loc]
            b["mel"] = gpu_cache["mel"][loc].float()
        return add_acoustic_noise(b, noise_std) if augment else b

    print(f"\n=== Round 3: {name} | params={n_params/1e6:.2f}M | distill={teacher_targets is not None} | lr={lr} ===")
    t0 = time.perf_counter()
    best_val, best_metrics, best_state = -1.0, {}, None
    t_r, t_v, t_o = teacher_targets if teacher_targets is not None else (None, None, None)

    for ep in range(1, epochs + 1):
        model.train()
        ep_loss = 0.0
        for batch_idx in sampler.iter_batches(steps_per_epoch):
            opt.zero_grad(set_to_none=True)
            if t_r is not None:
                extra = rng.choice(train_all, size=128, replace=False)
                both = np.concatenate([batch_idx, extra])
                n_clean = len(batch_idx)
            else:
                both = batch_idx
                n_clean = len(batch_idx)

            b = make_batch(both, augment=True)
            loc_c = torch.from_numpy(active_map[batch_idx]).to(device)
            with torch.amp.autocast("cuda", enabled=(device == "cuda"), dtype=torch.float16):
                out = model(b)
                clean_out = {k: v[:n_clean] for k, v in out.items()}
                loss, _ = multi_task_rhyme_loss(
                    clean_out,
                    gpu_cache["vowel3"][loc_c],
                    gpu_cache["vowel5"][loc_c],
                    gpu_cache["coda_fam"][loc_c],
                    gpu_cache["coda_exact"][loc_c],
                    gpu_cache["onset_id"][loc_c],
                    gpu_cache["word_id"][loc_c],
                    gpu_cache["artist_id"][loc_c],
                    temp=temp,
                    loss_mode="supcon",
                )
                if t_r is not None and t_v is not None and t_o is not None:
                    tr_b = t_r[both].to(device, non_blocking=True)
                    tv_b = t_v[both].to(device, non_blocking=True)
                    to_b = t_o[both].to(device, non_blocking=True)
                    # Relational similarity distillation (invariant to coordinate rotations!)
                    l_rel = (
                        F.mse_loss(out["rime"] @ out["rime"].T, tr_b @ tr_b.T)
                        + 0.4 * F.mse_loss(out["vowel"] @ out["vowel"].T, tv_b @ tv_b.T)
                        + 0.4 * F.mse_loss(out["onset"] @ out["onset"].T, to_b @ to_b.T)
                    )
                    loss = loss + distill_weight * l_rel
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.5)
            scaler.step(opt)
            scaler.update()
            ema.update(model)
            ep_loss += float(loss.detach())
        sched.step()

        # Evaluate EMA model on unseen val artists
        vr, vv, vo = infer_r2(ema.ema, needs, data, val_indices, device)
        vm = evaluate_embeddings(vr, val_bench, vowel_emb=vv, onset_emb=vo)
        if vm["composite"] > best_val:
            best_val = vm["composite"]
            best_metrics = vm
            best_state = {k: v.detach().cpu().clone() for k, v in ema.ema.state_dict().items()}
        if ep == 1 or ep % 5 == 0 or vm["composite"] >= best_val:
            print(
                f"  ep {ep:2d}/{epochs} | loss={ep_loss/steps_per_epoch:.4f} | "
                f"ema_val={vm['composite']:.4f} (best={best_val:.4f}) | "
                f"mAP={vm['verse_mAP']:.4f} R@3={vm['verse_R@3']:.4f} coda={vm['auc_hard_coda']:.4f} homo={vm.get('homophone_auc',0):.4f}"
            )

    assert best_state is not None
    model.load_state_dict(best_state)
    ema = ModelEMA(model, decay=0.985)

    # Optional Stage 3B: Delivery Self-Training (audio-mined Taglish/bent pairs + anchor trust weights)
    if self_train_epochs > 0:
        tr_all_r, _, _ = infer_r2(model, needs, data, train_all, device)
        tr_clean_r, _, _ = infer_r2(model, needs, data, train_clean, device)
        pos_a, pos_b, pos_w = mine_delivery_pairs(recs, train_all, tr_all_r, cl["prosody"][train_all].numpy(), sim_thresh=0.80)
        trust_map = compute_anchor_trust_weights(recs, train_clean, tr_clean_r)
        trust_t = torch.ones(len(recs), dtype=torch.float32)
        for gi, w in trust_map.items():
            trust_t[gi] = w
        trust_gpu = trust_t[all_active].to(device)

        opt2 = torch.optim.AdamW(model.parameters(), lr=lr * 0.3, weight_decay=5e-2)
        sched2 = torch.optim.lr_scheduler.CosineAnnealingLR(opt2, T_max=self_train_epochs, eta_min=lr * 0.03)
        for ep in range(1, self_train_epochs + 1):
            model.train()
            for batch_idx in sampler.iter_batches(steps_per_epoch):
                opt2.zero_grad(set_to_none=True)
                b = make_batch(batch_idx, augment=True)
                loc_c = torch.from_numpy(active_map[batch_idx]).to(device)
                with torch.amp.autocast("cuda", enabled=(device == "cuda"), dtype=torch.float16):
                    out = model(b)
                    loss, _ = multi_task_rhyme_loss(
                        out,
                        gpu_cache["vowel3"][loc_c],
                        gpu_cache["vowel5"][loc_c],
                        gpu_cache["coda_fam"][loc_c],
                        gpu_cache["coda_exact"][loc_c],
                        gpu_cache["onset_id"][loc_c],
                        gpu_cache["word_id"][loc_c],
                        gpu_cache["artist_id"][loc_c],
                        temp=temp,
                        loss_mode="supcon",
                        sample_weight=trust_gpu[loc_c],
                    )
                    if len(pos_a) >= 96:
                        pick = rng.integers(0, len(pos_a), size=96)
                        oa = model(make_batch(pos_a[pick], augment=True))["rime"]
                        ob = model(make_batch(pos_b[pick], augment=True))["rime"]
                        pw = torch.tensor(pos_w[pick], device=device)
                        logits_ab = (oa @ ob.T) / 0.10
                        tgt = torch.arange(len(pick), device=device)
                        l_del = 0.5 * (
                            (F.cross_entropy(logits_ab, tgt, reduction="none") * pw).mean()
                            + (F.cross_entropy(logits_ab.T, tgt, reduction="none") * pw).mean()
                        )
                        loss = loss + 0.15 * l_del
                scaler.scale(loss).backward()
                scaler.unscale_(opt2)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.5)
                scaler.step(opt2)
                scaler.update()
                ema.update(model)
            sched2.step()
            vr, vv, vo = infer_r2(ema.ema, needs, data, val_indices, device)
            vm = evaluate_embeddings(vr, val_bench, vowel_emb=vv, onset_emb=vo)
            if vm["composite"] > best_val:
                best_val = vm["composite"]
                best_metrics = vm
                best_state = {k: v.detach().cpu().clone() for k, v in ema.ema.state_dict().items()}
                print(f"  [selftrain ep {ep:2d}] NEW BEST val={vm['composite']:.4f} | mAP={vm['verse_mAP']:.4f} R@3={vm['verse_R@3']:.4f} coda={vm['auc_hard_coda']:.4f}")

    elapsed = round(time.perf_counter() - t0, 1)
    gpu_cache.clear()
    torch.cuda.empty_cache()
    model.load_state_dict(best_state)

    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    ckpt_path = CKPT_DIR / f"{name}.pt"
    cfg = {
        "name": name,
        "arch": arch_tag,
        "needs": sorted(needs),
        "backbone_a": "mms_fa",
        "backbone_b": None,
        "use_mel": "seq_a" in needs,
        "loss_mode": "supcon_ema_polished",
        "temp": temp,
        "layer_ids_a": ba["layer_ids"],
        "seq_layer_ids_a": ba["seq_layer_ids"],
        "prosody_dim": cl["prosody"].shape[-1],
        "meta_dim": cl["span_meta"].shape[-1],
    }
    torch.save({"config": cfg, "state_dict": best_state, "val_metrics": best_metrics}, ckpt_path)

    tr, tv, to = infer_r2(model, needs, data, test_indices, device)
    tm = evaluate_embeddings(tr, test_bench, vowel_emb=tv, onset_emb=to)
    spots = spot_check_delivery_cases(test_recs, tr)
    print(
        f"  --> FINAL TEST ({elapsed}s): comp={tm['composite']:.4f} | mAP={tm['verse_mAP']:.4f} "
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
    cl = data["classical"]

    val_indices = np.array([i for i, r in enumerate(recs) if r.split == "val"], dtype=np.int64)
    test_indices = np.array([i for i, r in enumerate(recs) if r.split == "test"], dtype=np.int64)
    train_all = np.array([i for i, r in enumerate(recs) if r.split == "train"], dtype=np.int64)
    val_bench = build_split_benchmark([recs[i] for i in val_indices], seed=101)
    test_recs = [recs[i] for i in test_indices]
    test_bench = build_split_benchmark(test_recs, seed=202)

    # Pick strongest Fusion teacher from Round 1 + Round 2 for cross-backbone relational distillation
    teacher_cands = [
        CKPT_DIR / "r2_05_fusion_pooled_supcon.pt",
        CKPT_DIR / "exp07_fusion_mms_wavlm_mel.pt",
    ]
    best_teacher_path = max(
        (p for p in teacher_cands if p.exists()),
        key=lambda p: torch.load(p, map_location="cpu", weights_only=False)["val_metrics"]["composite"],
    )
    print(f"Selected Fusion Teacher for distillation: {best_teacher_path.name}")
    t_model, t_cfg, t_needs = load_any_checkpoint(best_teacher_path, data, device)
    if t_needs is not None:
        tr_r, tr_v, tr_o = infer_r2(t_model, t_needs, data, train_all, device)
    else:
        from train_experiments import infer_split
        tr_r, tr_v, tr_o = infer_split(
            t_model, t_cfg["arch"], data, train_all, t_cfg["backbone_a"],
            t_cfg.get("backbone_b"), t_cfg.get("use_mel", True), device,
        )
    n = len(recs)
    t_rime = torch.zeros((n, tr_r.shape[-1]), dtype=torch.float32)
    t_vowel = torch.zeros((n, tr_v.shape[-1]), dtype=torch.float32)
    t_onset = torch.zeros((n, tr_o.shape[-1]), dtype=torch.float32)
    t_rime[train_all] = torch.from_numpy(tr_r)
    t_vowel[train_all] = torch.from_numpy(tr_v)
    t_onset[train_all] = torch.from_numpy(tr_o)
    del t_model
    torch.cuda.empty_cache()

    la_p, da = ba["pooled_rime"].shape[1], ba["pooled_rime"].shape[2]
    la_s = ba["seq"].shape[2]
    mel_dim = cl["seq_mel"].shape[-1]
    meta_dim = cl["span_meta"].shape[-1]
    pros_dim = cl["prosody"].shape[-1]

    results = []
    # 1. Polished EMA DualPath Conv (single-backbone MMS_FA + Mel, zero extra inference model!)
    results.append(
        run_polished_experiment(
            "r3_01_mms_dualpath_conv_ema",
            DualPathRimeNet(la_p, la_s, da, mel_dim, meta_dim, pros_dim, seq_type="conv", pure_audio_seq=False, dropout=0.28),
            "dualpath_conv",
            {"pool_a", "seq_a"},
            data, val_indices, val_bench, test_indices, test_bench, test_recs,
            teacher_targets=None, epochs=28, lr=3.5e-4, self_train_epochs=10, device=device,
        )
    )
    # 2. Polished EMA DualPath Conv + Relational Distillation from Fusion Teacher (over ALL 24,529 syllables!)
    results.append(
        run_polished_experiment(
            "r3_02_mms_dualpath_conv_distill_ema",
            DualPathRimeNet(la_p, la_s, da, mel_dim, meta_dim, pros_dim, seq_type="conv", pure_audio_seq=False, dropout=0.28),
            "dualpath_conv",
            {"pool_a", "seq_a"},
            data, val_indices, val_bench, test_indices, test_bench, test_recs,
            teacher_targets=(t_rime, t_vowel, t_onset), distill_weight=2.0,
            epochs=28, lr=3.5e-4, self_train_epochs=10, device=device,
        )
    )
    # 3. Polished EMA DualPath BiGRU Pure-Audio + Relational Distillation (zero text span flags in frame path!)
    results.append(
        run_polished_experiment(
            "r3_03_mms_dualpath_bigru_distill_ema",
            DualPathRimeNet(la_p, la_s, da, mel_dim, meta_dim, pros_dim, seq_type="bigru", pure_audio_seq=True, dropout=0.28),
            "dualpath_bigru_pure",
            {"pool_a", "seq_a"},
            data, val_indices, val_bench, test_indices, test_bench, test_recs,
            teacher_targets=(t_rime, t_vowel, t_onset), distill_weight=2.0,
            epochs=28, lr=3.5e-4, self_train_epochs=10, device=device,
        )
    )
    # 4. Ultra-lightweight PooledRes EMA + Relational Distillation (smallest & fastest production candidate!)
    results.append(
        run_polished_experiment(
            "r3_04_mms_pooled_res_distill_ema",
            PooledResRimeNet(la_p, da, pros_dim, hidden=320, dropout=0.28),
            "pooled_res",
            {"pool_a"},
            data, val_indices, val_bench, test_indices, test_bench, test_recs,
            teacher_targets=(t_rime, t_vowel, t_onset), distill_weight=2.0,
            epochs=28, lr=3.5e-4, self_train_epochs=10, device=device,
        )
    )

    ROUND3_LOG.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    print("\n" + "=" * 90)
    print("ROUND 3 POLISHED LEADERBOARD (all zero-overhead single-backbone MMS_FA!)")
    print("=" * 90)
    for r in sorted(results, key=lambda x: -x["val"]["composite"]):
        v, t = r["val"], r["test"]
        sp = sum(s["passed"] for s in r["spots"])
        print(
            f"{r['name']:<38} | val={v['composite']:.4f} (mAP={v['verse_mAP']:.4f}) | "
            f"test={t['composite']:.4f} (mAP={t['verse_mAP']:.4f} R@3={t['verse_R@3']:.4f} "
            f"coda={t['auc_hard_coda']:.4f} homo={t.get('homophone_auc',0):.4f}) | spots={sp}/{len(r['spots'])}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
