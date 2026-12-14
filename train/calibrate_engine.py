"""Empirically calibrate cosine similarity thresholds on unseen `val` artists.

Finds optimal operating points (Precision / Recall / F1) for:
  1. Final-syllable rime matching (exact/tugma vs clashing coda/different vowel)
  2. Multi-syllable vowel continuation (same vowel vs different vowel)
  3. Spoken homophone detection (same onset + same rime vs diff onset + same rime)
  4. Spoken alliteration detection (same onset vs different onset)
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch
from sklearn.metrics import f1_score, precision_recall_fscore_support

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "train"))

from eval_benchmark import build_split_benchmark
from run_round2 import DualPathRimeNet, FusionPooledRimeNet, PooledResRimeNet, infer_r2
from self_train import build_model_from_config
from syllable_spans import SyllableRecord
from train_experiments import infer_split, load_cached_data


def load_any_checkpoint(ckpt_path: Path, data: dict[str, Any], device: str) -> tuple[torch.nn.Module, dict[str, Any], set[str] | None]:
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = ckpt["config"]
    arch = cfg["arch"]
    ba = data["backbones"]["mms_fa"]
    bb = data["backbones"].get("wavlm_base_plus")
    cl = data["classical"]

    if arch == "pooled_res":
        m = PooledResRimeNet(ba["pooled_rime"].shape[1], ba["pooled_rime"].shape[2], cl["prosody"].shape[-1])
        needs = set(cfg["needs"])
    elif arch in ("dualpath_conv", "dualpath_conv_pure", "dualpath_bigru_pure"):
        seq_type = "bigru" if "bigru" in arch else "conv"
        pure = "pure" in arch
        m = DualPathRimeNet(
            ba["pooled_rime"].shape[1], ba["seq"].shape[2], ba["pooled_rime"].shape[2],
            cl["seq_mel"].shape[-1], cl["span_meta"].shape[-1], cl["prosody"].shape[-1],
            seq_type=seq_type, pure_audio_seq=pure,
        )
        needs = set(cfg["needs"])
    elif arch == "fusion_pooled":
        assert bb is not None
        m = FusionPooledRimeNet(
            ba["pooled_rime"].shape[1], ba["pooled_rime"].shape[2],
            bb["pooled_rime"].shape[1], bb["pooled_rime"].shape[2],
            cl["prosody"].shape[-1],
        )
        needs = set(cfg["needs"])
    else:
        m = build_model_from_config(cfg, data)
        needs = None

    m.load_state_dict(ckpt["state_dict"])
    return m.to(device).eval(), cfg, needs


def best_threshold(pos: np.ndarray, neg: np.ndarray, grid: np.ndarray) -> dict[str, float]:
    y = np.concatenate([np.ones(len(pos)), np.zeros(len(neg))])
    s = np.concatenate([pos, neg])
    best = {"thresh": 0.5, "f1": 0.0, "prec": 0.0, "rec": 0.0}
    for t in grid:
        pred = (s >= t).astype(int)
        p, r, f1, _ = precision_recall_fscore_support(y, pred, average="binary", zero_division=0)
        if f1 > best["f1"]:
            best = {"thresh": round(float(t), 3), "f1": round(float(f1), 4), "prec": round(float(p), 4), "rec": round(float(r), 4)}
    return best


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", type=Path, required=True)
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    cfg = ckpt["config"]
    bbs = [cfg["backbone_a"]] + ([cfg["backbone_b"]] if cfg.get("backbone_b") else [])
    data = load_cached_data(bbs)
    recs: list[SyllableRecord] = data["recs"]

    model, cfg, needs = load_any_checkpoint(args.ckpt, data, device)
    val_idx = np.array([i for i, r in enumerate(recs) if r.split == "val"], dtype=np.int64)
    val_bench = build_split_benchmark([recs[i] for i in val_idx], seed=101)

    if needs is not None:
        vr, vv, vo = infer_r2(model, needs, data, val_idx, device)
    else:
        vr, vv, vo = infer_split(model, cfg["arch"], data, val_idx, cfg["backbone_a"], cfg.get("backbone_b"), cfg.get("use_mel", True), device)

    def cos(e, k):
        a, b = val_bench[k]
        return (e[a] * e[b]).sum(axis=-1)

    grid = np.linspace(0.25, 0.90, 66)

    # 1. Exact rime vs random + hard coda negatives
    p_exact = cos(vr, "pos_xspk")
    p_tugma = cos(vr, "pos_tugma")
    n_rand = cos(vr, "neg_rand")
    n_coda = cos(vr, "neg_coda")
    n_mixed = np.concatenate([n_rand[: len(n_rand) // 2], n_coda[: len(n_coda) // 2]])

    # 2. Vowel continuation
    v_pos = cos(vv, "pos_xspk")
    v_neg = np.concatenate([cos(vv, "neg_rand")[:3000], cos(vv, "diph_neg")[:1500]])

    # 3. Homophone (rime + onset combined)
    h_pos = 0.5 * cos(vr, "pos_homophone") + 0.5 * cos(vo, "pos_homophone")
    h_neg = 0.5 * cos(vr, "pos_xspk") + 0.5 * cos(vo, "pos_xspk")

    # 4. Onset (alliteration)
    o_pos = cos(vo, "pos_same_onset")
    o_neg = cos(vo, "pos_xspk")

    report = {
        "model": cfg["name"],
        "rime_exact_vs_mixed": best_threshold(p_exact, n_mixed, grid),
        "rime_tugma_vs_mixed": best_threshold(p_tugma, n_mixed, grid),
        "rime_exact_percentiles": {
            "p10": round(float(np.percentile(p_exact, 10)), 3),
            "p25": round(float(np.percentile(p_exact, 25)), 3),
            "p50": round(float(np.percentile(p_exact, 50)), 3),
        },
        "rime_coda_neg_percentiles": {
            "p50": round(float(np.percentile(n_coda, 50)), 3),
            "p75": round(float(np.percentile(n_coda, 75)), 3),
            "p90": round(float(np.percentile(n_coda, 90)), 3),
        },
        "rime_rand_neg_percentiles": {
            "p50": round(float(np.percentile(n_rand, 50)), 3),
            "p90": round(float(np.percentile(n_rand, 90)), 3),
            "p95": round(float(np.percentile(n_rand, 95)), 3),
        },
        "vowel_continuation": best_threshold(v_pos, v_neg, grid),
        "homophone_combined": best_threshold(h_pos, h_neg, grid),
        "alliteration_onset": best_threshold(o_pos, o_neg, grid),
    }
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
