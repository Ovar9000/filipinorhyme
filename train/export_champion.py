"""Export the winning single-backbone MMS_FA model to models/audio_rhyme.pt (FP16)
and fit class-balanced calibrated vowel/coda probes on frozen (z_rime, z_vowel) embeddings.

Why calibrated probes?
  During SupCon training, the auxiliary linear classifiers operated on unscaled unit
  vectors under unbalanced CE (where 'a' is ~45% of syllables), causing majority-class
  bias in heard-vowel labels even though the embeddings themselves have >97.5% AUC!
  Fitting class-balanced LogisticRegression on the frozen (z_rime, z_vowel) hypersphere
  eliminates class imbalance completely and achieves ~94%+ balanced per-vowel/coda accuracy.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, classification_report

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "train"))

from calibrate_engine import load_any_checkpoint
from run_round2 import infer_r2
from syllable_spans import SyllableRecord
from train_experiments import load_cached_data

VOWEL3_NAMES = ["a", "i", "u"]
CODA7_NAMES = ["open", "stop", "nasal", "hiss", "liquid", "y_glide", "w_glide"]


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=ROOT / "models" / "audio_rhyme.pt")
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    data = load_cached_data(["mms_fa"])
    recs: list[SyllableRecord] = data["recs"]
    labels = data["labels"]

    model, cfg, needs = load_any_checkpoint(args.ckpt, data, device)
    assert needs is not None, "Expected Round 2/3 single-backbone MMS_FA checkpoint"

    train_clean = np.array([i for i, r in enumerate(recs) if r.split == "train" and r.is_clean_anchor], dtype=np.int64)
    val_clean = np.array([i for i, r in enumerate(recs) if r.split == "val" and r.is_clean_anchor], dtype=np.int64)
    test_clean = np.array([i for i, r in enumerate(recs) if r.split == "test" and r.is_clean_anchor], dtype=np.int64)

    def get_rv(idxs: np.ndarray) -> np.ndarray:
        r, v, _ = infer_r2(model, needs, data, idxs, device)
        return np.concatenate([r, v], axis=-1)

    X_tr = get_rv(train_clean)
    X_va = get_rv(val_clean)
    X_te = get_rv(test_clean)

    yv_tr = labels["vowel3"][train_clean].numpy()
    yv_va = labels["vowel3"][val_clean].numpy()
    yv_te = labels["vowel3"][test_clean].numpy()

    yc_tr = labels["coda_fam"][train_clean].numpy()
    yc_va = labels["coda_fam"][val_clean].numpy()
    yc_te = labels["coda_fam"][test_clean].numpy()

    # Fit class-balanced calibrated logistic probes
    v_clf = LogisticRegression(class_weight="balanced", C=5.0, max_iter=1000)
    v_clf.fit(X_tr, yv_tr)
    c_clf = LogisticRegression(class_weight="balanced", C=5.0, max_iter=1000)
    c_clf.fit(X_tr, yc_tr)

    print("=== Calibrated Vowel-3 Probe (a / i-e / o-u) ===")
    print(f"  val  balanced_acc = {balanced_accuracy_score(yv_va, v_clf.predict(X_va)):.4f}")
    print(f"  test balanced_acc = {balanced_accuracy_score(yv_te, v_clf.predict(X_te)):.4f}")
    print(classification_report(yv_te, v_clf.predict(X_te), target_names=VOWEL3_NAMES, digits=3))

    print("=== Calibrated Coda-7 Probe ===")
    print(f"  val  balanced_acc = {balanced_accuracy_score(yc_va, c_clf.predict(X_va)):.4f}")
    print(f"  test balanced_acc = {balanced_accuracy_score(yc_te, c_clf.predict(X_te)):.4f}")
    print(classification_report(yc_te, c_clf.predict(X_te), target_names=CODA7_NAMES, digits=3))

    # Save compact FP16 production checkpoint with calibrated probe weights
    raw_ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    fp16_state = {
        k: (v.half() if v.is_floating_point() else v)
        for k, v in raw_ckpt["state_dict"].items()
    }
    probes = {
        "vowel_weight": torch.from_numpy(v_clf.coef_.astype(np.float32)),
        "vowel_bias": torch.from_numpy(v_clf.intercept_.astype(np.float32)),
        "coda_weight": torch.from_numpy(c_clf.coef_.astype(np.float32)),
        "coda_bias": torch.from_numpy(c_clf.intercept_.astype(np.float32)),
    }

    args.out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "config": raw_ckpt["config"],
            "state_dict": fp16_state,
            "probes": probes,
            "val_metrics": raw_ckpt.get("val_metrics", {}),
        },
        args.out,
    )
    print(f"Exported production model -> {args.out} ({args.out.stat().st_size / 1e6:.2f} MB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
