"""Inspect what a trained audio-rime model actually HEARS on unseen Filipino rap tracks.

Prints:
  1. Delivery/Taglish rhymes DISCOVERED by audio where text spelling disagrees.
  2. Spelling false positives REJECTED by audio.
  3. Audio-detected spoken vowels/codas on English/slang/tricky words.
  4. Spoken multi-syllable homophones & alliteration candidates from (z_rime, z_onset).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "train"))

from calibrate_engine import load_any_checkpoint
from syllable_spans import SyllableRecord, graded_rime_target
from train_experiments import load_cached_data

VOWEL5_NAMES = ["a", "e", "i", "o", "u"]
CODA_NAMES = ["open", "stop", "nasal", "hiss", "liquid", "y_glide", "w_glide"]


@torch.inference_mode()
def infer_with_probes(
    model: torch.nn.Module,
    cfg: dict[str, Any],
    needs: set[str] | None,
    data: dict[str, Any],
    indices: np.ndarray,
    device: str,
) -> dict[str, np.ndarray]:
    model.eval()
    ba = data["backbones"][cfg["backbone_a"]]
    bb = data["backbones"].get(cfg["backbone_b"]) if cfg.get("backbone_b") else None
    cl = data["classical"]

    out_lists: dict[str, list[np.ndarray]] = {k: [] for k in ("rime", "vowel", "onset", "v_pred", "c_pred")}
    for s in range(0, len(indices), 1024):
        idx = indices[s : s + 1024]
        batch: dict[str, torch.Tensor] = {"prosody": cl["prosody"][idx].to(device)}
        if needs is not None:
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
        else:
            arch = cfg["arch"]
            use_mel = cfg.get("use_mel", True)
            with torch.amp.autocast("cuda", enabled=(device == "cuda"), dtype=torch.float16):
                if arch == "pooled_mlp":
                    out = model(ba["pooled_rime"][idx].to(device).float(), ba["pooled_vowel"][idx].to(device).float(), ba["pooled_onset"][idx].to(device).float(), batch["prosody"])
                else:
                    mel = cl["seq_mel"][idx].to(device).float() if use_mel else None
                    out = model(ba["seq"][idx].to(device).float(), cl["span_meta"][idx].to(device), cl["mask"][idx].to(device), batch["prosody"], classical=mel)
        out_lists["rime"].append(out["rime"].float().cpu().numpy())
        out_lists["vowel"].append(out["vowel"].float().cpu().numpy())
        out_lists["onset"].append(out["onset"].float().cpu().numpy())
        out_lists["v_pred"].append(out["vowel_logits"].float().argmax(-1).cpu().numpy())
        out_lists["c_pred"].append(out["coda_logits"].float().argmax(-1).cpu().numpy())
    return {k: np.concatenate(v) for k, v in out_lists.items()}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", type=Path, required=True)
    parser.add_argument("--split", default="test", choices=["val", "test"])
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    cfg = ckpt["config"]
    backbones = [cfg["backbone_a"]] + ([cfg["backbone_b"]] if cfg.get("backbone_b") else [])
    data = load_cached_data(backbones)
    recs: list[SyllableRecord] = data["recs"]

    model, cfg, needs = load_any_checkpoint(args.ckpt, data, device)

    indices = np.array([i for i, r in enumerate(recs) if r.split == args.split], dtype=np.int64)
    sub_recs = [recs[i] for i in indices]
    preds = infer_with_probes(model, cfg, needs, data, indices, device)

    by_song: dict[str, list[int]] = {}
    for li, r in enumerate(sub_recs):
        by_song.setdefault(r.song_slug, []).append(li)

    print(f"=== Audio Discoveries on unseen `{args.split}` split ({cfg['name']}) ===")
    for slug, locs in by_song.items():
        end_locs = [i for i in locs if sub_recs[i].ends_word and sub_recs[i].line_conf >= 0.40]
        if len(end_locs) < 5:
            continue
        E = preds["rime"][end_locs]
        S = E @ E.T

        discovered = []
        rejected = []
        for a in range(len(end_locs)):
            ia = end_locs[a]
            ra = sub_recs[ia]
            for b in range(a + 1, len(end_locs)):
                ib = end_locs[b]
                rb = sub_recs[ib]
                if abs(ra.line_idx - rb.line_idx) > 4 or ra.word_text.lower() == rb.word_text.lower():
                    continue
                sim = float(S[a, b])
                txt = graded_rime_target(ra, rb)
                # Audio hears a strong rhyme where spelling disagrees (or non-Tagalog word!)
                if sim >= 0.78 and (txt <= 0.25 or not ra.is_tagalog or not rb.is_tagalog):
                    discovered.append((sim, ra, rb, ia, ib))
                # Spelling thinks exact/tugma rhyme, audio strongly disagrees!
                elif txt >= 0.85 and sim <= 0.25:
                    rejected.append((sim, ra, rb, ia, ib))

        discovered.sort(key=lambda x: -x[0])
        rejected.sort(key=lambda x: x[0])
        print(f"\n--- {slug} ---")
        print("  [AUDIO-DISCOVERED (Taglish / Bent / Missed by Spelling)]:")
        seen = set()
        for sim, ra, rb, ia, ib in discovered:
            key = tuple(sorted((ra.word_text.lower(), rb.word_text.lower())))
            if key in seen:
                continue
            seen.add(key)
            ha = f"{VOWEL5_NAMES[preds['v_pred'][ia]]}_{CODA_NAMES[preds['c_pred'][ia]]}"
            hb = f"{VOWEL5_NAMES[preds['v_pred'][ib]]}_{CODA_NAMES[preds['c_pred'][ib]]}"
            print(f"    sim={sim:.3f} | L{ra.line_idx+1:2d} '{ra.word_text}' ({ra.syl_text} -> heard {ha})  <~>  L{rb.line_idx+1:2d} '{rb.word_text}' ({rb.syl_text} -> heard {hb})")
            if len(seen) >= 8:
                break

        print("  [AUDIO-REJECTED (Spelling match, different sound/delivery)]:")
        seen = set()
        for sim, ra, rb, ia, ib in rejected:
            key = tuple(sorted((ra.word_text.lower(), rb.word_text.lower())))
            if key in seen:
                continue
            seen.add(key)
            ha = f"{VOWEL5_NAMES[preds['v_pred'][ia]]}_{CODA_NAMES[preds['c_pred'][ia]]}"
            hb = f"{VOWEL5_NAMES[preds['v_pred'][ib]]}_{CODA_NAMES[preds['c_pred'][ib]]}"
            print(f"    sim={sim:.3f} | L{ra.line_idx+1:2d} '{ra.word_text}' (heard {ha})  !=  L{rb.line_idx+1:2d} '{rb.word_text}' (heard {hb})")
            if len(seen) >= 5:
                break

        # Also show what the model HEARD on non-Tagalog / English words!
        eng_seen = set()
        eng_lines = []
        for i in end_locs:
            r = sub_recs[i]
            w = r.word_text.lower()
            if not r.is_tagalog and w not in eng_seen and len(w) >= 3:
                eng_seen.add(w)
                h = f"{VOWEL5_NAMES[preds['v_pred'][i]]}_{CODA_NAMES[preds['c_pred'][i]]}"
                eng_lines.append(f"{r.word_text}({r.syl_text}->{h})")
        if eng_lines:
            print("  [HEARD ON ENGLISH/SLANG]:", ", ".join(eng_lines[:14]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
