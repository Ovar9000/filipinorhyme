"""Rigorous, zero-leakage evaluation suite for audio-driven Filipino rap rhyme models.

Evaluates any syllable embedding model on unseen artists (val or test split):
  1. Cross-speaker exact rime AUC
  2. Cross-speaker Tagalog *tugma* slant-rhyme AUC
  3. Hard coda discrimination AUC (same vowel, matching vs clashing coda)
  4. Onset-invariance AUC (same rime diff onset vs diff rime same onset)
  5. Diphthong guard AUC (open -a vs -ay/-aw glide)
  6. Realistic Within-Verse Retrieval mAP & Recall@3 (±6 lines, different words)
  7. Spoken Onset / Homophone AUC (when onset embeddings are provided)
  8. Real-World Delivery / Taglish / Bug-Fix Spot Checks on unseen flagship tracks
"""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

from syllable_spans import SyllableRecord, graded_rime_target


def build_split_benchmark(recs: list[SyllableRecord], seed: int = 123, max_pairs: int = 8000) -> dict[str, Any]:
    """Pre-sample fixed evaluation pairs for deterministic comparison across experiments."""
    rng = np.random.default_rng(seed)
    clean_idx = [i for i, r in enumerate(recs) if r.is_clean_anchor]

    by_fine: dict[str, list[int]] = {}
    by_tugma: dict[str, list[int]] = {}
    by_vowel: dict[str, list[int]] = {}
    by_onset: dict[str, list[int]] = {}
    open_a: list[int] = []
    glide_a: list[int] = []

    for i in clean_idx:
        r = recs[i]
        by_fine.setdefault(r.fine_rime_label, []).append(i)
        by_tugma.setdefault(r.rime_label, []).append(i)
        by_vowel.setdefault(r.vowel_3, []).append(i)
        if r.onset:
            by_onset.setdefault(r.onset, []).append(i)
        if r.vowel_3 == "a" and r.coda_fam == "open":
            open_a.append(i)
        elif r.vowel_3 == "a" and r.coda_fam in ("y_glide", "w_glide"):
            glide_a.append(i)

    def sample_from(groups: dict[str, list[int]], cond, limit: int = max_pairs) -> tuple[np.ndarray, np.ndarray]:
        keys = [k for k, v in groups.items() if len(v) >= 2]
        a_out, b_out = [], []
        if not keys:
            return np.array([], dtype=np.int64), np.array([], dtype=np.int64)
        for _ in range(limit * 5):
            if len(a_out) >= limit:
                break
            g = groups[keys[rng.integers(len(keys))]]
            i, j = g[rng.integers(len(g))], g[rng.integers(len(g))]
            if i != j and cond(recs[i], recs[j]):
                a_out.append(i)
                b_out.append(j)
        return np.array(a_out, dtype=np.int64), np.array(b_out, dtype=np.int64)

    multi_artist = len({recs[i].artist_group for i in clean_idx}) >= 2

    pos_xspk = sample_from(
        by_fine,
        lambda x, y: x.word_text.lower() != y.word_text.lower()
        and x.onset != y.onset
        and (not multi_artist or x.artist_group != y.artist_group),
    )
    pos_tugma = sample_from(
        by_tugma,
        lambda x, y: x.word_text.lower() != y.word_text.lower()
        and x.coda != y.coda
        and x.onset != y.onset
        and x.coda_fam not in ("open", "y_glide", "w_glide"),
    )
    pos_same_onset = sample_from(
        by_onset,
        lambda x, y: x.word_text.lower() != y.word_text.lower() and x.vowel_3 != y.vowel_3,
    )
    pos_homophone = sample_from(
        by_fine,
        lambda x, y: x.word_text.lower() != y.word_text.lower() and x.onset == y.onset and x.onset != "",
    )

    # Negatives
    neg_rand_a, neg_rand_b = [], []
    for _ in range(max_pairs * 3):
        if len(neg_rand_a) >= max_pairs:
            break
        i, j = clean_idx[rng.integers(len(clean_idx))], clean_idx[rng.integers(len(clean_idx))]
        if recs[i].vowel_3 != recs[j].vowel_3:
            neg_rand_a.append(i)
            neg_rand_b.append(j)

    neg_coda = sample_from(
        by_vowel,
        lambda x, y: x.coda_fam != y.coda_fam
        and ((x.coda_fam == "open") != (y.coda_fam == "open") or (x.coda_fam in ("stop", "hiss")) != (y.coda_fam in ("stop", "hiss"))),
    )

    # Diphthong guard: open -a vs -ay/-aw
    diph_pos_a, diph_pos_b, diph_neg_a, diph_neg_b = [], [], [], []
    if len(open_a) >= 2 and len(glide_a) >= 2:
        for _ in range(min(3000, len(open_a) * 2)):
            i, j = open_a[rng.integers(len(open_a))], open_a[rng.integers(len(open_a))]
            if i != j and recs[i].word_text.lower() != recs[j].word_text.lower() and recs[i].onset != recs[j].onset:
                diph_pos_a.append(i)
                diph_pos_b.append(j)
            k = glide_a[rng.integers(len(glide_a))]
            diph_neg_a.append(i)
            diph_neg_b.append(k)

    # Within-verse retrieval queries (word-ending syllables within ±6 lines)
    by_song: dict[str, list[int]] = {}
    for i, r in enumerate(recs):
        by_song.setdefault(r.song_slug, []).append(i)

    verse_queries: list[tuple[int, np.ndarray, np.ndarray]] = []
    for slug, idxs in by_song.items():
        end_idxs = [i for i in idxs if recs[i].ends_word and recs[i].is_clean_anchor]
        for q in end_idxs:
            rq = recs[q]
            cands, labels = [], []
            for c in end_idxs:
                if c == q:
                    continue
                rc = recs[c]
                if abs(rc.line_idx - rq.line_idx) > 6:
                    continue
                if rc.word_text.lower() == rq.word_text.lower():
                    continue
                t = graded_rime_target(rq, rc)
                cands.append(c)
                labels.append(1 if t >= 0.8 else 0)
            if len(cands) >= 8 and sum(labels) >= 1 and sum(labels) < len(labels):
                verse_queries.append((q, np.array(cands, dtype=np.int64), np.array(labels, dtype=np.int32)))

    return {
        "pos_xspk": pos_xspk,
        "pos_tugma": pos_tugma,
        "pos_same_onset": pos_same_onset,
        "pos_homophone": pos_homophone,
        "neg_rand": (np.array(neg_rand_a, dtype=np.int64), np.array(neg_rand_b, dtype=np.int64)),
        "neg_coda": neg_coda,
        "diph_pos": (np.array(diph_pos_a, dtype=np.int64), np.array(diph_pos_b, dtype=np.int64)),
        "diph_neg": (np.array(diph_neg_a, dtype=np.int64), np.array(diph_neg_b, dtype=np.int64)),
        "verse_queries": verse_queries,
    }


def evaluate_embeddings(
    rime_emb: np.ndarray,
    bench: dict[str, Any],
    vowel_emb: np.ndarray | None = None,
    onset_emb: np.ndarray | None = None,
) -> dict[str, float]:
    """Compute comprehensive metrics from L2-normalized [N, D] numpy embeddings."""
    def cos(e: np.ndarray, pair_key: str) -> np.ndarray:
        a, b = bench[pair_key]
        if len(a) == 0:
            return np.array([], dtype=np.float32)
        return (e[a] * e[b]).sum(axis=-1)

    def auc(pos: np.ndarray, neg: np.ndarray) -> float:
        if len(pos) == 0 or len(neg) == 0:
            return 0.0
        y = np.concatenate([np.ones(len(pos)), np.zeros(len(neg))])
        s = np.concatenate([pos, neg])
        return float(roc_auc_score(y, s))

    p_xs = cos(rime_emb, "pos_xspk")
    p_tg = cos(rime_emb, "pos_tugma")
    n_rd = cos(rime_emb, "neg_rand")
    n_cd = cos(rime_emb, "neg_coda")
    n_so = cos(rime_emb, "pos_same_onset")

    # Within-verse retrieval mAP & Recall@3
    aps, r3s = [], []
    for q, cands, labels in bench["verse_queries"]:
        sims = rime_emb[cands] @ rime_emb[q]
        aps.append(float(average_precision_score(labels, sims)))
        top3 = np.argsort(-sims)[:3]
        r3s.append(float(labels[top3].max()))

    out = {
        "auc_xspk_exact": round(auc(p_xs, n_rd), 4),
        "auc_tugma_slant": round(auc(p_tg, n_rd), 4),
        "auc_hard_coda": round(auc(p_xs, n_cd), 4),
        "auc_onset_inv": round(auc(p_xs, n_so), 4),
        "auc_diph_guard": round(auc(cos(rime_emb, "diph_pos"), cos(rime_emb, "diph_neg")), 4),
        "verse_mAP": round(float(np.mean(aps)) if aps else 0.0, 4),
        "verse_R@3": round(float(np.mean(r3s)) if r3s else 0.0, 4),
    }

    if vowel_emb is not None:
        out["vowel_auc_vs_rand"] = round(auc(cos(vowel_emb, "pos_xspk"), cos(vowel_emb, "neg_rand")), 4)
        out["vowel_auc_diph"] = round(auc(cos(vowel_emb, "diph_pos"), cos(vowel_emb, "diph_neg")), 4)

    if onset_emb is not None:
        # Onset head should put same-onset pairs ABOVE diff-onset same-rime pairs!
        out["onset_auc"] = round(auc(cos(onset_emb, "pos_same_onset"), cos(onset_emb, "pos_xspk")), 4)
        # Combined audio homophone score: same onset + same rime vs diff onset + same rime
        h_pos = 0.5 * cos(rime_emb, "pos_homophone") + 0.5 * cos(onset_emb, "pos_homophone")
        h_neg = 0.5 * cos(rime_emb, "pos_xspk") + 0.5 * cos(onset_emb, "pos_xspk")
        out["homophone_auc"] = round(auc(h_pos, h_neg), 4)

    # Composite headline score for clean model selection
    out["composite"] = round(
        0.25 * out["verse_mAP"]
        + 0.20 * out["auc_xspk_exact"]
        + 0.20 * out["auc_hard_coda"]
        + 0.15 * out["auc_tugma_slant"]
        + 0.10 * out["auc_onset_inv"]
        + 0.10 * out["auc_diph_guard"],
        4,
    )
    return out


def spot_check_delivery_cases(recs: list[SyllableRecord], rime_emb: np.ndarray) -> list[dict[str, Any]]:
    """Verify real-world audio delivery & Taglish cases on unseen test tracks."""
    by_song: dict[str, list[tuple[int, SyllableRecord]]] = {}
    for i, r in enumerate(recs):
        by_song.setdefault(r.song_slug, []).append((i, r))

    def find_word_end(slug: str, word_sub: str, line_hint: int | None = None) -> int | None:
        items = by_song.get(slug, [])
        cands = [
            (i, r) for i, r in items
            if r.ends_word and r.word_text.lower().strip("'") == word_sub.lower()
        ]
        if not cands:
            cands = [(i, r) for i, r in items if r.ends_word and word_sub.lower() in r.word_text.lower()]
        if not cands:
            return None
        if line_hint is not None:
            cands.sort(key=lambda x: abs(x[1].line_idx - line_hint))
        return cands[0][0]

    checks = [
        # (slug, query_word, expected_rhymes, expected_non_rhymes, description)
        ("abra-ilusyon", "bumiyahe", ["tae", "sabi", "kunyari"], ["susmariya", "tamiya"],
         "Spoken final -e in 'bumiyahe' matches tae/sabi/kunyari, NOT susmariya"),
        ("abra-ilusyon", "boobs", ["bus", "kapos"], ["tae", "sabi", "makita"],
         "English loan 'boobs' rhymes by sound with 'bus/kapos' (u+s), NOT 'tae/sabi'"),
        ("abra-ilusyon", "traffic", ["makitid", "gilid", "mainit"], ["basura", "kotongan", "bumiyahe"],
         "English loan 'traffic' (-ik) rhymes with Tagalog 'makitid/gilid/mainit' (-id/-it)"),
        ("abra-cerberus", "buhay", ["sablay", "itay"], ["suka", "lupa", "basura"],
         "Diphthong 'buhay' (-ay) separates from open 'suka/lupa' (-a)"),
        ("abra-cerberus", "utak", ["maitulak", "sinukat", "sulat"], ["langit", "pihitin", "buhay"],
         "Stop-coda 'utak' rhymes with 'maitulak/sinukat/sulat' (-ak/-at)"),
        ("abra-cerberus", "pihitin", ["tingin", "sining", "nagiging"], ["suka", "lupa", "karit"],
         "Nasal 'pihitin' rhymes with 'tingin/sining/nagiging' (-in/-ing)"),
        ("gloc-9-upuan", "pinapaligiran", ["bakuran", "sasakyan", "upuan"], ["loob", "bubong", "tutong"],
         "Gloc-9 'pinapaligiran' matches bakuran/sasakyan/upuan (-an)"),
        ("loonie-tao-lang", "mag-rap", ["lahat", "lumakad", "bayad"], ["manood", "lapis", "itay"],
         "English loan 'mag-rap' rhymes by sound with 'lahat/lumakad/bayad'"),
        ("loonie-tao-lang", "humakbang", ["hanggang", "kang"], ["madapa", "magkamali", "itay"],
         "Cross-word 'humakbang' matches 'hanggang' and 'kang'"),
        ("shanti-dope-nadarang", "mamaya", ["paggagala", "ginagawa", "mapunta"], ["apoy", "panaginip", "naman"],
         "Shanti Dope 'mamaya' matches delivered open -a 'paggagala/ginagawa/mapunta'"),
    ]

    results = []
    for slug, q_word, pos_words, neg_words, desc in checks:
        qi = find_word_end(slug, q_word)
        if qi is None:
            continue
        pos_sims = {}
        for pw in pos_words:
            pi = find_word_end(slug, pw, recs[qi].line_idx)
            if pi is not None:
                pos_sims[pw] = round(float(rime_emb[qi] @ rime_emb[pi]), 3)
        neg_sims = {}
        for nw in neg_words:
            ni = find_word_end(slug, nw, recs[qi].line_idx)
            if ni is not None:
                neg_sims[nw] = round(float(rime_emb[qi] @ rime_emb[ni]), 3)
        if pos_sims and neg_sims:
            passed = min(pos_sims.values()) > max(neg_sims.values())
            margin = round(float(np.mean(list(pos_sims.values())) - np.mean(list(neg_sims.values()))), 3)
            results.append({
                "song": slug,
                "case": desc,
                "passed": passed,
                "margin": margin,
                "pos_sims": pos_sims,
                "neg_sims": neg_sims,
            })
    return results
