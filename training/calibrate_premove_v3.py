"""Phase v3 Workstream D — fit the conditional calibration layer on premove
v3, exactly as the hotfix did for v2 (§5 contingency).

Raw v3 wins the >60s band on 2026-06 data but loses the <10s cells to the
calibrated v2 stack, so per §5 a calibration layer is fitted on v3:
per-(bracket x band x move-bucket) logit shifts for normal rows (from the v3
population band_move counts), per-(bracket x band) shifts for recapture rows
— same code path, same thin-cell policy, same ±3.0 clip as the hotfix.

Writes the shifts INTO premove_model_v3.json's calibration block and emits
the calibrated-v3 vs calibrated-v2 head-to-head table (the §5 crown-rule
comparison) with the per-cell win count.

Usage: python training/calibrate_premove_v3.py
"""

from __future__ import annotations

import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from training import config as C  # noqa: E402
from training.train_premove_model_v2 import (  # noqa: E402
    BANDS, MOVE_BUCKETS, RATE_TOL, WEIGHT_CAP, VAL_HASH_FRAC,
    band_of, bucket_of, numeric_matrix, build_xy, logit,
)
from training.train_premove_model_v3 import (  # noqa: E402
    V3_JSON, V2C_JSON, POP_JSON, DATA_DIR, v2c_predict,
)

REPORT_MD = f"{C.OUTPUT_DIR}/premove_v3_calibrated_headtohead.md"


def main() -> int:
    import pandas as pd
    import pyarrow.parquet as pq

    pop = json.load(open(POP_JSON, encoding="utf-8"))
    art = json.load(open(V3_JSON, encoding="utf-8"))
    band_names = [n for _, _, n in BANDS]

    df = pq.read_table(f"{DATA_DIR}/instant_features.parquet").to_pandas()
    parts = [df, pq.read_table(f"{DATA_DIR}/lowclock_negatives.parquet").to_pandas()]
    midneg_path = f"{DATA_DIR}/midgame_negatives.parquet"
    if os.path.exists(midneg_path):
        parts.append(pq.read_table(midneg_path).to_pandas())
    df = pd.concat(parts, ignore_index=True)

    brackets = df["elo_bracket"].to_numpy()
    bands = band_of(df["clock_remaining_s"].to_numpy())
    buckets = np.array([bucket_of(mn) for mn in df["move_number"]])
    recaps = df["recapture_available"].to_numpy()
    yb = df["instant"].to_numpy()

    weights_all = np.ones(len(df))
    for b in range(8):
        for bi, name in enumerate(band_names):
            for cls, key in ((True, "instant"), (False, "normal")):
                m = (brackets == b) & (bands == bi) & (yb == cls)
                s = m.sum()
                if not s:
                    continue
                weights_all[m] = min(pop["bands"][name][key][C.BRACKET_LABELS[b]] / s,
                                     WEIGHT_CAP)
    weights_bucket = np.ones(len(df))
    for b in range(8):
        label = C.BRACKET_LABELS[b]
        for bi, bname in enumerate(band_names):
            for ki, kb in enumerate(MOVE_BUCKETS):
                cell = pop["band_move"][label][f"{bname}|{kb}"]
                for cls, key in ((True, "instant"), (False, "normal")):
                    m = (brackets == b) & (bands == bi) & (buckets == ki) & (yb == cls)
                    s = m.sum()
                    if not s:
                        continue
                    weights_bucket[m] = min(cell[key] / s, WEIGHT_CAP)
    weights_all /= weights_all.mean()
    weights_bucket /= weights_bucket.mean()

    h = (df["game_id"].to_numpy() * 2_654_435_761) % 1_000_000
    val = h < int(VAL_HASH_FRAC * 1_000_000)

    mean = np.array(art["mean"])
    std = np.array(art["std"])
    x, _y = build_xy(df, mean, std)
    logits_all = x @ np.array(art["weights"]) + art["bias"] \
        + np.array(art["bracket_bias"])[brackets]
    p_base = 1 / (1 + np.exp(-logits_all))

    # ---- conditional calibration shifts (hotfix code path, v3 data) --------
    shift_normal = np.zeros((8, len(BANDS), len(MOVE_BUCKETS)))
    shift_recap = np.zeros((8, len(BANDS)))
    for b in range(8):
        label = C.BRACKET_LABELS[b]
        for bi, bname in enumerate(band_names):
            for ki, bucket in enumerate(MOVE_BUCKETS):
                m = (brackets == b) & (bands == bi) & (buckets == ki) & ~recaps & ~val
                if m.sum() < 50:
                    continue
                cell = pop["band_move"][label][f"{bname}|{bucket}"]
                measured = cell["instant"] / max(cell["instant"] + cell["normal"], 1)
                n_val = ((brackets == b) & (bands == bi) & (buckets == ki)
                         & ~recaps & val).sum()
                if n_val < 1000:
                    m = (brackets == b) & (bands == bi) & (buckets == ki) & ~recaps
                pred = float((p_base[m] * weights_bucket[m]).sum() / weights_bucket[m].sum())
                shift_normal[b, bi, ki] = np.clip(logit(measured) - logit(pred), -3.0, 3.0)
            mr = (brackets == b) & (bands == bi) & recaps & ~val
            if mr.sum() < 50:
                continue
            if mr.sum() - ((brackets == b) & (bands == bi) & recaps & val).sum() < 200:
                mr = (brackets == b) & (bands == bi) & recaps
            measured_r = float((yb[mr] * weights_all[mr]).sum() / weights_all[mr].sum())
            pred_r = float((p_base[mr] * weights_all[mr]).sum() / weights_all[mr].sum())
            shift_recap[b, bi] = np.clip(logit(measured_r) - logit(pred_r), -3.0, 3.0)

    shift_rows = np.where(recaps, shift_recap[brackets, bands],
                          shift_normal[brackets, bands, buckets])
    p_cal = 1 / (1 + np.exp(-(logits_all + shift_rows)))

    # ---- head-to-head: calibrated v3 vs calibrated v2 (incumbent) ----------
    v2c = json.load(open(V2C_JSON, encoding="utf-8"))
    v2c_p = v2c_predict(df, v2c)

    cells = []
    wins = 0
    total = 0
    for b in C.BOT_BRACKET_INDICES:
        for bi, bname in enumerate(band_names):
            m = (brackets == b) & (bands == bi) & ~recaps & val
            if m.sum() < 50:
                continue
            pos_t = pop["bands"][bname]["instant"][C.BRACKET_LABELS[b]]
            neg_t = pop["bands"][bname]["normal"][C.BRACKET_LABELS[b]]
            true_rate = pos_t / max(pos_t + neg_t, 1)
            w2 = weights_bucket[m]
            pv3 = float((p_cal[m] * w2).sum() / w2.sum())
            pv2c = float((v2c_p[m] * w2).sum() / w2.sum())
            dev3 = abs(pv3 - true_rate) / max(true_rate, 1e-9)
            dev2 = abs(pv2c - true_rate) / max(true_rate, 1e-9)
            total += 1
            wins += dev3 <= dev2
            cells.append({"bracket": C.BRACKET_LABELS[b], "band": bname,
                          "true": true_rate, "v2c": pv2c, "v3c": pv3,
                          "dev2c": dev2, "dev3c": dev3,
                          "v3_wins": dev3 <= dev2})

    # recapture carve-out rate at >60s (the hotfix's §3 check)
    recs = []
    for b in range(8):
        m = (brackets == b) & (bands == 0) & recaps & val
        if m.sum() < 50:
            continue
        wm = weights_all[m]
        measured = float((yb[m] * wm).sum() / wm.sum())
        pred = float((p_cal[m] * wm).sum() / wm.sum())
        recs.append({"bracket": C.BRACKET_LABELS[b], "n": int(m.sum()),
                     "measured": measured, "pred": pred,
                     "dev": abs(pred - measured) / max(measured, 1e-9)})

    art["calibration"] = {
        "bands": band_names,
        "move_buckets": MOVE_BUCKETS,
        "shift_normal": {C.BRACKET_LABELS[b]: shift_normal[b].round(4).tolist()
                         for b in range(8)},
        "shift_recapture": {C.BRACKET_LABELS[b]: shift_recap[b].round(4).tolist()
                            for b in range(8)},
        "source": "data/v3/instant_population_bands4.json (fitted per §5 "
                  "contingency, exact hotfix method)",
    }
    art["variant"] = "v2_blueprint_v3data_calibrated"
    with open(V3_JSON, "w", encoding="utf-8") as f:
        json.dump(art, f, indent=2)
    print(f"[v3c] calibration written into {V3_JSON}", flush=True)

    L = ["# Premove v3 CALIBRATED vs calibrated v2 (incumbent) — §5 crown-rule "
         "head-to-head", "",
         f"Per-cell result: calibrated v3 wins **{wins}/{total}** "
         f"({wins/total:.0%}) held-out (bracket x band) cells.", "",
         "| Bracket | Band | True | v2 calibrated | v3 calibrated | v2c dev | v3c dev | v3 wins |",
         "|---|---|---|---|---|---|---|---|"]
    for r in cells:
        L.append(f"| {r['bracket']} | {r['band']} | {r['true']:.3f} | {r['v2c']:.3f} "
                 f"| {r['v3c']:.3f} | {r['dev2c']:.0%} | {r['dev3c']:.0%} | "
                 f"{'✅' if r['v3_wins'] else '❌'} |")
    L += ["", "## Recapture carve-out rate at >60s (calibrated v3)", "",
          "| Bracket | n | Measured | v3c pred | Dev |", "|---|---|---|---|---|"]
    for r in recs:
        L.append(f"| {r['bracket']} | {r['n']} | {r['measured']:.3f} | {r['pred']:.3f} "
                 f"| {r['dev']:.0%} |")
    with open(REPORT_MD, "w", encoding="utf-8") as f:
        f.write("\n".join(L) + "\n")
    print(f"[v3c] wrote {REPORT_MD}; v3 wins {wins}/{total}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
