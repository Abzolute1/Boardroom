"""Phase v3 Workstream C — premove classifier v3 (raw; NO calibration layer).

Same v2 feature blueprint (§4.2): absolute clock + initial clock + the
complexity/recapture features; NO raw move_number, NO clock-fraction (both
proven extrapolation hazards from the hotfix). Fresh weights, trained on the
2026-06 instant rows + negatives (extract_instant_v3.py).

Per §4.2 the conditional calibration layer is NOT trained here — §5 decides
whether v3 needs one (fitted per (bracket x band x move-bucket) exactly as
the hotfix did). This script therefore:
  - trains base logistic + per-bracket bracket_bias (part of the base
    blueprint since v1: case-control calibration to the population rate),
  - zero-fills shift_normal / shift_recap in the artifact,
  - validates per cell against the v3 population counts, with v1 AND the
    calibrated v2 stack (the incumbent) shown side by side — the head-to-head
    data for §5.

Usage: python training/train_premove_model_v3.py
"""

from __future__ import annotations

import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from training import config as C  # noqa: E402
from training import train_premove_model_v2 as V2  # noqa: E402
from training.train_premove_model_v2 import (  # noqa: E402
    BANDS, MOVE_BUCKETS, RATE_TOL, WEIGHT_CAP, LR, L2, EPOCHS, BATCH,
    VAL_HASH_FRAC, band_of, bucket_of, numeric_matrix, build_xy, logit,
    v1_predict, replay_viktor_game,
)

V1_JSON = f"{C.OUTPUT_DIR}/premove_model.json"
V2C_JSON = f"{C.OUTPUT_DIR}/premove_model_v2.json"   # incumbent (calibrated)
V3_JSON = f"{C.OUTPUT_DIR}/premove_model_v3.json"
REPORT_MD = f"{C.OUTPUT_DIR}/premove_v3_validation.md"
DATA_DIR = "training/data/v3"
POP_JSON = f"{DATA_DIR}/instant_population_bands4.json"


def v2c_predict(df, art):
    """Predict with the calibrated v2 stack (base + bracket_bias + shifts)."""
    n = len(df)
    x = np.zeros((n, 14))
    x[np.arange(n), df["elo_bracket"].to_numpy()] = 1.0
    x[:, 8:] = (numeric_matrix(df) - np.array(art["mean"])) / np.array(art["std"])
    logits = x @ np.array(art["weights"]) + art["bias"] \
        + np.array(art["bracket_bias"])[df["elo_bracket"].to_numpy()]
    bands = band_of(df["clock_remaining_s"].to_numpy())
    buckets = np.array([bucket_of(mn) for mn in df["move_number"]])
    recaps = df["recapture_available"].to_numpy()
    brackets = df["elo_bracket"].to_numpy()
    sn = np.zeros((8, len(BANDS), len(MOVE_BUCKETS)))
    sr = np.zeros((8, len(BANDS)))
    for b in range(8):
        lb = C.BRACKET_LABELS[b]
        sn[b] = np.array(art["calibration"]["shift_normal"][lb])
        sr[b] = np.array(art["calibration"]["shift_recapture"][lb])
    shift_rows = np.where(recaps, sr[brackets, bands],
                          sn[brackets, bands, buckets])
    return 1 / (1 + np.exp(-(logits + shift_rows)))


def main() -> int:
    import pandas as pd
    import pyarrow.parquet as pq
    import torch

    pop = json.load(open(POP_JSON, encoding="utf-8"))
    band_names = [n for _, _, n in BANDS]
    df = pq.read_table(f"{DATA_DIR}/instant_features.parquet").to_pandas()
    low = pq.read_table(f"{DATA_DIR}/lowclock_negatives.parquet").to_pandas()
    parts = [df, low]
    midneg_path = f"{DATA_DIR}/midgame_negatives.parquet"
    if os.path.exists(midneg_path):
        parts.append(pq.read_table(midneg_path).to_pandas())
    df = pd.concat(parts, ignore_index=True)
    print(f"[v3] {len(df):,} rows (incl. low-clock + midgame negatives)", flush=True)

    brackets = df["elo_bracket"].to_numpy()
    bands = band_of(df["clock_remaining_s"].to_numpy())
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
    weights_all /= weights_all.mean()

    h = (df["game_id"].to_numpy() * 2_654_435_761) % 1_000_000
    val = h < int(VAL_HASH_FRAC * 1_000_000)

    mean = numeric_matrix(df).mean(axis=0)
    std = numeric_matrix(df).std(axis=0) + 1e-9
    x, y = build_xy(df, mean, std)
    xtr, ytr, wtr = x[~val], y[~val], weights_all[~val]
    w = torch.zeros(14, dtype=torch.float64, requires_grad=True)
    bias = torch.zeros(1, dtype=torch.float64, requires_grad=True)
    opt = torch.optim.Adam([w, bias], lr=LR)
    xt, yt, wt = torch.from_numpy(xtr), torch.from_numpy(ytr), torch.from_numpy(wtr)
    n = len(xt)
    for epoch in range(EPOCHS):
        perm = torch.randperm(n)
        tot = 0.0
        for i in range(0, n, BATCH):
            idx = perm[i:i + BATCH]
            loss = (torch.nn.functional.binary_cross_entropy_with_logits(
                xt[idx] @ w + bias, yt[idx], reduction="none") * wt[idx]).mean() \
                + L2 * (w ** 2).sum()
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot += loss.item() * len(idx)
        print(f"[v3] epoch {epoch+1}/{EPOCHS} loss {tot/n:.4f}", flush=True)
    w_np, b_np = w.detach().numpy(), float(bias.detach().item())

    # ---- per-bracket intercept calibration (base blueprint, since v1) ------
    logits_all = x @ w_np + b_np
    bracket_bias = np.zeros(8)
    for b in C.BOT_BRACKET_INDICES:
        m = (brackets == b) & ~val
        lg = logits_all[m]
        ww = weights_all[~val][brackets[~val] == b]
        target = pop["instant_rate"][C.BRACKET_LABELS[b]]
        lo, hi = -8.0, 8.0
        for _ in range(40):
            mid = 0.5 * (lo + hi)
            p = 1 / (1 + np.exp(-(lg + mid)))
            if float((p * ww).sum() / ww.sum()) < target:
                lo = mid
            else:
                hi = mid
        bracket_bias[b] = 0.5 * (lo + hi)
    logits_all += bracket_bias[brackets]

    # §4.2: NO conditional calibration layer — shifts are zero for raw v3.
    shift_normal = np.zeros((8, len(BANDS), len(MOVE_BUCKETS)))
    shift_recap = np.zeros((8, len(BANDS)))
    p_v3 = 1 / (1 + np.exp(-logits_all))

    # ---- per-cell validation: true vs v1 vs calibrated-v2 vs raw-v3 --------
    v1 = json.load(open(V1_JSON, encoding="utf-8"))
    v1_p = v1_predict(df, v1)
    v2c = json.load(open(V2C_JSON, encoding="utf-8"))
    v2c_p = v2c_predict(df, v2c)

    cells = []
    for b in C.BOT_BRACKET_INDICES:
        for bi, bname in enumerate(band_names):
            m = (brackets == b) & (bands == bi) & ~recaps & val
            if m.sum() < 50:
                continue
            pos_t = pop["bands"][bname]["instant"][C.BRACKET_LABELS[b]]
            neg_t = pop["bands"][bname]["normal"][C.BRACKET_LABELS[b]]
            true_rate = pos_t / max(pos_t + neg_t, 1)
            wm = weights_all[m]
            pv3 = float((p_v3[m] * wm).sum() / wm.sum())
            pv2c = float((v2c_p[m] * wm).sum() / wm.sum())
            pv1 = float((v1_p[m] * wm).sum() / wm.sum())
            dev = abs(pv3 - true_rate) / max(true_rate, 1e-9)
            cells.append({"bracket": C.BRACKET_LABELS[b], "band": bname,
                          "true": true_rate, "v1": pv1, "v2c": pv2c, "v3": pv3,
                          "dev": dev, "ok": dev <= RATE_TOL})

    replay = replay_viktor_game(v1, {
        "mean": mean, "std": std, "w": w_np, "b": b_np,
        "bracket_bias": bracket_bias,
        "shift_normal": shift_normal, "shift_recap": shift_recap,
    })
    print(f"[v3] replay>60s={replay['v2_rate']:.0%} vs conditional "
          f"{replay['conditional_rate']:.3f} (v1 {replay['v1_rate']:.0%})",
          flush=True)

    artifact = {
        "version": 3,
        "kind": "logistic-regression",
        "variant": "v2_blueprint_raw_no_calibration",
        "feature_layout": (
            "[0..7] elo bracket one-hot (600-1000..2200+); "
            "[8] ln1p(clock_remaining_s); [9] increment_s; [10] legal_moves; "
            "[11] in_check; [12] recapture_available; [13] ln1p(initial_clock_s) "
            "— numerics standardized with mean/std; plus per-bracket "
            "bracket_bias. NO move_number, NO clock_fraction (hotfix "
            "extrapolation hazards). NO conditional calibration layer "
            "(§4.2 — §5 decides whether v3 needs one)."),
        "mean": mean.tolist(),
        "std": std.tolist(),
        "weights": w_np.tolist(),
        "bias": b_np,
        "bracket_bias": bracket_bias.tolist(),
        "calibration": {
            "bands": band_names,
            "move_buckets": MOVE_BUCKETS,
            "shift_normal": {C.BRACKET_LABELS[b]: shift_normal[b].round(4).tolist()
                             for b in range(8)},
            "shift_recapture": {C.BRACKET_LABELS[b]: shift_recap[b].round(4).tolist()
                                for b in range(8)},
            "source": "none — raw v3 (§4.2)",
        },
        "population_instant_rate": pop["instant_rate"],
        "trained_on": "lichess_db_standard_rated_2026-06",
    }
    with open(V3_JSON, "w", encoding="utf-8") as f:
        json.dump(artifact, f, indent=2)
    print(f"[v3] wrote {V3_JSON}", flush=True)

    write_report(cells, replay)
    return 0


def write_report(cells, replay):
    L = ["# Premove Classifier v3 — Training + Per-Cell Validation (raw, no "
         "calibration layer)", "",
         "Blueprint: v2 final features (absolute + initial clock, complexity, "
         "recapture; NO move_number, NO clock_fraction), fresh weights, "
         "2026-06 instant rows (1M/bracket target) + low-clock and midgame "
         "negatives. Conditional calibration deliberately NOT fitted (§4.2); "
         "the §5 head-to-head against the calibrated v2 stack decides whether "
         "v3 needs one.", "",
         "## Replay of the hotfix-exposing 10+0 Viktor game", "",
         f"- v1 instant rate at >60s clock: **{replay['v1_rate']:.0%}**",
         f"- raw v3 instant rate at >60s clock: **{replay['v2_rate']:.0%}** "
         f"(measured conditional rate for the game's move mix: "
         f"{replay['conditional_rate']:.3f})", "",
         "## Per-cell instant rates (held-out games)", "",
         "| Bracket | Band | True | v1 | v2 calibrated (incumbent) | v3 raw | v3 dev |",
         "|---|---|---|---|---|---|---|"]
    for r in cells:
        L.append(f"| {r['bracket']} | {r['band']} | {r['true']:.3f} | {r['v1']:.3f} "
                 f"| {r['v2c']:.3f} | {r['v3']:.3f} | {r['dev']:.0%} |")
    with open(REPORT_MD, "w", encoding="utf-8") as f:
        f.write("\n".join(L) + "\n")
    print(f"[v3] wrote {REPORT_MD}", flush=True)


if __name__ == "__main__":
    raise SystemExit(main())
