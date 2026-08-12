"""Phase 4, Workstream C — premove (instant-move) classifier.

Trains P(instant | context) on extract_instant.py's output. Positives are the
moves Phase 3 filtered out (think_time < 0.15s) — real human premoves and
instant scramble moves.

Artifact decision (documented): a plain JSON weight dump, not ONNX. The
classifier is logistic regression over 13 features — inference in TS is a dot
product (no runtime dependency, <1µs).

Calibration (documented): the extraction sampled ALL instant moves (up to a
per-bracket cap) but only ~2 normal moves per game, so the raw sample's class
balance is artificial. The model is first trained on the sample, then each
bracket's intercept is shifted (case-control correction) so the
population-weighted mean predicted P matches the TRUE instant rate measured
by `extract_instant.py --stage count` over the full parsed population.
Per-bracket intercepts are stored explicitly in the artifact (bracket_bias).

Validation (§4.1): per bracket, population-weighted mean predicted P on
held-out games matches the true rate within ±30%, and mean predicted P is
monotone increasing as the clock drops below 10s in every bracket. Split is
by HASHED game id (sequential-id modulo splits correlate with archive order).

Usage: python training/train_premove_model.py
"""

from __future__ import annotations

import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from training import config as C  # noqa: E402

FEATURES_PARQUET = f"{C.DATA_DIR}/instant_features.parquet"
LOWCLOCK_PARQUET = f"{C.DATA_DIR}/lowclock_negatives.parquet"
POPULATION_JSON = f"{C.DATA_DIR}/instant_population.json"
MODEL_JSON = f"{C.OUTPUT_DIR}/premove_model.json"
REPORT_MD = f"{C.OUTPUT_DIR}/premove_validation.md"

LR = 0.05
L2 = 1e-4
EPOCHS = 5
BATCH = 8192
VAL_HASH_FRAC = 0.05
RATE_TOL = 0.30
WEIGHT_CAP = 200.0     # tiny sampled cells get large but bounded leverage
SCRAMBLE_BANDS = [(5.0, 10.0, "5-10s"), (1.0, 5.0, "1-5s"), (0.0, 1.0, "<1s")]
POP_BANDS = [(60.0, None, ">60s"), (10.0, 60.0, "10-60s"), (5.0, 10.0, "5-10s"),
             (1.0, 5.0, "1-5s"), (0.0, 1.0, "<1s")]


def band_of(clock: np.ndarray) -> np.ndarray:
    """Map clock seconds to band index 0..4 matching POP_BANDS."""
    out = np.zeros(len(clock), dtype=int)
    for i, (lo, hi, _n) in enumerate(POP_BANDS):
        m = clock > lo
        if hi is not None:
            m &= clock <= hi
        out[m] = i
    return out


def build_xy(df):
    """Feature matrix: 8 bracket one-hots + 6 standardized numerics."""
    n = len(df)
    x = np.zeros((n, 8 + 6), dtype=np.float64)
    x[np.arange(n), df["elo_bracket"].to_numpy()] = 1.0
    x[:, 8] = np.log1p(df["clock_remaining_s"].to_numpy())
    x[:, 9] = df["increment_s"].to_numpy()
    x[:, 10] = np.log1p(df["move_number"].to_numpy())
    x[:, 11] = df["legal_moves"].to_numpy()
    x[:, 12] = df["in_check"].to_numpy().astype(float)
    x[:, 13] = df["recapture_available"].to_numpy().astype(float)
    y = df["instant"].to_numpy().astype(np.float64)
    return x, y


def main() -> int:
    import pyarrow.parquet as pq
    import torch

    with open(POPULATION_JSON, encoding="utf-8") as f:
        pop = json.load(f)
    true_rate = {i: pop["instant_rate"][C.BRACKET_LABELS[i]] for i in range(8)}

    import pandas as pd
    df = pq.read_table(FEATURES_PARQUET).to_pandas()
    if os.path.exists(LOWCLOCK_PARQUET):
        low = pq.read_table(LOWCLOCK_PARQUET).to_pandas()
        df = pd.concat([df, low], ignore_index=True)
        print(f"[premove] +{len(low):,} targeted low-clock negatives", flush=True)
    print(f"[premove] {len(df):,} rows, sample instant rate {df['instant'].mean():.3f}",
          flush=True)
    # hashed split by game (sequential ids correlate with archive order)
    h = (df["game_id"].to_numpy() * 2_654_435_761) % 1_000_000
    val_games = h < int(VAL_HASH_FRAC * 1_000_000)
    x, y = build_xy(df)
    mean = x[:, 8:].mean(axis=0)
    std = x[:, 8:].std(axis=0) + 1e-9
    x[:, 8:] = (x[:, 8:] - mean) / std

    # ---- per-(bracket, band, class) sample weights -------------------------
    # The extraction sampled ALL instant moves (capped) but ~2 normal moves
    # per game, starving low-clock negatives. Weights restore the true
    # population composition measured by the banded counting pass.
    brackets_all = df["elo_bracket"].to_numpy()
    bands_all = band_of(df["clock_remaining_s"].to_numpy())
    weights_all = np.ones(len(df))
    for b in range(8):
        for band_i, (_lo, _hi, band_name) in enumerate(POP_BANDS):
            for cls, tot_key in ((True, "instant"), (False, "normal")):
                m = (brackets_all == b) & (bands_all == band_i) & (df["instant"].to_numpy() == cls)
                sampled = m.sum()
                if not sampled:
                    continue
                total = pop["bands"][band_name][tot_key][C.BRACKET_LABELS[b]]
                weights_all[m] = min(total / sampled, WEIGHT_CAP)
    weights_all /= weights_all.mean()

    xtr, ytr = x[~val_games], y[~val_games]
    brackets_tr = brackets_all[~val_games]

    w = torch.zeros(x.shape[1], dtype=torch.float64, requires_grad=True)
    b = torch.zeros(1, dtype=torch.float64, requires_grad=True)
    opt = torch.optim.Adam([w, b], lr=LR)
    xt = torch.from_numpy(xtr)
    yt = torch.from_numpy(ytr)
    wt = torch.from_numpy(weights_all[~val_games])
    n = len(xt)
    for epoch in range(EPOCHS):
        perm = torch.randperm(n)
        tot = 0.0
        for i in range(0, n, BATCH):
            idx = perm[i:i + BATCH]
            logits = xt[idx] @ w + b
            loss = (torch.nn.functional.binary_cross_entropy_with_logits(
                logits, yt[idx], reduction="none") * wt[idx]).mean() + L2 * (w ** 2).sum()
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot += loss.item() * len(idx)
        print(f"[premove] epoch {epoch+1}/{EPOCHS} train_loss {tot/n:.4f}", flush=True)

    w_np = w.detach().numpy()
    b_np = float(b.detach().item())

    # ---- case-control calibration: per-bracket intercept shift ------------
    # After weighted training these should be small; they pin each bracket's
    # weighted mean predicted P exactly onto the true population rate.
    bracket_bias = np.zeros(8)
    wtr = weights_all[~val_games]
    for bracket in C.BOT_BRACKET_INDICES:
        m = brackets_tr == bracket
        xx, ww = xtr[m], wtr[m]
        logits = xx @ w_np + b_np

        def weighted_mean_p(shift):
            p = 1 / (1 + np.exp(-(logits + shift)))
            return float((p * ww).sum() / ww.sum())

        lo, hi = -8.0, 8.0
        for _ in range(40):
            mid = 0.5 * (lo + hi)
            if weighted_mean_p(mid) < true_rate[bracket]:
                lo = mid
            else:
                hi = mid
        bracket_bias[bracket] = 0.5 * (lo + hi)
    print(f"[premove] bracket bias: {np.round(bracket_bias, 3).tolist()}", flush=True)

    # ---- validation on held-out games (population-weighted) ----------------
    dfv = df[val_games]
    xv, yv = x[val_games], y[val_games]
    bv = brackets_all[val_games]
    wv = weights_all[val_games]
    logits = xv @ w_np + b_np + bracket_bias[bv]
    pv = 1 / (1 + np.exp(-logits))

    passed = True
    rows = []
    for bracket in C.BOT_BRACKET_INDICES:
        m = bv == bracket
        predicted = float((pv[m] * wv[m]).sum() / wv[m].sum())
        measured = true_rate[bracket]
        dev = abs(predicted - measured) / max(measured, 1e-9)
        ok = dev <= RATE_TOL
        band_ps = []
        for lo, hi2, _name in SCRAMBLE_BANDS:
            mm = m & (dfv["clock_remaining_s"].to_numpy() > lo) & \
                (dfv["clock_remaining_s"].to_numpy() <= hi2)
            band_ps.append(float((pv[mm] * wv[mm]).sum() / wv[mm].sum()) if mm.sum() else np.nan)
        mono = all(band_ps[i] <= band_ps[i + 1] + 1e-9
                   for i in range(len(band_ps) - 1))
        passed &= ok and mono
        rows.append({"bracket": C.BRACKET_LABELS[bracket], "measured": measured,
                     "predicted": predicted, "dev": dev, "rate_ok": ok,
                     "band_ps": band_ps, "mono": mono})

    artifact = {
        "version": 1,
        "kind": "logistic-regression",
        "feature_layout": (
            "[0..7] elo bracket one-hot (600-1000..2200+); "
            "[8] ln1p(clock_remaining_s); [9] increment_s; "
            "[10] ln1p(move_number); [11] legal_moves; [12] in_check; "
            "[13] recapture_available — numerics standardized with mean/std; "
            "plus per-bracket intercept bracket_bias[bracket]"),
        "mean": mean.tolist(),
        "std": std.tolist(),
        "weights": w_np.tolist(),
        "bias": b_np,
        "bracket_bias": bracket_bias.tolist(),
        "population_instant_rate": {C.BRACKET_LABELS[i]: true_rate[i] for i in range(8)},
    }
    with open(MODEL_JSON, "w", encoding="utf-8") as f:
        json.dump(artifact, f, indent=2)
    print(f"[premove] wrote {MODEL_JSON}", flush=True)

    L = ["# Premove Classifier — Validation", "",
         "Artifact: JSON logistic regression (13 features + bias + per-bracket "
         "calibration intercepts). Measured = TRUE population instant rate "
         "from the full-parse counting pass; predicted = population-weighted "
         "mean P on held-out games.", "",
         "| Bracket | True instant rate | Predicted P | Dev | ±30% | "
         "P@5-10s | P@1-5s | P@<1s | Monotone |",
         "|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        bps = " | ".join("n/a" if np.isnan(v) else f"{v:.3f}" for v in r["band_ps"])
        L.append(f"| {r['bracket']} | {r['measured']:.3f} | {r['predicted']:.3f} "
                 f"| {r['dev']:.0%} | {'✅' if r['rate_ok'] else '❌'} | {bps} "
                 f"| {'✅' if r['mono'] else '❌'} |")
    L += ["", f"## Overall: {'PASS ✅' if passed else 'FAIL ❌'}"]
    with open(REPORT_MD, "w", encoding="utf-8") as f:
        f.write("\n".join(L) + "\n")
    print(f"[premove] wrote {REPORT_MD}; {'PASS' if passed else 'FAIL'}", flush=True)
    return 0 if passed else 3


if __name__ == "__main__":
    raise SystemExit(main())
