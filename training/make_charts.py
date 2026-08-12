"""Hotfix Workstream C — validation charts (backfill).

Generates PNG charts for every existing model/measurement artifact from the
data already on disk (no retraining). Standing rule (hotfix §3): no
validation report is complete without its charts.

Output: training/output/charts/*.png — every chart labeled with dataset
version, model version, and generation date.

Usage: python training/make_charts.py
"""

from __future__ import annotations

import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from training import config as C  # noqa: E402

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

CHARTS_DIR = f"{C.OUTPUT_DIR}/charts"
DATASET = f"lichess_{C.LICHESS_MONTH}"
DATE = time.strftime("%Y-%m-%d")


def _footer(fig, model_version: str):
    fig.text(0.99, 0.01, f"dataset: {DATASET} · model: {model_version} · generated {DATE}",
             ha="right", va="bottom", fontsize=7, color="gray")


def _band_masks(clock):
    return {
        ">60s": clock > 60,
        "10-60s": (clock > 10) & (clock <= 60),
        "<10s": clock <= 10,
    }


def chart_time_model(onnx_path: str, version: str, df) -> None:
    """Predicted (sampled from the quantile grid) vs measured think-time
    distributions, per bracket × clock band, log-x."""
    import onnxruntime as ort
    from training.train_time_model import build_features, sample_from_quantiles
    from training.train_time_model_v2 import build_features_v2

    sess = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
    is_v2 = version == "v2"
    fig, axes = plt.subplots(len(C.BOT_BRACKET_INDICES), 3,
                             figsize=(15, 2.2 * len(C.BOT_BRACKET_INDICES)), sharex=True)
    rng = np.random.default_rng(0)
    bins = np.logspace(-1, 2, 40)
    for row, b in enumerate(C.BOT_BRACKET_INDICES):
        sub = df[df["elo_bracket"] == b]
        if len(sub) > 100_000:
            sub = sub.sample(100_000, random_state=1)
        x = build_features_v2(sub) if is_v2 else build_features(sub)
        (qs,) = sess.run(None, {"features": x.astype(np.float32)})
        sim = sample_from_quantiles(qs, rng)
        real = sub["think_time_s"].to_numpy()
        clock = sub["clock_remaining_s"].to_numpy()
        masks = _band_masks(clock)
        for col, (band, m) in enumerate(masks.items()):
            ax = axes[row][col]
            ax.hist(real[m], bins=bins, density=True, alpha=0.55, label="measured", color="#2563eb")
            ax.hist(sim[m], bins=bins, density=True, alpha=0.55, label="model", color="#dc2626")
            ax.set_xscale("log")
            ax.set_title(f"{C.BRACKET_LABELS[b]} · {band}", fontsize=8)
            if row == 0 and col == 2:
                ax.legend(fontsize=7)
            ax.tick_params(labelsize=7)
    fig.suptitle(f"Time model {version}: predicted vs measured think-time distribution (log-x)", fontsize=11)
    fig.tight_layout(rect=(0, 0.02, 1, 0.99))
    _footer(fig, f"time_model_{version}.onnx")
    fig.savefig(f"{CHARTS_DIR}/time_model_{version}_distributions.png", dpi=110)
    plt.close(fig)
    print(f"[charts] time_model_{version}_distributions.png", flush=True)


def chart_premove() -> None:
    """Predicted vs measured instant rates per bracket × band, v1 vs v2."""
    v1 = json.load(open(f"{C.OUTPUT_DIR}/premove_model.json", encoding="utf-8"))
    v2 = json.load(open(f"{C.OUTPUT_DIR}/premove_model_v2.json", encoding="utf-8"))
    pop = json.load(open(f"{C.DATA_DIR}/instant_population_bands4.json", encoding="utf-8"))
    bands = [n for _, _, n in [(60.0, None, ">60s"), (30.0, 60.0, "30-60s"),
                               (10.0, 30.0, "10-30s"), (0.0, 10.0, "<10s")]]
    # measured from population counts; predicted = cell means from the two
    # validation reports (recomputed quickly from the sample)
    import pandas as pd
    import pyarrow.parquet as pq
    df = pq.read_table(f"{C.DATA_DIR}/instant_features.parquet").to_pandas()
    low = pq.read_table(f"{C.DATA_DIR}/lowclock_negatives.parquet").to_pandas()
    parts = [df, low]
    midneg_path = f"{C.DATA_DIR}/midgame_negatives.parquet"
    if os.path.exists(midneg_path):
        parts.append(pq.read_table(midneg_path).to_pandas())
    df = pd.concat(parts, ignore_index=True)

    def band_of(c):
        for i, (lo, hi, _n) in enumerate([(60.0, None, ""), (30.0, 60.0, ""),
                                          (10.0, 30.0, ""), (0.0, 10.0, "")]):
            if c > lo and (hi is None or c <= hi):
                return i
        return 3

    brackets = df["elo_bracket"].to_numpy()
    band_idx = np.array([band_of(c) for c in df["clock_remaining_s"]])
    buckets_idx = np.array([0 if mn <= 10 else (1 if mn <= 20 else (2 if mn <= 30 else 3))
                            for mn in df["move_number"]])
    y = df["instant"].to_numpy()
    # bucket-level weights (same as the v2 validation): make every
    # (bracket, band, bucket, class) cell population-representative
    MOVE_BUCKETS = ["1-10", "10-20", "20-30", "30+"]
    weights = np.ones(len(df))
    for b in range(8):
        label = C.BRACKET_LABELS[b]
        for bi, name in enumerate(bands):
            for ki, kb in enumerate(MOVE_BUCKETS):
                cell = pop["band_move"][label][f"{name}|{kb}"]
                for cls, key in ((True, "instant"), (False, "normal")):
                    m = (brackets == b) & (band_idx == bi) & (buckets_idx == ki) & (y == cls)
                    s = m.sum()
                    if s:
                        weights[m] = min(cell[key] / s, 10_000)

    def p_of(art, drop):
        import math
        if art.get("version") == 2:
            # variant C numerics: [clock, inc, legal, check, recap, initClock]
            feats = np.column_stack([
                np.log1p(df["clock_remaining_s"]),
                df["increment_s"].astype(float),
                df["legal_moves"].astype(float),
                df["in_check"].astype(float),
                df["recapture_available"].astype(float),
                np.log1p(df["initial_clock_s"]),
            ])
        else:
            feats = np.column_stack([
                np.log1p(df["clock_remaining_s"]),
                df["increment_s"].astype(float),
                np.log1p(df["move_number"]),
                df["legal_moves"].astype(float),
                df["in_check"].astype(float),
                df["recapture_available"].astype(float),
            ])
        n = len(df)
        x = np.zeros((n, 8 + feats.shape[1]))
        x[np.arange(n), brackets] = 1.0
        x[:, 8:] = (feats - np.array(art["mean"])) / np.array(art["std"])
        logit = x @ np.array(art["weights"]) + art["bias"] \
            + np.array(art["bracket_bias"])[brackets]
        if art.get("version") == 2:
            recaps = df["recapture_available"].to_numpy()
            cal = art["calibration"]
            sn = np.array([cal["shift_normal"][C.BRACKET_LABELS[b]] for b in brackets])
            sr = np.array([cal["shift_recapture"][C.BRACKET_LABELS[b]] for b in brackets])
            logit += np.where(recaps,
                              sr[np.arange(n), band_idx],
                              sn[np.arange(n), band_idx, buckets_idx])
        return 1 / (1 + np.exp(-logit))

    p1 = p_of(v1, False)
    p2 = p_of(v2, False)

    fig, axes = plt.subplots(1, 4, figsize=(16, 4.5), sharey=False)
    for bi, name in enumerate(bands):
        ax = axes[bi]
        labels, meas, pred1, pred2 = [], [], [], []
        for b in C.BOT_BRACKET_INDICES:
            m = (brackets == b) & (band_idx == bi)
            pos_t = pop["bands"][name]["instant"][C.BRACKET_LABELS[b]]
            neg_t = pop["bands"][name]["normal"][C.BRACKET_LABELS[b]]
            labels.append(C.BRACKET_LABELS[b].replace("-", "–"))
            meas.append(pos_t / (pos_t + neg_t))
            pred1.append(float((p1[m] * weights[m]).sum() / weights[m].sum()))
            pred2.append(float((p2[m] * weights[m]).sum() / weights[m].sum()))
        xpos = np.arange(len(labels))
        ax.bar(xpos - 0.28, meas, 0.26, label="measured", color="#2563eb")
        ax.bar(xpos, pred1, 0.26, label="v1", color="#dc2626", alpha=0.8)
        ax.bar(xpos + 0.28, pred2, 0.26, label="v2", color="#16a34a", alpha=0.8)
        ax.set_xticks(xpos, labels, fontsize=7, rotation=30)
        ax.set_title(f"clock {name}", fontsize=9)
        if bi == 0:
            ax.legend(fontsize=7)
    fig.suptitle("Premove classifier: instant rate per bracket × clock band — measured vs v1 vs v2", fontsize=11)
    fig.tight_layout(rect=(0, 0.03, 1, 0.97))
    _footer(fig, "premove_model.json (v1) + premove_model_v2.json")
    fig.savefig(f"{CHARTS_DIR}/premove_rates_v1_v2.png", dpi=110)
    plt.close(fig)
    print("[charts] premove_rates_v1_v2.png", flush=True)


def chart_resignation() -> None:
    """Predicted vs measured resignation rate by deficit bucket per bracket."""
    import pandas as pd
    import pyarrow.parquet as pq
    art = json.load(open(f"{C.OUTPUT_DIR}/resign_model.json", encoding="utf-8"))
    df = pq.read_table(C.ANNOT_RESIGN_PARQUET).to_pandas()
    ev = np.where(df["side"] == "w", df["eval_white"], -df["eval_white"])
    df["deficit"] = -ev
    df = df[df["bracket"].notna()].copy()
    df["bracket"] = df["bracket"].astype(int)
    w = np.array(art["weights"])
    bbias = np.array(art["bracket_bias"])

    def predict(d):
        n = len(d)
        x = np.zeros((n, 11))
        x[:, 0] = d["deficit"].to_numpy() / 1000.0
        x[:, 1] = np.log1p(d["move_number"].to_numpy())
        x[:, 2] = np.log1p(d["clock_remaining_s"].fillna(art["clock_impute_s"]).to_numpy())
        x[np.arange(n), 3 + d["bracket"].to_numpy()] = 1.0
        p = 1 / (1 + np.exp(-(x @ w + art["bias"] + bbias[d["bracket"].to_numpy()])))
        return np.where(d["deficit"].to_numpy() < art["floor_deficit_cp"], 0.0, p)

    df["p"] = predict(df)
    buckets = [(200, 300), (300, 400), (400, 600), (600, 1100)]
    fig, axes = plt.subplots(1, 4, figsize=(16, 4), sharey=False)
    for ax, (lo, hi) in zip(axes, buckets):
        sub = df[(df["deficit"] >= lo) & (df["deficit"] < hi)]
        labels, meas, pred = [], [], []
        for b in C.BOT_BRACKET_INDICES:
            s = sub[sub["bracket"] == b]
            if len(s) < 20:
                continue
            labels.append(C.BRACKET_LABELS[b])
            meas.append(float(s["resigned"].mean()))
            pred.append(float(s["p"].mean()))
        xpos = np.arange(len(labels))
        ax.bar(xpos - 0.2, meas, 0.38, label="measured (sample)", color="#2563eb")
        ax.bar(xpos + 0.2, pred, 0.38, label="model", color="#dc2626", alpha=0.85)
        ax.set_xticks(xpos, [l.replace("-", "–") for l in labels], fontsize=7, rotation=30)
        ax.set_title(f"deficit {lo}–{hi}cp" if hi < 1100 else f"deficit {lo}+cp", fontsize=9)
        if lo == 200:
            ax.legend(fontsize=7)
    fig.suptitle("Resignation model: rate by deficit bucket per bracket "
                 "(case-control sample shares; per-bracket intercepts calibrated "
                 "to game-level measurement)", fontsize=10)
    fig.tight_layout(rect=(0, 0.03, 1, 0.96))
    _footer(fig, "resign_model.json v1")
    fig.savefig(f"{CHARTS_DIR}/resignation_by_deficit.png", dpi=110)
    plt.close(fig)
    print("[charts] resignation_by_deficit.png", flush=True)


def chart_error_calibration() -> None:
    """Measured vs hand-tuned error frequency and size per bracket."""
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from training.calibrate_error_model import HAND_TUNED

    meas_freq, meas_size = {}, {}
    for b in C.BOT_BRACKET_INDICES:
        label = C.BRACKET_LABELS[b]
        cpls = []
        with open(f"{C.CALIB_CHECKPOINT_DIR}/results_{label}.jsonl", encoding="utf-8") as f:
            for line in f:
                cpls.append(json.loads(line)["cpl"])
        cpls = np.array(cpls, dtype=float)
        errors = cpls[cpls > C.CALIB_ERROR_CPL_THRESHOLD]
        meas_freq[label] = float((cpls > C.CALIB_ERROR_CPL_THRESHOLD).mean())
        meas_size[label] = float(np.percentile(errors, 75)) if len(errors) else 0.0

    midpoints = {"1000-1200": 1100, "1200-1400": 1300, "1400-1600": 1500,
                 "1600-1800": 1700, "1800-2000": 1900, "2000-2200": 2100, "2200+": 2300}
    hand = HAND_TUNED["anchors"]

    def interp(elo):
        if elo <= hand[0][0]:
            return hand[0][1]
        for (e0, p0), (e1, p1) in zip(hand, hand[1:]):
            if e0 <= elo <= e1:
                return p0 + (p1 - p0) * (elo - e0) / (e1 - e0)
        return hand[-1][1]

    labels = list(meas_freq.keys())
    xpos = np.arange(len(labels))
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))
    ax1.bar(xpos - 0.2, [meas_freq[l] for l in labels], 0.38, label="measured", color="#2563eb")
    ax1.bar(xpos + 0.2, [interp(midpoints[l]) for l in labels], 0.38, label="hand-tuned", color="#dc2626", alpha=0.85)
    ax1.set_xticks(xpos, [l.replace("-", "–") for l in labels], fontsize=8, rotation=30)
    ax1.set_title("Error frequency (share of moves with cpl > 100)")
    ax1.legend(fontsize=8)
    ax2.bar(xpos - 0.2, [meas_size[l] for l in labels], 0.38, label="measured p75 of error cpl", color="#2563eb")
    ax2.set_xticks(xpos, [l.replace("-", "–") for l in labels], fontsize=8, rotation=30)
    ax2.set_title("Error size (p75 of centipawn loss among errors)")
    ax2.legend(fontsize=8)
    fig.suptitle("Error-model calibration: measured vs hand-tuned", fontsize=11)
    fig.tight_layout(rect=(0, 0.03, 1, 0.96))
    _footer(fig, "error_model_calibrated.json v1 (depth-10 Stockfish annotation)")
    fig.savefig(f"{CHARTS_DIR}/error_calibration.png", dpi=110)
    plt.close(fig)
    print("[charts] error_calibration.png", flush=True)


def main() -> int:
    os.makedirs(CHARTS_DIR, exist_ok=True)
    import pandas as pd
    import pyarrow.parquet as pq

    feats = pq.read_table(C.FEATURES_PARQUET).to_pandas()
    annot = pq.read_table(C.ANNOT_TIME_PARQUET).to_pandas()
    df_v2 = feats.merge(
        annot[["game_id", "ply", "eval_cp_normalized", "eval_swing_cp"]],
        on=["game_id", "ply"], how="inner")

    chart_time_model(C.TIME_MODEL_ONNX, "v1", feats)
    chart_time_model(f"{C.OUTPUT_DIR}/time_model_v2.onnx", "v2", df_v2)
    chart_premove()
    chart_resignation()
    chart_error_calibration()
    print("[charts] done. Note: no Phase 5 (tilt/lure) measurement reports exist "
          "yet — nothing to chart there.", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
