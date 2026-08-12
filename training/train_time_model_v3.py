"""Phase v3 Workstream C — time model v3 (blank slate, same blueprint).

Same architecture/features as v2 (18-dim: v1's 16 + eval + eval swing), same
quantile head, same per-game pace factor design, train/val split by game —
trained from FRESH random weights on the 2026-06 dataset (35M feature rows)
joined to the v3 depth-10 annotations. v2 is never overwritten.

Head-to-head is against the INCUMBENT v2 (not v1): distributional fit per
bracket x clock band, absurd-output rate, critical-moment ratio vs measured,
replay flag simulation (500 blitz games/bracket) with v3-refitted pace
sigma/shift. The incumbent runs the SAME 18-dim feature builder (identical
blueprint), so the comparison is exact.

Capacity experiment (§4.4): --wide trains ONE 2x-width variant
((256,256,128) instead of (128,128,64)) to time_model_v3_wide.onnx, same
data/features. Its fate is decided by the §5 head-to-head, not here.

Usage: python training/train_time_model_v3.py [--wide] [--validate-only]
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from training import config as C  # noqa: E402
from training import config_v3 as CV3  # noqa: E402
from training import train_time_model_v2 as T  # noqa: E402
from training.train_time_model import (  # noqa: E402
    pinball_loss, quantile_eval, sample_from_quantiles,
)

# --- retarget the dataset this process sees to v3 ---------------------------
C.GAMES_PARQUET = CV3.GAMES_PARQUET
C.MOVES_PARQUET = CV3.MOVES_PARQUET
C.FEATURES_PARQUET = f"{CV3.DATA_DIR}/train_features.parquet"
C.ANNOT_TIME_PARQUET = f"{CV3.DATA_DIR}/annot_time.parquet"

V3_ONNX = f"{C.OUTPUT_DIR}/time_model_v3.onnx"
V3_PT = f"{C.OUTPUT_DIR}/time_model_v3.pt"
V3W_ONNX = f"{C.OUTPUT_DIR}/time_model_v3_wide.onnx"
V3W_PT = f"{C.OUTPUT_DIR}/time_model_v3_wide.pt"
V3_REPORT_MD = f"{C.OUTPUT_DIR}/time_model_v3_validation.md"
V3_FLAG_ANNOT_JSONL = "training/checkpoints/v3/flagsim_annot.jsonl"
PACE_V3_JSON = f"{C.OUTPUT_DIR}/pace_sigma_v3.json"
INCUMBENT_ONNX = f"{C.OUTPUT_DIR}/time_model_v2.onnx"

# the shared v2 helpers read these module globals at call time
T.V2_FLAG_ANNOT_JSONL = V3_FLAG_ANNOT_JSONL
import training.fit_pace_sigma as FPS  # noqa: E402
FPS.PACE_SIGMA_JSON = PACE_V3_JSON  # (see note: v2's .replace() is a no-op here)


def load_annotated_frame():
    """Join v3 annotations with v3 feature rows: the 35M-move sample features
    PLUS the dedicated annot-coverage pass (annot_features.parquet) so the
    join keeps ~all 2M annotated positions."""
    import pandas as pd
    import pyarrow.parquet as pq
    annot = pq.read_table(C.ANNOT_TIME_PARQUET).to_pandas()
    feats = pq.read_table(C.FEATURES_PARQUET).to_pandas()
    extra_path = f"{CV3.DATA_DIR}/annot_features.parquet"
    if os.path.exists(extra_path):
        feats = pd.concat([feats, pq.read_table(extra_path).to_pandas()],
                          ignore_index=True)
        feats = feats.drop_duplicates(subset=["game_id", "ply"])
    df = feats.merge(
        annot[["game_id", "ply", "eval_cp_normalized", "eval_swing_cp"]],
        on=["game_id", "ply"], how="inner")
    print(f"[v3] annotated training frame: {len(df):,} rows", flush=True)
    return df


class TimeModelV3(T.TimeModelV2):
    pass


class TimeModelV3Wide(T.TimeModel):
    """2x-width capacity variant: (256,256,128)."""

    def __init__(self):
        super().__init__()
        import torch.nn as nn
        layers: list[nn.Module] = []
        din = T.V2_FEATURE_DIM
        for h in (256, 256, 128):
            layers += [nn.Linear(din, h), nn.ReLU()]
            din = h
        self.body = nn.Sequential(*layers)
        self.head = nn.Linear(din, C.N_QUANTILES)


def train(device, df, model, out_pt: str):
    import torch
    game_ids = df["game_id"].to_numpy()
    val_games = np.mod(game_ids, 1_000_000) < int(C.VAL_GAME_FRACTION * 1_000_000)
    x = T.build_features_v2(df)
    # dequantization jitter: 2026-06 thinks are integer seconds too (measured
    # in the dataset report) — same U(-0.5,+0.5) convention as v2.
    rng = np.random.default_rng(13)
    y = np.clip(df["think_time_s"].to_numpy().astype(np.float32)
                + rng.uniform(-0.5, 0.5, len(df)).astype(np.float32),
                C.TARGET_MIN_S, C.TARGET_MAX_S)
    xtr = torch.from_numpy(x[~val_games]).to(device)
    ytr = torch.from_numpy(y[~val_games]).to(device)
    xva = torch.from_numpy(x[val_games])
    yva = torch.from_numpy(y[val_games])
    model = model.to(device)
    opt = torch.optim.Adam(model.parameters(), lr=C.TRAIN_LR)
    n = len(xtr)
    for epoch in range(C.TRAIN_EPOCHS):
        perm = torch.randperm(n, device=device)
        tot = 0.0
        for i in range(0, n, C.TRAIN_BATCH_SIZE):
            idx = perm[i:i + C.TRAIN_BATCH_SIZE]
            loss = pinball_loss(model(xtr[idx]), ytr[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot += loss.item() * len(idx)
        with torch.no_grad():
            vl = pinball_loss(model(xva.to(device)), yva.to(device)).item()
        print(f"[v3] epoch {epoch+1}/{C.TRAIN_EPOCHS} train {tot/n:.4f} "
              f"val {vl:.4f}", flush=True)
    torch.save(model.state_dict(), out_pt)
    return model


def export_onnx(model, device, out_onnx: str) -> None:
    import torch
    model.eval().cpu()
    dummy = torch.zeros(1, T.V2_FEATURE_DIM)
    torch.onnx.export(
        model, dummy, out_onnx,
        input_names=["features"], output_names=["quantiles"],
        dynamic_axes={"features": {0: "batch"}, "quantiles": {0: "batch"}},
        opset_version=17)
    print(f"[v3] wrote {out_onnx} ({os.path.getsize(out_onnx):,} bytes) "
          "opset=17", flush=True)
    model.to(device)


def parity_check(model, onnx_path: str) -> float:
    import onnxruntime as ort
    import torch
    sess = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
    rng = np.random.default_rng(0)
    x = rng.random((C.ONNX_PARITY_SAMPLES, T.V2_FEATURE_DIM)).astype(np.float32)
    x[:, :8] = 0.0
    x[np.arange(len(x)), rng.integers(0, 8, len(x))] = 1.0
    with torch.no_grad():
        q_t = model(torch.from_numpy(x)).numpy()
    (q_o,) = sess.run(None, {"features": x})
    diff = float(np.abs(q_t - q_o).max())
    ok = diff < C.ONNX_PARITY_TOL
    print(f"[v3 parity] max |diff|: {diff:.2e} ({'PASS' if ok else 'FAIL'})",
          flush=True)
    if not ok:
        raise RuntimeError("v3 ONNX parity failed")
    return diff


def fit_incumbent(sess, df) -> dict:
    """Distributional fit of the incumbent v2 on the SAME v3 annotated subset
    (same 18-dim builder — identical blueprint)."""
    out = {}
    for b in C.BOT_BRACKET_INDICES:
        label = C.BRACKET_LABELS[b]
        sub = df[df["elo_bracket"] == b]
        qs = T._predict(sess, T.build_features_v2(sub))
        med_model = quantile_eval(qs, 0.50)
        p90_model = quantile_eval(qs, 0.90)
        bands = {}
        for lo, hi, name in C.CLOCK_BANDS:
            mask = sub["clock_remaining_s"].to_numpy() > lo
            if hi is not None:
                mask &= sub["clock_remaining_s"].to_numpy() <= hi
            if mask.sum() < 100:
                bands[name] = None
                continue
            real = T._jitter(sub["think_time_s"].to_numpy()[mask])
            bands[name] = {
                "median_dev": round(T._interval_dev(float(np.median(med_model[mask])),
                                                    float(np.median(real))), 3),
                "p90_dev": round(T._interval_dev(float(np.median(p90_model[mask])),
                                                 float(np.percentile(real, 90))), 3),
            }
        out[label] = bands
    return out


def fit_pace_v3(onnx_path: str, pace_json: str) -> None:
    """Refit pace sigma/shift on v3 games (fit_pace_sigma_v2 logic, v3
    paths — no new engine evals, uses the v3 flagsim cache)."""
    import training.fit_pace_sigma_v2 as F
    F.V2_ONNX = onnx_path
    F.V2_FLAG_ANNOT_JSONL = V3_FLAG_ANNOT_JSONL
    F.PACE_V2_JSON = pace_json
    F.main()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--wide", action="store_true",
                    help="train the 2x-width capacity variant instead")
    ap.add_argument("--validate-only", action="store_true")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 4) - 2))
    args = ap.parse_args()

    out_onnx = V3W_ONNX if args.wide else V3_ONNX
    out_pt = V3W_PT if args.wide else V3_PT
    pace_json = PACE_V3_JSON.replace(".json", "_wide.json") if args.wide else PACE_V3_JSON
    FPS.PACE_SIGMA_JSON = pace_json  # flag_sim_v2's .replace() is a no-op here

    import onnxruntime as ort
    parity_diff = None
    df = load_annotated_frame()
    if not args.validate_only:
        import torch
        device = "cuda" if torch.cuda.is_available() else "cpu"
        print(f"[v3] device: {device} ({'WIDE 2x capacity variant' if args.wide else 'normal width'})",
              flush=True)
        model = TimeModelV3Wide() if args.wide else TimeModelV3()
        model = train(device, df, model, out_pt)
        export_onnx(model, device, out_onnx)
        parity_diff = parity_check(model.cpu(), out_onnx)

    sess = ort.InferenceSession(out_onnx, providers=["CPUExecutionProvider"])
    inc_sess = ort.InferenceSession(INCUMBENT_ONNX,
                                    providers=["CPUExecutionProvider"])

    fit_v3 = T.fit_table(sess, df)
    fit_inc = fit_incumbent(inc_sess, df)

    fit_ok = True
    worse_cells = []
    for label, bands in fit_v3.items():
        for band, d in bands.items():
            if d is None or fit_inc[label][band] is None:
                continue
            vd = fit_inc[label][band]
            if (d["median_dev"] > C.FIT_MEDIAN_TOL
                    or d["p90_dev"] > C.FIT_P90_TOL
                    or d["median_dev"] > vd["median_dev"] + 0.10
                    or d["p90_dev"] > vd["p90_dev"] + 0.10):
                fit_ok = False
                worse_cells.append(f"{label} {band}")

    abs_v3 = T.absurd_rate(sess, df)
    abs_ok = abs_v3 < C.RAW_OUTLIER_MAX_RATE
    cm = T.critical_moment(sess, df)

    print("[v3] annotating flag-sim positions (engine pass)...", flush=True)
    T._annotate_flagsim_positions(args.workers)
    print("[v3] refitting pace sigma/shift...", flush=True)
    fit_pace_v3(out_onnx, pace_json)
    fs = T.flag_sim_v2(sess)
    fs_ok = True
    rates = []
    for b in C.BOT_BRACKET_INDICES:
        d = fs[C.BRACKET_LABELS[b]]
        m = d["measured_flag_rate"]
        within = 0.5 * m <= d["sim_flag_rate"] <= 1.5 * m
        fs_ok &= within
        rates.append(d["sim_flag_rate"])
    mono = all(rates[i] >= rates[i + 1] - C.FLAG_MONO_TOL
               for i in range(len(rates) - 1))
    # NOTE: the 2026 measured flag-rate gradient RISES with rating (dataset
    # report), so monotonicity is reported as a finding, not enforced on v3 —
    # the pace fit targets the measured rates, whatever their shape.
    fs_ok &= rates[0] > 0

    passed = fit_ok and abs_ok and cm["pass"] and fs_ok

    tag = "v3-wide" if args.wide else "v3"
    L = [f"# Time Model {tag} — Validation (2026-06 blank-slate retrain)", ""]
    if parity_diff is not None:
        L.append(f"ONNX parity: max |diff| = {parity_diff:.2e} — PASS (opset 17)")
    L += ["", "## 1. Distributional fit vs incumbent v2 (head-to-head, v3 "
          "annotated subset)", "",
          "| Bracket | Band | v3 med dev | v2 med dev | v3 p90 dev | v2 p90 dev |",
          "|---|---|---|---|---|---|"]
    for label, bands in fit_v3.items():
        for band, d in bands.items():
            if d is None:
                continue
            vd = fit_inc[label][band]
            L.append(f"| {label} | {band} | {d['median_dev']:.0%} | "
                     f"{vd['median_dev']:.0%} | {d['p90_dev']:.0%} | {vd['p90_dev']:.0%} |")
    L += ["", f"Equal-or-better (absolute tolerances + ≤0.10 behind v2 in any "
          f"cell): **{'PASS' if fit_ok else 'FAIL: ' + ', '.join(worse_cells)}**",
          f"Absurd-output rate: **{abs_v3:.4%}** (max 0.1%) — "
          f"{'PASS' if abs_ok else 'FAIL'}",
          "", "## 2. Critical-moment test", "",
          f"Aggregate (count-weighted) model ratio: **{cm['agg_model_ratio']}×**; "
          f"measured ratio in 2026-06 data: **{cm['agg_measured_ratio']}×**; "
          f"within ±{cm['tol']:.0%}: {'PASS' if cm['pass'] else 'FAIL'}", "",
          "| Cell | Measured ratio | Model ratio | n hot | n quiet |",
          "|---|---|---|---|---|"]
    for cell, d in cm["cells"].items():
        L.append(f"| {cell} | {d['measured_ratio']} | {d['model_ratio']} "
                 f"| {d['n_hot']:,} | {d['n_quiet']:,} |")
    L += ["", "## 3. Flag simulation (v3 features, v3 pace fit)", "",
          "| Bracket | Sim | Measured (2026) | Within ±50% |", "|---|---|---|---|"]
    for label, d in fs.items():
        m = d["measured_flag_rate"]
        L.append(f"| {label} | {d['sim_flag_rate']:.3f} | {m:.3f} | "
                 f"{'✅' if 0.5*m <= d['sim_flag_rate'] <= 1.5*m else '❌'} |")
    L += ["", f"Sim-rate gradient across brackets (2026 measured gradient "
          f"RISES with rating — reported as a finding, not gated): {rates}",
          "", f"## Overall: {'PASS ✅' if passed else 'FAIL ❌'}"]
    with open(V3_REPORT_MD if not args.wide else V3_REPORT_MD.replace(
            ".md", "_wide.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(L) + "\n")
    print(f"[v3] wrote report; {'PASS' if passed else 'FAIL'}", flush=True)
    return 0 if passed else 3


if __name__ == "__main__":
    raise SystemExit(main())
