"""Boardroom v3 research demo — load every adopted model and run documented
sample inputs. CPU-only, no app, no GPU, no build.

    pip install onnxruntime numpy
    python demo.py

Expected output is pinned in README.md (deterministic: fixed RNG seeds).
"""

from __future__ import annotations

import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
MODELS = os.path.join(HERE, "..", "models")

BRACKET_LABELS = [
    "600-1000", "1000-1200", "1200-1400", "1400-1600",
    "1600-1800", "1800-2000", "2000-2200", "2200+",
]
QUANTILE_GRID = [0.05, 0.15, 0.25, 0.35, 0.45, 0.55, 0.65, 0.75, 0.85, 0.95]


def sample_from_quantiles(qs, u):
    """u in [0,1] -> think seconds (piecewise-linear, clamped to [q05, q95])."""
    if u <= QUANTILE_GRID[0]:
        return float(qs[0])
    if u >= QUANTILE_GRID[-1]:
        return float(qs[-1])
    for i in range(9):
        if QUANTILE_GRID[i] <= u <= QUANTILE_GRID[i + 1]:
            t = (u - QUANTILE_GRID[i]) / (QUANTILE_GRID[i + 1] - QUANTILE_GRID[i])
            return float(qs[i] * (1 - t) + qs[i + 1] * t)
    return float(qs[-1])


# ---------------------------------------------------------------------------
def time_model_demo():
    import onnxruntime as ort
    sess = ort.InferenceSession(os.path.join(MODELS, "time_model_v3.onnx"),
                                providers=["CPUExecutionProvider"])

    def features(bracket, initial_clock, clock_remaining, increment,
                 move_number, legal_moves, pieces, in_check, captures,
                 eval_cp, eval_swing_cp):
        x = np.zeros(18, dtype=np.float32)
        x[bracket] = 1.0
        x[8] = np.log1p(initial_clock) / 8.0
        x[9] = np.log1p(clock_remaining) / 8.0
        x[10] = increment / 30.0
        x[11] = np.log1p(move_number) / 8.0
        x[12] = legal_moves / 64.0
        x[13] = pieces / 64.0
        x[14] = 1.0 if in_check else 0.0
        x[15] = captures / 64.0
        x[16] = np.clip(eval_cp, -1000, 1000) / 1000.0
        x[17] = np.clip(eval_swing_cp, -2000, 2000) / 1000.0
        return x.reshape(1, -1)

    print("== time_model_v3.onnx (think-time quantiles, seconds) ==")
    cases = [
        ("1400-1600, 3+0 blitz, move 12, quiet middlegame",
         features(3, 180, 150, 2, 12, 32, 26, False, 3, 20, -15)),
        ("1400-1600, same position but big swing just happened (-350cp)",
         features(3, 180, 150, 2, 12, 32, 26, False, 3, 20, -350)),
        ("2200+, 1+0 bullet, 8s left, time scramble",
         features(7, 60, 8, 0, 31, 28, 14, True, 2, -80, 40)),
    ]
    for label, x in cases:
        (qs,) = sess.run(None, {"features": x})
        qs = qs[0]
        rng = np.random.default_rng(42)
        samples = [round(sample_from_quantiles(qs, u), 2)
                   for u in rng.random(3)]
        print(f"  {label}")
        print(f"    q05={qs[0]:.2f} q25={qs[2]:.2f} median={qs[4]:.2f} "
              f"q75={qs[6]:.2f} q95={qs[8]:.2f}  samples={samples}")


# ---------------------------------------------------------------------------
def premove_demo():
    art = json.load(open(os.path.join(MODELS, "premove_model_v3.json"),
                         encoding="utf-8"))
    bands = art["calibration"]["bands"]  # >60s, 30-60s, 10-30s, <10s
    buckets = art["calibration"]["move_buckets"]

    def predict(bracket, clock_s, increment_s, legal_moves, in_check,
                recapture, initial_clock_s, move_number):
        numerics = np.array([np.log1p(clock_s), increment_s, legal_moves,
                             1.0 if in_check else 0.0, 1.0 if recapture else 0.0,
                             np.log1p(initial_clock_s)])
        x = np.zeros(14)
        x[bracket] = 1.0
        x[8:] = (numerics - np.array(art["mean"])) / np.array(art["std"])
        logit = float(x @ np.array(art["weights"]) + art["bias"]
                      + art["bracket_bias"][bracket])
        band = next(i for i, (lo, hi) in enumerate(
            [(60, None), (30, 60), (10, 30), (0, 10)])
            if clock_s > lo and (hi is None or clock_s <= hi))
        label = BRACKET_LABELS[bracket]
        if recapture:
            logit += art["calibration"]["shift_recapture"][label][band]
        else:
            bucket = 0 if move_number <= 10 else 1 if move_number <= 20 \
                else 2 if move_number <= 30 else 3
            logit += art["calibration"]["shift_normal"][label][band][bucket]
        return 1 / (1 + np.exp(-logit))

    print("== premove_model_v3.json (P(instant reply)) ==")
    cases = [
        ("1800-2000, 10+0 game, 500s left, move 20, quiet",
         (5, 500, 0, 32, False, False, 600, 20)),
        ("1800-2000, same but 6s left (scramble)",
         (5, 6, 0, 32, False, False, 600, 20)),
        ("1800-2000, 500s left, recapture available (carve-out)",
         (5, 500, 0, 32, False, True, 600, 20)),
    ]
    for label, args in cases:
        print(f"  {label}: P = {predict(*args):.3f}")


# ---------------------------------------------------------------------------
def resign_demo():
    art = json.load(open(os.path.join(MODELS, "resign_model_v3.json"),
                         encoding="utf-8"))

    def predict(bracket, deficit_cp, move_number, clock_s):
        x = np.zeros(11)
        x[0] = deficit_cp / 1000.0
        x[1] = np.log1p(move_number)
        x[2] = np.log1p(clock_s)
        x[3 + bracket] = 1.0
        if deficit_cp < art["floor_deficit_cp"]:
            return 0.0
        logit = float(x @ np.array(art["weights"]) + art["bias"]
                      + art["bracket_bias"][bracket])
        return 1 / (1 + np.exp(-logit))

    print("== resign_model_v3.json (P(resign this position)) ==")
    cases = [
        ("1400-1600, -450cp, move 30, 90s left", (3, 450, 30, 90)),
        ("1400-1600, -150cp (below 200cp floor)", (3, 150, 30, 90)),
        ("2200+, -450cp, move 30, 90s left", (7, 450, 30, 90)),
    ]
    for label, args in cases:
        print(f"  {label}: P = {predict(*args):.3f}")


# ---------------------------------------------------------------------------
def error_demo():
    art = json.load(open(os.path.join(MODELS, "error_model_calibrated_v3.json"),
                         encoding="utf-8"))
    anchors = art["eloProbAnchors"]
    print("== error_model_calibrated_v3.json (P(error|cpl>100) by Elo) ==")
    for elo in (1200, 1500, 1900, 2300):
        p = min(anchors, key=lambda a: abs(a[0] - elo))
        print(f"  elo ~{elo}: P = {p[1]:.3f}")

    v5 = json.load(open(os.path.join(MODELS, "error_model_calibrated_v5.json"),
                        encoding="utf-8"))
    print("== error_model_calibrated_v5.json (delivery-corrected injection anchors) ==")
    for elo, p in v5["eloProbAnchors"]:
        print(f"  elo {elo}: anchor = {p:.4f}")


if __name__ == "__main__":
    time_model_demo()
    premove_demo()
    resign_demo()
    error_demo()
