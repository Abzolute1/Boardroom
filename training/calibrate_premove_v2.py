"""Hotfix Workstream A — premove classifier v2: per-(bracket × clock-band)
recalibration with a recapture carve-out.

The bug: v1's move_number feature dominates at high move counts, producing
~0.7 instant probability by move 35 REGARDLESS of remaining clock (in the
training data, late moves coincide with low clocks). A real 10+0 game vs the
1900 bot ran ~55% instants vs the ~15% true rate at high clock.

Fix choice (documented): post-hoc recalibration, NOT retraining. For each
(elo_bracket × clock_band) cell we shift the logit so the population-weighted
mean predicted P equals the TRUE measured rate (bands: >60s, 30-60s, 10-30s,
<10s — instant_population_bands4.json). Recaptures are a separate class: the
shift is NOT applied to recapture contexts (humans premove recaptures at any
clock; v1's recapture behavior was validated in the field and is preserved).

Validation (mandatory, §1 of the hotfix prompt):
  1. predicted rate within ±20% of measured in every (bracket × band) cell;
  2. no regression in the 10-30s / <10s scramble cells (they were good);
  3. recapture carve-out: model recapture P at >60s stays within ±20% of the
     measured recapture-premove rate (exactly measurable for the uncapped
     600-1000 bracket; weighted-sample estimate for the rest, flagged);
  4. replay of the exposing 10+0 Viktor game (movetext from history.json):
     instant rate at >60s clock drops from ~55% into the measured band.

Artifact: training/output/premove_model_v2.json (v1 never overwritten).

Usage: python training/calibrate_premove_v2.py
"""

from __future__ import annotations

import json
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from training import config as C  # noqa: E402

V1_JSON = f"{C.OUTPUT_DIR}/premove_model.json"
V2_JSON = f"{C.OUTPUT_DIR}/premove_model_v2.json"
REPORT_MD = f"{C.OUTPUT_DIR}/premove_v2_validation.md"
POP_JSON = f"{C.DATA_DIR}/instant_population_bands4.json"
HISTORY_JSON = os.path.join(os.environ.get("APPDATA", ""), "com.boardroom.app", "history.json")
THINK_LOG = os.path.join(os.environ.get("APPDATA", ""), "com.boardroom.app", "think_times.log")

BANDS = [(60.0, None, ">60s"), (30.0, 60.0, "30-60s"), (10.0, 30.0, "10-30s"),
         (0.0, 10.0, "<10s")]
RATE_TOL = 0.20
SHIFT_CLIP = 3.0
WEIGHT_CAP = 200.0


def band_of(clock: float) -> int:
    for i, (lo, hi, _n) in enumerate(BANDS):
        if clock > lo and (hi is None or clock <= hi):
            return i
    return len(BANDS) - 1


def logit(p: float) -> float:
    p = min(max(p, 1e-6), 1 - 1e-6)
    return math.log(p / (1 - p))


def build_xy(df, art):
    n = len(df)
    x = np.zeros((n, 14))
    x[np.arange(n), df["elo_bracket"].to_numpy()] = 1.0
    vals = np.column_stack([
        np.log1p(df["clock_remaining_s"].to_numpy()),
        df["increment_s"].to_numpy().astype(float),
        np.log1p(df["move_number"].to_numpy()),
        df["legal_moves"].to_numpy().astype(float),
        df["in_check"].to_numpy().astype(float),
        df["recapture_available"].to_numpy().astype(float),
    ])
    x[:, 8:] = (vals - np.array(art["mean"])) / np.array(art["std"])
    return x


def sigmoid(z):
    return 1 / (1 + np.exp(-z))


def main() -> int:
    import pandas as pd
    import pyarrow.parquet as pq

    art = json.load(open(V1_JSON, encoding="utf-8"))
    pop = json.load(open(POP_JSON, encoding="utf-8"))
    band_names = [n for _, _, n in BANDS]

    df = pq.read_table(f"{C.DATA_DIR}/instant_features.parquet").to_pandas()
    low = pq.read_table(f"{C.DATA_DIR}/lowclock_negatives.parquet").to_pandas()
    df = pd.concat([df, low], ignore_index=True)
    brackets = df["elo_bracket"].to_numpy()
    clocks = df["clock_remaining_s"].to_numpy()
    bands = np.array([band_of(c) for c in clocks])
    recaps = df["recapture_available"].to_numpy()
    y = df["instant"].to_numpy().astype(bool)

    x = build_xy(df, art)
    w = np.array(art["weights"])
    base_logit = x @ w + art["bias"] + np.array(art["bracket_bias"])[brackets]
    raw_p = sigmoid(base_logit)

    # ---- cell weights (restore population composition) ---------------------
    weights = np.ones(len(df))
    for b in range(8):
        for bi, name in enumerate(band_names):
            for cls, key in ((True, "instant"), (False, "normal")):
                m = (brackets == b) & (bands == bi) & (y == cls)
                sampled = m.sum()
                if not sampled:
                    continue
                total = pop["bands"][name][key][C.BRACKET_LABELS[b]]
                weights[m] = min(total / sampled, WEIGHT_CAP)

    # ---- calibration shifts (non-recapture rows only) ----------------------
    shifts = np.zeros((8, len(BANDS)))
    cell_report = {}
    for b in range(8):
        for bi, name in enumerate(band_names):
            m = (brackets == b) & (bands == bi) & ~recaps
            if m.sum() < 50:
                shifts[b, bi] = 0.0
                cell_report[(b, bi)] = {"skipped": True, "n": int(m.sum())}
                continue
            pos_true = pop["bands"][name]["instant"][C.BRACKET_LABELS[b]]
            neg_true = pop["bands"][name]["normal"][C.BRACKET_LABELS[b]]
            true_rate = pos_true / max(pos_true + neg_true, 1)
            pred_rate = float((raw_p[m] * weights[m]).sum() / weights[m].sum())
            shift = np.clip(logit(true_rate) - logit(pred_rate), -SHIFT_CLIP, SHIFT_CLIP)
            shifts[b, bi] = shift
            cell_report[(b, bi)] = {
                "n": int(m.sum()), "true_rate": round(true_rate, 4),
                "v1_pred": round(pred_rate, 4), "shift": round(float(shift), 3),
            }

    calibrated_logit = base_logit.copy()
    non_recap = ~recaps
    calibrated_logit[non_recap] += shifts[brackets[non_recap], bands[non_recap]]
    v2_p = sigmoid(calibrated_logit)

    # ---- validation 1+2: every cell within ±20%, scramble cells no worse ---
    passed = True
    val_rows = []
    for b in C.BOT_BRACKET_INDICES:
        for bi, name in enumerate(band_names):
            m = (brackets == b) & (bands == bi) & ~recaps
            if m.sum() < 50:
                continue
            pos_true = pop["bands"][name]["instant"][C.BRACKET_LABELS[b]]
            neg_true = pop["bands"][name]["normal"][C.BRACKET_LABELS[b]]
            true_rate = pos_true / max(pos_true + neg_true, 1)
            p_v1 = float((raw_p[m] * weights[m]).sum() / weights[m].sum())
            p_v2 = float((v2_p[m] * weights[m]).sum() / weights[m].sum())
            dev = abs(p_v2 - true_rate) / max(true_rate, 1e-9)
            scramble_ok = bi < 2 or p_v2 <= max(p_v1 * 1.2, true_rate * 1.2 + 0.02)
            ok = dev <= RATE_TOL
            passed &= ok and scramble_ok
            val_rows.append({"bracket": C.BRACKET_LABELS[b], "band": name,
                             "true": true_rate, "v1": p_v1, "v2": p_v2,
                             "dev": dev, "ok": ok, "scramble_ok": scramble_ok})

    # ---- validation 3: recapture carve-out ---------------------------------
    recap_rows = []
    for b in range(8):
        m = (brackets == b) & (bands == 0) & recaps
        if m.sum() < 20:
            recap_rows.append({"bracket": C.BRACKET_LABELS[b], "skipped": True,
                               "n": int(m.sum())})
            continue
        # measured recapture-premove rate (weighted sample estimate;
        # exact only for the uncapped 600-1000 bracket)
        pos_s = y[m].sum()
        neg_s = m.sum() - pos_s
        w_pos = 1.0 if b == 0 else None  # bracket 0 is uncapped → exact
        if b == 0:
            measured = pos_s / max(pos_s + neg_s * (pop["bands"][">60s"]["normal"][C.BRACKET_LABELS[0]] / max(neg_s, 1)), 1)
            exact = True
        else:
            wm = weights[m]
            measured = float((y[m] * wm).sum() / wm.sum())
            exact = False
        pred = float(raw_p[m].mean())
        dev = abs(pred - measured) / max(measured, 1e-9)
        ok = dev <= RATE_TOL
        passed &= ok
        recap_rows.append({"bracket": C.BRACKET_LABELS[b], "n": int(m.sum()),
                           "measured": round(float(measured), 4),
                           "pred": round(pred, 4), "dev": round(dev, 3),
                           "ok": ok, "exact": exact})

    # ---- validation 4: replay the exposing Viktor game ---------------------
    replay = replay_viktor_game(art, shifts)
    passed &= replay["v2_in_band"]

    # ---- artifact -----------------------------------------------------------
    v2 = dict(art)
    v2["version"] = 2
    v2["calibration"] = {
        "kind": "per-(bracket × clock-band) logit shift, non-recapture rows only",
        "bands": band_names,
        "shift": {C.BRACKET_LABELS[b]: [round(float(s), 4) for s in shifts[b]]
                  for b in range(8)},
        "recapture_passthrough": True,
        "source": "instant_population_bands4.json (full-parse counting pass)",
    }
    with open(V2_JSON, "w", encoding="utf-8") as f:
        json.dump(v2, f, indent=2)
    print(f"[v2] wrote {V2_JSON}", flush=True)

    # ---- report --------------------------------------------------------------
    L = ["# Premove Classifier v2 — Validation (clock-bug hotfix)", "",
         "Fix choice: post-hoc per-(bracket × clock-band) logit-shift "
         "recalibration (NOT retraining). Recaptures are a separate class — "
         "no shift applied (carve-out preserves high-clock recapture "
         "premoves).", "",
         "## 1-2. Per-cell rates (non-recapture contexts)", "",
         "| Bracket | Band | True | v1 pred | v2 pred | v2 dev ≤20% |",
         "|---|---|---|---|---|---|"]
    for r in val_rows:
        L.append(f"| {r['bracket']} | {r['band']} | {r['true']:.3f} | {r['v1']:.3f} "
                 f"| {r['v2']:.3f} | {'✅' if r['ok'] else '❌'} |")
    L += ["", "## 3. Recapture carve-out (>60s clock, raw model P preserved)", "",
          "| Bracket | n | Measured rate | Model P | Dev | Note |",
          "|---|---|---|---|---|---|"]
    for r in recap_rows:
        if r.get("skipped"):
            L.append(f"| {r['bracket']} | {r['n']} | — | — | — | too few rows |")
        else:
            L.append(f"| {r['bracket']} | {r['n']} | {r['measured']:.3f} | {r['pred']:.3f} "
                     f"| {r['dev']:.0%} | {'exact (uncapped bracket)' if r['exact'] else 'weighted estimate'} "
                     f"{'✅' if r['ok'] else '❌'} |")
    L += ["", "## 4. Replay of the exposing 10+0 Viktor game", "",
          f"- v1 instant rate at >60s clock: **{replay['v1_rate']:.0%}**",
          f"- v2 instant rate at >60s clock: **{replay['v2_rate']:.0%}** "
          f"(measured band rate {replay['band_rate']:.3f}, "
          f"{'IN BAND ✅' if replay['v2_in_band'] else 'OUT ❌'})",
          f"- v2 recapture premoves preserved: {replay['recap_instants']}",
          "", f"## Overall: {'PASS ✅' if passed else 'FAIL ❌'}"]
    with open(REPORT_MD, "w", encoding="utf-8") as f:
        f.write("\n".join(L) + "\n")
    print(f"[v2] wrote {REPORT_MD}; {'PASS' if passed else 'FAIL'}", flush=True)
    return 0 if passed else 3


def replay_viktor_game(art, shifts) -> dict:
    """Replay the exposing 10+0 game (history.json last Viktor game), scoring
    every bot position with v1 and v2. Rates = mean predicted P over his
    >60s-clock positions (deterministic expectation, no rolls)."""
    import chess
    hist = json.load(open(HISTORY_JSON, encoding="utf-8"))
    entry = next(e for e in reversed(hist) if e["botId"] == "veteran-viktor")
    body = entry["pgn"].split("\n\n")[1]
    tokens = [t for t in body.split() if not t.endswith(".")
              and t not in ("1-0", "0-1", "1/2-1/2", "*")]
    # clock trajectory from the think log (Viktor's last game, by move number)
    logs = [json.loads(l) for l in open(THINK_LOG, encoding="utf-8")]
    vik = [r for r in logs if r["botId"] == "veteran-viktor"]
    games, cur, prev = [], [], None
    for r in vik:
        if prev is not None and r["moveNumber"] < prev:
            games.append(cur)
            cur = []
        cur.append(r)
        prev = r["moveNumber"]
    games.append(cur)
    clock_by_move = {r["moveNumber"]: r["clockBeforeMs"] / 1000 for r in games[-1]}

    bracket = 5  # 1800-2000
    w = np.array(art["weights"])
    mean, std = np.array(art["mean"]), np.array(art["std"])
    bb = np.array(art["bracket_bias"])
    board = chess.Board()
    prev_capture_sq = None
    p1s, p2s, recap_flags = [], [], []
    for ply, san in enumerate(tokens):
        if ply % 2 == 1:  # Viktor is Black
            mn = ply // 2 + 1
            clock = clock_by_move.get(mn, 600.0)
            legal = list(board.legal_moves)
            recap = prev_capture_sq is not None and any(
                m.to_square == prev_capture_sq and board.is_capture(m) for m in legal)
            x = np.zeros(14)
            x[bracket] = 1.0
            vals = np.array([math.log1p(clock), 0.0, math.log1p(mn), len(legal),
                             1.0 if board.is_check() else 0.0, 1.0 if recap else 0.0])
            x[8:] = (vals - mean) / std
            base = float(x @ w + art["bias"] + bb[bracket])
            p1 = 1 / (1 + math.exp(-base))
            shift = 0.0 if recap else shifts[bracket, band_of(clock)]
            p2 = 1 / (1 + math.exp(-(base + shift)))
            if clock > 60:
                p1s.append(p1)
                p2s.append(p2)
                recap_flags.append(recap)
            mv = board.parse_san(san)
            board.push(mv)
            prev_capture_sq = None
        else:
            mv = board.parse_san(san)
            prev_capture_sq = mv.to_square if board.is_capture(mv) else None
            board.push(mv)
    pop = json.load(open(POP_JSON, encoding="utf-8"))
    pos_t = pop["bands"][">60s"]["instant"]["1800-2000"]
    neg_t = pop["bands"][">60s"]["normal"]["1800-2000"]
    band_rate = pos_t / (pos_t + neg_t)
    v2_rate = float(np.mean(p2s)) if p2s else 0.0
    return {
        "v1_rate": float(np.mean(p1s)) if p1s else 0.0,
        "v2_rate": v2_rate,
        "band_rate": band_rate,
        "v2_in_band": abs(v2_rate - band_rate) / max(band_rate, 1e-9) <= RATE_TOL,
        "recap_instants": sum(1 for p, r in zip(p2s, recap_flags)
                              if r and p > 0.5),
    }


if __name__ == "__main__":
    raise SystemExit(main())
