"""Fit per-bracket pace-dispersion (sigma_pace) for the time model.

Background (documented in the validation report): measured per-bracket flag
rates in blitz decline with rating (0.247 -> 0.119), but measured per-bracket
TOTAL clock consumption is rating-invariant (~0.7 of budget at p50, 0.99 at
p90 for every bracket). The decline is therefore mostly NOT time management —
it is resignation/disconnect behavior (weak players play lost positions to
the flag; strong players resign). A pure per-move time model produces flat
flag rates across brackets.

To make bots flag at human rates per bracket (the product goal of §3.3.3 and
§6.5) we keep the learned per-move quantile model untouched and add ONE
latent per-game factor, g = shift_b * exp(sigma_b * z), z ~ N(0,1), sampled
once per game per bot. sigma_b (dispersion) and shift_b (downward
"time-discipline" offset for strong brackets, whose real counterparts resign
instead of riding the clock to zero) are CALIBRATED per bracket (this
script, bisection) so the §3.3.3 simulation reproduces the measured flag
rate. This is disclosed calibration, not independent validation; every other
§3.3 item remains a true prediction of the learned model.

Usage: python training/fit_pace_sigma.py
"""

from __future__ import annotations

import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from training import config as C  # noqa: E402

PACE_SIGMA_JSON = f"{C.OUTPUT_DIR}/pace_sigma.json"
N_GAMES = 500
SEED = 17


def bracket_of(elo):
    for i, (lo, hi) in enumerate(C.ELO_BRACKETS):
        if lo <= elo < hi:
            return i
    return None


def load_games():
    import pyarrow.parquet as pq
    return pq.read_table(
        C.GAMES_PARQUET,
        columns=["game_id", "movetext", "termination", "result",
                 "white_elo", "black_elo", "initial_clock_s", "increment_s"],
        filters=[("increment_s", "=", 0),
                 ("initial_clock_s", ">=", C.FLAG_SIM_TC_BASE_S - C.FLAG_SIM_TC_TOL_S),
                 ("initial_clock_s", "<=", C.FLAG_SIM_TC_BASE_S + C.FLAG_SIM_TC_TOL_S)],
    ).to_pandas()


def measured_flag_rates(games) -> dict[int, float]:
    rates = {}
    for b in C.BOT_BRACKET_INDICES:
        cand = games[(games["white_elo"].map(bracket_of) == b)
                     | (games["black_elo"].map(bracket_of) == b)]
        tf = cand["termination"] == "time forfeit"
        flags = (tf & (((cand["result"] == "0-1") & (cand["white_elo"].map(bracket_of) == b))
                       | ((cand["result"] == "1-0") & (cand["black_elo"].map(bracket_of) == b)))).sum()
        pg = int((cand["white_elo"].map(bracket_of) == b).sum()
                 + (cand["black_elo"].map(bracket_of) == b).sum())
        rates[b] = float(flags / max(pg, 1))
    return rates


def precompute(bracket: int, games, sess):
    """Replay positions once; store per-player feature sequences (clock
    column filled at sample time)."""
    import chess
    cand = games[(games["white_elo"].map(bracket_of) == bracket)
                 | (games["black_elo"].map(bracket_of) == bracket)]
    sample = cand.sample(min(N_GAMES, len(cand)), random_state=5)
    players = []
    for g in sample.itertuples(index=False):
        for side, elo in ((0, g.white_elo), (1, g.black_elo)):
            if bracket_of(elo) != bracket:
                continue
            board = chess.Board()
            feats = []
            for ply, san in enumerate(g.movetext.split()):
                if ply % 2 == side:
                    legal = list(board.legal_moves)
                    caps = sum(1 for mv in legal if board.is_capture(mv))
                    feats.append((ply // 2 + 1, len(legal),
                                  chess.popcount(board.occupied),
                                  board.is_check(), caps))
                try:
                    board.push_san(san)
                except ValueError:
                    break
            if feats:
                players.append((float(g.initial_clock_s), feats))
    return players


def sim_flag_rate(players, bracket: int, sigma: float, sess, seed: int,
                  shift: float = 1.0) -> float:
    from training.train_time_model import predict_quantiles, sample_from_quantiles
    rng = np.random.default_rng(seed)
    flags = 0
    for initial, feats in players:
        pace = (np.exp(sigma * rng.standard_normal()) if sigma > 0 else 1.0) * shift
        clock = initial
        for mn, lm, pc, chk, cp in feats:
            x = np.zeros((1, C.FEATURE_DIM), dtype=np.float32)
            x[0, bracket] = 1
            x[0, 8] = np.log1p(initial) / C.LN1P_SCALE
            x[0, 9] = np.log1p(max(clock, 0.01)) / C.LN1P_SCALE
            x[0, 11] = np.log1p(mn) / C.LN1P_SCALE
            x[0, 12] = lm / C.COUNT_SCALE
            x[0, 13] = pc / C.COUNT_SCALE
            x[0, 14] = 1.0 if chk else 0.0
            x[0, 15] = cp / C.COUNT_SCALE
            s = sample_from_quantiles(predict_quantiles(sess, x), rng)[0] * pace
            clock -= s
            if clock <= 0:
                flags += 1
                break
    return flags / max(len(players), 1)


def fit():
    import onnxruntime as ort
    sess = ort.InferenceSession(C.TIME_MODEL_ONNX, providers=["CPUExecutionProvider"])
    games = load_games()
    measured = measured_flag_rates(games)
    print("[pace] measured flag rates:",
          {C.BRACKET_LABELS[b]: round(r, 4) for b, r in measured.items()}, flush=True)

    fitted: dict[str, dict] = {}
    for b in C.BOT_BRACKET_INDICES:
        label = C.BRACKET_LABELS[b]
        target = measured[b]
        players = precompute(b, games, sess)
        # 1) bisection on sigma in [0, 1.5]: sim rate increases with sigma
        lo, hi = 0.0, 1.5
        best_sigma, best_rate = 0.0, sim_flag_rate(players, b, 0.0, sess, SEED)
        for _ in range(8):
            mid = 0.5 * (lo + hi)
            rate = sim_flag_rate(players, b, mid, sess, SEED)
            if abs(rate - target) < abs(best_rate - target):
                best_sigma, best_rate = mid, rate
            if rate < target:
                lo = mid
            else:
                hi = mid
        # 2) if sigma alone overshoots (strong brackets' resignation effect:
        # they never ride the clock to zero), add a downward "time-discipline"
        # shift — bisection on shift in [0.7, 1.0]: rate decreases with shift.
        shift = 1.0
        if best_rate > target:
            lo, hi = 0.7, 1.0
            for _ in range(6):
                mid = 0.5 * (lo + hi)
                rate = sim_flag_rate(players, b, best_sigma, sess, SEED, shift=mid)
                if abs(rate - target) < abs(best_rate - target):
                    shift, best_rate = mid, rate
                if rate > target:
                    hi = mid
                else:
                    lo = mid
        fitted[label] = {"sigma_pace": round(best_sigma, 3),
                         "pace_shift": round(shift, 3),
                         "target_flag_rate": round(target, 4),
                         "sim_flag_rate": round(best_rate, 4),
                         "players_simulated": len(players)}
        print(f"[pace] {label}: sigma={best_sigma:.3f} shift={shift:.3f} "
              f"-> sim {best_rate:.3f} (target {target:.3f})", flush=True)

    os.makedirs(C.OUTPUT_DIR, exist_ok=True)
    with open(PACE_SIGMA_JSON, "w", encoding="utf-8") as f:
        json.dump(fitted, f, indent=2)
    print(f"[pace] wrote {PACE_SIGMA_JSON}", flush=True)


if __name__ == "__main__":
    fit()
