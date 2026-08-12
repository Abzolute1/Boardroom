"""Phase 4, Workstream B — fit per-bracket pace sigma/shift for time model v2.

Same disclosed calibration as Phase 3's fit_pace_sigma.py, but for the v2
model: v2 thinks longer in critical moments (by design), so v1's pace
factors overshoot flag rates. Uses the cached v2 flag-sim annotations
(train_time_model_v2._annotate_flagsim_positions) — no new engine evals.

Output: training/output/pace_sigma_v2.json
"""

from __future__ import annotations

import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from training import config as C  # noqa: E402
from training.train_time_model_v2 import (  # noqa: E402
    V2_FEATURE_DIM, V2_FLAG_ANNOT_JSONL, V2_ONNX, _predict,
)

PACE_V2_JSON = f"{C.OUTPUT_DIR}/pace_sigma_v2.json"
SEED = 17


def main() -> int:
    import onnxruntime as ort
    from training.fit_pace_sigma import load_games, measured_flag_rates
    from training.train_time_model import sample_from_quantiles

    sess = ort.InferenceSession(V2_ONNX, providers=["CPUExecutionProvider"])
    games = load_games()
    measured = measured_flag_rates(games)

    annot: dict[int, list] = {}
    with open(V2_FLAG_ANNOT_JSONL, encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            annot.setdefault(r["game_id"], []).append(r)

    def sim(players, bracket, sigma, shift, seed):
        rng = np.random.default_rng(seed)
        flags = 0
        for initial, rows in players:
            pace = (np.exp(sigma * rng.standard_normal()) if sigma > 0 else 1.0) * shift
            clock = initial
            for r in rows:
                x = np.zeros((1, V2_FEATURE_DIM), dtype=np.float32)
                x[0, bracket] = 1
                x[0, 8] = np.log1p(r["initial_clock_s"]) / C.LN1P_SCALE
                x[0, 9] = np.log1p(max(clock, 0.01)) / C.LN1P_SCALE
                x[0, 10] = r["increment_s"] / C.INC_SCALE
                x[0, 11] = np.log1p(r["move_number"]) / C.LN1P_SCALE
                x[0, 12] = r["legal_moves"] / C.COUNT_SCALE
                x[0, 13] = r["pieces"] / C.COUNT_SCALE
                x[0, 14] = 1.0 if r["in_check"] else 0.0
                x[0, 15] = r["captures"] / C.COUNT_SCALE
                x[0, 16] = r["eval_cp"] / 1000.0
                x[0, 17] = np.clip(r["eval_swing_cp"], -2000, 2000) / 1000.0
                s = sample_from_quantiles(_predict(sess, x), rng)[0] * pace
                clock -= s
                if clock <= 0:
                    flags += 1
                    break
        return flags / max(len(players), 1)

    fitted = {}
    for b in C.BOT_BRACKET_INDICES:
        label = C.BRACKET_LABELS[b]
        target = measured[b]
        # players = trajectories for this bracket from the annotation cache
        players = []
        for gid, rows in annot.items():
            by_side: dict[int, list] = {}
            for r in rows:
                if r["bracket"] == b:
                    by_side.setdefault(r["ply"] % 2, []).append(r)
            for side, rs in by_side.items():
                rs = sorted(rs, key=lambda r: r["ply"])
                players.append((float(rs[0]["initial_clock_s"]), rs))
        lo, hi = 0.0, 1.5
        best_sigma, best_rate = 0.0, sim(players, b, 0.0, 1.0, SEED)
        for _ in range(8):
            mid = 0.5 * (lo + hi)
            rate = sim(players, b, mid, 1.0, SEED)
            if abs(rate - target) < abs(best_rate - target):
                best_sigma, best_rate = mid, rate
            if rate < target:
                lo = mid
            else:
                hi = mid
        shift = 1.0
        if best_rate > target:
            lo, hi = 0.7, 1.0
            for _ in range(6):
                mid = 0.5 * (lo + hi)
                rate = sim(players, b, best_sigma, mid, SEED)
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
        print(f"[pace-v2] {label}: sigma={best_sigma:.3f} shift={shift:.3f} "
              f"-> {best_rate:.3f} (target {target:.3f})", flush=True)

    with open(PACE_V2_JSON, "w", encoding="utf-8") as f:
        json.dump(fitted, f, indent=2)
    print(f"[pace-v2] wrote {PACE_V2_JSON}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
