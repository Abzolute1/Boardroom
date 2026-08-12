"""Phase v3 Workstream B — error-calibration subset on 2026-06 data.

Thin wrapper over training/calibrate_error_model.py (same blueprint: sample
positions per bracket, Stockfish depth-10 before/after evals -> centipawn
loss, fit onto the existing error-model structure). v3 deltas (§3):

- >= 300,000 positions total: 45,000 x 7 bot brackets = 315,000.
- All checkpoint/output paths retargeted to v3 names — the 2017 checkpoints
  (training/checkpoints/results_*.jsonl) and the incumbent
  error_model_calibrated.json are never touched.
- The fit stage writes training/output/error_model_calibrated_v3.json and
  does NOT install into the app data dir — installation is a Workstream D
  adoption decision, not a side effect of measurement.

Stages:  sample | evaluate | fit   (default: all)

Usage: python training/calibrate_error_v3.py [--stage ...] [--workers N]
"""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from training import config_v3 as CV3  # noqa: E402
from training import calibrate_error_model as E  # noqa: E402

C = E.C  # the Phase-3 config module the stages read at call time

C.GAMES_PARQUET = CV3.GAMES_PARQUET
C.LICHESS_MONTH = CV3.LICHESS_MONTH
C.CALIB_POSITIONS_PER_BRACKET = 45_000   # 45k x 7 bot brackets = 315k >= 300k
C.CALIB_CHECKPOINT_DIR = "training/checkpoints/v3_error"
C.CALIB_CONSTANTS_JSON = "training/output/error_model_calibrated_v3.json"
C.CALIB_REPORT_MD = "training/output/calibration_report_v3.md"

os.makedirs(C.CALIB_CHECKPOINT_DIR, exist_ok=True)

if __name__ == "__main__":
    # Adoption is Workstream D's call: force the fit stage's app-data install
    # off unless the operator explicitly passes --app-data-dir.
    if "--app-data-dir" not in sys.argv:
        sys.argv += ["--app-data-dir", ""]
    raise SystemExit(E.main())
