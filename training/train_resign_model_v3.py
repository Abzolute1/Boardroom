"""Phase v3 Workstream C — resignation model v3 (blank slate, same design).

Thin wrapper over training/train_resign_model.py: same logistic design, same
MEASURE stage (500 games/bracket, true P(resign | reached -400cp)), fresh
weights, v3 data. All paths retargeted to v3; the incumbent
resign_model.json is never touched. §5 additionally asks for the
rating-monotonicity shape as it exists in the v3 data — the v3 report
carries it (measured rates by bracket, rise-then-plateau reported as found).

Stages: measure | train (default: all). Resumable; 2 cores left free.

Usage: python training/train_resign_model_v3.py [--stage ...] [--workers N]
"""

from __future__ import annotations

import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from training import config_v3 as CV3  # noqa: E402
from training import train_resign_model as R  # noqa: E402

C = R.C  # the Phase-3 config module the stages read at call time

C.GAMES_PARQUET = CV3.GAMES_PARQUET
C.MOVES_PARQUET = CV3.MOVES_PARQUET
C.ANNOT_RESIGN_PARQUET = f"{CV3.DATA_DIR}/annot_resign.parquet"

R.MEASURE_JSONL = "training/checkpoints/v3/resign_measure.jsonl"
R.MODEL_JSON = "training/output/resign_model_v3.json"
R.REPORT_MD = "training/output/resign_v3_validation.md"

os.makedirs("training/checkpoints/v3", exist_ok=True)

if __name__ == "__main__":
    rc = R.main()
    if rc == 0 and os.path.exists(R.MODEL_JSON):
        with open(R.MODEL_JSON, encoding="utf-8") as f:
            art = json.load(f)
        art["version"] = 3
        art["trained_on"] = "lichess_db_standard_rated_2026-06"
        with open(R.MODEL_JSON, "w", encoding="utf-8") as f:
            json.dump(art, f, indent=2)
    raise SystemExit(rc)
