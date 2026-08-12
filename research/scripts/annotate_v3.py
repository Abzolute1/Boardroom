"""Phase v3 Workstream B — eval annotation at the new scale (2026-06 data).

Thin wrapper over training/annotate_evals.py (same blueprint: Stockfish
depth 10, resumable JSONL checkpoints every 1,000, below-normal priority, 2
cores left free). Only the config surface changes — v3 dataset paths, v3
checkpoint paths, and the v3 targets from the retrain prompt (§3):

- Time-model subset: 2,000,000 positions (uniform across the 7 bot brackets,
  move numbers 8-70, both colors; before/after evals -> eval + eval swing).
- Resignation subset: 150,000 inferred-resignation finals + 150,000
  play-continued negatives (same inference: decisive + normal-terminated +
  non-checkmate; 2026-06 Termination vocabulary verified identical to 2017 in
  the dataset report).

Budget honesty (§3): ~2.3M positions here plus the 320k error-calibration
positions (calibrate_error_v3.py) is multi-night-class. The job is
resumable; kill and re-run freely. Do NOT reduce depth or counts.

Stages:  sample-time | sample-resign | evaluate | report   (default: all)

Usage: python training/annotate_v3.py [--stage ...] [--workers N]
"""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from training import config_v3 as CV3  # noqa: E402
from training import annotate_evals as A  # noqa: E402

C = A.C  # the Phase-3 config module the stages read at call time

# --- retarget dataset paths to the v3 dataset -----------------------------
C.GAMES_PARQUET = CV3.GAMES_PARQUET
C.MOVES_PARQUET = CV3.MOVES_PARQUET

# --- v3 targets (§3) --------------------------------------------------------
C.ANNOT_TIME_TARGET = 2_000_000
C.ANNOT_RESIGN_TARGET = 150_000   # 150k positives + 150k negatives

# --- v3 checkpoint + output paths (never touch the 2017 artifacts) ---------
_CKPT = "training/checkpoints/v3"
os.makedirs(_CKPT, exist_ok=True)
C.ANNOT_TIME_SAMPLES_JSONL = f"{_CKPT}/annot_time_samples.jsonl"
C.ANNOT_TIME_RESULTS_JSONL = f"{_CKPT}/annot_time_results.jsonl"
C.ANNOT_RESIGN_SAMPLES_JSONL = f"{_CKPT}/annot_resign_samples.jsonl"
C.ANNOT_RESIGN_RESULTS_JSONL = f"{_CKPT}/annot_resign_results.jsonl"
C.ANNOT_TIME_PARQUET = f"{CV3.DATA_DIR}/annot_time.parquet"
C.ANNOT_RESIGN_PARQUET = f"{CV3.DATA_DIR}/annot_resign.parquet"
C.ANNOT_REPORT_MD = "training/output/annotation_report_v3.md"

if __name__ == "__main__":
    raise SystemExit(A.main())
