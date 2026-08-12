"""Workstream B (premove refit) — download the Lichess 2026-05 standard
rated archive, resume-capable and byte-verified, reusing pipeline.download.

Destination is OUTSIDE training/data/v3/ (the 2026-06 dataset is untouched);
the 2026-05 parse lands in training/data/v3_m05/.

Usage: python training/download_2026_05.py
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from training import config_v3 as CV3  # noqa: E402
from training import pipeline as P  # noqa: E402

DEST_DIR = "training/data/v3_m05"
DEST = f"{DEST_DIR}/lichess_db_standard_rated_{CV3.LICHESS_PREV_MONTH}.pgn.zst"

if __name__ == "__main__":
    os.makedirs(DEST_DIR, exist_ok=True)
    P.download(CV3.LICHESS_PREV_URL, DEST, CV3.LICHESS_PREV_EXPECTED_BYTES)
