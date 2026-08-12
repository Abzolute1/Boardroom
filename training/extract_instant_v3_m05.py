"""Workstream B (2026-08 consolidation, premove refit) — instant-move
extraction on the 2026-05 archive, the §5 "span into the consecutive month"
clause for the v3c calibration asterisk.

Thin wrapper over training/extract_instant.py, mirroring extract_instant_v3.py
(same blueprint, same filters, same 1M/bracket instant target). All outputs
land in training/data/v3_m05/; the 2026-06 (v3) and 2017 files are never
touched. NO Stockfish annotation anywhere in this workstream — the premove
calibration needs only per-move rows (instant/normal label, absolute clock,
initial clock, move bucket, bracket) and population cells.

lowclock/midneg stages are intentionally NOT mirrored for 2026-05: they patch
classifier-TRAINING coverage from the general moves.parquet (which the 2026-05
span does not build). The calibration-layer refit consumes only
instant_features.parquet rows and the banded population cells.

COUNT_GAME_LIMIT: set to the 2026-05 parse span AFTER stage parse reports it
(env M05_COUNT_LIMIT), so population counts and the extraction sample cover
the same games — the same convention the v3 wrapper used (4,833,508).

Usage: python training/extract_instant_v3_m05.py [--stage parse|features|count|all] [--workers N]
"""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from training import config_v3 as CV3  # noqa: E402
from training import extract_instant as E  # noqa: E402

C = E.C  # the Phase-3 config module the stages read at call time

DATA_DIR = "training/data/v3_m05"

# NB: extract_instant.py binds its parquet paths as MODULE-LEVEL constants
# (evaluated at import) — patch them explicitly (see extract_instant_v3.py's
# warning; the 2017 overwrite incident is recorded in training/README.md).
C.DATA_DIR = DATA_DIR
C.ARCHIVE_PATH = f"{DATA_DIR}/lichess_db_standard_rated_{CV3.LICHESS_PREV_MONTH}.pgn.zst"
C.MOVES_PARQUET = f"{DATA_DIR}/moves.parquet"   # unused (no lowclock/midneg)
C.GAMES_PARQUET = f"{DATA_DIR}/games.parquet"   # unused (no lowclock/midneg)
E.INSTANT_PARQUET = f"{DATA_DIR}/instant_moves.parquet"
E.INSTANT_GAMES_PARQUET = f"{DATA_DIR}/instant_games.parquet"
E.INSTANT_FEATURES_PARQUET = f"{DATA_DIR}/instant_features.parquet"
E.LOWCLOCK_PARQUET = f"{DATA_DIR}/lowclock_negatives.parquet"  # unused
E.MIDNEG_PARQUET = f"{DATA_DIR}/midgame_negatives.parquet"     # unused

E.INSTANT_TARGET_PER_BRACKET = 1_000_000   # same as the v3 extraction
E.COUNT_GAME_LIMIT = int(os.environ.get("M05_COUNT_LIMIT", "0"))

if __name__ == "__main__":
    wants_count = (
        len(sys.argv) == 1  # default stage is "all", which includes count
        or any(a in ("count", "all") for a in sys.argv)
    )
    if wants_count and E.COUNT_GAME_LIMIT <= 0:
        raise SystemExit(
            "M05_COUNT_LIMIT not set — run --stage parse first, then re-run "
            "with M05_COUNT_LIMIT=<games_parsed reported by parse>."
        )
    raise SystemExit(E.main())
