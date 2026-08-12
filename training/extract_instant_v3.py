"""Phase v3 Workstream C (data) — instant-move extraction on the 2026-06
archive for the premove classifier v3 (§4.2).

Thin wrapper over training/extract_instant.py (same blueprint: instant rows
<0.15s + banded population counts + targeted low-clock and midgame negatives,
re-extracted from the NEW archive). All outputs land in training/data/v3/;
the 2017 instant parquets and population JSONs are never touched.

INSTANT_TARGET_PER_BRACKET is raised 250k -> 1M (4x Phase 4): the 2017
high-clock extrapolation bug was at root a coverage problem, and 2026-06 has
~42M instant moves available. Coverage per (bracket x clock band x
move-number band) is verified and reported before premove training.

Stages:  parse | features | count | lowclock | midneg | all

Usage: python training/extract_instant_v3.py [--stage ...] [--workers N]
"""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from training import config_v3 as CV3  # noqa: E402
from training import extract_instant as E  # noqa: E402

C = E.C  # the Phase-3 config module the stages read at call time

# NB: extract_instant.py binds its parquet paths as MODULE-LEVEL constants
# (evaluated at import). Patching C.DATA_DIR alone would silently write the
# v3 outputs over the 2017 files — this happened once (2026-08-03, caught and
# restored; see training/README.md). Patch the module constants explicitly.
C.DATA_DIR = CV3.DATA_DIR
C.ARCHIVE_PATH = CV3.ARCHIVE_PATH
C.MOVES_PARQUET = CV3.MOVES_PARQUET
C.GAMES_PARQUET = CV3.GAMES_PARQUET
E.INSTANT_PARQUET = f"{CV3.DATA_DIR}/instant_moves.parquet"
E.INSTANT_GAMES_PARQUET = f"{CV3.DATA_DIR}/instant_games.parquet"
E.INSTANT_FEATURES_PARQUET = f"{CV3.DATA_DIR}/instant_features.parquet"
E.LOWCLOCK_PARQUET = f"{CV3.DATA_DIR}/lowclock_negatives.parquet"
E.MIDNEG_PARQUET = f"{CV3.DATA_DIR}/midgame_negatives.parquet"

E.INSTANT_TARGET_PER_BRACKET = 1_000_000   # 4x Phase 4 (see module docstring)
E.COUNT_GAME_LIMIT = 4_833_508   # the full v3 parse span (dataset report §2)

if __name__ == "__main__":
    raise SystemExit(E.main())
