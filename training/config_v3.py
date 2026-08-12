"""Phase v3 (generalization retrain) — dataset constants.

Same blueprints as config.py (Phase 3), new month and 10x stop targets.
Nothing here overwrites the 2017 dataset or any incumbent artifact; every v3
path lives under training/data/v3/ or carries a _v3 suffix.

Chosen month: 2026-06 — exactly 9 years after the 2017-06 baseline, the most
recent complete month at selection time, 28,241,946,492 bytes compressed
(byte-verified via HTTP HEAD, 2026-08-02). Disk gate (§2): 270 GB free >=
3x26.3 GiB + 30 GB headroom (~109 GB) — PASS, so no fallback month needed.
If a single month cannot fill every bot bracket to STOP_MOVES_PER_BRACKET,
the parser supports continuing into the consecutive month 2026-05
(29,689,176,290 bytes) — §2's "span two consecutive months" clause.
"""

from training.config import (  # noqa: F401  (re-exported unchanged blueprint)
    ELO_BRACKETS, BRACKET_LABELS, BOT_BRACKET_INDICES,
    MIN_THINK_TIME_S, NEGATIVE_TOLERANCE_S, MIN_BASE_CLOCK_S,
    BERSERK_CLOCK_FRACTION, CLOCK_BANDS, EXCLUDED_TERMINATIONS,
    DOWNLOAD_CHUNK, DOWNLOAD_MAX_RETRIES, DOWNLOAD_BACKOFF_BASE_S,
    PARQUET_BATCH_ROWS, MAX_FILTER_DROP_RATE,
)

LICHESS_MONTH = "2026-06"
LICHESS_URL = (
    "https://database.lichess.org/standard/"
    f"lichess_db_standard_rated_{LICHESS_MONTH}.pgn.zst"
)
LICHESS_EXPECTED_BYTES = 28_241_946_492
# Fallback/continuation months (consecutive), used only if a bracket starves.
LICHESS_PREV_MONTH = "2026-05"
LICHESS_PREV_URL = (
    "https://database.lichess.org/standard/"
    f"lichess_db_standard_rated_{LICHESS_PREV_MONTH}.pgn.zst"
)
LICHESS_PREV_EXPECTED_BYTES = 29_689_176_290

DATA_DIR = "training/data/v3"
ARCHIVE_PATH = f"{DATA_DIR}/lichess_db_standard_rated_{LICHESS_MONTH}.pgn.zst"
ARCHIVE_PREV_PATH = (
    f"{DATA_DIR}/lichess_db_standard_rated_{LICHESS_PREV_MONTH}.pgn.zst"
)
# Segment dir during parsing; merged single files after completion.
SEGMENTS_DIR = f"{DATA_DIR}/segments"
MOVES_PARQUET = f"{DATA_DIR}/moves.parquet"
GAMES_PARQUET = f"{DATA_DIR}/games.parquet"
USERS_PARQUET = f"{DATA_DIR}/users.parquet"  # LOCAL ONLY — never published (§6.7)

DATASET_REPORT_JSON = "training/output/dataset_report_v3.json"
DATASET_REPORT_MD = "training/output/dataset_report_v3.md"

# 10x the Phase 3 stop targets (§2).
STOP_MOVES_PER_BRACKET = 20_000_000   # stop parsing when each bot bracket hits this
TARGET_MOVES_PER_BRACKET = 20_000_000  # self-validation gate target

# Parse checkpointing (§2): marker written every this many parsed games;
# resume restarts at the marker, never from scratch.
CHECKPOINT_EVERY_GAMES = 100_000
PARSE_MARKER = "training/checkpoints/v3_parse_marker.json"
PROGRESS_EVERY_GAMES = 100_000

# Movetext -> FEN round-trip validation sample size (§2 gate).
ROUNDTRIP_SAMPLE_GAMES = 200
