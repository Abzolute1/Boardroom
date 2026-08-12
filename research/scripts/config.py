"""Phase 3 pipeline / model constants.

Every tunable of the data pipeline, time-management model, and error-model
calibration lives here so scripts stay free of magic numbers.
"""

# ---------------------------------------------------------------------------
# Workstream A — dataset
# ---------------------------------------------------------------------------

# Chosen month: 2017-06. Rationale: clock annotations ([%clk]) only exist in
# Lichess exports from ~2017-04 onward (probed 2016-06/2017-01: none), and
# 2017-06 is the smallest month that comfortably supplies every Elo bracket
# (3,524,680,473 bytes compressed; 103 GB free disk >= 3x requirement).
LICHESS_MONTH = "2017-06"
LICHESS_URL = (
    "https://database.lichess.org/standard/"
    f"lichess_db_standard_rated_{LICHESS_MONTH}.pgn.zst"
)
LICHESS_EXPECTED_BYTES = 3_524_680_473

DATA_DIR = "training/data"
ARCHIVE_PATH = f"{DATA_DIR}/lichess_db_standard_rated_{LICHESS_MONTH}.pgn.zst"
MOVES_PARQUET = f"{DATA_DIR}/moves.parquet"
GAMES_PARQUET = f"{DATA_DIR}/games.parquet"
DATASET_REPORT_JSON = "training/output/dataset_report.json"
DATASET_REPORT_MD = "training/output/dataset_report.md"

# Elo buckets (low inclusive, high exclusive). The 600-1000 bucket is kept for
# insight only; no bot uses it and it does not gate the stop condition.
ELO_BRACKETS = [
    (600, 1000),
    (1000, 1200),
    (1200, 1400),
    (1400, 1600),
    (1600, 1800),
    (1800, 2000),
    (2000, 2200),
    (2200, 10000),  # "2200+"
]
BRACKET_LABELS = [
    "600-1000", "1000-1200", "1200-1400", "1400-1600",
    "1600-1800", "1800-2000", "2000-2200", "2200+",
]
# Brackets that gate the stop condition / need >= MIN moves (bot-relevant).
BOT_BRACKET_INDICES = [1, 2, 3, 4, 5, 6, 7]
STOP_MOVES_PER_BRACKET = 2_000_000   # stop parsing when each bot bracket hits this
TARGET_MOVES_PER_BRACKET = 1_000_000  # self-validation gate target (§2.4)
MAX_FILTER_DROP_RATE = 0.40           # >40% drop by any filter => STOP (§2.3)

# Move-level filters
MIN_THINK_TIME_S = 0.15     # below this = premove, drop the move
NEGATIVE_TOLERANCE_S = 5.0   # lag compensation can add ~1-2s/move; only beyond this is a game corrupt
MIN_BASE_CLOCK_S = 15       # exclude ultrashort/no-clock games
BERSERK_CLOCK_FRACTION = 0.55  # move-1 clock < 55% of TC base => berserked game

# Time-control bands for the dataset report (clock remaining BEFORE the move)
CLOCK_BANDS = [(60.0, None, ">60s"), (10.0, 60.0, "10-60s"), (0.0, 10.0, "<10s")]

# Termination values to exclude (§2.3)
EXCLUDED_TERMINATIONS = {"abandoned", "unterminated"}

DOWNLOAD_CHUNK = 1 << 20          # 1 MiB
DOWNLOAD_MAX_RETRIES = 12
DOWNLOAD_BACKOFF_BASE_S = 2.0
PARQUET_BATCH_ROWS = 250_000
PROGRESS_EVERY_GAMES = 50_000

# ---------------------------------------------------------------------------
# Workstream B — time-management model
# ---------------------------------------------------------------------------

OUTPUT_DIR = "training/output"
TIME_MODEL_ONNX = f"{OUTPUT_DIR}/time_model.onnx"
TIME_MODEL_PT = f"{OUTPUT_DIR}/time_model.pt"
VALIDATION_REPORT_MD = f"{OUTPUT_DIR}/time_model_validation.md"
FEATURES_PARQUET = f"{DATA_DIR}/train_features.parquet"

# Feature layout (must match Rust inference exactly — see src-tauri/src/timemodel.rs)
# [0..7]  elo bracket one-hot (8 buckets, same order as BRACKET_LABELS)
# [8]     log1p(initial_clock_s) / LN1P_SCALE
# [9]     log1p(clock_remaining_s) / LN1P_SCALE
# [10]    increment_s / INC_SCALE
# [11]    log1p(move_number) / LN1P_SCALE
# [12]    legal_move_count / COUNT_SCALE
# [13]    pieces_on_board / COUNT_SCALE
# [14]    in_check (0/1)
# [15]    capture_move_count / COUNT_SCALE
FEATURE_DIM = 16
N_BRACKETS = 8
LN1P_SCALE = 8.0
INC_SCALE = 30.0
COUNT_SCALE = 64.0

HIDDEN_SIZES = (128, 128, 64)
TRAIN_BATCH_SIZE = 4096
TRAIN_EPOCHS = 12
TRAIN_LR = 1e-3
VAL_GAME_FRACTION = 0.05      # split BY GAME, never by move (§3.2)
MAX_TRAIN_MOVES_PER_BRACKET = 2_000_000  # cap to keep training balanced
ONNX_PARITY_SAMPLES = 1000
ONNX_PARITY_TOL = 1e-4

# Output head DECISION (documented per §3.1): the log-normal (mu, sigma) head
# under-fit the tails (model p90 25-33% low in mid clock bands; simulated flag
# rates ~0 vs measured 12-25%) — humans' heavy right tail IS the realism, and
# i.i.d. sampling from an under-dispersed log-normal paces too perfectly to
# ever flag. Validation therefore selects the sanctioned fallback: a
# 10-quantile regression head (monotone via cumulative softplus). Sampling
# draws u ~ U(0,1) and interpolates the quantile function piecewise-linearly,
# clamped to the learned [q05, q95] range (no tail extrapolation).
QUANTILES = [0.05, 0.15, 0.25, 0.35, 0.45, 0.55, 0.65, 0.75, 0.85, 0.95]
N_QUANTILES = len(QUANTILES)
# Winsorize the training target: sub-0.15s moves are premoves (already
# filtered) and >120s thinks are classical-only outliers the runtime clamp
# would cut anyway.
TARGET_MIN_S = 0.15
TARGET_MAX_S = 120.0

# Validation gates (§3.3)
FIT_MEDIAN_TOL = 0.20
FIT_P90_TOL = 0.30
# The 2017-era [%clk] data has 1-second resolution, so each recorded think is
# the true think ± up to 1s of rounding/aliasing noise (unbiased, but the
# empirical quantiles are aliased to integer values). The §3.3.1 fit gate
# therefore compares model quantiles against the real quantile's
# ±QUANTIZATION_NOISE_S uncertainty INTERVAL, not a point value.
QUANTIZATION_NOISE_S = 0.5
FLAG_SIM_GAMES_PER_BRACKET = 500
FLAG_SIM_TC_BASE_S = 180      # blitz 3+0
FLAG_SIM_TC_TOL_S = 60        # ±60s initial clock tolerance
FLAG_RATE_TOL = 0.50          # within ±50% of measured
# Flag-sim replications: per-move sampling is stochastic, so per-bracket
# flag-rate estimates carry Monte Carlo noise (±~0.02 at n≈500 player
# clocks). The §3.3.3 gates are evaluated on the mean of this many
# independent sampling replications over the same games.
FLAG_SIM_REPLICATIONS = 5
# Adjacent-bracket measured flag rates differ by as little as 0.007, below
# Monte Carlo resolution; monotonicity tolerates inversions up to this size
# (documented in the validation report).
FLAG_MONO_TOL = 0.01
SAMPLE_MIN_S = 0.1
SAMPLE_MAX_S = 120.0
RAW_OUTLIER_MAX_RATE = 0.001  # <0.1% raw samples outside sane range

# Runtime clamps (duplicated in Rust — timemodel.rs)
RUNTIME_CLAMP_MIN_S = 0.1
RUNTIME_CLAMP_MAX_S = 120.0

# ---------------------------------------------------------------------------
# Workstream C — error-model calibration
# ---------------------------------------------------------------------------

CALIB_POSITIONS_PER_BRACKET = 20_000
CALIB_SF_DEPTH = 10
CALIB_SHALLOW_DEPTH = 6       # "refutation is shallow" = already lost at depth 6
CALIB_MOVE_NUMBER_RANGE = (10, 60)
CALIB_CHECKPOINT_EVERY = 1_000
CALIB_CHECKPOINT_DIR = "training/checkpoints"
CALIB_ERROR_CPL_THRESHOLD = 100   # cpl > 100 counts as an error (§4.1)
CALIB_WORKERS_LEAVE_CORES_FREE = 2
CALIB_REPORT_MD = f"{OUTPUT_DIR}/calibration_report.md"
CALIB_CONSTANTS_JSON = f"{OUTPUT_DIR}/error_model_calibrated.json"
STOCKFISH_PATH = "src-tauri/resources/engines/stockfish.exe"

# Where the app looks for the calibrated constants at runtime (feature flag):
# {app_data_dir}/error_model_calibrated.json — deleting that file reverts to
# hand-tuned Phase 2 behavior.

# ---------------------------------------------------------------------------
# Phase 4, Workstream A — eval annotation at scale
# ---------------------------------------------------------------------------

# Time-model subset: positions sampled from dataset games for v2 stakes
# features. Uniform across the 7 bot brackets.
ANNOT_TIME_TARGET = 600_000
ANNOT_TIME_MOVE_RANGE = (8, 70)     # move numbers, both colors
ANNOT_TIME_SAMPLES_JSONL = f"{CALIB_CHECKPOINT_DIR}/annot_time_samples.jsonl"
ANNOT_TIME_RESULTS_JSONL = f"{CALIB_CHECKPOINT_DIR}/annot_time_results.jsonl"
ANNOT_TIME_PARQUET = f"{DATA_DIR}/annot_time.parquet"

# Resignation subset (interpretation documented in annotate_evals.py):
# 60k TOTAL positives (resignation final positions, distributed as available
# across brackets) + 60k TOTAL negatives (play-continued positions at move
# numbers 15-70). 2017 PGNs have no "resign" termination — a resignation is a
# decisive, "normal"-terminated game whose final position is not checkmate.
ANNOT_RESIGN_TARGET = 60_000
ANNOT_RESIGN_MIN_CONTINUATION_PLIES = 10   # "play continued >= 5 more moves"
ANNOT_RESIGN_NEG_MOVE_RANGE = (15, 70)
ANNOT_RESIGN_SAMPLES_JSONL = f"{CALIB_CHECKPOINT_DIR}/annot_resign_samples.jsonl"
ANNOT_RESIGN_RESULTS_JSONL = f"{CALIB_CHECKPOINT_DIR}/annot_resign_results.jsonl"
ANNOT_RESIGN_PARQUET = f"{DATA_DIR}/annot_resign.parquet"

ANNOT_SF_DEPTH = 10
ANNOT_CHECKPOINT_EVERY = 1_000
ANNOT_GATE_MIN_FRACTION = 0.80   # >=80% of targets annotated, else STOP
ANNOT_EVAL_CLAMP_CP = 1_000      # eval_cp_normalized clamp (v2 feature spec)
ANNOT_REPORT_MD = f"{OUTPUT_DIR}/annotation_report.md"
MATE_SCORE_CP = 10_000           # mate mapped to this before clamping
