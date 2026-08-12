# NanoChess Elo Estimator

This directory contains a supervised neural training pipeline for estimating a player's Lichess-style playing level from a chess game. It is intentionally structured as a real subsystem, not a notebook.

The first implementation goal is pipeline correctness: stream PGNs, filter usable games, create one White-perspective and one Black-perspective sample per accepted game, train a regression model, evaluate segmented errors, and run inference from PGN without rating headers.

## Setup

Use a dedicated environment so the ML stack does not pollute an application runtime:

```bash
python3 -m venv .venv-elo-estimator
. .venv-elo-estimator/bin/activate
python -m pip install --upgrade pip
python -m pip install -r ml/elo_estimator/requirements.txt
```

## Download Data

Download only selected monthly standard-rated Lichess files:

```bash
python ml/elo_estimator/scripts/download_lichess.py \
  --year 2024 \
  --month 01 \
  --out ml/elo_estimator/data/raw
```

The downloader uses this configurable URL pattern:

```text
https://database.lichess.org/standard/lichess_db_standard_rated_YYYY-MM.pgn.zst
```

It skips complete existing files and can resume partial downloads.

## Inspect Data

```bash
python ml/elo_estimator/scripts/inspect_pgn_sample.py \
  ml/elo_estimator/data/raw/lichess_db_standard_rated_2024-01.pgn.zst \
  --config ml/elo_estimator/config/small_debug.yaml \
  --max-games 1000
```

## Build A Dataset

```bash
python ml/elo_estimator/scripts/build_dataset.py \
  --config ml/elo_estimator/config/small_debug.yaml \
  --input ml/elo_estimator/data/raw/lichess_db_standard_rated_2024-01.pgn.zst \
  --out-name lichess_2024_01_debug \
  --max-games 1000
```

Output is written under:

```text
ml/elo_estimator/data/processed/<run_name>/
  manifest.json
  stats.json
  train_shard_000.pt
  val_shard_000.pt
  test_shard_000.pt
```

The split is deterministic by game ID so both player-perspective samples from one game stay in the same split.

## Train A Debug Model

```bash
python ml/elo_estimator/scripts/train.py \
  --config ml/elo_estimator/config/small_debug.yaml \
  --dataset ml/elo_estimator/data/processed/lichess_2024_01_debug
```

Checkpoints and reports are written to:

```text
ml/elo_estimator/checkpoints/best.pt
ml/elo_estimator/checkpoints/last.pt
ml/elo_estimator/reports/training_metrics.json
ml/elo_estimator/reports/training_summary.md
```

## First Serious Run

After the debug run succeeds:

```bash
python ml/elo_estimator/scripts/build_dataset.py \
  --config ml/elo_estimator/config/first_serious_run.yaml \
  --input ml/elo_estimator/data/raw/lichess_db_standard_rated_2024-01.pgn.zst \
  --out-name lichess_2024_01_first_serious

python ml/elo_estimator/scripts/train.py \
  --config ml/elo_estimator/config/first_serious_run.yaml \
  --dataset ml/elo_estimator/data/processed/lichess_2024_01_first_serious
```

Start with one recent month and `max_games: 100000`. Expect a large `.zst` download, processed cache in the multi-GB range, and GPU training to be strongly preferred. A first useful target is beating the mean-rating and metadata baselines by a meaningful margin on MAE while not collapsing 400-1000 and 2200+ bands into the average.

## Evaluate

```bash
python ml/elo_estimator/scripts/evaluate.py \
  --checkpoint ml/elo_estimator/checkpoints/best.pt \
  --dataset ml/elo_estimator/data/processed/lichess_2024_01_debug \
  --split test
```

Reports include overall MAE/RMSE/median AE/bias, rating-band metrics, time-control metrics, length buckets, result buckets, clock availability, worst examples, best examples, and baselines.

Evaluate the current calibrated reliability ensemble:

```bash
python ml/elo_estimator/scripts/evaluate_ensemble.py \
  --checkpoint ml/elo_estimator/checkpoints/accepted_stream_calibrated/best.pt \
  --calibration ml/elo_estimator/reports/accepted_stream_calibrated/isotonic_anchor_val_calibrator.json \
  --weight 0.35 \
  --checkpoint ml/elo_estimator/checkpoints/stream_chunk4_50k_band_bias_retry/best.pt \
  --calibration ml/elo_estimator/reports/stream_chunk4_50k_band_bias_retry/isotonic_anchor_val_calibrator.json \
  --weight 0.65 \
  --dataset ml/elo_estimator/data/processed/anchor_2026_03_300k_12k \
  --split test \
  --out ml/elo_estimator/reports/ensemble_accepted_band_bias_alpha065/evaluation_anchor_test_calibrated.md
```

## Inference

```bash
python ml/elo_estimator/scripts/infer_game.py \
  --checkpoint ml/elo_estimator/checkpoints/best.pt \
  --pgn ml/elo_estimator/data/samples/debug_games.pgn \
  --color both
```

For a calibrated checkpoint, pass the calibrator explicitly:

```bash
python ml/elo_estimator/scripts/infer_game.py \
  --checkpoint ml/elo_estimator/checkpoints/accepted_stream_calibrated/best.pt \
  --calibration ml/elo_estimator/reports/accepted_stream_calibrated/isotonic_anchor_val_calibrator.json \
  --pgn ml/elo_estimator/data/samples/debug_games.pgn \
  --color both
```

Run the current calibrated ensemble:

```bash
python ml/elo_estimator/scripts/infer_ensemble.py \
  --checkpoint ml/elo_estimator/checkpoints/accepted_stream_calibrated/best.pt \
  --calibration ml/elo_estimator/reports/accepted_stream_calibrated/isotonic_anchor_val_calibrator.json \
  --weight 0.35 \
  --checkpoint ml/elo_estimator/checkpoints/stream_chunk4_50k_band_bias_retry/best.pt \
  --calibration ml/elo_estimator/reports/stream_chunk4_50k_band_bias_retry/isotonic_anchor_val_calibrator.json \
  --weight 0.65 \
  --pgn ml/elo_estimator/data/samples/debug_games.pgn \
  --color both
```

## Multi-Game Evaluation

Build a fixed repeat-player panel:

```bash
python ml/elo_estimator/scripts/build_player_panel.py \
  --input ml/elo_estimator/data/raw/lichess_db_standard_rated_2026-03.pgn.zst \
  --config ml/elo_estimator/config/first_serious_run.yaml \
  --output ml/elo_estimator/data/eval_panels/lichess_2026_03_player_panel_250k_180p.json \
  --max-raw-games 250000 \
  --min-games-per-player 5 \
  --max-games-per-player 10 \
  --max-players 180 \
  --max-rating-drift 250
```

Evaluate multi-game aggregation:

```bash
python ml/elo_estimator/scripts/evaluate_player_panel.py \
  --panel ml/elo_estimator/data/eval_panels/lichess_2026_03_player_panel_250k_180p.json \
  --checkpoint ml/elo_estimator/checkpoints/accepted_stream_calibrated/best.pt \
  --calibration ml/elo_estimator/reports/accepted_stream_calibrated/isotonic_anchor_val_calibrator.json \
  --game-counts 1,2,3,5,10 \
  --out ml/elo_estimator/reports/player_panel_250k_180p_accepted/evaluation_multi_game.md
```

Fit empirical error ranges from the panel. These are residual quantiles, not formal confidence guarantees, and inference hides them when the source count is too small:

```bash
python ml/elo_estimator/scripts/fit_confidence_intervals.py \
  --evaluation-panel ml/elo_estimator/reports/player_panel_250k_180p_accepted/evaluation_multi_game.json \
  --out ml/elo_estimator/reports/player_panel_250k_180p_accepted/confidence_intervals.json \
  --min-source-count 30
```

Run multi-game inference with a calibrated range:

```bash
python ml/elo_estimator/scripts/infer_multi_game.py \
  --checkpoint ml/elo_estimator/checkpoints/accepted_stream_calibrated/best.pt \
  --calibration ml/elo_estimator/reports/accepted_stream_calibrated/isotonic_anchor_val_calibrator.json \
  --pgn game1.pgn --color white \
  --pgn game2.pgn --color white \
  --pgn game3.pgn --color white \
  --method trimmed_mean \
  --confidence ml/elo_estimator/reports/player_panel_250k_180p_accepted/confidence_intervals.json \
  --confidence-level 80
```

## Quality Features

Extract move-quality features from PGN `%eval` comments, or provide `--engine-path` for a UCI engine such as Stockfish when PGNs do not include evals:

```bash
python ml/elo_estimator/scripts/extract_quality_features.py \
  --panel ml/elo_estimator/data/eval_panels/lichess_2026_03_player_panel_250k_180p.json \
  --out ml/elo_estimator/data/eval_panels/lichess_2026_03_player_panel_250k_180p_quality_pgn_eval.json
```

Run a full Stockfish-backed pass. Use `--force-engine` when the model should use one consistent eval source instead of mixing PGN eval comments and engine fallback:

```bash
python ml/elo_estimator/scripts/extract_quality_features.py \
  --panel ml/elo_estimator/data/eval_panels/lichess_2026_03_player_panel_250k_180p.json \
  --out ml/elo_estimator/data/eval_panels/lichess_2026_03_player_panel_250k_180p_quality_stockfish_d8_move_quality.json \
  --engine-path .tools/stockfish_local/usr/games/stockfish \
  --engine-depth 8 \
  --force-engine \
  --engine-analysis-mode move_quality \
  --engine-threads 4 \
  --engine-hash-mb 512 \
  --resume
```

Evaluate whether quality features improve the neural estimate:

```bash
python ml/elo_estimator/scripts/evaluate_quality_stack.py \
  --evaluation-panel ml/elo_estimator/reports/player_panel_250k_180p_accepted/evaluation_multi_game.json \
  --quality-panel ml/elo_estimator/data/eval_panels/lichess_2026_03_player_panel_250k_180p_quality_pgn_eval.json \
  --out ml/elo_estimator/reports/player_panel_250k_180p_quality_stack_accepted/evaluation_quality_stack.md
```

Build a non-overlapping train-only panel for second-stage quality-stack training:

```bash
python ml/elo_estimator/scripts/build_player_panel.py \
  --input ml/elo_estimator/data/raw/lichess_db_standard_rated_2026-03.pgn.zst \
  --config ml/elo_estimator/config/first_serious_run.yaml \
  --output ml/elo_estimator/data/eval_panels/lichess_2026_03_player_panel_train_after250k_500p.json \
  --skip-raw-games 250000 \
  --max-raw-games 500000 \
  --min-games-per-player 5 \
  --max-games-per-player 10 \
  --max-players 500 \
  --max-rating-drift 250
```

For stricter isolation, build a frozen-gate exclusion manifest and check overlap before training or gating:

```bash
python ml/elo_estimator/scripts/build_exclusion_manifest.py \
  --input ml/elo_estimator/data/eval_panels/lichess_2026_03_player_panel_250k_180p.json \
  --input ml/elo_estimator/data/eval_panels/lichess_2026_03_player_panel_gate2_after1500k_180p.json \
  --out ml/elo_estimator/data/eval_panels/frozen_gate_exclusions.json

python ml/elo_estimator/scripts/check_game_overlap.py \
  --left ml/elo_estimator/data/eval_panels/frozen_gate_exclusions.json \
  --right ml/elo_estimator/reports/player_panel_train_after250k_after500k_after1000k_ensemble/evaluation_multi_game.json
```

Evaluate the calibrated ensemble and extract Stockfish features for that train-only panel:

```bash
python ml/elo_estimator/scripts/evaluate_player_panel.py \
  --panel ml/elo_estimator/data/eval_panels/lichess_2026_03_player_panel_train_after250k_500p.json \
  --checkpoint ml/elo_estimator/checkpoints/accepted_stream_calibrated/best.pt \
  --calibration ml/elo_estimator/reports/accepted_stream_calibrated/isotonic_anchor_val_calibrator.json \
  --weight 0.35 \
  --checkpoint ml/elo_estimator/checkpoints/stream_chunk4_50k_band_bias_retry/best.pt \
  --calibration ml/elo_estimator/reports/stream_chunk4_50k_band_bias_retry/isotonic_anchor_val_calibrator.json \
  --weight 0.65 \
  --game-counts 1,2,3,5,10 \
  --out ml/elo_estimator/reports/player_panel_train_after250k_500p_ensemble/evaluation_multi_game.md

python ml/elo_estimator/scripts/extract_quality_features.py \
  --panel ml/elo_estimator/data/eval_panels/lichess_2026_03_player_panel_train_after250k_500p.json \
  --out ml/elo_estimator/data/eval_panels/lichess_2026_03_player_panel_train_after250k_500p_quality_stockfish_d8_move_quality.json \
  --engine-path .tools/stockfish_local/usr/games/stockfish \
  --engine-depth 8 \
  --force-engine \
  --engine-analysis-mode move_quality \
  --engine-threads 4 \
  --engine-hash-mb 512 \
  --resume
```

Evaluate and train the current Stockfish quality-stack candidate on top of the calibrated ensemble:

```bash
python ml/elo_estimator/scripts/merge_player_panels.py \
  --panel ml/elo_estimator/reports/player_panel_train_after250k_500p_ensemble/evaluation_multi_game.json \
  --panel ml/elo_estimator/reports/player_panel_train_after500k_500p_ensemble/evaluation_multi_game.json \
  --panel ml/elo_estimator/reports/player_panel_train_after1000k_500p_ensemble/evaluation_multi_game.json \
  --out ml/elo_estimator/reports/player_panel_train_after250k_after500k_after1000k_ensemble/evaluation_multi_game.json

python ml/elo_estimator/scripts/merge_player_panels.py \
  --panel ml/elo_estimator/data/eval_panels/lichess_2026_03_player_panel_train_after250k_500p_quality_stockfish_d8_move_quality.json \
  --panel ml/elo_estimator/data/eval_panels/lichess_2026_03_player_panel_train_after500k_500p_quality_stockfish_d8_move_quality.json \
  --panel ml/elo_estimator/data/eval_panels/lichess_2026_03_player_panel_train_after1000k_500p_quality_stockfish_d8_move_quality.json \
  --out ml/elo_estimator/data/eval_panels/lichess_2026_03_player_panel_train_after250k_after500k_after1000k_quality_stockfish_d8_move_quality.json

python ml/elo_estimator/scripts/search_quality_stack_ridge.py \
  --evaluation-panel ml/elo_estimator/reports/player_panel_train_after250k_after500k_after1000k_ensemble/evaluation_multi_game.json \
  --quality-panel ml/elo_estimator/data/eval_panels/lichess_2026_03_player_panel_train_after250k_after500k_after1000k_quality_stockfish_d8_move_quality.json \
  --alphas 0.001,0.003,0.01,0.03,0.1,0.3,1,3,10,30,100,300,1000,3000,10000 \
  --out ml/elo_estimator/reports/quality_stack_train_after250k_after500k_after1000k_stockfish_d8_move_quality_ensemble_ridge_alpha_search.md

python ml/elo_estimator/scripts/train_quality_stack.py \
  --evaluation-panel ml/elo_estimator/reports/player_panel_train_after250k_after500k_after1000k_ensemble/evaluation_multi_game.json \
  --quality-panel ml/elo_estimator/data/eval_panels/lichess_2026_03_player_panel_train_after250k_after500k_after1000k_quality_stockfish_d8_move_quality.json \
  --out ml/elo_estimator/checkpoints/quality_stack_train_after250k_after500k_after1000k_stockfish_d8_move_quality_ensemble_hgb/quality_stack.joblib \
  --model hist_gradient_boosting \
  --base-model-name ensemble_accepted_band_bias_alpha065
```

Gate a trained quality-stack artifact on the frozen 180-player panel:

```bash
python ml/elo_estimator/scripts/evaluate_quality_stack_artifact.py \
  --quality-stack ml/elo_estimator/checkpoints/quality_stack_train_after250k_after500k_after1000k_stockfish_d8_move_quality_ensemble_hgb/quality_stack.joblib \
  --evaluation-panel ml/elo_estimator/reports/player_panel_250k_180p_ensemble/evaluation_multi_game.json \
  --quality-panel ml/elo_estimator/data/eval_panels/lichess_2026_03_player_panel_250k_180p_quality_stockfish_d8_move_quality.json \
  --game-counts 1,2,3,5,10 \
  --out ml/elo_estimator/reports/quality_stack_train_after250k_after500k_after1000k_stockfish_d8_move_quality_ensemble_hgb/gate_player_panel_250k_180p.md

python ml/elo_estimator/scripts/fit_confidence_intervals.py \
  --evaluation-panel ml/elo_estimator/reports/quality_stack_train_after250k_after500k_after1000k_stockfish_d8_move_quality_ensemble_hgb/gate_player_panel_250k_180p.json \
  --out ml/elo_estimator/reports/quality_stack_train_after250k_after500k_after1000k_stockfish_d8_move_quality_ensemble_hgb/confidence_intervals.json
```

Validate the accepted quality stack on the second later frozen gate:

```bash
python ml/elo_estimator/scripts/build_player_panel.py \
  --input ml/elo_estimator/data/raw/lichess_db_standard_rated_2026-03.pgn.zst \
  --config ml/elo_estimator/config/first_serious_run.yaml \
  --output ml/elo_estimator/data/eval_panels/lichess_2026_03_player_panel_gate2_after1500k_180p.json \
  --skip-raw-games 1500000 \
  --max-raw-games 250000 \
  --min-games-per-player 5 \
  --max-games-per-player 10 \
  --max-players 180 \
  --max-rating-drift 250 \
  --seed 20260430

python ml/elo_estimator/scripts/evaluate_player_panel.py \
  --panel ml/elo_estimator/data/eval_panels/lichess_2026_03_player_panel_gate2_after1500k_180p.json \
  --checkpoint ml/elo_estimator/checkpoints/accepted_stream_calibrated/best.pt \
  --calibration ml/elo_estimator/reports/accepted_stream_calibrated/isotonic_anchor_val_calibrator.json \
  --weight 0.35 \
  --checkpoint ml/elo_estimator/checkpoints/stream_chunk4_50k_band_bias_retry/best.pt \
  --calibration ml/elo_estimator/reports/stream_chunk4_50k_band_bias_retry/isotonic_anchor_val_calibrator.json \
  --weight 0.65 \
  --game-counts 1,2,3,5,10 \
  --out ml/elo_estimator/reports/player_panel_gate2_after1500k_180p_ensemble/evaluation_multi_game.md

python ml/elo_estimator/scripts/extract_quality_features.py \
  --panel ml/elo_estimator/data/eval_panels/lichess_2026_03_player_panel_gate2_after1500k_180p.json \
  --out ml/elo_estimator/data/eval_panels/lichess_2026_03_player_panel_gate2_after1500k_180p_quality_stockfish_d8_move_quality.json \
  --engine-path .tools/stockfish_local/usr/games/stockfish \
  --engine-depth 8 \
  --force-engine \
  --engine-analysis-mode move_quality \
  --engine-threads 4 \
  --engine-hash-mb 512 \
  --resume

python ml/elo_estimator/scripts/evaluate_quality_stack_artifact.py \
  --quality-stack ml/elo_estimator/checkpoints/quality_stack_train_after250k_after500k_after1000k_stockfish_d8_move_quality_ensemble_hgb/quality_stack.joblib \
  --evaluation-panel ml/elo_estimator/reports/player_panel_gate2_after1500k_180p_ensemble/evaluation_multi_game.json \
  --quality-panel ml/elo_estimator/data/eval_panels/lichess_2026_03_player_panel_gate2_after1500k_180p_quality_stockfish_d8_move_quality.json \
  --game-counts 1,2,3,5,10 \
  --out ml/elo_estimator/reports/quality_stack_train_after250k_after500k_after1000k_stockfish_d8_move_quality_ensemble_hgb/gate2_player_panel_after1500k_180p.md

python ml/elo_estimator/scripts/fit_confidence_intervals.py \
  --evaluation-panel ml/elo_estimator/reports/quality_stack_train_after250k_after500k_after1000k_stockfish_d8_move_quality_ensemble_hgb/gate2_player_panel_after1500k_180p.json \
  --out ml/elo_estimator/reports/quality_stack_train_after250k_after500k_after1000k_stockfish_d8_move_quality_ensemble_hgb/confidence_intervals_gate2.json
```

Current accepted HGB quality-stack results:

- gate #1: MAE `203.48`, median AE `174.75`, RMSE `259.04`, bias `3.87`
- gate #2: MAE `208.01`, median AE `175.54`, RMSE `264.75`, bias `-1.58`
- gate #2 base ensemble MAE: `236.34`
- gate #2 previous RF artifact MAE: `211.75`

Run inference with the calibrated ensemble plus the quality-stack artifact:

```bash
python ml/elo_estimator/scripts/infer_quality_stack.py \
  --quality-stack ml/elo_estimator/checkpoints/quality_stack_train_after250k_after500k_after1000k_stockfish_d8_move_quality_ensemble_hgb/quality_stack.joblib \
  --checkpoint ml/elo_estimator/checkpoints/accepted_stream_calibrated/best.pt \
  --calibration ml/elo_estimator/reports/accepted_stream_calibrated/isotonic_anchor_val_calibrator.json \
  --weight 0.35 \
  --checkpoint ml/elo_estimator/checkpoints/stream_chunk4_50k_band_bias_retry/best.pt \
  --calibration ml/elo_estimator/reports/stream_chunk4_50k_band_bias_retry/isotonic_anchor_val_calibrator.json \
  --weight 0.65 \
  --pgn game1.pgn --color white \
  --engine-path .tools/stockfish_local/usr/games/stockfish \
  --engine-depth 8 \
  --engine-analysis-mode move_quality \
  --confidence ml/elo_estimator/reports/quality_stack_train_after250k_after500k_after1000k_stockfish_d8_move_quality_ensemble_hgb/confidence_intervals.json \
  --confidence-level 80
```

Programmatic adapter:

```python
from elo_estimator.inference import EloEstimator

estimator = EloEstimator.load(
    "ml/elo_estimator/checkpoints/accepted_stream_calibrated/best.pt",
    calibration_path="ml/elo_estimator/reports/accepted_stream_calibrated/isotonic_anchor_val_calibrator.json",
)
result = estimator.estimate_from_pgn(pgn_text, color="white")
```

The inference path does not require `WhiteElo` or `BlackElo` headers.

## Hardware Notes

The small debug config runs on CPU. The first serious config uses a transformer and is intended for a CUDA GPU. Increase `shard_size` only if memory and disk I/O are comfortable.

## Accuracy Warning

Do not present one-game predictions as official Elo. This model should be described as estimating Lichess-style playing-level resemblance from move patterns and optional clock usage. Error ranges should stay null until calibrated on validation residuals or a real uncertainty method.
