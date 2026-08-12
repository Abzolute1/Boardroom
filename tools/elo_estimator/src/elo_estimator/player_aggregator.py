from __future__ import annotations

import statistics
import math
from pathlib import Path
from typing import Any

import joblib
import numpy as np

from .calibration import apply_calibrator
from .aggregation import aggregate_values
from .clock_parser import time_control_feature_dict, time_control_reliability_weight
from .config import resolve_path


TIME_CONTROL_CATEGORIES = ("classical", "rapid", "blitz", "bullet", "ultrabullet", "correspondence", "unknown")


def _safe_std(values: list[float]) -> float:
    if len(values) < 2:
        return 0.0
    return float(np.std(np.asarray(values, dtype=np.float64)))


def _safe_mean(values: list[float]) -> float:
    return float(statistics.fmean(values)) if values else 0.0


def _is_finite_number(value: Any) -> bool:
    if isinstance(value, bool):
        return True
    if isinstance(value, (int, float)):
        return math.isfinite(float(value))
    return False


def _weighted_mean(values: list[float], weights: list[float]) -> float:
    total = float(sum(weights))
    if total <= 0:
        return _safe_mean(values)
    return float(sum(value * weight for value, weight in zip(values, weights)) / total)


def _add_distribution_features(
    features: dict[str, float],
    prefix: str,
    values: list[float],
    weights: list[float] | None = None,
) -> None:
    if not values:
        return
    count = float(len(values))
    mean = aggregate_values(values, "mean")
    std = _safe_std(values)
    features[f"{prefix}_mean"] = mean
    if weights is not None:
        features[f"{prefix}_reliability_weighted_mean"] = _weighted_mean(values, weights)
    features[f"{prefix}_median"] = aggregate_values(values, "median")
    features[f"{prefix}_trimmed_mean"] = aggregate_values(values, "trimmed_mean")
    features[f"{prefix}_std"] = std
    features[f"{prefix}_sem"] = float(std / np.sqrt(count))
    features[f"{prefix}_min"] = float(min(values))
    features[f"{prefix}_max"] = float(max(values))
    features[f"{prefix}_range"] = float(max(values) - min(values))
    features[f"{prefix}_mean_abs_deviation"] = _safe_mean([abs(value - mean) for value in values])


def build_player_aggregate_features(games: list[dict[str, Any]]) -> dict[str, float]:
    if not games:
        raise ValueError("Cannot build player aggregate features from an empty game list")

    estimates = [float(game["estimated_rating"]) for game in games]
    raw_estimates = [float(game.get("raw_estimated_rating", game["estimated_rating"])) for game in games]
    base_estimates = [float(game.get("base_estimated_rating", game["estimated_rating"])) for game in games]
    stack_deltas = [estimate - base for estimate, base in zip(estimates, base_estimates)]
    plies = [float(game.get("plies", 0.0) or 0.0) for game in games]
    reliability_weights = [time_control_reliability_weight(game.get("time_control", "")) for game in games]
    time_feature_rows = [time_control_feature_dict(game.get("time_control", ""), prefix="time_control_") for game in games]
    game_count = float(len(games))
    estimate_mean = aggregate_values(estimates, "mean")
    estimate_std = _safe_std(estimates)
    raw_mean = aggregate_values(raw_estimates, "mean")
    features = {
        "game_count": game_count,
        "inv_sqrt_game_count": float(1.0 / np.sqrt(game_count)),
        "estimated_mean": estimate_mean,
        "estimated_reliability_weighted_mean": _weighted_mean(estimates, reliability_weights),
        "estimated_median": aggregate_values(estimates, "median"),
        "estimated_trimmed_mean": aggregate_values(estimates, "trimmed_mean"),
        "estimated_std": estimate_std,
        "estimated_sem": float(estimate_std / np.sqrt(game_count)),
        "estimated_min": float(min(estimates)),
        "estimated_max": float(max(estimates)),
        "estimated_range": float(max(estimates) - min(estimates)),
        "estimated_mean_abs_deviation": _safe_mean([abs(value - estimate_mean) for value in estimates]),
        "raw_estimated_mean": raw_mean,
        "raw_estimated_reliability_weighted_mean": _weighted_mean(raw_estimates, reliability_weights),
        "raw_estimated_median": aggregate_values(raw_estimates, "median"),
        "raw_estimated_trimmed_mean": aggregate_values(raw_estimates, "trimmed_mean"),
        "raw_estimated_std": _safe_std(raw_estimates),
        "raw_estimated_range": float(max(raw_estimates) - min(raw_estimates)),
        "base_estimated_mean": aggregate_values(base_estimates, "mean"),
        "base_estimated_median": aggregate_values(base_estimates, "median"),
        "base_estimated_trimmed_mean": aggregate_values(base_estimates, "trimmed_mean"),
        "base_estimated_std": _safe_std(base_estimates),
        "base_estimated_range": float(max(base_estimates) - min(base_estimates)),
        "quality_stack_delta_mean": aggregate_values(stack_deltas, "mean"),
        "quality_stack_delta_median": aggregate_values(stack_deltas, "median"),
        "quality_stack_delta_trimmed_mean": aggregate_values(stack_deltas, "trimmed_mean"),
        "quality_stack_delta_std": _safe_std(stack_deltas),
        "quality_stack_delta_range": float(max(stack_deltas) - min(stack_deltas)),
        "plies_mean": _safe_mean(plies),
        "plies_std": _safe_std(plies),
        "plies_min": float(min(plies)),
        "plies_max": float(max(plies)),
        "time_control_reliability_weight_mean": _safe_mean(reliability_weights),
        "time_control_reliability_weight_min": float(min(reliability_weights)),
        "time_control_reliability_weight_max": float(max(reliability_weights)),
        "time_control_reliability_weight_sum": float(sum(reliability_weights)),
    }
    for key in sorted(time_feature_rows[0]):
        values = [float(row.get(key, 0.0)) for row in time_feature_rows]
        features[f"{key}_mean"] = _safe_mean(values)
        features[f"{key}_min"] = float(min(values))
        features[f"{key}_max"] = float(max(values))
    for category in TIME_CONTROL_CATEGORIES:
        features[f"time_control_{category}_rate"] = float(
            sum(str(game.get("time_control_category", "unknown")) == category for game in games) / game_count
        )
    quality_keys = sorted(
        {
            str(key)
            for game in games
            for key, value in game.items()
            if str(key).startswith("quality_") and _is_finite_number(value)
        }
    )
    for key in quality_keys:
        values = []
        weights = []
        for game, weight in zip(games, reliability_weights):
            if _is_finite_number(game.get(key)):
                values.append(float(game[key]))
                weights.append(weight)
        _add_distribution_features(features, key, values, weights)
    return features


def load_player_aggregator(path: str | Path) -> dict[str, Any]:
    artifact = joblib.load(resolve_path(path))
    if "estimator" not in artifact and "estimators_by_game_count" not in artifact:
        raise ValueError(f"Invalid player-aggregator artifact: {path}")
    if "feature_names" not in artifact:
        raise ValueError(f"Invalid player-aggregator artifact: {path}")
    return artifact


def _feature_matrix(feature_rows: list[dict[str, float]], feature_names: list[str]) -> np.ndarray:
    for index, features in enumerate(feature_rows):
        missing = [name for name in feature_names if name not in features]
        if missing:
            raise ValueError(f"Missing player-aggregator features in row {index}: {missing[:20]}")
    return np.asarray([[float(features[name]) for name in feature_names] for features in feature_rows], dtype=np.float64)


def predict_player_ratings(artifact: dict[str, Any], game_rows: list[list[dict[str, Any]]]) -> list[float]:
    if not game_rows:
        return []
    feature_rows = [build_player_aggregate_features(games) for games in game_rows]
    feature_names = [str(name) for name in artifact["feature_names"]]
    x = _feature_matrix(feature_rows, feature_names)
    predictions = np.zeros(len(feature_rows), dtype=np.float64)
    estimators_by_game_count = artifact.get("estimators_by_game_count")
    if estimators_by_game_count is not None:
        shift_by_count = artifact.get("prediction_shift_by_game_count") or {}
        for game_count in sorted({str(int(features["game_count"])) for features in feature_rows}):
            if game_count not in estimators_by_game_count:
                raise ValueError(f"Player aggregator does not support game_count={game_count}")
            idx = np.asarray(
                [index for index, features in enumerate(feature_rows) if str(int(features["game_count"])) == game_count],
                dtype=np.int64,
            )
            estimator = estimators_by_game_count[game_count]
            prediction_shift = float(shift_by_count.get(game_count, artifact.get("prediction_shift", 0.0)) or 0.0)
            predictions[idx] = np.asarray(estimator.predict(x[idx]), dtype=np.float64) + prediction_shift
    else:
        estimator = artifact["estimator"]
        prediction_shift = float(artifact.get("prediction_shift", 0.0) or 0.0)
        predictions = np.asarray(estimator.predict(x), dtype=np.float64) + prediction_shift
    if str(artifact.get("target_mode", "direct")) == "residual":
        baseline_feature = str(artifact.get("baseline_feature", "estimated_trimmed_mean"))
        residual_scale = float(artifact.get("residual_scale", 1.0))
        baseline = np.asarray([float(features[baseline_feature]) for features in feature_rows], dtype=np.float64)
        predictions = baseline + residual_scale * predictions
    calibrator = artifact.get("calibrator")
    if calibrator is not None:
        predictions = np.asarray(apply_calibrator(predictions.tolist(), calibrator), dtype=np.float64)
    return [float(value) for value in predictions]


def predict_player_rating(artifact: dict[str, Any], games: list[dict[str, Any]]) -> float:
    return predict_player_ratings(artifact, [games])[0]
