from __future__ import annotations

import statistics
from typing import Any

import numpy as np

from .clock_parser import time_control_reliability_weight
from .metrics import rating_band, regression_metrics


AGGREGATION_METHODS = ("mean", "median", "trimmed_mean", "reliability_weighted_mean")


def aggregate_values(values: list[float], method: str, weights: list[float] | None = None) -> float:
    if not values:
        raise ValueError("Cannot aggregate an empty value list")
    method = method.lower()
    if method == "mean":
        return float(statistics.fmean(values))
    if method == "median":
        return float(statistics.median(values))
    if method == "trimmed_mean":
        if len(values) >= 5:
            ordered = sorted(float(value) for value in values)
            return float(statistics.fmean(ordered[1:-1]))
        return float(statistics.fmean(values))
    if method == "reliability_weighted_mean":
        if weights is None:
            weights = [1.0] * len(values)
        if len(weights) != len(values):
            raise ValueError("Weighted aggregation requires one weight per value")
        total_weight = float(sum(max(0.0, float(weight)) for weight in weights))
        if total_weight <= 0:
            return float(statistics.fmean(values))
        return float(
            sum(float(value) * max(0.0, float(weight)) for value, weight in zip(values, weights)) / total_weight
        )
    raise ValueError(f"Unknown aggregation method: {method}")


def game_reliability_weight(game: dict[str, Any]) -> float:
    if "time_control_reliability_weight" in game:
        return float(game.get("time_control_reliability_weight") or 0.0)
    return time_control_reliability_weight(str(game.get("time_control") or ""))


def aggregate_player_predictions(
    players: list[dict[str, Any]],
    game_counts: list[int],
    methods: list[str] | None = None,
    fixed_cohort: bool = True,
) -> dict[str, Any]:
    methods = methods or list(AGGREGATION_METHODS)
    max_game_count = max(game_counts) if game_counts else 0
    eligible_players = [
        player for player in players if len(player.get("games", [])) >= (max_game_count if fixed_cohort else 1)
    ]
    report: dict[str, Any] = {
        "methods": {},
        "game_counts": game_counts,
        "fixed_cohort": fixed_cohort,
        "cohort_players": len(eligible_players),
        "cohort_min_games": max_game_count if fixed_cohort else None,
    }
    for method in methods:
        method_report: dict[str, Any] = {}
        for game_count in game_counts:
            true_values: list[float] = []
            predicted_values: list[float] = []
            rows: list[dict[str, Any]] = []
            for player in eligible_players if fixed_cohort else players:
                games = player.get("games", [])
                if len(games) < game_count:
                    continue
                selected = games[:game_count]
                player_target = player.get("mean_rating")
                actual = float(
                    player_target
                    if player_target is not None
                    else aggregate_values([float(game["actual_rating"]) for game in games], "mean")
                )
                selected_estimates = [float(game["estimated_rating"]) for game in selected]
                selected_weights = [game_reliability_weight(game) for game in selected]
                predicted = aggregate_values(selected_estimates, method, selected_weights)
                true_values.append(actual)
                predicted_values.append(predicted)
                rows.append(
                    {
                        "player": player.get("player", ""),
                        "target_rating": actual,
                        "predicted_rating": predicted,
                        "absolute_error": abs(predicted - actual),
                        "prediction_std": float(np.std(selected_estimates)),
                        "time_control_reliability_weight_mean": float(statistics.fmean(selected_weights)),
                        "time_control_reliability_weight_sum": float(sum(selected_weights)),
                        "rating_band": rating_band(actual),
                        "games_used": game_count,
                    }
                )
            metrics = regression_metrics(np.asarray(true_values), np.asarray(predicted_values))
            metrics["players"] = len(rows)
            metrics["by_rating_band"] = _by_rating_band(rows)
            method_report[str(game_count)] = {"overall": metrics, "rows": rows}
        report["methods"][method] = method_report
    return report


def _by_rating_band(rows: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    grouped: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        grouped.setdefault(str(row["rating_band"]), []).append(row)
    output: dict[str, dict[str, Any]] = {}
    for band, band_rows in sorted(grouped.items()):
        true_values = np.asarray([row["target_rating"] for row in band_rows], dtype=np.float64)
        predicted_values = np.asarray([row["predicted_rating"] for row in band_rows], dtype=np.float64)
        metrics = regression_metrics(true_values, predicted_values)
        metrics["players"] = len(band_rows)
        output[band] = metrics
    return output
