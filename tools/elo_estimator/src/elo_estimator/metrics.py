from __future__ import annotations

from collections import defaultdict
from math import sqrt
from typing import Any

import numpy as np


RATING_BANDS = [
    ("400-999", 400, 1000),
    ("1000-1399", 1000, 1400),
    ("1400-1799", 1400, 1800),
    ("1800-2199", 1800, 2200),
    ("2200-2599", 2200, 2600),
    ("2600+", 2600, 10000),
]


def regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred = np.asarray(y_pred, dtype=np.float64)
    if len(y_true) == 0:
        return {"mae": float("nan"), "rmse": float("nan"), "median_ae": float("nan"), "bias": float("nan")}
    errors = y_pred - y_true
    abs_errors = np.abs(errors)
    return {
        "mae": float(np.mean(abs_errors)),
        "rmse": float(sqrt(np.mean(errors**2))),
        "median_ae": float(np.median(abs_errors)),
        "bias": float(np.mean(errors)),
    }


def rating_band(rating: float) -> str:
    for name, low, high in RATING_BANDS:
        if low <= rating < high:
            return name
    return "out_of_scope"


def length_bucket(plies: int) -> str:
    if plies < 40:
        return "<40 plies"
    if plies < 80:
        return "40-79 plies"
    if plies < 120:
        return "80-119 plies"
    return "120+ plies"


def grouped_metrics(y_true: np.ndarray, y_pred: np.ndarray, groups: list[str]) -> dict[str, dict[str, Any]]:
    grouped: dict[str, list[int]] = defaultdict(list)
    for idx, group in enumerate(groups):
        grouped[str(group)].append(idx)
    output: dict[str, dict[str, Any]] = {}
    for group, indices in grouped.items():
        idx = np.asarray(indices, dtype=np.int64)
        metrics = regression_metrics(y_true[idx], y_pred[idx])
        metrics["count"] = int(len(idx))
        output[group] = metrics
    return dict(sorted(output.items()))


def summarize_predictions(y_true: list[float], y_pred: list[float], rows: list[dict[str, Any]]) -> dict[str, Any]:
    true = np.asarray(y_true, dtype=np.float64)
    pred = np.asarray(y_pred, dtype=np.float64)
    report: dict[str, Any] = {"overall": regression_metrics(true, pred), "count": int(len(true))}
    report["by_rating_band"] = grouped_metrics(true, pred, [rating_band(value) for value in true])
    report["by_time_control"] = grouped_metrics(true, pred, [row.get("time_control_category", "unknown") for row in rows])
    report["by_game_length"] = grouped_metrics(true, pred, [length_bucket(int(row.get("game_length", 0))) for row in rows])
    report["by_result"] = grouped_metrics(true, pred, [str(row.get("result", "unknown")) for row in rows])
    report["by_clock_availability"] = grouped_metrics(
        true,
        pred,
        ["clock" if row.get("clock_available") else "no_clock" for row in rows],
    )
    abs_errors = np.abs(pred - true)
    worst_indices = np.argsort(-abs_errors)[:10]
    best_indices = np.argsort(abs_errors)[:10]
    report["worst_examples"] = [_example_summary(i, true, pred, rows, abs_errors) for i in worst_indices]
    report["best_examples"] = [_example_summary(i, true, pred, rows, abs_errors) for i in best_indices]
    return report


def _example_summary(index: int, true: np.ndarray, pred: np.ndarray, rows: list[dict[str, Any]], abs_errors: np.ndarray) -> dict[str, Any]:
    row = dict(rows[int(index)])
    row.update(
        {
            "true_rating": float(true[index]),
            "predicted_rating": float(pred[index]),
            "absolute_error": float(abs_errors[index]),
        }
    )
    return row
