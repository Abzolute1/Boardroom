from __future__ import annotations

from collections import defaultdict
from typing import Any

import numpy as np

from .dataset import ShardedEloDataset
from .metrics import regression_metrics


def collect_dataset_rows(dataset: ShardedEloDataset) -> tuple[np.ndarray, list[dict[str, Any]], np.ndarray]:
    targets: list[float] = []
    rows: list[dict[str, Any]] = []
    features: list[np.ndarray] = []
    for idx in range(len(dataset)):
        item = dataset[idx]
        targets.append(float(item["targets_raw"]))
        rows.append(
            {
                "time_control_category": item["time_control_category"],
                "game_length": int(item["game_lengths"]),
                "result": float(item["results"]),
                "clock_available": bool(item["clock_available"]),
            }
        )
        features.append(item["metadata_features"].numpy().astype(np.float64))
    feature_array = np.stack(features, axis=0) if features else np.zeros((0, 0), dtype=np.float64)
    return np.asarray(targets, dtype=np.float64), rows, feature_array


def evaluate_mean_baseline(train_targets: np.ndarray, test_targets: np.ndarray) -> dict[str, float]:
    prediction = np.full_like(test_targets, float(np.mean(train_targets)) if len(train_targets) else 1500.0)
    return regression_metrics(test_targets, prediction)


def evaluate_time_control_mean_baseline(
    train_targets: np.ndarray,
    train_rows: list[dict[str, Any]],
    test_targets: np.ndarray,
    test_rows: list[dict[str, Any]],
) -> dict[str, float]:
    global_mean = float(np.mean(train_targets)) if len(train_targets) else 1500.0
    grouped: defaultdict[str, list[float]] = defaultdict(list)
    for target, row in zip(train_targets, train_rows):
        grouped[str(row.get("time_control_category", "unknown"))].append(float(target))
    means = {key: float(np.mean(values)) for key, values in grouped.items()}
    predictions = np.asarray([means.get(str(row.get("time_control_category", "unknown")), global_mean) for row in test_rows])
    return regression_metrics(test_targets, predictions)


def evaluate_ridge_metadata_baseline(
    train_targets: np.ndarray,
    train_features: np.ndarray,
    test_targets: np.ndarray,
    test_features: np.ndarray,
) -> dict[str, float] | None:
    try:
        from sklearn.linear_model import Ridge
    except Exception:
        return None
    if len(train_targets) == 0 or train_features.size == 0:
        return None
    model = Ridge(alpha=1.0)
    model.fit(train_features, train_targets)
    predictions = model.predict(test_features)
    return regression_metrics(test_targets, predictions)


def evaluate_baselines(dataset_dir: str, split: str) -> dict[str, Any]:
    train = ShardedEloDataset(dataset_dir, "train")
    target = ShardedEloDataset(dataset_dir, split)
    train_targets, train_rows, train_features = collect_dataset_rows(train)
    test_targets, test_rows, test_features = collect_dataset_rows(target)
    report: dict[str, Any] = {
        "mean_rating": evaluate_mean_baseline(train_targets, test_targets),
        "time_control_mean": evaluate_time_control_mean_baseline(train_targets, train_rows, test_targets, test_rows),
    }
    ridge = evaluate_ridge_metadata_baseline(train_targets, train_features, test_targets, test_features)
    if ridge is not None:
        report["ridge_metadata"] = ridge
    else:
        report["ridge_metadata"] = {"skipped": "scikit-learn unavailable or no features"}
    return report
