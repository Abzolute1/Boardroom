from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import numpy as np

from .config import resolve_path
from .quality_features import flatten_quality_features


def build_quality_stack_features(
    base_result: dict[str, Any],
    quality_features: dict[str, Any],
) -> dict[str, float]:
    input_summary = base_result.get("input_summary") or {}
    features = {
        "estimated_rating": float(base_result["estimated_rating"]),
        "raw_estimated_rating": float(base_result.get("raw_estimated_rating", base_result["estimated_rating"])),
        "game_length": float(input_summary.get("total_plies", input_summary.get("plies_used", 0.0)) or 0.0),
    }
    features.update(flatten_quality_features(quality_features))
    return features


def load_quality_stack(path: str | Path) -> dict[str, Any]:
    artifact = joblib.load(resolve_path(path))
    if "estimator" not in artifact or "feature_names" not in artifact:
        raise ValueError(f"Invalid quality-stack artifact: {path}")
    return artifact


def predict_quality_stack_rating(artifact: dict[str, Any], features: dict[str, float]) -> float:
    feature_names = [str(name) for name in artifact["feature_names"]]
    missing = [name for name in feature_names if name not in features]
    if missing and not bool(artifact.get("allow_missing_features", False)):
        raise ValueError(f"Missing quality-stack features: {missing[:20]}")
    x = np.asarray([[float(features.get(name, 0.0)) for name in feature_names]], dtype=np.float64)
    prediction_shift = float(artifact.get("prediction_shift", 0.0) or 0.0)
    return float(artifact["estimator"].predict(x)[0]) + prediction_shift
