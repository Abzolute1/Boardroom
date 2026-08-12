from __future__ import annotations

from typing import Any

import joblib

from .clock_parser import time_control_feature_dict, time_control_reliability_weight


def build_prediction_stack_features(game: dict[str, Any]) -> dict[str, float]:
    estimated = float(game["estimated_rating"])
    raw_estimated = float(game.get("raw_estimated_rating", estimated))
    plies = float(game.get("plies", 0.0) or 0.0)
    color = str(game.get("color", "")).lower()
    time_control_category = str(game.get("time_control_category", "unknown") or "unknown").lower()
    features = {
        "estimated_rating": estimated,
        "raw_estimated_rating": raw_estimated,
        "estimated_minus_raw": estimated - raw_estimated,
        "game_length": plies,
        "color_white": 1.0 if color == "white" else 0.0,
        "color_black": 1.0 if color == "black" else 0.0,
        "time_control_reliability_weight": time_control_reliability_weight(game.get("time_control", "")),
    }
    features.update(time_control_feature_dict(game.get("time_control", ""), prefix="time_control_"))
    for category in ("blitz", "rapid", "classical", "correspondence", "unknown"):
        features[f"time_control_{category}"] = 1.0 if time_control_category == category else 0.0
    return features


def load_prediction_stack(path: str) -> dict[str, Any]:
    artifact = joblib.load(path)
    if not isinstance(artifact, dict) or artifact.get("artifact_type") != "elo_prediction_stack":
        raise ValueError(f"Not an elo_prediction_stack artifact: {path}")
    return artifact


def predict_stacked_rating(artifact: dict[str, Any], game: dict[str, Any]) -> float:
    feature_names = list(artifact["feature_names"])
    features = build_prediction_stack_features(game)
    x = [[float(features.get(name, 0.0)) for name in feature_names]]
    prediction = float(artifact["estimator"].predict(x)[0])
    if artifact.get("target_mode", "direct") == "residual":
        baseline = float(game["estimated_rating"])
        prediction = baseline + float(artifact.get("residual_scale", 1.0)) * prediction
    prediction += float(artifact.get("prediction_shift", 0.0))
    return prediction
