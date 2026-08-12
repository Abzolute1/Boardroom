from __future__ import annotations

from pathlib import Path
from typing import Any
import hashlib

import numpy as np
from sklearn.isotonic import IsotonicRegression

from .utils import json_dump


def fit_isotonic_calibrator(
    y_pred: list[float],
    y_true: list[float],
    metadata: dict[str, Any] | None = None,
) -> dict[str, Any]:
    pred = np.asarray(y_pred, dtype=np.float64)
    true = np.asarray(y_true, dtype=np.float64)
    model = IsotonicRegression(out_of_bounds="clip")
    model.fit(pred, true)
    calibrator = {
        "type": "isotonic",
        "x_thresholds": model.X_thresholds_.astype(float).tolist(),
        "y_thresholds": model.y_thresholds_.astype(float).tolist(),
        "input_min": float(np.min(pred)),
        "input_max": float(np.max(pred)),
        "target_min": float(np.min(true)),
        "target_max": float(np.max(true)),
        "samples": int(len(pred)),
    }
    if metadata:
        calibrator["metadata"] = metadata
    return calibrator


def apply_calibrator(values: list[float] | np.ndarray, calibrator: dict[str, Any] | None) -> np.ndarray:
    values_array = np.asarray(values, dtype=np.float64)
    if calibrator is None:
        return values_array
    if calibrator.get("type") != "isotonic":
        raise ValueError(f"Unsupported calibrator type: {calibrator.get('type')}")
    x = np.asarray(calibrator["x_thresholds"], dtype=np.float64)
    y = np.asarray(calibrator["y_thresholds"], dtype=np.float64)
    return np.interp(values_array, x, y, left=float(y[0]), right=float(y[-1]))


def load_calibrator(path: str | Path | None) -> dict[str, Any] | None:
    if path is None:
        return None
    import json

    with Path(path).open("r", encoding="utf-8") as handle:
        data = json.load(handle)
    if not isinstance(data, dict):
        raise ValueError(f"Calibrator must be a JSON object: {path}")
    return data


def file_sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def validate_calibrator_for_checkpoint(calibrator: dict[str, Any] | None, checkpoint_path: str | Path) -> None:
    if calibrator is None:
        return
    metadata = calibrator.get("metadata") or {}
    expected = metadata.get("checkpoint_sha256")
    if expected and expected != file_sha256(checkpoint_path):
        raise ValueError("Calibrator checkpoint hash does not match the checkpoint being evaluated")


def save_calibrator(calibrator: dict[str, Any], path: str | Path) -> None:
    json_dump(calibrator, path)
