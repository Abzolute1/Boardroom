from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

import chess
import torch

from .calibration import apply_calibrator, load_calibrator, validate_calibrator_for_checkpoint
from .config import resolve_path
from .encoders import encode_sample
from .model import EloEstimatorNet, primary_rating_output
from .pgn_stream import GameRecord, record_from_pgn_text
from .train_loop import move_batch_to_device


ColorArg = Literal["white", "black", "both"]


class EloEstimator:
    def __init__(
        self,
        model: EloEstimatorNet,
        config: dict[str, Any],
        target_mean: float,
        target_std: float,
        model_version: str,
        device: torch.device,
        calibrator: dict[str, Any] | None = None,
    ):
        self.model = model
        self.config = config
        self.target_mean = float(target_mean)
        self.target_std = float(target_std)
        self.model_version = model_version
        self.device = device
        self.calibrator = calibrator

    @classmethod
    def load(
        cls,
        checkpoint_path: str | Path,
        device: str | None = None,
        calibration_path: str | Path | None = None,
    ) -> "EloEstimator":
        device_obj = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        checkpoint = torch.load(resolve_path(checkpoint_path), map_location=device_obj, weights_only=False)
        config = checkpoint["config"]
        model = EloEstimatorNet(config).to(device_obj)
        model.load_state_dict(checkpoint["model_state"])
        model.eval()
        calibrator = load_calibrator(resolve_path(calibration_path)) if calibration_path else None
        validate_calibrator_for_checkpoint(calibrator, resolve_path(checkpoint_path))
        return cls(
            model=model,
            config=config,
            target_mean=float(checkpoint["target_mean"]),
            target_std=float(checkpoint["target_std"]),
            model_version=str(checkpoint.get("model_version", "unknown")),
            device=device_obj,
            calibrator=calibrator,
        )

    @torch.no_grad()
    def estimate_from_record(self, record: GameRecord, color: str) -> dict[str, Any]:
        target_color = chess.WHITE if color == "white" else chess.BLACK
        sample = encode_sample(record, target_color, self.config["encoder"])
        batch: dict[str, Any] = {key: torch.from_numpy(value).unsqueeze(0) for key, value in sample.tensors.items()}
        batch = move_batch_to_device(batch, self.device)
        prediction_norm = float(primary_rating_output(self.model(batch)).detach().cpu().item())
        raw_estimate = prediction_norm * self.target_std + self.target_mean
        estimate = float(apply_calibrator([raw_estimate], self.calibrator)[0])
        warnings: list[str] = []
        if not any(item is not None for item in record.clock_seconds):
            warnings.append("No PGN clock data was available.")
        if not record.headers.get("TimeControl"):
            warnings.append("No TimeControl header was available.")
        return {
            "estimated_rating": int(round(estimate)),
            "raw_estimated_rating": int(round(raw_estimate)),
            "error_range": None,
            "model_version": self.model_version,
            "calibrated": self.calibrator is not None,
            "warnings": warnings,
            "input_summary": {
                "plies_used": int(sample.tensors["sequence_mask"].sum()),
                "total_plies": int(record.plies),
                "clock_data_available": bool(any(item is not None for item in record.clock_seconds)),
                "time_control": record.headers.get("TimeControl", ""),
            },
        }

    def estimate_from_pgn(self, pgn_text: str, color: ColorArg = "white") -> dict[str, Any]:
        record = record_from_pgn_text(pgn_text)
        if color == "both":
            return {
                "white": self.estimate_from_record(record, "white"),
                "black": self.estimate_from_record(record, "black"),
            }
        if color not in {"white", "black"}:
            raise ValueError("color must be white, black, or both")
        return self.estimate_from_record(record, color)
