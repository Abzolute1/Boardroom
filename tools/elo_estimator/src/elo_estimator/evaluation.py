from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
from torch.utils.data import DataLoader

from .baselines import evaluate_baselines
from .calibration import apply_calibrator, load_calibrator, validate_calibrator_for_checkpoint
from .config import resolve_path
from .dataset import ShardedEloDataset, collate_batch
from .metrics import summarize_predictions
from .model import EloEstimatorNet
from .train_loop import choose_device, predict_dataset
from .utils import ensure_dir, json_dump


def load_checkpoint(checkpoint_path: str | Path, device: torch.device) -> dict[str, Any]:
    return torch.load(resolve_path(checkpoint_path), map_location=device, weights_only=False)


def evaluate_checkpoint(
    checkpoint_path: str | Path,
    dataset_dir: str | Path | None = None,
    split: str = "test",
    batch_size: int | None = None,
    with_baselines: bool = True,
    calibration_path: str | Path | None = None,
) -> dict[str, Any]:
    device = choose_device({"training": {"device": "auto"}})
    checkpoint = load_checkpoint(checkpoint_path, device)
    config = checkpoint["config"]
    dataset_dir = resolve_path(dataset_dir or checkpoint["dataset_dir"])
    dataset = ShardedEloDataset(dataset_dir, split)
    loader = DataLoader(
        dataset,
        batch_size=batch_size or int(config["training"].get("batch_size", 32)),
        shuffle=False,
        num_workers=0,
        collate_fn=collate_batch,
    )
    model = EloEstimatorNet(config).to(device)
    model.load_state_dict(checkpoint["model_state"])
    y_true, y_pred, rows = predict_dataset(model, loader, device, checkpoint["target_mean"], checkpoint["target_std"])
    calibrator = load_calibrator(resolve_path(calibration_path)) if calibration_path else None
    validate_calibrator_for_checkpoint(calibrator, resolve_path(checkpoint_path))
    if calibrator is not None:
        y_pred = apply_calibrator(y_pred, calibrator).astype(float).tolist()
    report = summarize_predictions(y_true, y_pred, rows)
    if calibrator is not None:
        report["calibration_path"] = str(resolve_path(calibration_path))
    if with_baselines:
        report["baselines"] = evaluate_baselines(str(dataset_dir), split)
    return report


def write_evaluation_report(report: dict[str, Any], output_path: str | Path) -> None:
    output_path = Path(output_path)
    ensure_dir(output_path.parent)
    overall = report["overall"]
    lines = [
        "# Evaluation Report",
        "",
        f"Samples: {report.get('count', 0)}",
        f"MAE: {overall['mae']:.2f}",
        f"RMSE: {overall['rmse']:.2f}",
        f"Median AE: {overall['median_ae']:.2f}",
        f"Bias: {overall['bias']:.2f}",
        "",
        "## Rating Bands",
        "",
        "| band | count | MAE | RMSE | bias |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for name, metrics in report.get("by_rating_band", {}).items():
        lines.append(f"| {name} | {metrics['count']} | {metrics['mae']:.2f} | {metrics['rmse']:.2f} | {metrics['bias']:.2f} |")
    if "baselines" in report:
        lines.extend(["", "## Baselines", ""])
        for name, metrics in report["baselines"].items():
            if "mae" in metrics:
                lines.append(f"- {name}: MAE {metrics['mae']:.2f}, RMSE {metrics['rmse']:.2f}, bias {metrics['bias']:.2f}")
            else:
                lines.append(f"- {name}: {metrics}")
    output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    json_dump(report, output_path.with_suffix(".json"))
