from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from .config import resolve_path
from .dataset import ShardedBatchSampler, ShardedEloDataset, collate_batch
from .metrics import summarize_predictions
from .model import EloEstimatorNet, primary_rating_output
from .utils import ensure_dir, json_dump, set_seed


def choose_device(config: dict[str, Any]) -> torch.device:
    requested = str(config["training"].get("device", "auto"))
    if requested != "auto":
        return torch.device(requested)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def move_batch_to_device(batch: dict[str, Any], device: torch.device) -> dict[str, Any]:
    output: dict[str, Any] = {}
    for key, value in batch.items():
        output[key] = value.to(device, non_blocking=True) if torch.is_tensor(value) else value
    return output


def normalized_targets(batch: dict[str, torch.Tensor], mean: float, std: float) -> torch.Tensor:
    return (batch["targets_raw"].float() - float(mean)) / max(float(std), 1.0)


def target_loss_weights(batch: dict[str, torch.Tensor], config: dict[str, Any]) -> torch.Tensor | None:
    weights_config = config["training"].get("rating_band_loss_weights")
    if not weights_config:
        return None
    ratings = batch["targets_raw"].float()
    weights = torch.ones_like(ratings)
    bands = [
        ("400-999", 400, 1000),
        ("1000-1399", 1000, 1400),
        ("1400-1799", 1400, 1800),
        ("1800-2199", 1800, 2200),
        ("2200-2599", 2200, 2600),
        ("2600+", 2600, 10000),
    ]
    for name, low, high in bands:
        if name not in weights_config:
            continue
        mask = (ratings >= low) & (ratings < high)
        weights = torch.where(mask, torch.full_like(weights, float(weights_config[name])), weights)
    return weights


def balanced_mse_contrastive_loss(
    predictions: torch.Tensor,
    targets: torch.Tensor,
    batch: dict[str, torch.Tensor],
    config: dict[str, Any],
) -> tuple[torch.Tensor, torch.Tensor]:
    coefficient = float(config["training"].get("balanced_mse_weight", 0.0) or 0.0)
    if coefficient <= 0.0:
        zero = predictions.new_zeros(())
        return zero, zero
    if predictions.ndim != 1 or targets.ndim != 1:
        raise ValueError("Balanced MSE expects one-dimensional prediction and target tensors")
    if predictions.shape[0] < 2:
        zero = predictions.new_zeros(())
        return zero, zero

    noise_var = max(float(config["training"].get("balanced_mse_noise_var", 1.0)), 1e-6)
    logits = -0.5 * (predictions.unsqueeze(1) - targets.unsqueeze(0)).pow(2) / noise_var
    labels = torch.arange(predictions.shape[0], device=predictions.device)
    per_sample = F.cross_entropy(logits, labels, reduction="none")
    weights = target_loss_weights(batch, config)
    if weights is not None:
        raw_loss = _weighted_mean(per_sample, weights)
    else:
        raw_loss = per_sample.mean()
    raw_loss = raw_loss * (2.0 * noise_var)
    return coefficient * raw_loss, raw_loss.detach()


def regression_loss(
    predictions: torch.Tensor,
    targets: torch.Tensor,
    batch: dict[str, torch.Tensor],
    config: dict[str, Any],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    loss_name = str(config["training"].get("loss", "mse")).lower()
    errors = predictions - targets
    if loss_name == "mae":
        per_sample_loss = errors.abs()
    elif loss_name in {"huber", "smooth_l1"}:
        beta = max(float(config["training"].get("huber_beta", 0.5)), 1e-6)
        abs_errors = errors.abs()
        per_sample_loss = torch.where(abs_errors < beta, 0.5 * errors.pow(2) / beta, abs_errors - 0.5 * beta)
    elif loss_name == "mse":
        per_sample_loss = errors.pow(2)
    else:
        raise ValueError(f"Unsupported training.loss: {loss_name}")

    weights = target_loss_weights(batch, config)
    if weights is not None:
        main_loss = (per_sample_loss * weights).sum() / weights.sum().clamp_min(1.0)
    else:
        main_loss = per_sample_loss.mean()

    band_bias_penalty = rating_band_bias_penalty(errors, batch, config)
    balanced_mse_penalty, balanced_mse_loss = balanced_mse_contrastive_loss(predictions, targets, batch, config)
    return (
        main_loss + band_bias_penalty + balanced_mse_penalty,
        main_loss.detach(),
        band_bias_penalty.detach(),
        balanced_mse_loss.detach(),
    )


def rating_band_threshold_targets(ratings: torch.Tensor) -> torch.Tensor:
    thresholds = ratings.new_tensor([1000.0, 1400.0, 1800.0, 2200.0, 2600.0])
    return (ratings.unsqueeze(-1) >= thresholds).float()


def _sample_weights(batch: dict[str, torch.Tensor], config: dict[str, Any]) -> torch.Tensor:
    weights = target_loss_weights(batch, config)
    if weights is None:
        return torch.ones_like(batch["targets_raw"].float())
    return weights


def _weighted_mean(loss: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
    return (loss * weights).sum() / weights.sum().clamp_min(1.0)


def _weighted_masked_mean(loss: torch.Tensor, mask: torch.Tensor, sample_weights: torch.Tensor) -> torch.Tensor:
    weights = mask.float() * sample_weights.float().unsqueeze(-1)
    return (loss * weights).sum() / weights.sum().clamp_min(1.0)


def per_move_rating_loss(
    move_predictions: torch.Tensor,
    targets: torch.Tensor,
    batch: dict[str, torch.Tensor],
    config: dict[str, Any],
) -> torch.Tensor:
    training_cfg = config["training"]
    mask = batch["sequence_mask"].float()
    if bool(training_cfg.get("per_move_rating_target_only", True)):
        mask = mask * (batch["ply_features"].float()[..., 0] > 0.5).float()
    target_matrix = targets.unsqueeze(-1).expand_as(move_predictions)
    errors = move_predictions - target_matrix
    loss_name = str(training_cfg.get("per_move_rating_loss", training_cfg.get("loss", "huber"))).lower()
    if loss_name in {"huber", "smooth_l1"}:
        beta = max(float(training_cfg.get("per_move_rating_huber_beta", training_cfg.get("huber_beta", 0.5))), 1e-6)
        abs_errors = errors.abs()
        per_token_loss = torch.where(abs_errors < beta, 0.5 * errors.pow(2) / beta, abs_errors - 0.5 * beta)
    elif loss_name == "mae":
        per_token_loss = errors.abs()
    elif loss_name == "mse":
        per_token_loss = errors.pow(2)
    else:
        raise ValueError(f"Unsupported training.per_move_rating_loss: {loss_name}")
    return _weighted_masked_mean(per_token_loss, mask, _sample_weights(batch, config))


def ordinal_rating_band_loss(
    logits: torch.Tensor,
    batch: dict[str, torch.Tensor],
    config: dict[str, Any],
) -> torch.Tensor:
    labels = rating_band_threshold_targets(batch["targets_raw"].float())
    per_threshold = F.binary_cross_entropy_with_logits(logits, labels, reduction="none")
    per_sample = per_threshold.mean(dim=-1)
    return _weighted_mean(per_sample, _sample_weights(batch, config))


def move_policy_loss(
    output: dict[str, torch.Tensor],
    batch: dict[str, torch.Tensor],
    config: dict[str, Any],
) -> torch.Tensor:
    mask = batch["sequence_mask"].float()
    if bool(config["training"].get("move_policy_target_only", True)):
        mask = mask * (batch["ply_features"].float()[..., 0] > 0.5).float()
    sample_weights = _sample_weights(batch, config)
    from_loss = F.cross_entropy(
        output["policy_from_logits"].transpose(1, 2),
        batch["from_squares"].long(),
        reduction="none",
    )
    to_loss = F.cross_entropy(
        output["policy_to_logits"].transpose(1, 2),
        batch["to_squares"].long(),
        reduction="none",
    )
    promotion_loss = F.cross_entropy(
        output["policy_promotion_logits"].transpose(1, 2),
        batch["promotions"].long(),
        reduction="none",
    )
    combined = from_loss + to_loss + 0.25 * promotion_loss
    return _weighted_masked_mean(combined, mask, sample_weights)


def training_objective(
    output: torch.Tensor | dict[str, torch.Tensor],
    targets: torch.Tensor,
    batch: dict[str, torch.Tensor],
    config: dict[str, Any],
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    predictions = primary_rating_output(output)
    base_loss, main_loss, band_bias_penalty, balanced_mse_loss = regression_loss(predictions, targets, batch, config)
    metrics = {
        "main_loss": main_loss,
        "band_bias_penalty": band_bias_penalty,
        "balanced_mse_loss": balanced_mse_loss,
        "per_move_rating_loss": predictions.new_zeros(()),
        "rating_band_loss": predictions.new_zeros(()),
        "move_policy_loss": predictions.new_zeros(()),
    }
    total = base_loss
    if isinstance(output, dict):
        per_move_weight = float(config["training"].get("per_move_rating_loss_weight", 0.0) or 0.0)
        if per_move_weight > 0.0 and "move_ratings" in output:
            loss = per_move_rating_loss(output["move_ratings"], targets, batch, config)
            metrics["per_move_rating_loss"] = loss.detach()
            total = total + per_move_weight * loss

        band_weight = float(config["training"].get("rating_band_loss_weight", 0.0) or 0.0)
        if band_weight > 0.0 and "rating_band_logits" in output:
            loss = ordinal_rating_band_loss(output["rating_band_logits"], batch, config)
            metrics["rating_band_loss"] = loss.detach()
            total = total + band_weight * loss

        policy_weight = float(config["training"].get("move_policy_loss_weight", 0.0) or 0.0)
        if policy_weight > 0.0 and "policy_from_logits" in output:
            loss = move_policy_loss(output, batch, config)
            metrics["move_policy_loss"] = loss.detach()
            total = total + policy_weight * loss

    metrics["total_loss"] = total.detach()
    return total, metrics


def rating_band_bias_penalty(errors: torch.Tensor, batch: dict[str, torch.Tensor], config: dict[str, Any]) -> torch.Tensor:
    coefficient = float(config["training"].get("rating_band_bias_penalty", 0.0) or 0.0)
    if coefficient <= 0.0:
        return errors.new_zeros(())

    min_count = int(config["training"].get("rating_band_bias_min_count", 8))
    ratings = batch["targets_raw"].float()
    penalties: list[torch.Tensor] = []
    bands = [
        ("400-999", 400, 1000),
        ("1000-1399", 1000, 1400),
        ("1400-1799", 1400, 1800),
        ("1800-2199", 1800, 2200),
        ("2200-2599", 2200, 2600),
        ("2600+", 2600, 10000),
    ]
    for _name, low, high in bands:
        mask = (ratings >= low) & (ratings < high)
        if int(mask.sum().detach().cpu()) < min_count:
            continue
        penalties.append(errors[mask].mean().pow(2))
    if not penalties:
        return errors.new_zeros(())
    return coefficient * torch.stack(penalties).mean()


@torch.no_grad()
def predict_dataset(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    target_mean: float,
    target_std: float,
    max_batches: int | None = None,
) -> tuple[list[float], list[float], list[dict[str, Any]]]:
    model.eval()
    y_true: list[float] = []
    y_pred: list[float] = []
    rows: list[dict[str, Any]] = []
    for batch_index, batch in enumerate(loader):
        batch = move_batch_to_device(batch, device)
        pred_norm = primary_rating_output(model(batch))
        pred_raw = pred_norm.detach().cpu().numpy() * float(target_std) + float(target_mean)
        true_raw = batch["targets_raw"].detach().cpu().numpy()
        y_true.extend(true_raw.astype(float).tolist())
        y_pred.extend(pred_raw.astype(float).tolist())
        game_lengths = batch["game_lengths"].detach().cpu().numpy().tolist()
        results = batch["results"].detach().cpu().numpy().tolist()
        clock_available = batch["clock_available"].detach().cpu().numpy().tolist()
        for idx, sample_id in enumerate(batch["sample_ids"]):
            rows.append(
                {
                    "sample_id": sample_id,
                    "game_id": batch["game_ids"][idx],
                    "color": batch["colors"][idx],
                    "time_control_category": batch["time_control_category"][idx],
                    "game_length": int(game_lengths[idx]),
                    "result": float(results[idx]),
                    "clock_available": bool(clock_available[idx]),
                }
            )
        if max_batches is not None and batch_index + 1 >= max_batches:
            break
    return y_true, y_pred, rows


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler,
    device: torch.device,
    target_mean: float,
    target_std: float,
    config: dict[str, Any],
    max_batches: int | None = None,
) -> dict[str, float]:
    model.train()
    total_loss = 0.0
    total_main_loss = 0.0
    total_band_bias_penalty = 0.0
    total_balanced_mse_loss = 0.0
    total_per_move_rating_loss = 0.0
    total_rating_band_loss = 0.0
    total_move_policy_loss = 0.0
    total_count = 0
    batches_seen = 0
    use_amp = bool(config["training"].get("mixed_precision", False)) and device.type == "cuda"
    clip_norm = float(config["training"].get("gradient_clip_norm", 1.0))
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    for batch_index, batch in enumerate(loader):
        batch = move_batch_to_device(batch, device)
        targets = normalized_targets(batch, target_mean, target_std)
        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast(device_type=device.type, enabled=use_amp):
            output = model(batch)
            loss, loss_metrics = training_objective(output, targets, batch, config)
        scaler.scale(loss).backward()
        if clip_norm > 0:
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), clip_norm)
        scaler.step(optimizer)
        scaler.update()
        batch_count = int(targets.shape[0])
        total_loss += float(loss.detach().cpu()) * batch_count
        total_main_loss += float(loss_metrics["main_loss"].cpu()) * batch_count
        total_band_bias_penalty += float(loss_metrics["band_bias_penalty"].cpu()) * batch_count
        total_balanced_mse_loss += float(loss_metrics["balanced_mse_loss"].cpu()) * batch_count
        total_per_move_rating_loss += float(loss_metrics["per_move_rating_loss"].cpu()) * batch_count
        total_rating_band_loss += float(loss_metrics["rating_band_loss"].cpu()) * batch_count
        total_move_policy_loss += float(loss_metrics["move_policy_loss"].cpu()) * batch_count
        total_count += batch_count
        batches_seen += 1
        if max_batches is not None and batch_index + 1 >= max_batches:
            break
    metrics = {
        "train_loss": total_loss / max(1, total_count),
        "train_main_loss": total_main_loss / max(1, total_count),
        "train_band_bias_penalty": total_band_bias_penalty / max(1, total_count),
        "train_balanced_mse_loss": total_balanced_mse_loss / max(1, total_count),
        "train_per_move_rating_loss": total_per_move_rating_loss / max(1, total_count),
        "train_rating_band_loss": total_rating_band_loss / max(1, total_count),
        "train_move_policy_loss": total_move_policy_loss / max(1, total_count),
        "train_batches": batches_seen,
        "train_samples": total_count,
    }
    if device.type == "cuda":
        metrics["cuda_max_memory_allocated_mb"] = torch.cuda.max_memory_allocated(device) / (1024 * 1024)
        metrics["cuda_max_memory_reserved_mb"] = torch.cuda.max_memory_reserved(device) / (1024 * 1024)
    return metrics


def write_training_summary(path: Path, metrics: list[dict[str, Any]], best_val_mae: float) -> None:
    lines = [
        "# Training Summary",
        "",
        f"Best validation MAE: {best_val_mae:.2f}",
        "",
        "| epoch | train_loss | bmc | per_move | band | policy | val_mae | val_rmse | val_bias |",
        "| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for item in metrics:
        val = item.get("validation", {}).get("overall", {})
        train_loss = item.get("train_loss")
        train_loss_text = f"{train_loss:.6f}" if isinstance(train_loss, (int, float)) and math.isfinite(float(train_loss)) else ""
        per_move_loss = item.get("train_per_move_rating_loss")
        balanced_mse_loss = item.get("train_balanced_mse_loss")
        band_loss = item.get("train_rating_band_loss")
        policy_loss = item.get("train_move_policy_loss")
        lines.append(
            f"| {item['epoch']} | {train_loss_text} | "
            f"{balanced_mse_loss if isinstance(balanced_mse_loss, (int, float)) else float('nan'):.6f} | "
            f"{per_move_loss if isinstance(per_move_loss, (int, float)) else float('nan'):.6f} | "
            f"{band_loss if isinstance(band_loss, (int, float)) else float('nan'):.6f} | "
            f"{policy_loss if isinstance(policy_loss, (int, float)) else float('nan'):.6f} | "
            f"{val.get('mae', float('nan')):.2f} | {val.get('rmse', float('nan')):.2f} | "
            f"{val.get('bias', float('nan')):.2f} |"
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def load_training_state(
    model: nn.Module,
    optimizer: torch.optim.Optimizer | None,
    checkpoint: dict[str, Any],
    config: dict[str, Any],
    scheduler: torch.optim.lr_scheduler.LRScheduler | torch.optim.lr_scheduler.ReduceLROnPlateau | None = None,
    scaler: torch.amp.GradScaler | None = None,
) -> None:
    allow_partial = bool(config["training"].get("allow_partial_resume", False))
    reset_optimizer = bool(config["training"].get("reset_optimizer_on_resume", False))
    checkpoint_model_state = checkpoint["model_state"]
    mismatched: list[str] = []
    if allow_partial and bool(config["training"].get("ignore_mismatched_resume_shapes", False)):
        current_state = model.state_dict()
        compatible_state = {}
        for key, value in checkpoint_model_state.items():
            current_value = current_state.get(key)
            if (
                current_value is not None
                and hasattr(value, "shape")
                and tuple(value.shape) != tuple(current_value.shape)
            ):
                mismatched.append(key)
                continue
            compatible_state[key] = value
        checkpoint_model_state = compatible_state
    result = model.load_state_dict(checkpoint_model_state, strict=not allow_partial)
    if allow_partial:
        missing = sorted(result.missing_keys)
        unexpected = sorted(result.unexpected_keys)
        allowed_prefixes = tuple(
            str(item)
            for item in config["training"].get(
                "partial_resume_allowed_missing_prefixes",
                [
                    "per_move_rating_head.",
                    "rating_band_head.",
                    "policy_from_head.",
                    "policy_to_head.",
                    "policy_promotion_head.",
                ],
            )
        )
        disallowed_missing = [key for key in missing if not key.startswith(allowed_prefixes)]
        if unexpected or disallowed_missing:
            raise ValueError(
                "Partial resume mismatch: "
                f"disallowed_missing={disallowed_missing[:20]} unexpected={unexpected[:20]}"
            )
        if missing or unexpected:
            print(
                "partial_resume=true "
                f"missing_keys={len(missing)} unexpected_keys={len(unexpected)} "
                f"mismatched_shapes={len(mismatched)} "
                f"missing={missing[:12]} unexpected={unexpected[:12]} "
                f"mismatched={mismatched[:12]}",
                flush=True,
            )
    if optimizer is not None and not reset_optimizer and not allow_partial:
        optimizer.load_state_dict(checkpoint["optimizer_state"])
        if scheduler is not None and isinstance(checkpoint.get("scheduler_state"), dict):
            scheduler.load_state_dict(checkpoint["scheduler_state"])
        if scaler is not None and isinstance(checkpoint.get("scaler_state"), dict):
            scaler.load_state_dict(checkpoint["scaler_state"])
    elif optimizer is not None and allow_partial and not reset_optimizer:
        print("partial_resume=true optimizer_state=reset_due_to_new_parameters", flush=True)


def save_checkpoint(
    path: Path,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    epoch: int,
    config: dict[str, Any],
    dataset_dir: Path,
    best_val_mae: float,
    target_mean: float | None = None,
    target_std: float | None = None,
    scheduler: torch.optim.lr_scheduler.LRScheduler | torch.optim.lr_scheduler.ReduceLROnPlateau | None = None,
    scaler: torch.amp.GradScaler | None = None,
    extra_metadata: dict[str, Any] | None = None,
) -> None:
    if target_mean is None or target_std is None:
        train_dataset = ShardedEloDataset(dataset_dir, "train")
        target_mean = train_dataset.target_mean
        target_std = train_dataset.target_std
    payload = {
        "model_state": model.state_dict(),
        "optimizer_state": optimizer.state_dict(),
        "epoch": epoch,
        "config": config,
        "dataset_dir": str(dataset_dir),
        "target_mean": float(target_mean),
        "target_std": float(target_std),
        "model_version": config["model"].get("version", "unknown"),
        "encoder_version": config["encoder"].get("version", "unknown"),
        "best_val_mae": best_val_mae,
    }
    if scheduler is not None:
        payload["scheduler_state"] = scheduler.state_dict()
    if scaler is not None:
        payload["scaler_state"] = scaler.state_dict()
    if extra_metadata:
        payload.update(extra_metadata)
    torch.save(
        payload,
        path,
    )


def run_training(config: dict[str, Any], dataset_dir: str | Path) -> Path:
    set_seed(int(config["training"].get("seed", 42)))
    dataset_dir = resolve_path(dataset_dir)
    checkpoint_dir = ensure_dir(resolve_path(config["paths"]["checkpoints_dir"]))
    report_dir = ensure_dir(resolve_path(config["paths"]["reports_dir"]))
    train_dataset = ShardedEloDataset(dataset_dir, "train")
    val_dataset = ShardedEloDataset(dataset_dir, "val")
    if len(train_dataset) == 0:
        raise ValueError("Training split is empty")
    if len(val_dataset) == 0:
        raise ValueError("Validation split is empty")

    device = choose_device(config)
    batch_size = int(config["training"].get("batch_size", 32))
    num_workers = int(config["training"].get("num_workers", 0))
    pin_memory = device.type == "cuda"
    persistent_workers = num_workers > 0
    train_sampler = ShardedBatchSampler(
        train_dataset,
        batch_size=batch_size,
        shuffle=bool(config["training"].get("shuffle", True)),
        seed=int(config["training"].get("seed", 42)),
    )
    train_loader = DataLoader(
        train_dataset,
        batch_sampler=train_sampler,
        num_workers=num_workers,
        collate_fn=collate_batch,
        pin_memory=pin_memory,
        persistent_workers=persistent_workers,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        collate_fn=collate_batch,
        pin_memory=pin_memory,
        persistent_workers=persistent_workers,
    )
    model = EloEstimatorNet(config).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(config["training"].get("learning_rate", 3e-4)),
        weight_decay=float(config["training"].get("weight_decay", 1e-4)),
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=2)
    use_amp = bool(config["training"].get("mixed_precision", False)) and device.type == "cuda"
    try:
        scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    except TypeError:
        scaler = torch.cuda.amp.GradScaler(enabled=use_amp)
    resume_from = config["training"].get("resume_from")
    start_epoch = 1
    best_val_mae = float("inf")
    if resume_from:
        checkpoint = torch.load(resolve_path(resume_from), map_location=device, weights_only=False)
        load_training_state(model, optimizer, checkpoint, config, scheduler=scheduler, scaler=scaler)
        start_epoch = int(checkpoint.get("epoch", 0)) + 1
        best_val_mae = float(checkpoint.get("best_val_mae", best_val_mae))

    epochs = int(config["training"].get("epochs", 5))
    patience = int(config["training"].get("early_stopping_patience", 5))
    stale_epochs = 0
    history: list[dict[str, Any]] = []
    target_mean = train_dataset.target_mean
    target_std = train_dataset.target_std
    max_train_batches = config["training"].get("max_train_batches")
    max_val_batches = config["training"].get("max_val_batches")
    max_train_batches = int(max_train_batches) if max_train_batches is not None else None
    max_val_batches = int(max_val_batches) if max_val_batches is not None else None

    if resume_from and bool(config["training"].get("evaluate_resume_baseline", False)):
        y_true, y_pred, rows = predict_dataset(
            model,
            val_loader,
            device,
            target_mean,
            target_std,
            max_batches=max_val_batches,
        )
        validation = summarize_predictions(y_true, y_pred, rows)
        best_val_mae = float(validation["overall"]["mae"])
        baseline_epoch = start_epoch - 1
        baseline_row = {
            "epoch": baseline_epoch,
            "device": str(device),
            "train_loss": None,
            "train_batches": 0,
            "train_samples": 0,
            "validation": validation,
        }
        history.append(baseline_row)
        json_dump(history, report_dir / "training_metrics.json")
        save_checkpoint(
            checkpoint_dir / "best.pt",
            model,
            optimizer,
            baseline_epoch,
            config,
            dataset_dir,
            best_val_mae,
            scheduler=scheduler,
            scaler=scaler,
        )
        write_training_summary(report_dir / "training_summary.md", history, best_val_mae)
        print(
            f"epoch={baseline_epoch} device={device} resume_baseline=true "
            f"val_mae={best_val_mae:.2f} val_rmse={validation['overall']['rmse']:.2f} "
            f"val_bias={validation['overall']['bias']:.2f}",
            flush=True,
        )

    for epoch in range(start_epoch, epochs + 1):
        train_sampler.set_epoch(epoch)
        train_metrics = train_one_epoch(
            model,
            train_loader,
            optimizer,
            scaler,
            device,
            target_mean,
            target_std,
            config,
            max_batches=max_train_batches,
        )
        y_true, y_pred, rows = predict_dataset(
            model,
            val_loader,
            device,
            target_mean,
            target_std,
            max_batches=max_val_batches,
        )
        validation = summarize_predictions(y_true, y_pred, rows)
        val_mae = float(validation["overall"]["mae"])
        scheduler.step(val_mae)
        epoch_row = {"epoch": epoch, "device": str(device), **train_metrics, "validation": validation}
        history.append(epoch_row)
        json_dump(history, report_dir / "training_metrics.json")

        if val_mae < best_val_mae:
            best_val_mae = val_mae
            stale_epochs = 0
            save_checkpoint(
                checkpoint_dir / "best.pt",
                model,
                optimizer,
                epoch,
                config,
                dataset_dir,
                best_val_mae,
                scheduler=scheduler,
                scaler=scaler,
            )
        else:
            stale_epochs += 1
        save_checkpoint(
            checkpoint_dir / "last.pt",
            model,
            optimizer,
            epoch,
            config,
            dataset_dir,
            best_val_mae,
            scheduler=scheduler,
            scaler=scaler,
        )
        write_training_summary(report_dir / "training_summary.md", history, best_val_mae)
        print(
            f"epoch={epoch} device={device} train_loss={train_metrics['train_loss']:.6f} "
            f"val_mae={val_mae:.2f} val_rmse={validation['overall']['rmse']:.2f} "
            f"val_bias={validation['overall']['bias']:.2f}",
            flush=True,
        )
        if stale_epochs >= patience:
            break

    return checkpoint_dir / "best.pt"
