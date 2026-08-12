from __future__ import annotations

from collections import Counter, defaultdict
import json
from pathlib import Path
from typing import Any

import chess
import numpy as np

from .config import resolve_path
from .dataset_builder import ShardWriter, _rating_band, assign_split
from .encoders import encode_sample
from .pgn_stream import record_from_pgn_text
from .utils import ensure_dir, json_dump, utc_timestamp


def _color_value(value: str) -> chess.Color:
    normalized = str(value).lower()
    if normalized == "white":
        return chess.WHITE
    if normalized == "black":
        return chess.BLACK
    raise ValueError(f"Unsupported color: {value}")


def _iter_panel_games(panel: dict[str, Any]):
    for player in panel.get("players", []):
        player_key = str(player.get("player_key", player.get("player", "")))
        for game in player.get("games", []):
            yield player, player_key, game


def _source_lookup(source_panel: dict[str, Any]) -> dict[tuple[str, str], dict[str, Any]]:
    lookup: dict[tuple[str, str], dict[str, Any]] = {}
    for _player, _player_key, game in _iter_panel_games(source_panel):
        key = (str(game["game_id"]), str(game["color"]))
        if key not in lookup:
            lookup[key] = game
    return lookup


def _teacher_rows(teacher_panel: dict[str, Any], target_field: str) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for player, player_key, game in _iter_panel_games(teacher_panel):
        target = game.get(target_field)
        if target is None:
            raise ValueError(f"Teacher row is missing target field {target_field!r}")
        rows.append(
            {
                "player_key": player_key,
                "player": player.get("player"),
                "game_id": str(game["game_id"]),
                "color": str(game["color"]),
                "teacher_target": float(target),
                "actual_rating": float(game["actual_rating"]) if game.get("actual_rating") is not None else None,
                "base_estimated_rating": (
                    float(game["base_estimated_rating"]) if game.get("base_estimated_rating") is not None else None
                ),
                "time_control_category": game.get("time_control_category"),
            }
        )
    return rows


def _blended_target(row: dict[str, Any], teacher_weight: float) -> float:
    teacher_target = float(row["teacher_target"])
    if teacher_weight >= 1.0:
        return teacher_target
    actual_rating = row.get("actual_rating")
    if actual_rating is None:
        raise ValueError("Blended teacher targets require actual_rating in the teacher panel")
    return (1.0 - teacher_weight) * float(actual_rating) + teacher_weight * teacher_target


def _empty_split_stats() -> dict[str, Any]:
    return {
        "samples": 0,
        "training_target_sum": 0.0,
        "training_target_min": None,
        "training_target_max": None,
        "teacher_label_sum": 0.0,
        "actual_target_sum": 0.0,
        "actual_target_count": 0,
    }


def _update_split_stats(
    stats: dict[str, Any],
    training_target: float,
    teacher_target: float,
    actual_rating: float | None,
) -> None:
    stats["samples"] += 1
    stats["training_target_sum"] += float(training_target)
    stats["training_target_min"] = (
        float(training_target)
        if stats["training_target_min"] is None
        else min(float(stats["training_target_min"]), float(training_target))
    )
    stats["training_target_max"] = (
        float(training_target)
        if stats["training_target_max"] is None
        else max(float(stats["training_target_max"]), float(training_target))
    )
    stats["teacher_label_sum"] += float(teacher_target)
    if actual_rating is not None:
        stats["actual_target_sum"] += float(actual_rating)
        stats["actual_target_count"] += 1


def _finalize_split_stats(stats: dict[str, Any]) -> dict[str, Any]:
    samples = int(stats["samples"])
    actual_count = int(stats["actual_target_count"])
    return {
        "samples": samples,
        "training_target_mean": float(stats["training_target_sum"] / samples) if samples else None,
        "training_target_min": stats["training_target_min"],
        "training_target_max": stats["training_target_max"],
        "teacher_label_mean": float(stats["teacher_label_sum"] / samples) if samples else None,
        "actual_target_mean": float(stats["actual_target_sum"] / actual_count) if actual_count else None,
        "actual_target_count": actual_count,
    }


def build_teacher_distillation_dataset(
    *,
    source_panels: list[str | Path],
    teacher_panels: list[str | Path],
    output_dir: str | Path,
    encoder_config: dict[str, Any],
    model_config: dict[str, Any],
    split_config: dict[str, Any],
    shard_size: int = 512,
    target_field: str = "estimated_rating",
    teacher_weight: float = 1.0,
    max_samples: int | None = None,
    target_source_name: str = "sf18_quality_stack",
) -> Path:
    if len(source_panels) != len(teacher_panels):
        raise ValueError("source_panels and teacher_panels must have the same length")
    teacher_weight = float(teacher_weight)
    if teacher_weight < 0.0 or teacher_weight > 1.0:
        raise ValueError("teacher_weight must be between 0.0 and 1.0")
    out = ensure_dir(resolve_path(output_dir))
    writer = ShardWriter(out, int(shard_size))
    sample_counts: Counter[str] = Counter()
    game_counts: Counter[str] = Counter()
    rating_bands: Counter[str] = Counter()
    time_controls: Counter[str] = Counter()
    target_sums: defaultdict[str, float] = defaultdict(float)
    target_squares: defaultdict[str, float] = defaultdict(float)
    split_stats: dict[str, dict[str, Any]] = {split: _empty_split_stats() for split in ["train", "val", "test"]}
    missing_source_rows = 0
    duplicate_teacher_rows = 0
    encoding_errors = 0
    seen_samples: set[tuple[str, str]] = set()
    pair_summaries: list[dict[str, Any]] = []

    for source_path_raw, teacher_path_raw in zip(source_panels, teacher_panels):
        source_path = resolve_path(source_path_raw)
        teacher_path = resolve_path(teacher_path_raw)
        source_panel = json.loads(source_path.read_text(encoding="utf-8"))
        teacher_panel = json.loads(teacher_path.read_text(encoding="utf-8"))
        sources = _source_lookup(source_panel)
        rows = _teacher_rows(teacher_panel, target_field)
        pair_used = 0
        pair_missing = 0
        for row in rows:
            key = (row["game_id"], row["color"])
            if key in seen_samples:
                duplicate_teacher_rows += 1
                continue
            source_game = sources.get(key)
            if source_game is None:
                missing_source_rows += 1
                pair_missing += 1
                continue
            try:
                record = record_from_pgn_text(str(source_game["pgn"]))
                encoded = encode_sample(record, _color_value(row["color"]), encoder_config)
            except Exception:
                encoding_errors += 1
                continue

            target = _blended_target(row, teacher_weight)
            split = assign_split(row["game_id"], split_config)
            metadata = dict(encoded.metadata)
            metadata["time_control_category"] = str(
                source_game.get("time_control_category") or metadata.get("time_control_category") or "unknown"
            )
            writer.add(
                split,
                {
                    "tensors": encoded.tensors,
                    "target_raw": target,
                    "sample_id": f"{row['game_id']}_{row['color']}",
                    "game_id": row["game_id"],
                    "color": row["color"],
                    "metadata": metadata,
                },
            )
            seen_samples.add(key)
            sample_counts[split] += 1
            game_counts[split] += 1
            target_sums[split] += target
            target_squares[split] += target**2
            rating_bands[_rating_band(target)] += 1
            time_controls[str(metadata["time_control_category"])] += 1
            _update_split_stats(split_stats[split], target, float(row["teacher_target"]), row["actual_rating"])
            pair_used += 1
            if max_samples is not None and sum(sample_counts.values()) >= int(max_samples):
                break
        pair_summaries.append(
            {
                "source_panel": str(source_path),
                "teacher_panel": str(teacher_path),
                "teacher_rows": len(rows),
                "samples_used": pair_used,
                "missing_source_rows": pair_missing,
            }
        )
        if max_samples is not None and sum(sample_counts.values()) >= int(max_samples):
            break

    writer.flush_all()

    train_count = max(1, sample_counts["train"])
    target_mean = target_sums["train"] / train_count
    variance = max(1.0, target_squares["train"] / train_count - target_mean**2)
    target_std = float(np.sqrt(variance))
    if sample_counts["train"] == 0:
        target_mean = 1500.0
        target_std = 500.0

    manifest = {
        "created_utc": utc_timestamp(),
        "source_dataset": "teacher_distillation_panels",
        "source_panels": [str(resolve_path(path)) for path in source_panels],
        "teacher_panels": [str(resolve_path(path)) for path in teacher_panels],
        "target_source": target_source_name,
        "target_field": target_field,
        "teacher_weight": teacher_weight,
        "target_formula": "(1 - teacher_weight) * actual_rating + teacher_weight * teacher_target",
        "split_policy": split_config,
        "target_normalization": {"mean": float(target_mean), "std": float(target_std)},
        "encoder_config": encoder_config,
        "encoder_version": encoder_config.get("version", "unknown"),
        "model_config": model_config,
        "splits": {
            split: {
                "games": int(game_counts[split]),
                "samples": int(sample_counts[split]),
                "shards": writer.shards[split],
            }
            for split in ["train", "val", "test"]
        },
    }
    stats = {
        "pair_summaries": pair_summaries,
        "samples": int(sum(sample_counts.values())),
        "teacher_weight": teacher_weight,
        "missing_source_rows": missing_source_rows,
        "duplicate_teacher_rows": duplicate_teacher_rows,
        "encoding_errors": encoding_errors,
        "sample_counts": dict(sample_counts),
        "rating_distribution": dict(rating_bands),
        "time_control_distribution": dict(time_controls),
        "splits": {split: _finalize_split_stats(split_stats[split]) for split in ["train", "val", "test"]},
    }
    json_dump(manifest, out / "manifest.json")
    json_dump(stats, out / "stats.json")
    return out
