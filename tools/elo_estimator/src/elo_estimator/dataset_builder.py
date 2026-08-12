from __future__ import annotations

from collections import Counter, defaultdict
from pathlib import Path
import sys
from typing import Any

import chess
import numpy as np
import torch
from tqdm import tqdm

from .config import resolve_path
from .encoders import encode_sample
from .exclusions import is_record_excluded, load_excluded_game_ids
from .filters import filter_game
from .pgn_stream import iter_pgn_records
from .utils import ensure_dir, hash_to_unit_interval, json_dump, utc_timestamp


TENSOR_KEYS = [
    "boards",
    "from_squares",
    "to_squares",
    "promotions",
    "clock_features",
    "ply_features",
    "metadata_features",
    "sequence_mask",
]


class ShardWriter:
    def __init__(self, output_dir: Path, shard_size: int):
        self.output_dir = output_dir
        self.shard_size = int(shard_size)
        self.buffers: dict[str, list[dict[str, Any]]] = {"train": [], "val": [], "test": []}
        self.shard_indices = {"train": 0, "val": 0, "test": 0}
        self.shards: dict[str, list[dict[str, Any]]] = {"train": [], "val": [], "test": []}

    def add(self, split: str, sample: dict[str, Any]) -> None:
        self.buffers[split].append(sample)
        if len(self.buffers[split]) >= self.shard_size:
            self.flush(split)

    def flush_all(self) -> None:
        for split in ["train", "val", "test"]:
            self.flush(split)

    def flush(self, split: str) -> None:
        buffer = self.buffers[split]
        if not buffer:
            return
        shard_name = f"{split}_shard_{self.shard_indices[split]:03d}.pt"
        shard_path = self.output_dir / shard_name
        payload: dict[str, Any] = {}
        payload["boards"] = torch.from_numpy(np.stack([item["tensors"]["boards"] for item in buffer], axis=0).astype(np.uint8))
        for key in ["from_squares", "to_squares", "promotions"]:
            payload[key] = torch.from_numpy(np.stack([item["tensors"][key] for item in buffer], axis=0).astype(np.uint8))
        payload["sequence_mask"] = torch.from_numpy(np.stack([item["tensors"]["sequence_mask"] for item in buffer], axis=0).astype(bool))
        for key in ["clock_features", "ply_features", "metadata_features"]:
            payload[key] = torch.from_numpy(np.stack([item["tensors"][key] for item in buffer], axis=0).astype(np.float32))
        payload["targets_raw"] = torch.tensor([item["target_raw"] for item in buffer], dtype=torch.float32)
        payload["game_lengths"] = torch.tensor([item["metadata"]["game_length"] for item in buffer], dtype=torch.int16)
        payload["results"] = torch.tensor([item["metadata"]["result"] for item in buffer], dtype=torch.float32)
        payload["clock_available"] = torch.tensor([item["metadata"]["clock_available"] for item in buffer], dtype=torch.bool)
        payload["sample_ids"] = [item["sample_id"] for item in buffer]
        payload["game_ids"] = [item["game_id"] for item in buffer]
        payload["colors"] = [item["color"] for item in buffer]
        payload["time_control_category"] = [item["metadata"]["time_control_category"] for item in buffer]
        torch.save(payload, shard_path)
        self.shards[split].append({"path": shard_name, "samples": len(buffer)})
        self.shard_indices[split] += 1
        self.buffers[split] = []


def discover_input_files(config: dict[str, Any]) -> list[Path]:
    configured = config["data"].get("input_files") or []
    if configured:
        return [resolve_path(item) for item in configured]
    raw_dir = resolve_path(config["paths"]["raw_dir"])
    patterns = ["*.pgn", "*.pgn.zst"]
    files: list[Path] = []
    for pattern in patterns:
        files.extend(sorted(raw_dir.glob(pattern)))
    return files


def assign_split(game_id: str, split_config: dict[str, Any]) -> str:
    train = float(split_config.get("train", 0.8))
    val = float(split_config.get("val", 0.1))
    seed = int(split_config.get("seed", 42))
    value = hash_to_unit_interval(f"{seed}:{game_id}")
    if value < train:
        return "train"
    if value < train + val:
        return "val"
    return "test"


def _rating_band(rating: float) -> str:
    if rating < 1000:
        return "400-999"
    if rating < 1400:
        return "1000-1399"
    if rating < 1800:
        return "1400-1799"
    if rating < 2200:
        return "1800-2199"
    if rating < 2600:
        return "2200-2599"
    return "2600+"


def build_dataset(config: dict[str, Any], output_name: str | None = None) -> Path:
    input_files = discover_input_files(config)
    if not input_files:
        raise FileNotFoundError("No .pgn or .pgn.zst input files found. Download data or pass --input.")

    processed_dir = ensure_dir(resolve_path(config["paths"]["processed_dir"]))
    run_name = output_name or config["data"].get("output_name") or f"run_{utc_timestamp()}"
    output_dir = ensure_dir(processed_dir / run_name)
    writer = ShardWriter(output_dir, int(config["data"].get("shard_size", 512)))
    exclude_files_config = config["data"].get("exclude_game_ids_files") or []
    exclude_files = [exclude_files_config] if isinstance(exclude_files_config, (str, Path)) else list(exclude_files_config)
    if config["data"].get("exclude_game_ids_file"):
        exclude_files = [*exclude_files, config["data"]["exclude_game_ids_file"]]
    excluded_game_ids = load_excluded_game_ids(exclude_files)

    max_games = config["data"].get("max_games")
    max_games = int(max_games) if max_games is not None else None
    skip_accepted_games = int(config["data"].get("skip_accepted_games") or 0)
    raw_seen = 0
    accepted_skipped = 0
    accepted_games = 0
    excluded_games = 0
    rejected_games = 0
    encoding_errors = 0
    rejection_reasons: Counter[str] = Counter()
    split_counts: Counter[str] = Counter()
    sample_counts: Counter[str] = Counter()
    rating_bands: Counter[str] = Counter()
    time_controls: Counter[str] = Counter()
    clock_games = 0
    target_sums: defaultdict[str, float] = defaultdict(float)
    target_squares: defaultdict[str, float] = defaultdict(float)

    for input_path in input_files:
        progress = tqdm(
            iter_pgn_records(input_path),
            desc=f"Parsing {input_path.name}",
            unit="game",
            mininterval=10.0,
            disable=not sys.stderr.isatty(),
        )
        for record in progress:
            raw_seen += 1
            if is_record_excluded(record, excluded_game_ids):
                excluded_games += 1
                continue
            result = filter_game(record, config["filter"])
            if not result.accepted:
                rejected_games += 1
                rejection_reasons.update(result.reasons)
                continue

            if accepted_skipped < skip_accepted_games:
                accepted_skipped += 1
                continue

            split = assign_split(record.game_id, config["data"]["split"])
            try:
                samples = [
                    encode_sample(record, chess.WHITE, config["encoder"]),
                    encode_sample(record, chess.BLACK, config["encoder"]),
                ]
            except Exception:
                encoding_errors += 1
                rejection_reasons["encoding_error"] += 1
                continue

            accepted_games += 1
            split_counts[split] += 1
            if any(item is not None for item in record.clock_seconds):
                clock_games += 1
            time_controls[result.metadata["time_control_category"]] += 1

            for sample in samples:
                writer.add(
                    split,
                    {
                        "tensors": sample.tensors,
                        "target_raw": sample.target_raw,
                        "sample_id": sample.sample_id,
                        "game_id": sample.game_id,
                        "color": sample.color,
                        "metadata": sample.metadata,
                    },
                )
                sample_counts[split] += 1
                rating_bands[_rating_band(sample.target_raw)] += 1
                target_sums[split] += sample.target_raw
                target_squares[split] += sample.target_raw**2

            if sys.stderr.isatty():
                progress.set_postfix(accepted=accepted_games, rejected=rejected_games)
            if max_games is not None and accepted_games >= max_games:
                break
        if max_games is not None and accepted_games >= max_games:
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
        "source_files": [str(path) for path in input_files],
        "skip_accepted_games": skip_accepted_games,
        "exclude_game_ids_files": [str(resolve_path(path)) for path in exclude_files],
        "excluded_game_ids": len(excluded_game_ids),
        "filter_config": config["filter"],
        "encoder_config": config["encoder"],
        "encoder_version": config["encoder"].get("version", "unknown"),
        "model_config": config["model"],
        "split_policy": config["data"]["split"],
        "target_normalization": {"mean": float(target_mean), "std": float(target_std)},
        "splits": {
            split: {
                "games": int(split_counts[split]),
                "samples": int(sample_counts[split]),
                "shards": writer.shards[split],
            }
            for split in ["train", "val", "test"]
        },
    }
    stats = {
        "raw_games_seen": raw_seen,
        "accepted_games_skipped": accepted_skipped,
        "accepted_games": accepted_games,
        "excluded_games": excluded_games,
        "rejected_games": rejected_games,
        "encoding_errors": encoding_errors,
        "rejection_reasons": dict(rejection_reasons),
        "sample_counts": dict(sample_counts),
        "game_split_counts": dict(split_counts),
        "rating_distribution": dict(rating_bands),
        "time_control_distribution": dict(time_controls),
        "clock_availability_rate": float(clock_games / accepted_games) if accepted_games else 0.0,
    }
    json_dump(manifest, output_dir / "manifest.json")
    json_dump(stats, output_dir / "stats.json")
    return output_dir
