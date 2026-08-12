from __future__ import annotations

import bisect
import json
import math
from pathlib import Path
import random
from typing import Any

import torch
from torch.utils.data import Dataset, Sampler


TENSOR_KEYS = [
    "boards",
    "from_squares",
    "to_squares",
    "promotions",
    "clock_features",
    "ply_features",
    "metadata_features",
    "sequence_mask",
    "targets_raw",
    "game_lengths",
    "results",
    "clock_available",
]


class ShardedEloDataset(Dataset):
    def __init__(self, dataset_dir: str | Path, split: str):
        self.dataset_dir = Path(dataset_dir)
        self.split = split
        with (self.dataset_dir / "manifest.json").open("r", encoding="utf-8") as handle:
            self.manifest = json.load(handle)
        split_info = self.manifest["splits"][split]
        self.shards = [self.dataset_dir / shard["path"] for shard in split_info["shards"]]
        self.counts = [int(shard["samples"]) for shard in split_info["shards"]]
        self.cumulative: list[int] = []
        running = 0
        for count in self.counts:
            running += count
            self.cumulative.append(running)
        self._loaded_path: Path | None = None
        self._loaded: dict[str, Any] | None = None

    def __len__(self) -> int:
        return self.cumulative[-1] if self.cumulative else 0

    @property
    def target_mean(self) -> float:
        return float(self.manifest["target_normalization"]["mean"])

    @property
    def target_std(self) -> float:
        return float(self.manifest["target_normalization"]["std"])

    def _load_shard(self, path: Path) -> dict[str, Any]:
        if self._loaded_path != path:
            self._loaded = torch.load(path, map_location="cpu", weights_only=False)
            self._loaded_path = path
        assert self._loaded is not None
        return self._loaded

    def __getitem__(self, index: int) -> dict[str, Any]:
        if index < 0 or index >= len(self):
            raise IndexError(index)
        shard_index = bisect.bisect_right(self.cumulative, index)
        previous = 0 if shard_index == 0 else self.cumulative[shard_index - 1]
        local_index = index - previous
        shard = self._load_shard(self.shards[shard_index])
        item: dict[str, Any] = {}
        for key in TENSOR_KEYS:
            item[key] = shard[key][local_index]
        for key in ["sample_ids", "game_ids", "colors", "time_control_category"]:
            item[key] = shard[key][local_index]
        return item


def collate_batch(batch: list[dict[str, Any]]) -> dict[str, Any]:
    output: dict[str, Any] = {}
    tensor_keys = [key for key in batch[0].keys() if torch.is_tensor(batch[0][key])]
    for key in tensor_keys:
        output[key] = torch.stack([item[key] for item in batch], dim=0)
    for key in batch[0].keys():
        if key not in tensor_keys:
            output[key] = [item[key] for item in batch]
    return output


class ShardedBatchSampler(Sampler[list[int]]):
    def __init__(
        self,
        dataset: ShardedEloDataset,
        batch_size: int,
        shuffle: bool = True,
        drop_last: bool = False,
        seed: int = 42,
    ):
        self.dataset = dataset
        self.batch_size = int(batch_size)
        self.shuffle = shuffle
        self.drop_last = drop_last
        self.seed = int(seed)
        self.epoch = 0

    def __len__(self) -> int:
        total = len(self.dataset)
        if self.drop_last:
            return total // self.batch_size
        return math.ceil(total / self.batch_size)

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def __iter__(self):
        rng = random.Random(self.seed + self.epoch)
        shard_order = list(range(len(self.dataset.shards)))
        if self.shuffle:
            rng.shuffle(shard_order)

        for shard_index in shard_order:
            start = 0 if shard_index == 0 else self.dataset.cumulative[shard_index - 1]
            stop = self.dataset.cumulative[shard_index]
            indices = list(range(start, stop))
            if self.shuffle:
                rng.shuffle(indices)
            for offset in range(0, len(indices), self.batch_size):
                batch = indices[offset : offset + self.batch_size]
                if len(batch) == self.batch_size or not self.drop_last:
                    yield batch
