from __future__ import annotations

from collections.abc import Iterator
from collections import Counter
from pathlib import Path
import random
import sys
from typing import Any

import chess
import torch
from torch.utils.data import IterableDataset

from .config import resolve_path
from .encoders import encode_sample
from .exclusions import is_record_excluded, load_excluded_game_ids
from .filters import filter_game, filter_headers
from .pgn_stream import iter_pgn_records


def sample_to_item(sample: Any) -> dict[str, Any]:
    item: dict[str, Any] = {}
    for key, value in sample.tensors.items():
        item[key] = torch.from_numpy(value)
    item["targets_raw"] = torch.tensor(sample.target_raw, dtype=torch.float32)
    item["game_lengths"] = torch.tensor(sample.metadata["game_length"], dtype=torch.int16)
    item["results"] = torch.tensor(sample.metadata["result"], dtype=torch.float32)
    item["clock_available"] = torch.tensor(sample.metadata["clock_available"], dtype=torch.bool)
    item["sample_ids"] = sample.sample_id
    item["game_ids"] = sample.game_id
    item["colors"] = sample.color
    item["time_control_category"] = sample.metadata["time_control_category"]
    return item


class StreamingPgnDataset(IterableDataset):
    def __init__(self, config: dict[str, Any]):
        super().__init__()
        self.config = config
        self.input_files = [resolve_path(path) for path in config["data"].get("input_files", [])]
        if not self.input_files:
            raw_dir = resolve_path(config["paths"]["raw_dir"])
            self.input_files = sorted(raw_dir.glob("*.pgn")) + sorted(raw_dir.glob("*.pgn.zst"))
        if not self.input_files:
            raise FileNotFoundError("No PGN input files found for streaming training")
        self.skip_accepted_games = int(config["data"].get("skip_accepted_games") or 0)
        self.max_games = config["data"].get("max_games")
        self.max_games = int(self.max_games) if self.max_games is not None else None
        raw_pool_quotas = config["data"].get("pool_quotas") or {}
        self.pool_quotas: dict[str, int] = {str(key): int(value) for key, value in raw_pool_quotas.items()}
        if self.pool_quotas:
            self.max_games = sum(self.pool_quotas.values())
        self.shuffle_buffer_size = int(config["training"].get("stream_shuffle_buffer_size", 0) or 0)
        self.log_interval_games = int(config["training"].get("stream_log_interval_games", 25000) or 0)
        self.seed = int(config["training"].get("seed", 42))
        exclude_files_config = config["data"].get("exclude_game_ids_files") or []
        self.exclude_files = (
            [exclude_files_config] if isinstance(exclude_files_config, (str, Path)) else list(exclude_files_config)
        )
        if config["data"].get("exclude_game_ids_file"):
            self.exclude_files.append(config["data"]["exclude_game_ids_file"])
        self.excluded_game_ids = load_excluded_game_ids(self.exclude_files)

    def __iter__(self) -> Iterator[dict[str, Any]]:
        iterator = self._iter_samples()
        if self.shuffle_buffer_size <= 1:
            yield from iterator
        else:
            yield from self._buffered_shuffle(iterator)

    def _iter_samples(self) -> Iterator[dict[str, Any]]:
        accepted_seen = 0
        accepted_used = 0
        excluded_seen = 0
        pool_used: Counter[str] = Counter()
        for input_path in self.input_files:
            header_filter = lambda headers: filter_headers(headers, self.config["filter"]).accepted
            for record in iter_pgn_records(input_path, header_filter=header_filter):
                if is_record_excluded(record, self.excluded_game_ids):
                    excluded_seen += 1
                    self._maybe_log(accepted_seen, accepted_used, "excluded", excluded_seen)
                    continue
                result = filter_game(record, self.config["filter"])
                if not result.accepted:
                    continue
                category = str(result.metadata["time_control_category"])
                if accepted_seen < self.skip_accepted_games:
                    accepted_seen += 1
                    self._maybe_log(accepted_seen, accepted_used, "skipping", excluded_seen, pool_used)
                    continue
                accepted_seen += 1
                if self.max_games is not None and accepted_used >= self.max_games:
                    return
                if self.pool_quotas and pool_used[category] >= self.pool_quotas.get(category, 0):
                    if sum(pool_used.values()) >= sum(self.pool_quotas.values()):
                        return
                    self._maybe_log(accepted_seen, accepted_used, f"quota_full_{category}", excluded_seen, pool_used)
                    continue
                try:
                    samples = [
                        encode_sample(record, chess.WHITE, self.config["encoder"]),
                        encode_sample(record, chess.BLACK, self.config["encoder"]),
                    ]
                except Exception:
                    self._maybe_log(accepted_seen, accepted_used, "encoding_error", excluded_seen, pool_used)
                    continue
                accepted_used += 1
                pool_used[category] += 1
                self._maybe_log(accepted_seen, accepted_used, "training", excluded_seen, pool_used)
                for sample in samples:
                    yield sample_to_item(sample)

    def _buffered_shuffle(self, iterator: Iterator[dict[str, Any]]) -> Iterator[dict[str, Any]]:
        rng = random.Random(self.seed)
        buffer: list[dict[str, Any]] = []
        for item in iterator:
            if len(buffer) < self.shuffle_buffer_size:
                buffer.append(item)
                continue
            index = rng.randrange(len(buffer))
            yield buffer[index]
            buffer[index] = item
        rng.shuffle(buffer)
        yield from buffer

    def _maybe_log(
        self,
        accepted_seen: int,
        accepted_used: int,
        phase: str,
        excluded_seen: int = 0,
        pool_used: Counter[str] | None = None,
    ) -> None:
        if self.log_interval_games <= 0:
            return
        if accepted_seen % self.log_interval_games != 0:
            return
        pool_text = ""
        if pool_used:
            pool_text = " pool_used=" + ",".join(f"{key}:{pool_used[key]}" for key in sorted(pool_used))
        print(
            f"stream phase={phase} accepted_seen={accepted_seen} accepted_used={accepted_used} "
            f"excluded_seen={excluded_seen} skip_accepted_games={self.skip_accepted_games} "
            f"max_games={self.max_games}{pool_text}",
            file=sys.stderr,
            flush=True,
        )
