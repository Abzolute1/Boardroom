from __future__ import annotations

import hashlib
import json
import os
import random
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np


def ensure_dir(path: str | Path) -> Path:
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    return path


def utc_timestamp() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")


def json_dump(data: Any, path: str | Path) -> None:
    with Path(path).open("w", encoding="utf-8") as handle:
        json.dump(data, handle, indent=2, sort_keys=True)
        handle.write("\n")


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except Exception:
        pass


def stable_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8", errors="ignore")).hexdigest()


def hash_to_unit_interval(text: str) -> float:
    digest = stable_hash(text)
    value = int(digest[:16], 16)
    return value / float(0xFFFFFFFFFFFFFFFF)


def make_game_id(source: str, index: int, headers: dict[str, str], moves_uci: list[str]) -> str:
    site = headers.get("Site", "")
    lichess_id = ""
    if "lichess.org/" in site:
        lichess_id = site.rstrip("/").split("/")[-1].split("?")[0]
    payload = "|".join(
        [
            "game_v2",
            lichess_id,
            site if not lichess_id else "",
            headers.get("UTCDate", headers.get("Date", "")),
            headers.get("UTCTime", ""),
            headers.get("White", ""),
            headers.get("Black", ""),
            headers.get("Result", ""),
            " ".join(moves_uci),
        ]
    )
    return stable_hash(payload)[:24]


def atomic_write_text(text: str, path: str | Path) -> None:
    path = Path(path)
    tmp = path.with_suffix(path.suffix + f".tmp.{os.getpid()}")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(path)
