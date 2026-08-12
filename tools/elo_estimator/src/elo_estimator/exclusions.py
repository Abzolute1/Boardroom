from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Iterable

from .config import resolve_path
from .pgn_stream import GameRecord


def load_excluded_game_ids(paths: str | Path | Iterable[str | Path] | None) -> set[str]:
    if paths is None:
        return set()
    if isinstance(paths, (str, Path)):
        values: Iterable[str | Path] = [paths]
    else:
        values = paths
    excluded: set[str] = set()
    for value in values:
        path = resolve_path(value)
        if not path.exists():
            raise FileNotFoundError(f"Exclusion manifest not found: {path}")
        if path.suffix.lower() in {".json", ".jsonl"}:
            excluded.update(_load_json_ids(path))
        else:
            excluded.update(_load_text_ids(path))
    return {item for item in excluded if item}


def is_record_excluded(record: GameRecord, excluded_ids: set[str]) -> bool:
    if not excluded_ids:
        return False
    aliases = {record.game_id, *getattr(record, "game_id_aliases", [])}
    return bool(aliases & excluded_ids)


def _load_text_ids(path: Path) -> set[str]:
    return {
        line.strip()
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.lstrip().startswith("#")
    }


def _load_json_ids(path: Path) -> set[str]:
    if path.suffix.lower() == ".jsonl":
        ids: set[str] = set()
        for line in path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line:
                ids.update(_collect_ids(json.loads(line), allow_string_item=True))
        return ids
    return _collect_ids(json.loads(path.read_text(encoding="utf-8")), allow_string_item=True)


def _collect_ids(value: Any, allow_string_item: bool = False) -> set[str]:
    ids: set[str] = set()
    if isinstance(value, dict):
        game_id = value.get("game_id")
        if isinstance(game_id, str):
            ids.add(game_id)
        game_ids = value.get("game_ids")
        if isinstance(game_ids, list):
            ids.update(str(item) for item in game_ids if isinstance(item, (str, int)))
        for child in value.values():
            ids.update(_collect_ids(child, allow_string_item=False))
    elif isinstance(value, list):
        for item in value:
            if allow_string_item and isinstance(item, str):
                ids.add(item)
            else:
                ids.update(_collect_ids(item, allow_string_item=False))
    return ids
