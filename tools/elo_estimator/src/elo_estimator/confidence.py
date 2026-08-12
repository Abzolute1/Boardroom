from __future__ import annotations

import json
from pathlib import Path
from typing import Any


LEVEL_TO_KEY = {
    "median": "median_abs_error",
    "68": "p68_abs_error",
    "80": "p80_abs_error",
    "90": "p90_abs_error",
    "95": "p95_abs_error",
}


def load_confidence_intervals(path: str | Path | None) -> dict[str, Any] | None:
    if path is None:
        return None
    with Path(path).open("r", encoding="utf-8") as handle:
        data = json.load(handle)
    if not isinstance(data, dict):
        raise ValueError(f"Confidence interval file must be a JSON object: {path}")
    return data


def lookup_error_range(
    intervals: dict[str, Any] | None,
    game_count: int,
    method: str,
    level: str = "80",
    min_source_count: int | None = None,
) -> dict[str, Any] | None:
    if intervals is None:
        return None
    key = LEVEL_TO_KEY.get(str(level), str(level))
    method = method.lower()
    min_count = int(min_source_count if min_source_count is not None else intervals.get("minimum_source_count", 30))
    if game_count <= 1:
        stats = intervals.get("individual_games", {})
    else:
        method_stats = intervals.get("aggregation", {}).get(method, {})
        available = sorted((int(count), value) for count, value in method_stats.items() if int(count) <= game_count)
        stats = available[-1][1] if available else {}
    value = stats.get(key)
    if value is None:
        return None
    source_count = int(stats.get("count", 0))
    if source_count < min_count:
        return None
    return {
        "level": str(level),
        "kind": str(intervals.get("artifact_type", "empirical_error_range")),
        "plus_minus": int(round(float(value))),
        "source_count": source_count,
        "minimum_source_count": min_count,
        "method": method if game_count > 1 else "individual",
        "coverage_validated": bool(intervals.get("coverage_validated", False)),
    }
