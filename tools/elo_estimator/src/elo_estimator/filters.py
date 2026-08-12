from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from typing import Any

from .clock_parser import parse_time_control, time_control_feature_dict
from .pgn_stream import GameRecord


@dataclass
class FilterResult:
    accepted: bool
    reasons: list[str] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)


def parse_rating(value: str | None) -> int | None:
    if value is None:
        return None
    if "?" in str(value):
        return None
    try:
        rating = int(str(value).strip())
    except ValueError:
        return None
    return rating


def is_rated(headers: dict[str, str]) -> bool:
    event = headers.get("Event", "")
    lowered = event.lower()
    return "rated" in lowered and "unrated" not in lowered


def is_standard(headers: dict[str, str]) -> bool:
    variant = headers.get("Variant", "").strip().lower()
    return variant in {"", "standard", "chess"}


def time_control_allowed(category: str, policy: str) -> bool:
    policy = (policy or "all_standard").lower()
    if policy == "all_standard":
        return True
    if policy == "all_non_bullet":
        return category not in {"bullet", "ultrabullet"}
    if policy == "accepted_benchmark":
        return category in {"blitz", "rapid", "classical"}
    if policy == "rapid_only":
        return category == "rapid"
    if policy == "blitz_only":
        return category == "blitz"
    if policy == "classical_only":
        return category == "classical"
    raise ValueError(f"Unknown time control policy: {policy}")


def filter_headers(headers: dict[str, str], config: dict[str, Any]) -> FilterResult:
    reasons: list[str] = []
    white_elo = parse_rating(headers.get("WhiteElo"))
    black_elo = parse_rating(headers.get("BlackElo"))
    time_control = parse_time_control(headers.get("TimeControl"))
    event_lower = headers.get("Event", "").lower()
    category = "correspondence" if "correspondence" in event_lower else time_control.category

    if config.get("rated_only", True) and not is_rated(headers):
        reasons.append("not_rated")
    if config.get("standard_only", True) and not is_standard(headers):
        reasons.append("not_standard")
    if config.get("require_ratings", True) and (white_elo is None or black_elo is None):
        reasons.append("missing_rating")
    if config.get("reject_provisional_ratings", True) and (
        "?" in str(headers.get("WhiteElo", "")) or "?" in str(headers.get("BlackElo", ""))
    ):
        reasons.append("provisional_rating")

    min_rating = int(config.get("min_rating", 0))
    max_rating = int(config.get("max_rating", 9999))
    if white_elo is not None and not (min_rating <= white_elo <= max_rating):
        reasons.append("white_rating_out_of_range")
    if black_elo is not None and not (min_rating <= black_elo <= max_rating):
        reasons.append("black_rating_out_of_range")
    max_rating_diff = config.get("max_rating_diff")
    if max_rating_diff is not None and white_elo is not None and black_elo is not None:
        if abs(white_elo - black_elo) > int(max_rating_diff):
            reasons.append("rating_diff_too_large")

    termination = headers.get("Termination", "")
    excluded = {item.lower() for item in config.get("exclude_terminations", [])}
    if termination.lower() in excluded:
        reasons.append("excluded_termination")

    policy = config.get("time_control_policy", "all_standard")
    if config.get("reject_unknown_time_control", True) and category == "unknown":
        reasons.append("unknown_time_control")
    if not time_control_allowed(category, policy):
        reasons.append(f"time_control_{category}_excluded")

    metadata = {
        "white_elo": white_elo,
        "black_elo": black_elo,
        "time_control": time_control.raw,
        "time_control_category": category,
        "termination": termination,
        "rated": is_rated(headers),
        **time_control_feature_dict(headers.get("TimeControl"), prefix="time_control_"),
    }
    return FilterResult(accepted=not reasons, reasons=reasons, metadata=metadata)


def filter_game(record: GameRecord, config: dict[str, Any]) -> FilterResult:
    result = filter_headers(record.headers, config)
    reasons = list(result.reasons)

    if record.parse_errors:
        reasons.append("parse_errors")

    min_plies = int(config.get("min_plies", 0))
    max_plies = config.get("max_plies")
    if record.plies < min_plies:
        reasons.append("too_few_plies")
    if max_plies is not None and record.plies > int(max_plies):
        reasons.append("too_many_plies")
    if config.get("require_clock", False) and not any(item is not None for item in record.clock_seconds):
        reasons.append("missing_clock")
    min_clock_coverage = config.get("min_clock_coverage")
    if min_clock_coverage is not None and record.plies > 0:
        available = sum(1 for item in record.clock_seconds if item is not None)
        if available / record.plies < float(min_clock_coverage):
            reasons.append("low_clock_coverage")

    return FilterResult(accepted=not reasons, reasons=reasons, metadata=result.metadata)


def count_rejections(results: list[FilterResult]) -> Counter[str]:
    counter: Counter[str] = Counter()
    for result in results:
        for reason in result.reasons:
            counter[reason] += 1
    return counter
