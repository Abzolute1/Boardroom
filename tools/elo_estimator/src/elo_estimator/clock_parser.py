from __future__ import annotations

import re
from dataclasses import dataclass
from math import log1p


CLK_RE = re.compile(r"%clk\s+([0-9:.]+)")


@dataclass(frozen=True)
class TimeControl:
    raw: str
    initial_seconds: float | None
    increment_seconds: float
    category: str

    @property
    def estimated_duration(self) -> float | None:
        if self.initial_seconds is None:
            return None
        return float(self.initial_seconds + 40.0 * self.increment_seconds)

    @property
    def has_increment(self) -> bool:
        return self.increment_seconds > 0.0

    @property
    def increment_ratio(self) -> float:
        if not self.initial_seconds or self.initial_seconds <= 0:
            return 0.0
        return float(self.increment_seconds / self.initial_seconds)


def parse_clock_value(value: str | None) -> float | None:
    if not value:
        return None
    parts = value.strip().split(":")
    try:
        if len(parts) == 3:
            hours, minutes, seconds = parts
            return int(hours) * 3600 + int(minutes) * 60 + float(seconds)
        if len(parts) == 2:
            minutes, seconds = parts
            return int(minutes) * 60 + float(seconds)
        if len(parts) == 1:
            return float(parts[0])
    except ValueError:
        return None
    return None


def parse_clock_comment(comment: str | None) -> float | None:
    if not comment:
        return None
    match = CLK_RE.search(comment)
    if not match:
        return None
    return parse_clock_value(match.group(1))


def parse_time_control(raw: str | None) -> TimeControl:
    raw = (raw or "").strip()
    if not raw or raw == "-":
        return TimeControl(raw=raw, initial_seconds=None, increment_seconds=0.0, category="unknown")
    if "+" in raw:
        base_text, increment_text = raw.split("+", 1)
    else:
        base_text, increment_text = raw, "0"
    try:
        base = float(base_text)
        increment = float(increment_text)
    except ValueError:
        return TimeControl(raw=raw, initial_seconds=None, increment_seconds=0.0, category="unknown")
    return TimeControl(raw=raw, initial_seconds=base, increment_seconds=increment, category=time_control_category(base, increment))


def time_control_category(initial_seconds: float | None, increment_seconds: float = 0.0) -> str:
    if initial_seconds is None:
        return "unknown"
    estimated_seconds = initial_seconds + 40.0 * increment_seconds
    if estimated_seconds < 30:
        return "ultrabullet"
    if estimated_seconds < 180:
        return "bullet"
    if estimated_seconds < 480:
        return "blitz"
    if estimated_seconds < 1500:
        return "rapid"
    return "classical"


def time_control_feature_dict(raw: str | None, prefix: str = "time_control_") -> dict[str, float]:
    time_control = parse_time_control(raw)
    initial = time_control.initial_seconds
    estimated = time_control.estimated_duration
    has_increment = 1.0 if time_control.has_increment else 0.0
    return {
        f"{prefix}initial_seconds": float(initial or 0.0),
        f"{prefix}increment_seconds": float(time_control.increment_seconds),
        f"{prefix}estimated_duration": float(estimated or 0.0),
        f"{prefix}log_initial_seconds": float(log1p(initial or 0.0)),
        f"{prefix}log_estimated_duration": float(log1p(estimated or 0.0)),
        f"{prefix}has_increment": has_increment,
        f"{prefix}is_zero_increment": 1.0 - has_increment,
        f"{prefix}increment_ratio": float(time_control.increment_ratio),
    }


def time_control_reliability_weight(raw: str | None) -> float:
    time_control = parse_time_control(raw)
    category_weights = {
        "classical": 1.05,
        "rapid": 1.0,
        "blitz": 0.65,
        "bullet": 0.25,
        "ultrabullet": 0.15,
        "correspondence": 0.35,
        "unknown": 0.4,
    }
    weight = category_weights.get(time_control.category, 0.4)
    estimated = time_control.estimated_duration or 0.0
    if time_control.category == "blitz" and estimated < 300:
        weight *= 0.85
    if time_control.category in {"blitz", "rapid"} and not time_control.has_increment:
        weight *= 0.9
    if time_control.has_increment:
        weight *= 1.05
    return float(max(0.05, min(weight, 1.2)))
