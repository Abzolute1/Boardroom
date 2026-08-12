from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from typing import Any

from .aggregation import aggregate_values


BLITZ_RF_SUPPORTED_COUNTS = {2, 3, 4, 5, 10}


@dataclass(frozen=True)
class RouteDecision:
    pool: str
    status: str
    per_game_stack: str | None
    aggregation: str
    player_aggregator: str | None = None
    warnings: list[str] = field(default_factory=list)


def _game_category(game: dict[str, Any]) -> str:
    return str(game.get("time_control_category", "unknown") or "unknown").lower()


def _count_strings(values: list[str]) -> dict[str, int]:
    return dict(sorted(Counter(values).items()))


def summarize_time_control_mix(games: list[dict[str, Any]]) -> dict[str, Any]:
    categories = [_game_category(game) for game in games]
    raw_time_controls = [str(game.get("time_control") or "unknown") for game in games]
    known_time_controls = [
        raw for raw in raw_time_controls if raw.strip() and raw.strip().lower() not in {"-", "unknown"}
    ]
    game_count = len(games)
    return {
        "categories": _count_strings(categories),
        "time_controls": _count_strings(raw_time_controls),
        "homogeneous_category": len(set(categories)) <= 1,
        "known_time_control_fraction": round(len(known_time_controls) / game_count, 3) if game_count else 0.0,
    }


def route_reliability_summary(games: list[dict[str, Any]], route: RouteDecision) -> dict[str, Any]:
    game_count = len(games)
    mix = summarize_time_control_mix(games)
    base_by_status = {
        "accepted_candidate": 0.9,
        "accepted_candidate_conservative": 0.88,
        "accepted_candidate_fallback": 0.74,
        "candidate": 0.62,
        "exploratory": 0.42,
    }
    base = base_by_status.get(route.status, 0.5)
    game_factor = 0.52 + 0.48 * min(1.0, (max(game_count, 1) / 10.0) ** 0.5)
    score = base * game_factor
    if not mix["homogeneous_category"]:
        score *= 0.72
    if "unknown" in mix["categories"] or mix["known_time_control_fraction"] < 1.0:
        score *= 0.82
    if route.warnings:
        score *= 0.95
    score = max(0.05, min(1.0, score))
    if score >= 0.75:
        label = "high"
    elif score >= 0.5:
        label = "medium"
    else:
        label = "low"
    reasons = [
        f"{route.status} route",
        f"{game_count} game{'s' if game_count != 1 else ''}",
        "homogeneous time-control pool" if mix["homogeneous_category"] else "mixed time-control pool",
    ]
    if route.player_aggregator:
        reasons.append(f"{route.player_aggregator} aggregation")
    if route.warnings:
        reasons.extend(route.warnings)
    return {
        "label": label,
        "score": round(score, 2),
        "reasons": reasons,
    }


def select_time_control_route(
    games: list[dict[str, Any]],
    *,
    allow_mixed_experimental: bool = False,
    enable_rapid_rf_k10_candidate: bool = False,
    use_conservative_rapid_k10: bool = False,
) -> RouteDecision:
    if not games:
        raise ValueError("Cannot route an empty game list")

    categories = {_game_category(game) for game in games}
    game_count = len(games)
    if len(categories) != 1:
        if not allow_mixed_experimental:
            raise ValueError(
                "Accepted route requires homogeneous time-control pools; "
                f"got {sorted(categories)}"
            )
        return RouteDecision(
            pool="mixed",
            status="exploratory",
            per_game_stack=None,
            aggregation="trimmed_mean" if game_count >= 5 else "mean",
            warnings=["Mixed time-control pools are exploratory and not accepted benchmark routing."],
        )

    pool = next(iter(categories))
    if pool == "blitz":
        if game_count in BLITZ_RF_SUPPORTED_COUNTS:
            return RouteDecision(
                pool="blitz",
                status="accepted_candidate",
                per_game_stack="blitz_hgb_3win",
                aggregation="player_aggregator",
                player_aggregator="blitz_hgb_3win_percount_rf",
            )
        fallback = "trimmed_mean" if game_count >= 5 else "mean"
        return RouteDecision(
            pool="blitz",
            status="accepted_candidate_fallback",
            per_game_stack="blitz_hgb_3win",
            aggregation=fallback,
            warnings=[
                f"Blitz RF aggregator supports counts {sorted(BLITZ_RF_SUPPORTED_COUNTS)}; "
                f"using {fallback} for k={game_count}."
            ],
        )

    if pool == "rapid":
        if game_count == 10 and enable_rapid_rf_k10_candidate and not use_conservative_rapid_k10:
            return RouteDecision(
                pool="rapid",
                status="candidate",
                per_game_stack="rapid_hgb",
                aggregation="player_aggregator",
                player_aggregator="rapid_hgb_rf_k10_candidate",
                warnings=["Rapid RF k=10 remains candidate-only after Gate6 failed conservative-route promotion."],
            )
        warnings = []
        if game_count == 10 and use_conservative_rapid_k10:
            warnings.append("Rapid k=10 RF route disabled; using conservative ridge mean.")
        if enable_rapid_rf_k10_candidate and game_count != 10:
            warnings.append("Rapid RF candidate route is only available for k=10; using conservative ridge mean.")
        return RouteDecision(
            pool="rapid",
            status="accepted_candidate_conservative",
            per_game_stack="rapid_ridge",
            aggregation="mean",
            warnings=warnings,
        )

    raise ValueError(f"No accepted route for time-control pool: {pool}")


def route_player_rating(
    games: list[dict[str, Any]],
    *,
    route: RouteDecision,
    player_aggregators: dict[str, Any] | None = None,
) -> float:
    if not games:
        raise ValueError("Cannot estimate a player rating from an empty game list")
    if route.aggregation == "player_aggregator":
        if not route.player_aggregator:
            raise ValueError("Route selected player_aggregator without an artifact key")
        if not player_aggregators or route.player_aggregator not in player_aggregators:
            raise ValueError(f"Missing player aggregator artifact for route: {route.player_aggregator}")
        from .player_aggregator import predict_player_rating

        return float(predict_player_rating(player_aggregators[route.player_aggregator], games))
    return float(aggregate_values([float(game["estimated_rating"]) for game in games], route.aggregation))
