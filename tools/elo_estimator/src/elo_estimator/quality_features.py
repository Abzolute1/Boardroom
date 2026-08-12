from __future__ import annotations

from dataclasses import dataclass
import math
import re
from typing import Any

import chess
import chess.engine
import numpy as np

from .clock_parser import parse_time_control
from .pgn_stream import GameRecord


EVAL_RE = re.compile(r"%eval\s+([#]?[+-]?(?:\d+(?:\.\d+)?|M\d+|#?-?\d+))", re.IGNORECASE)
MATE_CP = 10000.0
PHASES = {
    "opening": (0, 20),
    "middlegame": (20, 80),
    "endgame": (80, 10_000),
}
QUALITY_FEATURE_SCHEMA_VERSION = "quality_features_v2"


@dataclass(frozen=True)
class MoveQuality:
    ply: int
    phase: str
    color: str
    eval_before_cp: float | None
    eval_after_cp: float | None
    loss_cp: float | None
    time_spent_seconds: float | None
    remaining_seconds: float | None
    time_pressure: bool
    played_move_uci: str | None = None
    best_move_uci: str | None = None
    best_move_match: bool | None = None


def parse_eval_comment(comment: str | None) -> float | None:
    if not comment:
        return None
    match = EVAL_RE.search(comment)
    if not match:
        return None
    token = match.group(1).strip()
    try:
        if token.startswith("#"):
            mate = int(token[1:])
            return math.copysign(MATE_CP, mate)
        if token.upper().startswith("M"):
            mate = int(token[1:])
            return math.copysign(MATE_CP, mate)
        return float(token) * 100.0
    except ValueError:
        return None


def comment_eval_sequence(record: GameRecord) -> list[float | None]:
    return [parse_eval_comment(comment) for comment in record.comments]


def phase_for_ply(ply: int) -> str:
    for name, (low, high) in PHASES.items():
        if low <= ply < high:
            return name
    return "unknown"


def _side_pov(value: float, color: chess.Color) -> float:
    return value if color == chess.WHITE else -value


def _move_losses_from_eval_sequence(
    record: GameRecord,
    eval_after: list[float | None],
    initial_eval: float | None = 0.0,
) -> list[MoveQuality]:
    time_control = parse_time_control(record.headers.get("TimeControl"))
    initial = time_control.initial_seconds
    increment = time_control.increment_seconds
    previous_clock = {chess.WHITE: initial, chess.BLACK: initial}
    rows: list[MoveQuality] = []
    previous_eval: float | None = initial_eval
    for ply, after_eval in enumerate(eval_after):
        mover = chess.WHITE if ply % 2 == 0 else chess.BLACK
        before_eval = previous_eval
        loss: float | None = None
        if before_eval is not None and after_eval is not None:
            before_pov = _side_pov(float(before_eval), mover)
            after_pov = _side_pov(float(after_eval), mover)
            loss = max(0.0, before_pov - after_pov)

        remaining = record.clock_seconds[ply] if ply < len(record.clock_seconds) else None
        before_clock = previous_clock[mover]
        spent: float | None = None
        if remaining is not None and before_clock is not None:
            spent = max(0.0, float(before_clock - remaining + increment))
        pressure_threshold = min(30.0, initial * 0.1) if initial else 30.0
        rows.append(
            MoveQuality(
                ply=ply + 1,
                phase=phase_for_ply(ply),
                color="white" if mover == chess.WHITE else "black",
                eval_before_cp=before_eval,
                eval_after_cp=after_eval,
                loss_cp=loss,
                time_spent_seconds=spent,
                remaining_seconds=remaining,
                time_pressure=bool(remaining is not None and remaining <= pressure_threshold),
                played_move_uci=record.moves_uci[ply] if ply < len(record.moves_uci) else None,
            )
        )
        if remaining is not None:
            previous_clock[mover] = remaining
        if after_eval is not None:
            previous_eval = after_eval
    return rows


def _score_to_cp(score: chess.engine.PovScore) -> float:
    pov = score.white()
    mate = pov.mate()
    if mate is not None:
        return float(math.copysign(MATE_CP, mate))
    return float(pov.score(mate_score=int(MATE_CP)) or 0)


def _analyse_position(
    engine: chess.engine.SimpleEngine,
    board: chess.Board,
    limit: chess.engine.Limit,
) -> tuple[float | None, chess.Move | None]:
    info = engine.analyse(board, limit)
    score = info.get("score")
    pv = info.get("pv") or []
    best_move = pv[0] if pv else None
    if score is None:
        return None, best_move
    return _score_to_cp(score), best_move


def engine_eval_sequence(
    record: GameRecord,
    engine_path: str,
    depth: int = 8,
    time_limit: float | None = None,
    max_plies: int | None = None,
    engine: chess.engine.SimpleEngine | None = None,
) -> list[float | None]:
    limit = chess.engine.Limit(depth=int(depth)) if time_limit is None else chess.engine.Limit(time=float(time_limit))
    board = chess.Board()
    scores: list[float | None] = []
    owned_engine: chess.engine.SimpleEngine | None = None
    active_engine = engine
    if active_engine is None:
        owned_engine = chess.engine.SimpleEngine.popen_uci(engine_path)
        active_engine = owned_engine
    try:
        for ply, move_uci in enumerate(record.moves_uci):
            if max_plies is not None and ply >= max_plies:
                break
            move = chess.Move.from_uci(move_uci)
            if move not in board.legal_moves:
                scores.append(None)
                continue
            board.push(move)
            info = active_engine.analyse(board, limit)
            score = info.get("score")
            if score is None:
                scores.append(None)
                continue
            pov = score.white()
            mate = pov.mate()
            if mate is not None:
                scores.append(math.copysign(MATE_CP, mate))
            else:
                scores.append(float(pov.score(mate_score=int(MATE_CP)) or 0))
    finally:
        if owned_engine is not None:
            owned_engine.quit()
    return scores + [None] * max(0, len(record.moves_uci) - len(scores))


def engine_move_quality_rows(
    record: GameRecord,
    engine_path: str,
    depth: int = 8,
    time_limit: float | None = None,
    max_plies: int | None = None,
    engine: chess.engine.SimpleEngine | None = None,
) -> list[MoveQuality]:
    limit = chess.engine.Limit(depth=int(depth)) if time_limit is None else chess.engine.Limit(time=float(time_limit))
    board = chess.Board()
    time_control = parse_time_control(record.headers.get("TimeControl"))
    initial = time_control.initial_seconds
    increment = time_control.increment_seconds
    previous_clock = {chess.WHITE: initial, chess.BLACK: initial}
    rows: list[MoveQuality] = []
    owned_engine: chess.engine.SimpleEngine | None = None
    active_engine = engine
    if active_engine is None:
        owned_engine = chess.engine.SimpleEngine.popen_uci(engine_path)
        active_engine = owned_engine
    try:
        before_eval, best_move = _analyse_position(active_engine, board, limit)
        for ply, move_uci in enumerate(record.moves_uci):
            mover = board.turn
            if max_plies is not None and ply >= max_plies:
                rows.append(_empty_move_quality(record, ply, mover, previous_clock, initial, increment, move_uci))
                move = chess.Move.from_uci(move_uci)
                if move in board.legal_moves:
                    board.push(move)
                continue

            move = chess.Move.from_uci(move_uci)
            best_move_uci = best_move.uci() if best_move is not None else None
            best_move_match = move == best_move if best_move is not None else None
            after_eval: float | None = None
            next_best_move: chess.Move | None = None
            if move in board.legal_moves:
                board.push(move)
                after_eval, next_best_move = _analyse_position(active_engine, board, limit)

            loss: float | None = None
            if before_eval is not None and after_eval is not None:
                before_pov = _side_pov(float(before_eval), mover)
                after_pov = _side_pov(float(after_eval), mover)
                loss = max(0.0, before_pov - after_pov)

            remaining = record.clock_seconds[ply] if ply < len(record.clock_seconds) else None
            before_clock = previous_clock[mover]
            spent: float | None = None
            if remaining is not None and before_clock is not None:
                spent = max(0.0, float(before_clock - remaining + increment))
            pressure_threshold = min(30.0, initial * 0.1) if initial else 30.0
            rows.append(
                MoveQuality(
                    ply=ply + 1,
                    phase=phase_for_ply(ply),
                    color="white" if mover == chess.WHITE else "black",
                    eval_before_cp=before_eval,
                    eval_after_cp=after_eval,
                    loss_cp=loss,
                    time_spent_seconds=spent,
                    remaining_seconds=remaining,
                    time_pressure=bool(remaining is not None and remaining <= pressure_threshold),
                    played_move_uci=move_uci,
                    best_move_uci=best_move_uci,
                    best_move_match=best_move_match,
                )
            )
            if remaining is not None:
                previous_clock[mover] = remaining
            before_eval = after_eval
            best_move = next_best_move
    finally:
        if owned_engine is not None:
            owned_engine.quit()
    return rows


def _empty_move_quality(
    record: GameRecord,
    ply: int,
    mover: chess.Color,
    previous_clock: dict[chess.Color, float | None],
    initial: float | None,
    increment: float,
    move_uci: str,
) -> MoveQuality:
    remaining = record.clock_seconds[ply] if ply < len(record.clock_seconds) else None
    before_clock = previous_clock[mover]
    spent: float | None = None
    if remaining is not None and before_clock is not None:
        spent = max(0.0, float(before_clock - remaining + increment))
    if remaining is not None:
        previous_clock[mover] = remaining
    pressure_threshold = min(30.0, initial * 0.1) if initial else 30.0
    return MoveQuality(
        ply=ply + 1,
        phase=phase_for_ply(ply),
        color="white" if mover == chess.WHITE else "black",
        eval_before_cp=None,
        eval_after_cp=None,
        loss_cp=None,
        time_spent_seconds=spent,
        remaining_seconds=remaining,
        time_pressure=bool(remaining is not None and remaining <= pressure_threshold),
        played_move_uci=move_uci,
    )


def extract_quality_features(
    record: GameRecord,
    target_color: str,
    engine_path: str | None = None,
    engine_depth: int = 8,
    engine_time_limit: float | None = None,
    max_engine_plies: int | None = None,
    force_engine: bool = False,
    engine: chess.engine.SimpleEngine | None = None,
    engine_analysis_mode: str = "played_eval",
) -> dict[str, Any]:
    color = chess.WHITE if target_color.lower() == "white" else chess.BLACK
    eval_after = comment_eval_sequence(record)
    has_comment_eval = any(value is not None for value in eval_after)
    source = "pgn_eval" if has_comment_eval else "none"
    if engine_path and (force_engine or not has_comment_eval):
        if engine_analysis_mode == "move_quality":
            move_rows = engine_move_quality_rows(
                record,
                engine_path=engine_path,
                depth=engine_depth,
                time_limit=engine_time_limit,
                max_plies=max_engine_plies,
                engine=engine,
            )
        else:
            eval_after = engine_eval_sequence(
                record,
                engine_path=engine_path,
                depth=engine_depth,
                time_limit=engine_time_limit,
                max_plies=max_engine_plies,
                engine=engine,
            )
            move_rows = _move_losses_from_eval_sequence(record, eval_after)
        source = "uci_engine"
    else:
        move_rows = _move_losses_from_eval_sequence(record, eval_after)

    target_rows = [row for row in move_rows if (row.color == "white") == (color == chess.WHITE)]
    all_losses = [float(row.loss_cp) for row in target_rows if row.loss_cp is not None]
    clock_spent = [float(row.time_spent_seconds) for row in target_rows if row.time_spent_seconds is not None]
    pressure_losses = [float(row.loss_cp) for row in target_rows if row.loss_cp is not None and row.time_pressure]
    best_move_matches = [row.best_move_match for row in target_rows if row.best_move_match is not None]
    features: dict[str, Any] = {
        "feature_schema_version": QUALITY_FEATURE_SCHEMA_VERSION,
        "source": source,
        "analysis_mode": engine_analysis_mode if source == "uci_engine" else "pgn_eval",
        "eval_coverage": float(sum(row.eval_after_cp is not None for row in move_rows) / max(1, len(record.moves_uci))),
        "target_moves": len(target_rows),
        "moves_with_loss": len(all_losses),
        "mean_loss_cp": _mean(all_losses),
        "median_loss_cp": _median(all_losses),
        "p90_loss_cp": _percentile(all_losses, 90),
        "max_loss_cp": max(all_losses) if all_losses else None,
        "best_move_matches": int(sum(bool(value) for value in best_move_matches)),
        "best_move_match_rate": _mean([1.0 if value else 0.0 for value in best_move_matches]),
        "inaccuracies": int(sum(loss >= 50 for loss in all_losses)),
        "mistakes": int(sum(loss >= 100 for loss in all_losses)),
        "blunders": int(sum(loss >= 300 for loss in all_losses)),
        "severe_blunders": int(sum(loss >= 600 for loss in all_losses)),
        "mean_time_spent_seconds": _mean(clock_spent),
        "median_time_spent_seconds": _median(clock_spent),
        "time_pressure_moves": int(sum(row.time_pressure for row in target_rows)),
        "time_pressure_mean_loss_cp": _mean(pressure_losses),
        "phase": {},
    }
    for phase in PHASES:
        phase_losses = [float(row.loss_cp) for row in target_rows if row.phase == phase and row.loss_cp is not None]
        phase_best_matches = [
            row.best_move_match for row in target_rows if row.phase == phase and row.best_move_match is not None
        ]
        features["phase"][phase] = {
            "moves_with_loss": len(phase_losses),
            "mean_loss_cp": _mean(phase_losses),
            "median_loss_cp": _median(phase_losses),
            "blunders": int(sum(loss >= 300 for loss in phase_losses)),
            "best_move_match_rate": _mean([1.0 if value else 0.0 for value in phase_best_matches]),
        }
    return features


def flatten_quality_features(features: dict[str, Any], prefix: str = "quality") -> dict[str, float]:
    flat: dict[str, float] = {}
    for key, value in features.items():
        if key == "phase" or isinstance(value, str):
            continue
        flat[f"{prefix}_{key}"] = _number(value)
    for phase, phase_features in (features.get("phase") or {}).items():
        for key, value in phase_features.items():
            flat[f"{prefix}_{phase}_{key}"] = _number(value)
    return flat


def _number(value: Any) -> float:
    if value is None:
        return 0.0
    if isinstance(value, bool):
        return float(value)
    if isinstance(value, (int, float)):
        if math.isfinite(float(value)):
            return float(value)
    return 0.0


def _mean(values: list[float]) -> float | None:
    return float(np.mean(values)) if values else None


def _median(values: list[float]) -> float | None:
    return float(np.median(values)) if values else None


def _percentile(values: list[float], percentile: float) -> float | None:
    return float(np.percentile(values, percentile)) if values else None
