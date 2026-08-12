from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import chess
import numpy as np

from .clock_parser import parse_time_control, time_control_feature_dict
from .filters import is_rated, parse_rating
from .pgn_stream import GameRecord


BOARD_CHANNELS = 18
CLOCK_FEATURES = 5
PLY_FEATURES = 2
METADATA_FEATURES = 13
SQUARE_PAD = 64
PROMOTION_PAD = 5
TIME_CATEGORIES = ["bullet", "blitz", "rapid", "classical", "unknown"]
PIECE_TYPES = [chess.PAWN, chess.KNIGHT, chess.BISHOP, chess.ROOK, chess.QUEEN, chess.KING]
PROMOTION_TO_ID = {None: 0, chess.KNIGHT: 1, chess.BISHOP: 2, chess.ROOK: 3, chess.QUEEN: 4}


@dataclass
class EncodedSample:
    tensors: dict[str, np.ndarray]
    target_raw: float
    sample_id: str
    game_id: str
    color: str
    metadata: dict[str, Any]


def orient_square(square: int, target_color: chess.Color) -> int:
    return square if target_color == chess.WHITE else square ^ 63


def encode_board(board: chess.Board, target_color: chess.Color) -> np.ndarray:
    planes = np.zeros((BOARD_CHANNELS, 8, 8), dtype=np.float32)
    for square, piece in board.piece_map().items():
        oriented = orient_square(square, target_color)
        rank = chess.square_rank(oriented)
        file = chess.square_file(oriented)
        piece_offset = PIECE_TYPES.index(piece.piece_type)
        own_offset = 0 if piece.color == target_color else 6
        planes[own_offset + piece_offset, rank, file] = 1.0

    if board.turn == target_color:
        planes[12, :, :] = 1.0
    if board.has_kingside_castling_rights(target_color):
        planes[13, :, :] = 1.0
    if board.has_queenside_castling_rights(target_color):
        planes[14, :, :] = 1.0
    opponent = not target_color
    if board.has_kingside_castling_rights(opponent):
        planes[15, :, :] = 1.0
    if board.has_queenside_castling_rights(opponent):
        planes[16, :, :] = 1.0
    if board.ep_square is not None:
        oriented = orient_square(board.ep_square, target_color)
        planes[17, chess.square_rank(oriented), chess.square_file(oriented)] = 1.0
    return planes


def encode_move(move: chess.Move, target_color: chess.Color) -> tuple[int, int, int]:
    return (
        orient_square(move.from_square, target_color),
        orient_square(move.to_square, target_color),
        PROMOTION_TO_ID.get(move.promotion, 0),
    )


def result_for_color(result: str | None, target_color: chess.Color) -> float:
    if result == "1/2-1/2":
        return 0.0
    if result == "1-0":
        return 1.0 if target_color == chess.WHITE else -1.0
    if result == "0-1":
        return 1.0 if target_color == chess.BLACK else -1.0
    return 0.0


def build_clock_features(record: GameRecord, max_plies: int) -> np.ndarray:
    features = np.zeros((max_plies, CLOCK_FEATURES), dtype=np.float32)
    time_control = parse_time_control(record.headers.get("TimeControl"))
    initial = time_control.initial_seconds
    increment = time_control.increment_seconds
    previous = {chess.WHITE: initial, chess.BLACK: initial}
    for ply, after in enumerate(record.clock_seconds[:max_plies]):
        color = chess.WHITE if ply % 2 == 0 else chess.BLACK
        if after is None:
            continue
        before = previous[color]
        spent = max(0.0, float(before - after + increment)) if before is not None else 0.0
        fraction = float(after / initial) if initial and initial > 0 else 0.0
        pressure_threshold = min(30.0, initial * 0.1) if initial else 30.0
        features[ply] = np.asarray(
            [
                float(after) / 3600.0,
                spent / 300.0,
                fraction,
                1.0 if after <= pressure_threshold else 0.0,
                1.0,
            ],
            dtype=np.float32,
        )
        previous[color] = after
    return features


def build_metadata_features(
    record: GameRecord,
    target_color: chess.Color,
    encoder_config: dict[str, Any],
    opponent_rating: int | None,
) -> np.ndarray:
    features: list[float] = []
    time_control = parse_time_control(record.headers.get("TimeControl"))
    category = time_control.category if time_control.category in TIME_CATEGORIES else "unknown"
    features.extend([1.0 if category == item else 0.0 for item in TIME_CATEGORIES])
    max_plies = float(encoder_config.get("max_plies", 160))
    features.append(min(record.plies, int(max_plies)) / max_plies)

    include_result = bool(encoder_config.get("include_result", False))
    features.append(result_for_color(record.headers.get("Result"), target_color) if include_result else 0.0)
    features.append(1.0 if include_result else 0.0)

    clock_count = sum(1 for item in record.clock_seconds if item is not None)
    features.append(float(clock_count) / max(1.0, float(record.plies)))

    include_opponent_rating = bool(encoder_config.get("include_opponent_rating", False))
    if include_opponent_rating and opponent_rating is not None:
        mean = float(encoder_config.get("opponent_rating_mean", 1500.0))
        std = float(encoder_config.get("opponent_rating_std", 500.0)) or 1.0
        features.append((float(opponent_rating) - mean) / std)
        features.append(1.0)
    else:
        features.append(0.0)
        features.append(0.0)

    features.append(1.0 if target_color == chess.BLACK else 0.0)
    features.append(1.0 if is_rated(record.headers) else 0.0)
    assert len(features) == METADATA_FEATURES
    return np.asarray(features, dtype=np.float32)


def encode_sample(record: GameRecord, target_color: chess.Color, encoder_config: dict[str, Any]) -> EncodedSample:
    max_plies = int(encoder_config.get("max_plies", 160))
    boards = np.zeros((max_plies, BOARD_CHANNELS, 8, 8), dtype=np.float32)
    from_squares = np.full((max_plies,), SQUARE_PAD, dtype=np.int64)
    to_squares = np.full((max_plies,), SQUARE_PAD, dtype=np.int64)
    promotions = np.full((max_plies,), PROMOTION_PAD, dtype=np.int64)
    sequence_mask = np.zeros((max_plies,), dtype=np.float32)
    ply_features = np.zeros((max_plies, PLY_FEATURES), dtype=np.float32)

    board = chess.Board()
    for ply, move_uci in enumerate(record.moves_uci[:max_plies]):
        move = chess.Move.from_uci(move_uci)
        if move not in board.legal_moves:
            raise ValueError(f"Illegal move during encoding: {move_uci} at ply {ply + 1}")
        boards[ply] = encode_board(board, target_color)
        from_squares[ply], to_squares[ply], promotions[ply] = encode_move(move, target_color)
        mover = chess.WHITE if ply % 2 == 0 else chess.BLACK
        ply_features[ply, 0] = 1.0 if mover == target_color else 0.0
        ply_features[ply, 1] = float(ply + 1) / float(max_plies)
        sequence_mask[ply] = 1.0
        board.push(move)

    clock_features = build_clock_features(record, max_plies)
    if not encoder_config.get("use_clock", True):
        clock_features[:] = 0.0

    white_elo = parse_rating(record.headers.get("WhiteElo"))
    black_elo = parse_rating(record.headers.get("BlackElo"))
    if target_color == chess.WHITE:
        target = white_elo
        opponent = black_elo
        color_name = "white"
    else:
        target = black_elo
        opponent = white_elo
        color_name = "black"
    if target is None:
        target = 0

    metadata_features = build_metadata_features(record, target_color, encoder_config, opponent)
    metadata = {
        "time_control": record.headers.get("TimeControl", ""),
        "time_control_category": parse_time_control(record.headers.get("TimeControl")).category,
        **time_control_feature_dict(record.headers.get("TimeControl"), prefix="time_control_"),
        "game_length": record.plies,
        "result": result_for_color(record.headers.get("Result"), target_color),
        "clock_available": bool(any(item is not None for item in record.clock_seconds)),
    }
    return EncodedSample(
        tensors={
            "boards": boards,
            "from_squares": from_squares,
            "to_squares": to_squares,
            "promotions": promotions,
            "clock_features": clock_features,
            "ply_features": ply_features,
            "metadata_features": metadata_features,
            "sequence_mask": sequence_mask,
        },
        target_raw=float(target),
        sample_id=f"{record.game_id}_{color_name}",
        game_id=record.game_id,
        color=color_name,
        metadata=metadata,
    )
