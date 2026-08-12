"""Build training features for the time-management model.

Replays kept games' movetexts through python-chess (positions are derived from
movetext on demand, never stored as FENs — §2.4) and joins each kept move (by
stored ply) with cheap position-complexity proxies: legal move count, pieces
on board, in-check flag, capture move count. Parallelized across cores.

Output: training/data/train_features.parquet — one row per kept move, exactly
the FEATURE_DIM inputs of the model plus the think_time target.

Usage: python training/build_features.py [--workers N] [--max-games N]
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from multiprocessing import Pool

import chess
import pyarrow as pa
import pyarrow.parquet as pq

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from training import config as C  # noqa: E402

FEATURES_SCHEMA = pa.schema([
    ("game_id", pa.int64()),
    ("ply", pa.int16()),
    ("elo_bracket", pa.int8()),
    ("initial_clock_s", pa.int32()),
    ("increment_s", pa.int16()),
    ("clock_remaining_s", pa.float32()),
    ("move_number", pa.int16()),
    ("think_time_s", pa.float32()),
    ("legal_moves", pa.int16()),
    ("pieces", pa.int16()),
    ("in_check", pa.bool_()),
    ("captures", pa.int16()),
])

BATCH_GAMES = 2_000


def process_game(args) -> list[dict]:
    """Replay one game; emit a feature row for each wanted ply."""
    game_id, movetext, wanted = args
    # wanted: {ply: (elo_bracket, initial_clock_s, increment_s,
    #                clock_remaining_s, move_number, think_time_s)}
    rows = []
    max_ply = max(wanted)
    board = chess.Board()
    for ply, san in enumerate(movetext.split()):
        if ply > max_ply:
            break
        w = wanted.get(ply)
        if w is not None:
            legal = list(board.legal_moves)
            caps = sum(1 for mv in legal if board.is_capture(mv))
            rows.append({
                "game_id": game_id, "ply": ply, "elo_bracket": w[0],
                "initial_clock_s": w[1], "increment_s": w[2],
                "clock_remaining_s": w[3], "move_number": w[4],
                "think_time_s": w[5],
                "legal_moves": len(legal),
                "pieces": chess.popcount(board.occupied),
                "in_check": board.is_check(),
                "captures": caps,
            })
        try:
            board.push_san(san)
        except ValueError:
            return []  # corrupt movetext — drop the whole game's rows
    return rows


def _chunks(items, n):
    for i in range(0, len(items), n):
        yield items[i:i + n]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 4) - 2))
    ap.add_argument("--max-games", type=int, default=0, help="debug cap")
    args = ap.parse_args()

    t0 = time.time()
    print("[features] loading moves + games parquet...", flush=True)
    moves = pq.read_table(C.MOVES_PARQUET).to_pandas()
    games = pq.read_table(C.GAMES_PARQUET, columns=["game_id", "movetext"]).to_pandas()

    # group kept moves by game: {game_id: {ply: tuple}}
    wanted_by_game: dict[int, dict[int, tuple]] = {}
    for r in moves.itertuples(index=False):
        wanted_by_game.setdefault(r.game_id, {})[r.ply] = (
            r.elo_bracket, r.initial_clock_s, r.increment_s,
            r.clock_remaining_s, r.move_number, r.think_time_s)
    del moves

    tasks = [(g.game_id, g.movetext, wanted_by_game[g.game_id])
             for g in games.itertuples(index=False)
             if g.game_id in wanted_by_game]
    del games, wanted_by_game
    if args.max_games:
        tasks = tasks[: args.max_games]
    print(f"[features] {len(tasks):,} games to replay on {args.workers} workers", flush=True)

    writer: pq.ParquetWriter | None = None
    total_rows = 0
    done_games = 0
    buf: list[dict] = []
    with Pool(args.workers) as pool:
        for batch in _chunks(tasks, BATCH_GAMES):
            for rows in pool.imap_unordered(process_game, batch, chunksize=50):
                buf.extend(rows)
            done_games += len(batch)
            if buf:
                table = pa.Table.from_pylist(buf, schema=FEATURES_SCHEMA)
                if writer is None:
                    writer = pq.ParquetWriter(C.FEATURES_PARQUET, FEATURES_SCHEMA,
                                              compression="zstd")
                writer.write_table(table)
                total_rows += len(buf)
                buf = []
            el = time.time() - t0
            print(f"[features] {done_games:,}/{len(tasks):,} games, "
                  f"{total_rows:,} rows, {el:,.0f}s", flush=True)
    if writer is not None:
        writer.close()
    print(f"[features] done: {total_rows:,} rows -> {C.FEATURES_PARQUET} "
          f"in {time.time()-t0:,.0f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
