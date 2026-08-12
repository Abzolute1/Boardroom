"""Phase v3 — feature rows for the annotated time-model positions.

The main feature build (build_features_v3.py) covers a 35M-move uniform
sample; the 2M annotated positions (annot_time.parquet) were sampled from
the FULL 269M-move dataset, so only ~1/7 of them had feature rows (280k
joined rows — LESS than the v2 incumbent's 600k training frame). This pass
closes the gap: replay the annotation games and emit feature rows for every
annotated (game_id, ply) pair -> data/v3/annot_features.parquet, which the
v3 trainer concatenates with train_features.parquet before the join
(~2M-row annotated training frame, ~3.3x the incumbent's).

Usage: python training/build_features_annot_v3.py [--workers N]
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from multiprocessing import Pool

import pyarrow as pa
import pyarrow.parquet as pq

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from training import config_v3 as C  # noqa: E402
from training.build_features import (  # noqa: E402
    FEATURES_SCHEMA, BATCH_GAMES, process_game, _chunks,
)

ANNOT_FEATURES_PARQUET = f"{C.DATA_DIR}/annot_features.parquet"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 4) - 2))
    args = ap.parse_args()

    t0 = time.time()
    print("[annot-features] loading annotations + moves + games...", flush=True)
    annot = pq.read_table(
        f"{C.DATA_DIR}/annot_time.parquet",
        columns=["game_id", "ply"]).to_pandas()
    moves = pq.read_table(
        C.MOVES_PARQUET,
        columns=["game_id", "ply", "elo_bracket", "initial_clock_s",
                 "increment_s", "clock_remaining_s", "move_number",
                 "think_time_s"]).to_pandas()
    key = annot.merge(moves, on=["game_id", "ply"], how="inner")
    del annot, moves
    print(f"[annot-features] {len(key):,} annotated pairs with clock context",
          flush=True)

    wanted_by_game: dict[int, dict[int, tuple]] = {}
    for r in key.itertuples(index=False):
        wanted_by_game.setdefault(r.game_id, {})[r.ply] = (
            r.elo_bracket, r.initial_clock_s, r.increment_s,
            r.clock_remaining_s, r.move_number, r.think_time_s)
    del key

    game_ids = list(wanted_by_game.keys())
    games = pq.read_table(
        C.GAMES_PARQUET, columns=["game_id", "movetext"],
        filters=[("game_id", "in", game_ids)]).to_pandas()
    tasks = [(g.game_id, g.movetext, wanted_by_game[g.game_id])
             for g in games.itertuples(index=False)
             if g.game_id in wanted_by_game]
    del games, wanted_by_game
    print(f"[annot-features] {len(tasks):,} games to replay on "
          f"{args.workers} workers", flush=True)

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
                    writer = pq.ParquetWriter(ANNOT_FEATURES_PARQUET,
                                              FEATURES_SCHEMA,
                                              compression="zstd")
                writer.write_table(table)
                total_rows += len(buf)
                buf = []
            print(f"[annot-features] {done_games:,}/{len(tasks):,} games, "
                  f"{total_rows:,} rows, {time.time()-t0:,.0f}s", flush=True)
    if writer is not None:
        writer.close()
    print(f"[annot-features] done: {total_rows:,} rows -> "
          f"{ANNOT_FEATURES_PARQUET} in {time.time()-t0:,.0f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
