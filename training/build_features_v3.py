"""Phase v3 — build time-model training features on a documented uniform
per-bracket sample of the v3 dataset (§4.6 memory bound).

Same blueprint as build_features.py (same process_game replay, same schema),
with one sanctioned deviation: instead of materializing all 269M kept moves,
we draw a uniform random sample of FEATURE_SAMPLE_PER_BRACKET moves per bot
bracket (5M x 7 = 35M rows; Phase 3 trained on a 2M/bracket cap, so this is
2.5x the prior training scale). The sampled move rows are persisted to
data/v3/moves_sampled.parquet for reproducibility, then feature-joined by
replaying the corresponding games, exactly as Phase 3 did.

Usage: python training/build_features_v3.py [--workers N] [--max-games N]
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from multiprocessing import Pool

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from training import config_v3 as C  # noqa: E402
from training.build_features import (  # noqa: E402
    FEATURES_SCHEMA, BATCH_GAMES, process_game, _chunks,
)

FEATURES_PARQUET = f"{C.DATA_DIR}/train_features.parquet"
SAMPLED_MOVES_PARQUET = f"{C.DATA_DIR}/moves_sampled.parquet"
SAMPLE_PER_BRACKET = 5_000_000
SAMPLE_SEED = 20260802


def sample_moves() -> "pa.Table":
    """Uniform per-bot-bracket Bernoulli sample of moves.parquet, streaming."""
    with open(C.DATASET_REPORT_JSON, encoding="utf-8") as f:
        totals = {lb: d["moves"] for lb, d in
                  json.load(f)["per_bracket"].items()}
    rng = np.random.default_rng(SAMPLE_SEED)
    kept_batches = []
    kept_counts = {}
    pf = pq.ParquetFile(C.MOVES_PARQUET)
    for batch in pf.iter_batches(batch_size=2_000_000):
        d = batch.to_pydict()
        bracket = np.asarray(d["elo_bracket"], dtype=np.int16)
        n = len(bracket)
        u = rng.random(n)
        mask = np.zeros(n, dtype=bool)
        for b in C.BOT_BRACKET_INDICES:
            lb = C.BRACKET_LABELS[b]
            p = min(1.0, SAMPLE_PER_BRACKET * 1.15 / max(totals[lb], 1))
            mask |= (bracket == b) & (u < p)
        sub = batch.filter(pa.array(mask))
        if sub.num_rows:
            kept_batches.append(sub)
    table = pa.Table.from_batches(kept_batches)
    # trim each bracket to exactly SAMPLE_PER_BRACKET (Bernoulli overshoots)
    rng2 = np.random.default_rng(SAMPLE_SEED + 1)
    bracket = table.column("elo_bracket").to_numpy()
    take_parts = []
    for b in C.BOT_BRACKET_INDICES:
        idx_b = np.flatnonzero(bracket == b)
        if len(idx_b) > SAMPLE_PER_BRACKET:
            idx_b = idx_b[rng2.choice(len(idx_b), SAMPLE_PER_BRACKET,
                                      replace=False)]
        take_parts.append(idx_b)
    take = np.sort(np.concatenate(take_parts))
    kept_counts = {C.BRACKET_LABELS[b]: int(min((bracket == b).sum(),
                                                SAMPLE_PER_BRACKET))
                   for b in C.BOT_BRACKET_INDICES}
    table = table.take(pa.array(take))
    pq.write_table(table, SAMPLED_MOVES_PARQUET, compression="zstd")
    print(f"[features] sampled moves: {kept_counts} -> {SAMPLED_MOVES_PARQUET}",
          flush=True)
    return table


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 4) - 2))
    ap.add_argument("--max-games", type=int, default=0, help="debug cap")
    args = ap.parse_args()

    t0 = time.time()
    print("[features] sampling moves per bracket...", flush=True)
    moves = sample_moves().to_pandas()
    games = pq.read_table(C.GAMES_PARQUET, columns=["game_id", "movetext"]).to_pandas()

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
    print(f"[features] {len(tasks):,} games to replay on {args.workers} workers",
          flush=True)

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
                    writer = pq.ParquetWriter(FEATURES_PARQUET, FEATURES_SCHEMA,
                                              compression="zstd")
                writer.write_table(table)
                total_rows += len(buf)
                buf = []
            el = time.time() - t0
            print(f"[features] {done_games:,}/{len(tasks):,} games, "
                  f"{total_rows:,} rows, {el:,.0f}s", flush=True)
    if writer is not None:
        writer.close()
    print(f"[features] done: {total_rows:,} rows -> {FEATURES_PARQUET} "
          f"in {time.time()-t0:,.0f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
