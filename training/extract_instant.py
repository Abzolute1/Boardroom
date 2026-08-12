"""Phase 4, Workstream C (data) — extract instant moves (think < 0.15s).

Phase 3's pipeline DROPPED these moves (premove filter). They are exactly the
premove classifier's training positives (§4.1). This script re-streams the
same archive (fully downloaded in Phase 3, no new network) and emits:

  data/instant_moves.parquet
    {game_id, ply, elo_bracket, initial_clock_s, increment_s,
     clock_remaining_s, move_number, instant}

Rows: EVERY instant move + a sampled set of normal moves (negatives) at a
~1:1 ratio. Game-level filters identical to Phase 3 (pipeline.py), so the
populations are comparable. Stops when every bot bracket has
INSTANT_TARGET_PER_BRACKET positives (parses past the Phase 3 stop point if
needed).

Stage 2 (--stage features) replays the sampled games and adds:
  legal_moves, in_check, recapture_available
(recapture_available: the previous move captured onto square X and at least
one legal move captures on X — the classic premove situation).

Usage: python training/extract_instant.py [--stage parse|features|all]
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
from training.pipeline import (  # noqa: E402
    bracket_index, parse_time_control, tokenize_movetext,
)

INSTANT_PARQUET = f"{C.DATA_DIR}/instant_moves.parquet"
INSTANT_GAMES_PARQUET = f"{C.DATA_DIR}/instant_games.parquet"
INSTANT_FEATURES_PARQUET = f"{C.DATA_DIR}/instant_features.parquet"
INSTANT_TARGET_PER_BRACKET = 250_000
# Game span for the banded population count (stage count). 2017: exactly the
# Phase 3 parse span. Module-level so the v3 wrapper can retarget it to the
# v3 parse span (4,833,508) without touching the 2017 default.
COUNT_GAME_LIMIT = 1_459_155
NORMAL_PER_GAME_CAP = 2          # negatives per game
PROGRESS_EVERY = 100_000

SCHEMA = pa.schema([
    ("game_id", pa.int64()),
    ("ply", pa.int16()),
    ("elo_bracket", pa.int8()),
    ("initial_clock_s", pa.int32()),
    ("increment_s", pa.int16()),
    ("clock_remaining_s", pa.float32()),
    ("move_number", pa.int16()),
    ("instant", pa.bool_()),
])

GAMES_SCHEMA = pa.schema([
    ("game_id", pa.int64()),
    ("movetext", pa.string()),
])

FEATURES_SCHEMA = pa.schema([
    ("game_id", pa.int64()),
    ("ply", pa.int16()),
    ("elo_bracket", pa.int8()),
    ("initial_clock_s", pa.int32()),
    ("increment_s", pa.int16()),
    ("clock_remaining_s", pa.float32()),
    ("move_number", pa.int16()),
    ("instant", pa.bool_()),
    ("legal_moves", pa.int16()),
    ("in_check", pa.bool_()),
    ("recapture_available", pa.bool_()),
])


def stage_parse() -> None:
    """Stream the archive; identical game filters to Phase 3."""
    import io
    import re
    import zstandard as zstd

    counts_pos = [0] * 8
    counts_neg = [0] * 8
    drops = dict.fromkeys(
        ["no_or_bad_timecontrol", "missing_elo", "elo_out_of_range",
         "excluded_termination", "berserk", "incomplete_clocks",
         "inconsistent_clocks"], 0)
    games_parsed = 0
    game_id = 0
    buf: list[dict] = []
    gbuf: list[dict] = []
    writer: pq.ParquetWriter | None = None
    gwriter: pq.ParquetWriter | None = None
    t0 = time.time()

    def brackets_full():
        return all(counts_pos[i] >= INSTANT_TARGET_PER_BRACKET
                   for i in C.BOT_BRACKET_INDICES)

    def flush(force=False):
        nonlocal writer, gwriter, buf, gbuf
        if len(buf) >= 250_000 or (force and buf):
            if writer is None:
                writer = pq.ParquetWriter(INSTANT_PARQUET, SCHEMA, compression="zstd")
            writer.write_table(pa.Table.from_pylist(buf, schema=SCHEMA))
            buf = []
        if len(gbuf) >= 100_000 or (force and gbuf):
            if gwriter is None:
                gwriter = pq.ParquetWriter(INSTANT_GAMES_PARQUET, GAMES_SCHEMA,
                                           compression="zstd")
            gwriter.write_table(pa.Table.from_pylist(gbuf, schema=GAMES_SCHEMA))
            gbuf = []

    dctx = zstd.ZstdDecompressor(max_window_size=2**31)
    headers: dict[str, str] = {}
    movetext: list[str] = []
    done = False
    with open(C.ARCHIVE_PATH, "rb") as fh:
        text = io.TextIOWrapper(dctx.stream_reader(fh), encoding="utf-8", errors="replace")
        for line in text:
            if done:
                break
            line = line.rstrip("\n")
            if not line:
                if movetext:
                    games_parsed += 1
                    game_id = _process_game(
                        headers, movetext, game_id, counts_pos, counts_neg, drops,
                        buf, gbuf)
                    headers, movetext = {}, []
                continue
            if line.startswith("["):
                if movetext:
                    games_parsed += 1
                    game_id = _process_game(
                        headers, movetext, game_id, counts_pos, counts_neg, drops,
                        buf, gbuf)
                    headers, movetext = {}, []
                m = re.match(r'\[(\w+) "(.*)"\]$', line)
                if m:
                    headers[m.group(1)] = m.group(2)
            else:
                movetext.append(line)
            flush()
            if games_parsed and games_parsed % PROGRESS_EVERY == 0:
                print(f"[instant] {games_parsed:,} games, pos={sum(counts_pos):,} "
                      f"neg={sum(counts_neg):,} ({time.time()-t0:,.0f}s)", flush=True)
            if brackets_full():
                done = True
    flush(force=True)
    if writer is not None:
        writer.close()
    if gwriter is not None:
        gwriter.close()
    print(f"[instant] done: {games_parsed:,} games, "
          f"positives per bracket={dict(zip(C.BRACKET_LABELS, counts_pos))}, "
          f"negatives={dict(zip(C.BRACKET_LABELS, counts_neg))}, "
          f"drops={drops}", flush=True)


def _process_game(headers, movetext_lines, game_id, counts_pos, counts_neg,
                  drops, buf, gbuf) -> int:
    tc = parse_time_control(headers.get("TimeControl", ""))
    if tc is None or tc[0] < C.MIN_BASE_CLOCK_S:
        drops["no_or_bad_timecontrol"] += 1
        return game_id
    base_s, inc_s = tc
    try:
        white_elo = int(headers["WhiteElo"])
        black_elo = int(headers["BlackElo"])
    except (KeyError, ValueError):
        drops["missing_elo"] += 1
        return game_id
    wb, bb = bracket_index(white_elo), bracket_index(black_elo)
    if wb is None and bb is None:
        drops["elo_out_of_range"] += 1
        return game_id
    termination = headers.get("Termination", "").strip().lower()
    if termination in C.EXCLUDED_TERMINATIONS:
        drops["excluded_termination"] += 1
        return game_id
    events = []
    for line in movetext_lines:
        events.extend(tokenize_movetext(line))
    sans = [v for k, v in events if k == "move"]
    clks = [v for k, v in events if k == "clk"]
    if not sans or len(sans) != len(clks):
        drops["incomplete_clocks"] += 1
        return game_id
    if clks[0] < base_s * C.BERSERK_CLOCK_FRACTION or (
            len(clks) > 1 and clks[1] < base_s * C.BERSERK_CLOCK_FRACTION):
        drops["berserk"] += 1
        return game_id

    before = [float(base_s), float(base_s)]
    rows = []
    neg_this_game = 0
    for ply, clk_after in enumerate(clks):
        side = ply % 2
        clock_before = before[side]
        think = clock_before - clk_after + inc_s
        before[side] = clk_after
        if think < -inc_s - C.NEGATIVE_TOLERANCE_S:
            drops["inconsistent_clocks"] += 1
            return game_id
        mover_bracket = wb if side == 0 else bb
        if mover_bracket is None:
            continue
        instant = think < C.MIN_THINK_TIME_S
        if instant:
            if counts_pos[mover_bracket] >= INSTANT_TARGET_PER_BRACKET:
                continue
            counts_pos[mover_bracket] += 1
        else:
            if neg_this_game >= NORMAL_PER_GAME_CAP:
                continue
            neg_this_game += 1
            counts_neg[mover_bracket] += 1
        rows.append({
            "game_id": game_id, "ply": ply, "elo_bracket": mover_bracket,
            "initial_clock_s": base_s, "increment_s": inc_s,
            "clock_remaining_s": clock_before,
            "move_number": ply // 2 + 1, "instant": instant,
        })
    if rows:
        buf.extend(rows)
        gbuf.append({"game_id": game_id, "movetext": " ".join(sans)})
        return game_id + 1
    return game_id


def _features_game(args):
    game_id, movetext, wanted = args
    # wanted: {ply: (bracket, initial, inc, clock_rem, move_number, instant)}
    rows = []
    max_ply = max(wanted)
    board = chess.Board()
    prev_capture_sq = None  # square index the previous move captured on, if any
    for ply, san in enumerate(movetext.split()):
        if ply > max_ply:
            break
        w = wanted.get(ply)
        if w is not None:
            legal = list(board.legal_moves)
            recapture = False
            if prev_capture_sq is not None:
                recapture = any(mv.to_square == prev_capture_sq and board.is_capture(mv)
                                for mv in legal)
            rows.append({
                "game_id": game_id, "ply": ply, "elo_bracket": w[0],
                "initial_clock_s": w[1], "increment_s": w[2],
                "clock_remaining_s": w[3], "move_number": w[4], "instant": w[5],
                "legal_moves": len(legal),
                "in_check": board.is_check(),
                "recapture_available": recapture,
            })
        try:
            mv = board.parse_san(san)
        except ValueError:
            return []
        prev_capture_sq = mv.to_square if board.is_capture(mv) else None
        board.push(mv)
    return rows


def stage_count() -> None:
    """Count instant vs normal moves per bracket over exactly the games the
    parse stage walked (1,459,155), giving true population instant rates for
    calibration/validation of the classifier. Also per clock band —
    low-clock negatives are starved in the extraction sample, so band-level
    true rates are needed for weighted training/validation."""
    import io
    import json
    import re
    import zstandard as zstd

    BANDS = [(60.0, None, ">60s"), (30.0, 60.0, "30-60s"), (10.0, 30.0, "10-30s"),
             (0.0, 10.0, "<10s")]
    MOVE_BUCKETS = ["1-10", "10-20", "20-30", "30+"]
    LIMIT = COUNT_GAME_LIMIT
    pos = [0] * 8
    neg = [0] * 8
    band_pos = {i: {name: 0 for _, _, name in BANDS} for i in range(8)}
    band_neg = {i: {name: 0 for _, _, name in BANDS} for i in range(8)}
    band_move_pos = {i: {} for i in range(8)}
    band_move_neg = {i: {} for i in range(8)}
    games_parsed = 0
    dctx = zstd.ZstdDecompressor(max_window_size=2**31)
    headers: dict[str, str] = {}
    movetext: list[str] = []
    t0 = time.time()
    with open(C.ARCHIVE_PATH, "rb") as fh:
        text = io.TextIOWrapper(dctx.stream_reader(fh), encoding="utf-8", errors="replace")
        for line in text:
            line = line.rstrip("\n")
            if not line:
                if movetext:
                    games_parsed += 1
                    _count_game(headers, movetext, pos, neg, band_pos, band_neg,
                                band_move_pos, band_move_neg, BANDS, MOVE_BUCKETS)
                    headers, movetext = {}, []
                    if games_parsed >= LIMIT:
                        break
                continue
            if line.startswith("["):
                if movetext:
                    games_parsed += 1
                    _count_game(headers, movetext, pos, neg, band_pos, band_neg,
                                band_move_pos, band_move_neg, BANDS, MOVE_BUCKETS)
                    headers, movetext = {}, []
                    if games_parsed >= LIMIT:
                        break
                m = re.match(r'\[(\w+) "(.*)"\]$', line)
                if m:
                    headers[m.group(1)] = m.group(2)
            else:
                movetext.append(line)
    out = {
        "games_parsed": games_parsed,
        "instant_per_bracket": dict(zip(C.BRACKET_LABELS, pos)),
        "normal_per_bracket": dict(zip(C.BRACKET_LABELS, neg)),
        "instant_rate": {C.BRACKET_LABELS[i]: pos[i] / max(pos[i] + neg[i], 1)
                         for i in range(8)},
        "bands": {name: {
            "instant": {C.BRACKET_LABELS[i]: band_pos[i][name] for i in range(8)},
            "normal": {C.BRACKET_LABELS[i]: band_neg[i][name] for i in range(8)},
        } for _, _, name in BANDS},
        "move_buckets": MOVE_BUCKETS,
        "band_move": {
            C.BRACKET_LABELS[b]: {
                f"{band_name}|{bucket}": {
                    "instant": band_move_pos[b].get((band_name, bucket), 0),
                    "normal": band_move_neg[b].get((band_name, bucket), 0),
                }
                for (_, _, band_name) in BANDS for bucket in MOVE_BUCKETS
            }
            for b in range(8)
        },
    }
    path = f"{C.DATA_DIR}/instant_population_bands4.json"
    with open(path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"[instant-count] {games_parsed:,} games in {time.time()-t0:,.0f}s -> {path}",
          flush=True)
    print(json.dumps(out["instant_rate"], indent=2), flush=True)


def _band_of(clock: float, bands) -> str:
    for lo, hi, name in bands:
        if clock > lo and (hi is None or clock <= hi):
            return name
    return bands[-1][2]


def _move_bucket(mn: int, buckets: list) -> str:
    if mn <= 10:
        return "1-10"
    if mn <= 20:
        return "10-20"
    if mn <= 30:
        return "20-30"
    return "30+"


def _count_game(headers, movetext_lines, pos, neg, band_pos, band_neg,
                band_move_pos, band_move_neg, bands, move_buckets) -> None:
    tc = parse_time_control(headers.get("TimeControl", ""))
    if tc is None or tc[0] < C.MIN_BASE_CLOCK_S:
        return
    base_s, inc_s = tc
    try:
        white_elo = int(headers["WhiteElo"])
        black_elo = int(headers["BlackElo"])
    except (KeyError, ValueError):
        return
    wb, bb = bracket_index(white_elo), bracket_index(black_elo)
    if wb is None and bb is None:
        return
    if headers.get("Termination", "").strip().lower() in C.EXCLUDED_TERMINATIONS:
        return
    events = []
    for line in movetext_lines:
        events.extend(tokenize_movetext(line))
    sans = [v for k, v in events if k == "move"]
    clks = [v for k, v in events if k == "clk"]
    if not sans or len(sans) != len(clks):
        return
    if clks[0] < base_s * C.BERSERK_CLOCK_FRACTION or (
            len(clks) > 1 and clks[1] < base_s * C.BERSERK_CLOCK_FRACTION):
        return
    before = [float(base_s), float(base_s)]
    for ply, clk_after in enumerate(clks):
        side = ply % 2
        clock_before = before[side]
        think = clock_before - clk_after + inc_s
        before[side] = clk_after
        if think < -inc_s - C.NEGATIVE_TOLERANCE_S:
            return
        b = wb if side == 0 else bb
        if b is None:
            continue
        band = _band_of(clock_before, bands)
        mb = _move_bucket(ply // 2 + 1, move_buckets)
        key = (band, mb)
        if think < C.MIN_THINK_TIME_S:
            pos[b] += 1
            band_pos[b][band] += 1
            band_move_pos[b][key] = band_move_pos[b].get(key, 0) + 1
        else:
            neg[b] += 1
            band_neg[b][band] += 1
            band_move_neg[b][key] = band_move_neg[b].get(key, 0) + 1


LOWCLOCK_PARQUET = f"{C.DATA_DIR}/lowclock_negatives.parquet"
LOWCLOCK_TARGET_PER_BRACKET = 20_000
LOWCLOCK_MAX_CLOCK_S = 10.0
MIDNEG_PARQUET = f"{C.DATA_DIR}/midgame_negatives.parquet"
MIDNEG_TARGET_PER_BRACKET = 30_000
MIDNEG_MIN_MOVE = 10
MIDNEG_MIN_CLOCK_S = 10.0


def _negatives_stage(workers: int, out_path: str, row_filter, label: str) -> None:
    """Shared implementation for targeted negative sampling stages."""
    moves = pq.read_table(
        C.MOVES_PARQUET,
        columns=["game_id", "ply", "elo_bracket", "initial_clock_s",
                 "increment_s", "clock_remaining_s", "move_number"],
    ).to_pandas()
    moves = row_filter(moves)
    parts = []
    for b in C.BOT_BRACKET_INDICES:
        sub = moves[moves["elo_bracket"] == b]
        target = (MIDNEG_TARGET_PER_BRACKET if "midgame" in label
                  else LOWCLOCK_TARGET_PER_BRACKET)
        parts.append(sub.sample(min(len(sub), target), random_state=11))
    import pandas as pd
    sample = pd.concat(parts, ignore_index=True)
    print(f"[{label}] sampled {len(sample):,} negative rows", flush=True)
    wanted: dict[int, dict[int, tuple]] = {}
    for r in sample.itertuples(index=False):
        wanted.setdefault(r.game_id, {})[r.ply] = (
            r.elo_bracket, r.initial_clock_s, r.increment_s,
            r.clock_remaining_s, r.move_number, False)  # instant=False
    del moves, sample
    games = pq.read_table(C.GAMES_PARQUET, columns=["game_id", "movetext"]).to_pandas()
    tasks = [(g.game_id, g.movetext, wanted[g.game_id])
             for g in games.itertuples(index=False) if g.game_id in wanted]
    del games, wanted
    print(f"[{label}] replaying {len(tasks):,} games", flush=True)
    writer: pq.ParquetWriter | None = None
    total = 0
    t0 = time.time()
    with Pool(workers) as pool:
        for i in range(0, len(tasks), 2_000):
            buf: list[dict] = []
            for rows in pool.imap_unordered(_features_game, tasks[i:i + 2_000], chunksize=50):
                buf.extend(rows)
            if buf:
                if writer is None:
                    writer = pq.ParquetWriter(out_path, FEATURES_SCHEMA,
                                              compression="zstd")
                writer.write_table(pa.Table.from_pylist(buf, schema=FEATURES_SCHEMA))
                total += len(buf)
            print(f"[{label}] {min(i + 2_000, len(tasks)):,}/{len(tasks):,} "
                  f"({total:,} rows, {time.time()-t0:,.0f}s)", flush=True)
    if writer is not None:
        writer.close()
    print(f"[{label}] done: {total:,} rows -> {out_path}", flush=True)


def stage_lowclock(workers: int) -> None:
    """Targeted negative sample: normal (>=0.15s think) moves below 10s from
    Phase 3's moves.parquet, replayed for position features. The main
    extraction's 2/game negative cap starves low-clock negatives almost
    entirely, and the premove classifier needs them to learn the real
    low-clock instant rates."""
    _negatives_stage(workers, LOWCLOCK_PARQUET,
                     lambda m: m[m["clock_remaining_s"] < LOWCLOCK_MAX_CLOCK_S],
                     "lowclock")


def stage_midneg(workers: int) -> None:
    """Targeted negative sample: normal moves at move_number >= 10 with
    clock > 10s. The 2/game negative cap yields mostly OPENING negatives, so
    mid/late-game high-clock cells have almost no negatives in the sample —
    the premove classifier needs them to learn the real midgame rates."""
    _negatives_stage(
        workers, MIDNEG_PARQUET,
        lambda m: m[(m["move_number"] >= MIDNEG_MIN_MOVE)
                    & (m["clock_remaining_s"] > MIDNEG_MIN_CLOCK_S)],
        "midneg")


def stage_features(workers: int) -> None:
    """Replay the sampled games (movetext stored in instant_games.parquet by
    the parse stage) and attach position context to each row."""
    moves = pq.read_table(INSTANT_PARQUET).to_pandas()
    games = pq.read_table(INSTANT_GAMES_PARQUET).to_pandas()
    wanted_by_game: dict[int, dict[int, tuple]] = {}
    for r in moves.itertuples(index=False):
        wanted_by_game.setdefault(r.game_id, {})[r.ply] = (
            r.elo_bracket, r.initial_clock_s, r.increment_s,
            r.clock_remaining_s, r.move_number, r.instant)
    del moves
    tasks = [(g.game_id, g.movetext, wanted_by_game[g.game_id])
             for g in games.itertuples(index=False)
             if g.game_id in wanted_by_game]
    del games, wanted_by_game
    print(f"[instant-features] {len(tasks):,} games to replay", flush=True)
    writer: pq.ParquetWriter | None = None
    total = 0
    buf: list[dict] = []
    t0 = time.time()
    done = 0
    with Pool(workers) as pool:
        for i in range(0, len(tasks), 2_000):
            for rows in pool.imap_unordered(_features_game, tasks[i:i + 2_000], chunksize=50):
                buf.extend(rows)
            done += 2_000
            if buf:
                if writer is None:
                    writer = pq.ParquetWriter(INSTANT_FEATURES_PARQUET,
                                              FEATURES_SCHEMA, compression="zstd")
                writer.write_table(pa.Table.from_pylist(buf, schema=FEATURES_SCHEMA))
                total += len(buf)
                buf = []
            print(f"[instant-features] {min(done, len(tasks)):,}/{len(tasks):,} games, "
                  f"{total:,} rows ({time.time()-t0:,.0f}s)", flush=True)
    if writer is not None:
        writer.close()
    print(f"[instant-features] done: {total:,} rows", flush=True)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default="all",
                    choices=["all", "parse", "features", "count", "lowclock", "midneg"])
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 4) - 2))
    args = ap.parse_args()
    if args.stage in ("all", "parse"):
        stage_parse()
    if args.stage in ("all", "features"):
        stage_features(args.workers)
    if args.stage == "count":
        stage_count()
    if args.stage == "lowclock":
        stage_lowclock(args.workers)
    if args.stage == "midneg":
        stage_midneg(args.workers)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
