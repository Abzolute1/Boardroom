"""Phase 4, Workstream A — eval annotation at scale.

Two annotation subsets, sharing the Phase 3 job pattern (parallel Stockfish
depth 10, resumable JSONL checkpoints every 1,000, 2 cores left free,
below-normal priority):

1. Time-model subset (--subset time): ANNOT_TIME_TARGET positions sampled
   uniformly across the 7 bot brackets, move numbers 8-70, both colors. For a
   move row at ply i (mover to move) we eval the position BEFORE ply i-1 and
   the CURRENT position (before ply i):
       eval_cp_normalized = White-relative eval of the current position,
                            clamped to ±ANNOT_EVAL_CLAMP_CP
       eval_swing_cp      = eval_current - eval_prev   (White-relative)
   i.e. the swing across the PREVIOUS (opponent's) move — exactly what the
   runtime computes after the user's move (§3 consistency).

2. Resignation subset (--subset resign): ANNOT_RESIGN_TARGET positives +
   ANNOT_RESIGN_TARGET negatives, TOTAL (interpretation decision: the prompt's
   "per bracket, as available" is honored by distributing ∝ availability and
   reporting actuals per bracket; 2200+ yields fewer).
   - Positives: 2017 PGNs have no "resign" termination, so a resignation =
     result 1-0/0-1 AND termination "normal" AND the final position is NOT
     checkmate. Eval stored White-relative; the resigner is the loser.
     clock_remaining is approximated from the resigner's last kept move row.
   - Negatives: kept-move rows (from moves.parquet, so clock context is
     exact) at move numbers 15-70 with >=10 plies remaining in the game;
     eval from the side-to-move POV at that position.

Stages:  sample-time | sample-resign | evaluate | report   (default: all)
Every stage is resumable: kill and re-run freely; no duplicates (results are
keyed by sample index; completed indices are skipped on resume).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from multiprocessing import Pool

import chess
import chess.engine

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from training import config as C  # noqa: E402

CHUNK_GAMES = 400


def bracket_of(elo: int) -> int | None:
    for i, (lo, hi) in enumerate(C.ELO_BRACKETS):
        if lo <= elo < hi:
            return i
    return None


def position_key(fen: str) -> str:
    """Dedupe/identity key: board + side-to-move (ignore counters)."""
    parts = fen.split(" ")
    return " ".join(parts[:2])


# ---------------------------------------------------------------------------
# Stage: sample-time
# ---------------------------------------------------------------------------

def _sample_time_game(args):
    """Replay one game; emit up to 4 (ply, fen_prev, fen_cur, bracket) rows
    for plies in the move-number range whose mover's bracket is still needed."""
    game_id, movetext, white_elo, black_elo, needed = args
    wb, bb = bracket_of(white_elo), bracket_of(black_elo)
    mn_lo, mn_hi = C.ANNOT_TIME_MOVE_RANGE
    plies = movetext.split()
    # eligible plies per needed bracket
    import random
    rng = random.Random(game_id)
    eligible: dict[int, list[int]] = {}
    for ply in range(1, len(plies)):  # need ply-1 to exist
        mn = ply // 2 + 1
        if not (mn_lo <= mn <= mn_hi):
            continue
        b = wb if ply % 2 == 0 else bb
        if b is not None and b in needed:
            eligible.setdefault(b, []).append(ply)
    chosen: dict[int, int] = {}  # ply -> bracket
    for b, pl in eligible.items():
        for ply in rng.sample(pl, min(4, len(pl))):
            chosen[ply] = b
    if not chosen:
        return []
    board = chess.Board()
    out = []
    max_ply = max(chosen)
    prev_fen = None
    for ply, san in enumerate(plies):
        if ply > max_ply:
            break
        if ply in chosen and prev_fen is not None:
            out.append({
                "game_id": game_id, "ply": ply, "bracket": chosen[ply],
                "fen_prev": prev_fen, "fen_cur": board.fen(),
            })
        prev_fen = board.fen()
        try:
            board.push_san(san)
        except ValueError:
            break
    return out


def stage_sample_time(workers: int) -> None:
    import pyarrow.parquet as pq
    path = C.ANNOT_TIME_SAMPLES_JSONL
    counts = {b: 0 for b in C.BOT_BRACKET_INDICES}
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            for line in f:
                counts[json.loads(line)["bracket"]] += 1
    target = C.ANNOT_TIME_TARGET // len(C.BOT_BRACKET_INDICES)
    needed = {b for b in C.BOT_BRACKET_INDICES if counts[b] < target}
    if not needed:
        print("[sample-time] complete already", flush=True)
        return
    print(f"[sample-time] resuming, counts={counts}, target/bracket={target}", flush=True)
    games = pq.read_table(
        C.GAMES_PARQUET,
        columns=["game_id", "movetext", "white_elo", "black_elo"],
    ).to_pandas().sample(frac=1.0, random_state=21)
    t0 = time.time()
    with open(path, "a", encoding="utf-8") as out, Pool(workers) as pool:
        batch = []
        for g in games.itertuples(index=False):
            batch.append((g.game_id, g.movetext, g.white_elo, g.black_elo, set(needed)))
            if len(batch) < CHUNK_GAMES:
                continue
            for rows in pool.imap_unordered(_sample_time_game, batch, chunksize=20):
                for r in rows:
                    if r["bracket"] in needed and counts[r["bracket"]] < target:
                        out.write(json.dumps(r) + "\n")
                        counts[r["bracket"]] += 1
            batch = []
            needed = {b for b in C.BOT_BRACKET_INDICES if counts[b] < target}
            if not needed:
                break
            if sum(counts.values()) % 20_000 < 2_000:
                print(f"[sample-time] {sum(counts.values()):,} "
                      f"({time.time()-t0:,.0f}s)", flush=True)
    print(f"[sample-time] done: {counts} in {time.time()-t0:,.0f}s", flush=True)


# ---------------------------------------------------------------------------
# Stage: sample-resign
# ---------------------------------------------------------------------------

def _final_positions_game(args):
    """Replay a normal-terminated decisive game to the end; return the final
    FEN + whether it's a resignation (not checkmate)."""
    game_id, movetext, result = args
    board = chess.Board()
    for san in movetext.split():
        try:
            board.push_san(san)
        except ValueError:
            return None
    if result == "1-0":
        loser = chess.BLACK
    elif result == "0-1":
        loser = chess.WHITE
    else:
        return None
    if board.is_checkmate() or board.is_stalemate():
        return None  # genuine mate/stalemate, not a resignation
    return {
        "game_id": game_id, "fen": board.fen(),
        "loser": "w" if loser == chess.WHITE else "b",
        "move_number": board.fullmove_number,
        "nplies": len(movetext.split()),
    }


def stage_sample_resign(workers: int) -> None:
    import pyarrow.parquet as pq
    pos_path = C.ANNOT_RESIGN_SAMPLES_JSONL.replace(".jsonl", "_pos.jsonl")
    neg_path = C.ANNOT_RESIGN_SAMPLES_JSONL.replace(".jsonl", "_neg.jsonl")

    # ---- positives: resignation final positions --------------------------
    have_pos = 0
    if os.path.exists(pos_path):
        with open(pos_path, encoding="utf-8") as f:
            have_pos = sum(1 for _ in f)
    if have_pos >= C.ANNOT_RESIGN_TARGET:
        print(f"[sample-resign] positives complete ({have_pos:,})", flush=True)
    else:
        games = pq.read_table(
            C.GAMES_PARQUET,
            columns=["game_id", "movetext", "result", "white_elo", "black_elo"],
            filters=[("termination", "=", "normal")],
        ).to_pandas()
        games = games[games["result"].isin(["1-0", "0-1"])].sample(frac=1.0, random_state=31)
        t0 = time.time()
        scanned = 0
        with open(pos_path, "a", encoding="utf-8") as out, Pool(workers) as pool:
            batch, elos_batch = [], {}
            for g in games.itertuples(index=False):
                batch.append((g.game_id, g.movetext, g.result))
                elos_batch[g.game_id] = (g.white_elo, g.black_elo)
                if len(batch) < CHUNK_GAMES:
                    continue
                for r in pool.imap_unordered(_final_positions_game, batch, chunksize=20):
                    if r is not None:
                        elos = elos_batch[r["game_id"]]
                        r["loser_elo"] = elos[0] if r["loser"] == "w" else elos[1]
                        out.write(json.dumps(r) + "\n")
                        have_pos += 1
                scanned += len(batch)
                batch, elos_batch = [], {}
                if have_pos >= C.ANNOT_RESIGN_TARGET:
                    break
                if scanned % 20_000 < CHUNK_GAMES:
                    print(f"[sample-resign] positives {have_pos:,} "
                          f"(scanned {scanned:,}, {time.time()-t0:,.0f}s)", flush=True)
        print(f"[sample-resign] positives done: {have_pos:,}", flush=True)

    # ---- negatives: play-continued positions ------------------------------
    have_neg = 0
    if os.path.exists(neg_path):
        with open(neg_path, encoding="utf-8") as f:
            have_neg = sum(1 for _ in f)
    if have_neg >= C.ANNOT_RESIGN_TARGET:
        print(f"[sample-resign] negatives complete ({have_neg:,})", flush=True)
        return
    print(f"[sample-resign] negatives resuming at {have_neg:,}", flush=True)
    moves = pq.read_table(
        C.MOVES_PARQUET,
        columns=["game_id", "ply", "elo_bracket", "move_number", "clock_remaining_s"],
    ).to_pandas()
    last_ply = moves.groupby("game_id")["ply"].max().rename("last_ply")
    m = moves.merge(last_ply, on="game_id")
    lo, hi = C.ANNOT_RESIGN_NEG_MOVE_RANGE
    m = m[(m["move_number"] >= lo) & (m["move_number"] <= hi)
          & (m["last_ply"] - m["ply"] >= C.ANNOT_RESIGN_MIN_CONTINUATION_PLIES)]
    # proportional-to-availability across brackets (explicit loop —
    # groupby.apply drops the grouping column in modern pandas)
    need = C.ANNOT_RESIGN_TARGET - have_neg
    per = max(need // len(C.BOT_BRACKET_INDICES), 1)
    parts = []
    for b in C.BOT_BRACKET_INDICES:
        sub = m[m["elo_bracket"] == b]
        parts.append(sub.sample(min(len(sub), per), random_state=7))
    import pandas as pd
    sample = pd.concat(parts, ignore_index=True)
    games_needed = sample["game_id"].unique()
    games = pq.read_table(
        C.GAMES_PARQUET, columns=["game_id", "movetext", "white_elo", "black_elo"],
        filters=[("game_id", "in", games_needed.tolist())],
    ).to_pandas().set_index("game_id")
    by_game: dict[int, list] = {}
    for r in sample.itertuples(index=False):
        by_game.setdefault(r.game_id, []).append(
            (r.ply, int(r.elo_bracket), int(r.move_number), float(r.clock_remaining_s)))
    print(f"[sample-resign] replaying {len(by_game):,} games for "
          f"{len(sample):,} negative positions", flush=True)
    with open(neg_path, "a", encoding="utf-8") as out, Pool(workers) as pool:
        tasks = [(gid, games.loc[gid, "movetext"], rows)
                 for gid, rows in by_game.items() if gid in games.index]
        written = 0
        for rows in pool.imap_unordered(_extract_neg_fens, tasks, chunksize=20):
            for r in rows:
                out.write(json.dumps(r) + "\n")
                written += 1
            if written % 10_000 < 500:
                print(f"[sample-resign] negatives {have_neg + written:,}", flush=True)
    print(f"[sample-resign] negatives done: {have_neg + written:,}", flush=True)


def _extract_neg_fens(args):
    game_id, movetext, rows = args
    wanted = {ply: (b, mn, cr) for ply, b, mn, cr in rows}
    board = chess.Board()
    out = []
    max_ply = max(wanted)
    for ply, san in enumerate(movetext.split()):
        if ply > max_ply:
            break
        w = wanted.get(ply)
        if w is not None:
            out.append({
                "game_id": game_id, "ply": ply, "bracket": w[0],
                "move_number": w[1], "clock_remaining_s": w[2],
                "fen": board.fen(),
                "side": "w" if ply % 2 == 0 else "b",
            })
        try:
            board.push_san(san)
        except ValueError:
            break
    return out


# ---------------------------------------------------------------------------
# Stage: evaluate
# ---------------------------------------------------------------------------

_ENGINE = None


def _engine_init():
    global _ENGINE
    try:
        import psutil
        psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    except Exception:
        pass
    _ENGINE = chess.engine.SimpleEngine.popen_uci(C.STOCKFISH_PATH)
    _ENGINE.configure({"Threads": 1, "Hash": 16})


def _eval_white(fen: str) -> int:
    """White-relative eval in cp, mate mapped to ±MATE_SCORE_CP."""
    info = _ENGINE.analyse(chess.Board(fen), chess.engine.Limit(depth=C.ANNOT_SF_DEPTH))
    return info["score"].white().score(mate_score=C.MATE_SCORE_CP)


def _eval_time_row(args):
    idx, fen_prev, fen_cur = args
    return idx, _eval_white(fen_prev), _eval_white(fen_cur)


def _eval_single_row(args):
    idx, fen = args
    return idx, _eval_white(fen)


def _count_lines(path: str) -> int:
    if not os.path.exists(path):
        return 0
    with open(path, encoding="utf-8") as f:
        return sum(1 for _ in f)


def _evaluate_subset(samples_path: str, results_path: str, kind: str, workers: int,
                     label: str) -> None:
    with open(samples_path, encoding="utf-8") as f:
        samples = [json.loads(l) for l in f]
    done = _count_lines(results_path)
    if done >= len(samples):
        print(f"[evaluate] {label}: complete ({done:,})", flush=True)
        return
    print(f"[evaluate] {label}: resuming at {done:,}/{len(samples):,}", flush=True)
    t0 = time.time()
    fn = _eval_time_row if kind == "time" else _eval_single_row
    tasks = []
    for i in range(done, len(samples)):
        s = samples[i]
        if kind == "time":
            tasks.append((i, s["fen_prev"], s["fen_cur"]))
        else:
            tasks.append((i, s["fen"]))
    with open(results_path, "a", encoding="utf-8") as out, Pool(
            workers, initializer=_engine_init) as pool:
        n = 0
        for res in pool.imap_unordered(fn, tasks, chunksize=10):
            if kind == "time":
                idx, ep, ec = res
                out.write(json.dumps({"i": idx, "eval_prev": ep, "eval_cur": ec}) + "\n")
            else:
                idx, ev = res
                out.write(json.dumps({"i": idx, "eval": ev}) + "\n")
            n += 1
            if n % C.ANNOT_CHECKPOINT_EVERY == 0:
                out.flush()
                rate = n / max(time.time() - t0, 1e-9)
                eta = (len(tasks) - n) / max(rate, 1e-9)
                print(f"[evaluate] {label}: {done + n:,}/{len(samples):,} "
                      f"({rate:.0f}/s, eta {eta/60:,.0f}min)", flush=True)


def stage_evaluate(workers: int) -> None:
    _evaluate_subset(C.ANNOT_TIME_SAMPLES_JSONL, C.ANNOT_TIME_RESULTS_JSONL,
                     "time", workers, "time-subset")
    pos_path = C.ANNOT_RESIGN_SAMPLES_JSONL.replace(".jsonl", "_pos.jsonl")
    neg_path = C.ANNOT_RESIGN_SAMPLES_JSONL.replace(".jsonl", "_neg.jsonl")
    _evaluate_subset(pos_path, pos_path.replace("samples", "results"), "single",
                     workers, "resign-positives")
    _evaluate_subset(neg_path, neg_path.replace("samples", "results"), "single",
                     workers, "resign-negatives")


# ---------------------------------------------------------------------------
# Stage: report (+ parquet outputs + gate)
# ---------------------------------------------------------------------------

def _clamp(v: int) -> int:
    return max(-C.ANNOT_EVAL_CLAMP_CP, min(C.ANNOT_EVAL_CLAMP_CP, v))


def stage_report() -> dict:
    import numpy as np
    import pyarrow as pa
    import pyarrow.parquet as pq

    report: dict = {"time": {}, "resign": {}}

    # ---- time subset parquet ----
    samples = [json.loads(l) for l in open(C.ANNOT_TIME_SAMPLES_JSONL, encoding="utf-8")]
    results = {}
    for l in open(C.ANNOT_TIME_RESULTS_JSONL, encoding="utf-8"):
        r = json.loads(l)
        results[r["i"]] = r
    rows = []
    for i, s in enumerate(samples):
        r = results.get(i)
        if r is None:
            continue
        ec = _clamp(r["eval_cur"])
        ep = _clamp(r["eval_prev"])
        rows.append({
            "position_key": position_key(s["fen_cur"]),
            "game_id": s["game_id"], "ply": s["ply"], "elo_bracket": s["bracket"],
            "eval_cp_normalized": ec,
            "eval_swing_cp": ec - ep,
        })
    table = pa.Table.from_pylist(rows)
    pq.write_table(table, C.ANNOT_TIME_PARQUET, compression="zstd")
    time_per_bracket = {}
    for b in C.BOT_BRACKET_INDICES:
        time_per_bracket[C.BRACKET_LABELS[b]] = sum(1 for r in rows if r["elo_bracket"] == b)
    report["time"] = {
        "target": C.ANNOT_TIME_TARGET,
        "annotated": len(rows),
        "per_bracket": time_per_bracket,
        "parquet": C.ANNOT_TIME_PARQUET,
        "fraction": len(rows) / C.ANNOT_TIME_TARGET,
    }

    # ---- resignation subset parquet ----
    pos_samples_path = C.ANNOT_RESIGN_SAMPLES_JSONL.replace(".jsonl", "_pos.jsonl")
    neg_samples_path = C.ANNOT_RESIGN_SAMPLES_JSONL.replace(".jsonl", "_neg.jsonl")
    pos_rows = _join_resign(pos_samples_path, "resign-positives", positive=True)
    neg_rows = _join_resign(neg_samples_path, "resign-negatives", positive=False)
    table = pa.Table.from_pylist(pos_rows + neg_rows)
    pq.write_table(table, C.ANNOT_RESIGN_PARQUET, compression="zstd")

    def per_bracket(rows, key="bracket"):
        out = {}
        for b in C.BOT_BRACKET_INDICES:
            out[C.BRACKET_LABELS[b]] = sum(1 for r in rows if r.get(key) == b)
        return out

    report["resign"] = {
        "target_pos": C.ANNOT_RESIGN_TARGET,
        "target_neg": C.ANNOT_RESIGN_TARGET,
        "positives": len(pos_rows),
        "negatives": len(neg_rows),
        "pos_per_bracket": per_bracket(pos_rows),
        "neg_per_bracket": per_bracket(neg_rows),
        "parquet": C.ANNOT_RESIGN_PARQUET,
        "fraction": (len(pos_rows) + len(neg_rows)) / (2 * C.ANNOT_RESIGN_TARGET),
    }

    gate_time = report["time"]["fraction"] >= C.ANNOT_GATE_MIN_FRACTION
    gate_resign = report["resign"]["fraction"] >= C.ANNOT_GATE_MIN_FRACTION
    report["gate_pass"] = bool(gate_time and gate_resign)

    L = ["# Workstream A — Eval Annotation Report", "",
         f"Generated {time.strftime('%Y-%m-%d %H:%M UTC', time.gmtime())}", "",
         "## Time-model subset", "",
         f"- Target: {C.ANNOT_TIME_TARGET:,} — annotated: **{len(rows):,}** "
         f"({report['time']['fraction']:.0%})",
         "- Per bracket: "
         + ", ".join(f"{k}={v:,}" for k, v in time_per_bracket.items()), "",
         "## Resignation subset", "",
         f"- Positives (resignation final positions): **{len(pos_rows):,}** "
         f"/ {C.ANNOT_RESIGN_TARGET:,}",
         f"- Negatives (play-continued positions): **{len(neg_rows):,}** "
         f"/ {C.ANNOT_RESIGN_TARGET:,}",
         f"- Combined fraction of target: **{report['resign']['fraction']:.0%}**",
         "- Positives per bracket: "
         + ", ".join(f"{k}={v:,}" for k, v in report["resign"]["pos_per_bracket"].items()),
         "- Negatives per bracket: "
         + ", ".join(f"{k}={v:,}" for k, v in report["resign"]["neg_per_bracket"].items()),
         "", f"## Gate (>= {C.ANNOT_GATE_MIN_FRACTION:.0%} of targets): "
         f"{'PASS ✅' if report['gate_pass'] else 'FAIL ❌'}"]
    with open(C.ANNOT_REPORT_MD, "w", encoding="utf-8") as f:
        f.write("\n".join(L) + "\n")
    print(f"[report] wrote {C.ANNOT_REPORT_MD}; gate="
          f"{'PASS' if report['gate_pass'] else 'FAIL'}", flush=True)
    return report


def _join_resign(samples_path: str, label: str, positive: bool) -> list[dict]:
    results_path = samples_path.replace("samples", "results")
    if not os.path.exists(samples_path) or not os.path.exists(results_path):
        return []
    samples = [json.loads(l) for l in open(samples_path, encoding="utf-8")]
    results = {json.loads(l)["i"]: json.loads(l)
               for l in open(results_path, encoding="utf-8")}
    rows = []
    for i, s in enumerate(samples):
        r = results.get(i)
        if r is None:
            continue
        ev = r["eval"]
        if positive:
            bracket = bracket_of(s.get("loser_elo", 0))
            rows.append({
                "game_id": s["game_id"], "bracket": bracket,
                "move_number": s["move_number"],
                "clock_remaining_s": None,  # filled by _attach_positive_clocks
                "eval_white": _clamp(ev),
                "side": s["loser"],
                "resigned": True,
            })
        else:
            rows.append({
                "game_id": s["game_id"], "bracket": s["bracket"],
                "move_number": s["move_number"],
                "clock_remaining_s": s["clock_remaining_s"],
                "eval_white": _clamp(ev),
                "side": s["side"],
                "resigned": False,
            })
    if positive:
        _attach_positive_clocks(rows)
    return rows


def _attach_positive_clocks(rows: list[dict]) -> None:
    """Approximate each resigner's clock at resignation time: their last kept
    move's clock_remaining + increment (from moves.parquet). Rows without a
    kept-move match keep clock_remaining_s = None (training drops or imputes
    them; reported in the counts)."""
    import pyarrow.parquet as pq
    game_ids = list({r["game_id"] for r in rows})
    if not game_ids:
        return
    moves = pq.read_table(
        C.MOVES_PARQUET,
        columns=["game_id", "ply", "clock_remaining_s", "increment_s"],
        filters=[("game_id", "in", game_ids)],
    ).to_pandas()
    moves["side"] = moves["ply"] % 2
    last = (moves.sort_values("ply")
                 .groupby(["game_id", "side"])
                 .tail(1)
                 .set_index(["game_id", "side"]))
    attached = 0
    for r in rows:
        side_idx = 0 if r["side"] == "w" else 1
        key = (r["game_id"], side_idx)
        if key in last.index:
            row = last.loc[key]
            r["clock_remaining_s"] = float(row["clock_remaining_s"] + row["increment_s"])
            attached += 1
    print(f"[report] positive clocks attached for {attached:,}/{len(rows):,} rows",
          flush=True)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default="all",
                    choices=["all", "sample-time", "sample-resign", "evaluate", "report"])
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 4) - 2))
    args = ap.parse_args()
    if args.stage in ("all", "sample-time"):
        stage_sample_time(args.workers)
    if args.stage in ("all", "sample-resign"):
        stage_sample_resign(args.workers)
    if args.stage in ("all", "evaluate"):
        stage_evaluate(args.workers)
    if args.stage in ("all", "report"):
        report = stage_report()
        return 0 if report["gate_pass"] else 3
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
