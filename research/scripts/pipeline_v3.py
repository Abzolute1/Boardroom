"""Phase v3 Workstream A — checkpointed Lichess parse on the modern month.

Same blueprint as pipeline.py (same filters, same movetext retention, same
moves/games schemas) with four v3 deltas mandated by the retrain prompt (§2):

1. 10x stop targets: >= 20M kept moves per bot-relevant bracket
   (config_v3.STOP_MOVES_PER_BRACKET).
2. Checkpointed/resumable parse: every CHECKPOINT_EVERY_GAMES a marker
   (decompressed byte offset + all counters + segment index) is written to
   config_v3.PARSE_MARKER. On restart the script restores counters from the
   marker, re-decompresses and skips exactly to the marked offset (cheap:
   decompression only, no re-parsing), and continues writing the NEXT parquet
   segment; the in-flight segment at kill time is discarded and rewritten.
3. Bonus identity extraction (cheap, for the pending tilt phase):
   users.parquet {game_id, white_user, black_user, utc_datetime}.
   LOCAL ONLY — must never be copied into research/ or any public location.
4. Clock-resolution + Termination-value probes (modern exports may differ
   from 2017; reported in dataset_report_v3.json).

Multiple consecutive months: archives listed in --archives order are parsed
back-to-back into the same dataset until every bot bracket is full.

Usage:
  python training/pipeline_v3.py                # parse (auto-resumes)
  python training/pipeline_v3.py --merge-only   # merge segments, report, gate
"""

from __future__ import annotations

import argparse
import collections
import io
import json
import os
import re
import sys
import time

import pyarrow as pa
import pyarrow.parquet as pq
import zstandard as zstd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from training import config_v3 as C  # noqa: E402
from training.pipeline import (  # noqa: E402  (same blueprint, reused verbatim)
    MOVES_SCHEMA, GAMES_SCHEMA, parse_time_control, bracket_index,
    tokenize_movetext,
)

USERS_SCHEMA = pa.schema([
    ("game_id", pa.int64()),
    ("white_user", pa.string()),
    ("black_user", pa.string()),
    ("utc_datetime", pa.string()),
])

CLK_SECONDS_RE = re.compile(r"\[%clk \d+:\d+:(\d+(?:\.(\d+))?)\]")


class PipelineV3:
    """Streaming parse state; serializable to/from the checkpoint marker."""

    def __init__(self):
        self.games_parsed = 0
        self.moves_kept = 0
        self.drops = {
            "no_or_bad_timecontrol": 0,
            "missing_elo": 0,
            "elo_out_of_range": 0,
            "excluded_termination": 0,
            "berserk": 0,
            "incomplete_clocks": 0,
            "inconsistent_clocks": 0,
        }
        self.moves_dropped_premove = 0
        self.bracket_moves = [0] * len(C.ELO_BRACKETS)
        self.bracket_games = [0] * len(C.ELO_BRACKETS)
        self.bracket_flags = [0] * len(C.ELO_BRACKETS)
        # instant-move (premove) counters: per bracket x clock band (report §2)
        self.instant_counts: dict[str, int] = collections.Counter()
        # clk seconds-token decimal-digit histogram: "0","1","2","3+"
        self.clk_decimals: dict[str, int] = collections.Counter()
        self.clk_values_total = 0
        # Termination header values over ALL parsed games (§3 verification)
        self.terminations: dict[str, int] = collections.Counter()
        self._game_id = 0
        self._moves_buf: list[dict] = []
        self._games_buf: list[dict] = []
        self._users_buf: list[dict] = []
        self._t0 = time.time()

    # -- (de)serialization for the checkpoint marker -------------------------
    def state_dict(self) -> dict:
        return {
            "games_parsed": self.games_parsed,
            "moves_kept": self.moves_kept,
            "drops": self.drops,
            "moves_dropped_premove": self.moves_dropped_premove,
            "bracket_moves": self.bracket_moves,
            "bracket_games": self.bracket_games,
            "bracket_flags": self.bracket_flags,
            "instant_counts": dict(self.instant_counts),
            "clk_decimals": dict(self.clk_decimals),
            "clk_values_total": self.clk_values_total,
            "terminations": dict(self.terminations),
            "game_id": self._game_id,
        }

    def load_state(self, d: dict) -> None:
        self.games_parsed = d["games_parsed"]
        self.moves_kept = d["moves_kept"]
        self.drops.update(d["drops"])
        self.moves_dropped_premove = d["moves_dropped_premove"]
        self.bracket_moves = d["bracket_moves"]
        self.bracket_games = d["bracket_games"]
        self.bracket_flags = d["bracket_flags"]
        self.instant_counts = collections.Counter(d["instant_counts"])
        self.clk_decimals = collections.Counter(d["clk_decimals"])
        self.clk_values_total = d["clk_values_total"]
        self.terminations = collections.Counter(d["terminations"])
        self._game_id = d["game_id"]

    # -- per-game handling (same filters as pipeline.py) ----------------------
    def process_game(self, headers: dict[str, str], movetext_lines: list[str]) -> None:
        self.games_parsed += 1
        self.terminations[headers.get("Termination", "").strip().lower() or "?"] += 1
        tc = parse_time_control(headers.get("TimeControl", ""))
        if tc is None or tc[0] < C.MIN_BASE_CLOCK_S:
            self.drops["no_or_bad_timecontrol"] += 1
            return
        base_s, inc_s = tc
        try:
            white_elo = int(headers["WhiteElo"])
            black_elo = int(headers["BlackElo"])
        except (KeyError, ValueError):
            self.drops["missing_elo"] += 1
            return
        wb, bb = bracket_index(white_elo), bracket_index(black_elo)
        if wb is None and bb is None:
            self.drops["elo_out_of_range"] += 1
            return
        termination = headers.get("Termination", "").strip().lower()
        if termination in C.EXCLUDED_TERMINATIONS:
            self.drops["excluded_termination"] += 1
            return

        events = []
        for line in movetext_lines:
            events.extend(tokenize_movetext(line))
            for m in CLK_SECONDS_RE.finditer(line):
                frac = m.group(2)
                nd = len(frac) if frac else 0
                self.clk_decimals[str(min(nd, 3)) + ("+" if nd >= 3 else "")] += 1
                self.clk_values_total += 1
        sans = [v for k, v in events if k == "move"]
        clks = [v for k, v in events if k == "clk"]
        if not sans or len(sans) != len(clks):
            self.drops["incomplete_clocks"] += 1
            return

        if clks[0] < base_s * C.BERSERK_CLOCK_FRACTION or (
                len(clks) > 1 and clks[1] < base_s * C.BERSERK_CLOCK_FRACTION):
            self.drops["berserk"] += 1
            return

        kept_moves = []
        kept_brackets: list[int] = []
        premoves_here = 0
        before = [float(base_s), float(base_s)]
        inconsistent = False
        for ply, clk_after in enumerate(clks):
            side = ply % 2
            clock_before = before[side]
            think = clock_before - clk_after + inc_s
            before[side] = clk_after
            if think < -inc_s - C.NEGATIVE_TOLERANCE_S:
                inconsistent = True
                break
            if think < C.MIN_THINK_TIME_S:
                premoves_here += 1
                mover_bracket = wb if side == 0 else bb
                if mover_bracket is not None:
                    for lo, hi, name in C.CLOCK_BANDS:
                        if clock_before > lo and (hi is None or clock_before <= hi):
                            self.instant_counts[f"{mover_bracket}|{name}"] += 1
                            break
            else:
                mover_bracket = wb if side == 0 else bb
                if mover_bracket is not None:
                    kept_moves.append({
                        "game_id": self._game_id,
                        "ply": ply,
                        "elo_bracket": mover_bracket,
                        "initial_clock_s": base_s,
                        "increment_s": inc_s,
                        "clock_remaining_s": clock_before,
                        "move_number": ply // 2 + 1,
                        "think_time_s": think,
                    })
                    kept_brackets.append(mover_bracket)
        if inconsistent:
            self.drops["inconsistent_clocks"] += 1
            return
        self.moves_dropped_premove += premoves_here
        for b in kept_brackets:
            self.bracket_moves[b] += 1
        if not kept_moves:
            self.drops["incomplete_clocks"] += 1
            return

        result = headers.get("Result", "*")
        for b in (wb, bb):
            if b is not None:
                self.bracket_games[b] += 1
        if termination == "time forfeit" and result in ("1-0", "0-1"):
            loser_bracket = bb if result == "1-0" else wb
            if loser_bracket is not None:
                self.bracket_flags[loser_bracket] += 1

        self._games_buf.append({
            "game_id": self._game_id,
            "movetext": " ".join(sans),
            "result": result,
            "termination": termination,
            "white_elo": white_elo,
            "black_elo": black_elo,
            "initial_clock_s": base_s,
            "increment_s": inc_s,
        })
        self._users_buf.append({
            "game_id": self._game_id,
            "white_user": headers.get("White", ""),
            "black_user": headers.get("Black", ""),
            "utc_datetime": (headers.get("UTCDate", "") + " " +
                             headers.get("UTCTime", "")).strip(),
        })
        self._moves_buf.extend(kept_moves)
        self.moves_kept += len(kept_moves)
        self._game_id += 1

    def brackets_full(self) -> bool:
        return all(self.bracket_moves[i] >= C.STOP_MOVES_PER_BRACKET
                   for i in C.BOT_BRACKET_INDICES)


# --------------------------------------------------------------------------
# Checkpointed segment writers
# --------------------------------------------------------------------------

class SegmentWriters:
    """One parquet segment per checkpoint interval; in-flight segment is
    disposable (deleted and rewritten on resume)."""

    def __init__(self, seg_idx: int):
        os.makedirs(C.SEGMENTS_DIR, exist_ok=True)
        self.seg_idx = seg_idx
        self._open(seg_idx)

    def _open(self, idx: int) -> None:
        self.moves = pq.ParquetWriter(
            f"{C.SEGMENTS_DIR}/moves_seg{idx:04d}.parquet", MOVES_SCHEMA,
            compression="zstd")
        self.games = pq.ParquetWriter(
            f"{C.SEGMENTS_DIR}/games_seg{idx:04d}.parquet", GAMES_SCHEMA,
            compression="zstd")
        self.users = pq.ParquetWriter(
            f"{C.SEGMENTS_DIR}/users_seg{idx:04d}.parquet", USERS_SCHEMA,
            compression="zstd")

    def flush(self, pipe: PipelineV3) -> None:
        if pipe._moves_buf:
            self.moves.write_table(
                pa.Table.from_pylist(pipe._moves_buf, schema=MOVES_SCHEMA))
            pipe._moves_buf = []
        if pipe._games_buf:
            self.games.write_table(
                pa.Table.from_pylist(pipe._games_buf, schema=GAMES_SCHEMA))
            pipe._games_buf = []
        if pipe._users_buf:
            self.users.write_table(
                pa.Table.from_pylist(pipe._users_buf, schema=USERS_SCHEMA))
            pipe._users_buf = []

    def rotate(self, pipe: PipelineV3) -> None:
        self.flush(pipe)
        self.close()
        self.seg_idx += 1
        self._open(self.seg_idx)

    def close(self) -> None:
        for w in (self.moves, self.games, self.users):
            w.close()


def write_marker(archive_idx: int, offset: int, seg_idx: int, pipe: PipelineV3) -> None:
    os.makedirs(os.path.dirname(C.PARSE_MARKER), exist_ok=True)
    tmp = C.PARSE_MARKER + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump({
            "archive_idx": archive_idx,
            "decompressed_offset": offset,
            "seg_idx": seg_idx,
            "state": pipe.state_dict(),
            "written_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        }, f)
    os.replace(tmp, C.PARSE_MARKER)


def read_marker() -> dict | None:
    if not os.path.exists(C.PARSE_MARKER):
        return None
    with open(C.PARSE_MARKER, encoding="utf-8") as f:
        return json.load(f)


def parse_archive(path: str, pipe: PipelineV3, writers: SegmentWriters,
                  skip_bytes: int = 0) -> int:
    """Stream-decompress + parse from `skip_bytes` (decompressed offset).
    Returns the decompressed offset where parsing stopped."""
    dctx = zstd.ZstdDecompressor(max_window_size=2**31)
    headers: dict[str, str] = {}
    movetext: list[str] = []
    offset = 0
    with open(path, "rb") as fh:
        raw = dctx.stream_reader(fh)
        buf = io.BufferedReader(raw, buffer_size=1 << 20)
        if skip_bytes:
            remaining = skip_bytes
            while remaining > 0:
                chunk = buf.read(min(remaining, 1 << 23))
                if not chunk:
                    raise RuntimeError("archive shorter than checkpoint offset")
                remaining -= len(chunk)
            offset = skip_bytes
            print(f"[resume] skipped to decompressed offset {offset:,}", flush=True)
        since_ckpt = 0
        while True:
            line_b = buf.readline()
            if not line_b:
                break
            offset += len(line_b)
            line = line_b.decode("utf-8", errors="replace").rstrip("\n")
            if not line:
                if movetext:
                    pipe.process_game(headers, movetext)
                    headers, movetext = {}, []
                    since_ckpt += 1
                continue
            if line.startswith("["):
                if movetext:
                    pipe.process_game(headers, movetext)
                    headers, movetext = {}, []
                    since_ckpt += 1
                m = re.match(r'\[(\w+) "(.*)"\]$', line)
                if m:
                    headers[m.group(1)] = m.group(2)
            else:
                movetext.append(line)
            if pipe.games_parsed and pipe.games_parsed % C.PROGRESS_EVERY_GAMES == 0 and since_ckpt:
                _progress(pipe)
            if since_ckpt >= C.CHECKPOINT_EVERY_GAMES:
                writers.rotate(pipe)
                write_marker(CURRENT_ARCHIVE_IDX, offset, writers.seg_idx, pipe)
                print(f"[ckpt] offset={offset:,} seg={writers.seg_idx} "
                      f"games={pipe.games_parsed:,}", flush=True)
                since_ckpt = 0
            if pipe.brackets_full():
                break
        if movetext and not pipe.brackets_full():
            pipe.process_game(headers, movetext)
    return offset


CURRENT_ARCHIVE_IDX = 0  # module-level so parse_archive can mark it


def _progress(pipe: PipelineV3) -> None:
    el = time.time() - pipe._t0
    rate = pipe.games_parsed / max(el, 1e-9)
    print(f"[parse] {pipe.games_parsed:,} games ({rate:,.0f}/s), "
          f"{pipe.moves_kept:,} moves kept, brackets="
          f"{ {C.BRACKET_LABELS[i]: pipe.bracket_moves[i] for i in range(8)} }",
          flush=True)


# --------------------------------------------------------------------------
# Merge + report + gate
# --------------------------------------------------------------------------

def merge_segments() -> None:
    """Concatenate segment parquets into the final v3 parquets, then remove
    the segments."""
    for kind, schema in (("moves", MOVES_SCHEMA), ("games", GAMES_SCHEMA),
                         ("users", USERS_SCHEMA)):
        segs = sorted(f for f in os.listdir(C.SEGMENTS_DIR)
                      if f.startswith(f"{kind}_seg") and f.endswith(".parquet"))
        if not segs:
            raise RuntimeError(f"no {kind} segments found")
        dest = {"moves": C.MOVES_PARQUET, "games": C.GAMES_PARQUET,
                "users": C.USERS_PARQUET}[kind]
        with pq.ParquetWriter(dest, schema, compression="zstd") as out:
            for s in segs:
                out.write_table(pq.read_table(os.path.join(C.SEGMENTS_DIR, s)))
        print(f"[merge] {kind}: {len(segs)} segments -> {dest}", flush=True)
    import shutil
    shutil.rmtree(C.SEGMENTS_DIR)


def build_report(pipe: PipelineV3, archives: list[str], stopped_early: bool) -> dict:
    games = max(pipe.games_parsed, 1)
    per_bracket = {}
    for i, label in enumerate(C.BRACKET_LABELS):
        per_bracket[label] = {
            "moves": pipe.bracket_moves[i],
            "games": pipe.bracket_games[i],
            "flag_rate": (pipe.bracket_flags[i] / pipe.bracket_games[i])
            if pipe.bracket_games[i] else None,
        }
    # clock resolution: decimal-digit histogram of [%clk] seconds tokens
    dec = pipe.clk_decimals
    frac_1dp = dec.get("1", 0) / max(pipe.clk_values_total, 1)
    frac_2dp = dec.get("2", 0) / max(pipe.clk_values_total, 1)
    frac_3dp = dec.get("3+", 0) / max(pipe.clk_values_total, 1)
    if frac_3dp > 0.01:
        resolution = "0.001s (millisecond)"
    elif frac_2dp > 0.01:
        resolution = "0.01s (centisecond)"
    elif frac_1dp > 0.01:
        resolution = "0.1s (decisecond)"
    else:
        resolution = "1s (integer)"
    instant_rates = {}
    for key, n in pipe.instant_counts.items():
        b, band = key.split("|")
        label = C.BRACKET_LABELS[int(b)]
        instant_rates.setdefault(label, {})[band] = n
    return {
        "source": {"months": archives,
                   "compressed_bytes": C.LICHESS_EXPECTED_BYTES},
        "stopped_early_all_brackets_full": stopped_early,
        "games_parsed": pipe.games_parsed,
        "games_kept": pipe._game_id,
        "moves_kept": pipe.moves_kept,
        "moves_dropped_premove": pipe.moves_dropped_premove,
        "drop_counts": pipe.drops,
        "drop_rates": {k: v / games for k, v in pipe.drops.items()},
        "per_bracket": per_bracket,
        "clock_resolution": {
            "verdict": resolution,
            "decimal_digit_histogram": dict(dec),
            "clk_values_seen": pipe.clk_values_total,
        },
        "termination_values": dict(pipe.terminations.most_common()),
        "instant_move_counts_by_bracket_band": instant_rates,
    }


def self_validate(report: dict) -> bool:
    """§2 gate: every bot bracket >= 20M AND no filter dropped >40%."""
    ok = True
    for i in C.BOT_BRACKET_INDICES:
        label = C.BRACKET_LABELS[i]
        n = report["per_bracket"][label]["moves"]
        if n < C.TARGET_MOVES_PER_BRACKET:
            print(f"[gate] FAIL: bracket {label} has {n:,} < "
                  f"{C.TARGET_MOVES_PER_BRACKET:,}", flush=True)
            ok = False
    for k, rate in report["drop_rates"].items():
        if rate > C.MAX_FILTER_DROP_RATE:
            print(f"[gate] FAIL: filter {k} dropped {rate:.1%} > "
                  f"{C.MAX_FILTER_DROP_RATE:.0%}", flush=True)
            ok = False
    if ok:
        print("[gate] PASS: all bot brackets >= 20M, all drop rates <= 40%",
              flush=True)
    return ok


def main() -> int:
    global CURRENT_ARCHIVE_IDX
    ap = argparse.ArgumentParser()
    ap.add_argument("--merge-only", action="store_true",
                    help="skip parsing; merge segments, report, gate")
    ap.add_argument("--archives", nargs="*", default=None,
                    help="archive paths in parse order (default: config paths "
                         "that exist)")
    args = ap.parse_args()

    if args.merge_only:
        marker = read_marker()
        if marker is None:
            print("no marker; nothing to merge", file=sys.stderr)
            return 2
        if marker["decompressed_offset"] != -1:
            print("parse not complete; refusing to merge partial segments",
                  file=sys.stderr)
            return 2
        pipe = PipelineV3()
        pipe.load_state(marker["state"])
        merge_segments()
        report = build_report(pipe, [C.LICHESS_MONTH], pipe.brackets_full())
        os.makedirs("training/output", exist_ok=True)
        with open(C.DATASET_REPORT_JSON, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2)
        print(f"[report] wrote {C.DATASET_REPORT_JSON}", flush=True)
        return 0 if self_validate(report) else 3

    archives = args.archives or [p for p in (C.ARCHIVE_PATH, C.ARCHIVE_PREV_PATH)
                                 if os.path.exists(p)]
    if not archives:
        print("no archive found", file=sys.stderr)
        return 2

    pipe = PipelineV3()
    marker = read_marker()
    start_idx, start_offset, seg_idx = 0, 0, 0
    if marker:
        if marker["decompressed_offset"] == -1:
            print("parse already complete (marker offset=-1); use --merge-only",
                  file=sys.stderr)
            return 2
        pipe.load_state(marker["state"])
        start_idx = marker["archive_idx"]
        start_offset = marker["decompressed_offset"]
        seg_idx = marker["seg_idx"]
        # discard the in-flight segment written after the last marker
        for kind in ("moves", "games", "users"):
            p = f"{C.SEGMENTS_DIR}/{kind}_seg{seg_idx:04d}.parquet"
            if os.path.exists(p):
                os.remove(p)
        print(f"[resume] marker: archive_idx={start_idx} offset={start_offset:,} "
              f"games={pipe.games_parsed:,} moves={pipe.moves_kept:,}", flush=True)
    writers = SegmentWriters(seg_idx)
    try:
        for idx in range(start_idx, len(archives)):
            CURRENT_ARCHIVE_IDX = idx
            skip = start_offset if idx == start_idx else 0
            print(f"[parse] archive {idx}: {archives[idx]} (skip={skip:,})",
                  flush=True)
            parse_archive(archives[idx], pipe, writers, skip_bytes=skip)
            if pipe.brackets_full():
                break
            # archive exhausted, brackets not full -> continue to next archive;
            # rotate FIRST so the marker's seg_idx is a fresh empty segment
            # (marker state already includes every row of the closed segment)
            writers.rotate(pipe)
            write_marker(idx + 1, 0, writers.seg_idx, pipe)
        writers.flush(pipe)
    finally:
        writers.close()
    stopped_early = pipe.brackets_full()
    print(f"[parse] done: {pipe.games_parsed:,} games parsed, "
          f"{pipe.moves_kept:,} moves kept, stopped_early={stopped_early}",
          flush=True)
    # final marker marks parse completion
    write_marker(CURRENT_ARCHIVE_IDX, -1, writers.seg_idx, pipe)
    merge_segments()
    report = build_report(pipe, [os.path.basename(a) for a in archives],
                          stopped_early)
    os.makedirs("training/output", exist_ok=True)
    with open(C.DATASET_REPORT_JSON, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(f"[report] wrote {C.DATASET_REPORT_JSON}", flush=True)
    return 0 if self_validate(report) else 3


if __name__ == "__main__":
    raise SystemExit(main())
