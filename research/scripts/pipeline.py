"""Workstream A — Lichess data pipeline.

Downloads the monthly standard-games archive (HTTP-range resume, exponential
backoff, byte-count verification), then stream-parses it WITHOUT storing the
decompressed data, producing:
  - training/data/moves.parquet  (one row per kept move)
  - training/data/games.parquet  (one row per kept game, incl. movetext)
  - training/output/dataset_report.{json,md}

Stops parsing early once every bot-relevant Elo bracket has
>= config.STOP_MOVES_PER_BRACKET kept moves (a partial month is fine, §2.2).

Usage:  python training/pipeline.py [--skip-download]
"""

from __future__ import annotations

import argparse
import io
import json
import os
import re
import sys
import time
import urllib.request

import pyarrow as pa
import pyarrow.parquet as pq
import zstandard as zstd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from training import config as C  # noqa: E402

# --------------------------------------------------------------------------
# Download
# --------------------------------------------------------------------------

def _remote_size(url: str) -> int:
    req = urllib.request.Request(url, method="HEAD")
    with urllib.request.urlopen(req, timeout=60) as r:
        return int(r.headers["Content-Length"])


def download(url: str, dest: str, expected_bytes: int) -> None:
    """Resumable download with exponential backoff. Verifies final size."""
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    part = dest + ".part"
    attempt = 0
    while True:
        have = os.path.getsize(part) if os.path.exists(part) else 0
        if have >= expected_bytes:
            break
        headers = {"Range": f"bytes={have}-"} if have else {}
        req = urllib.request.Request(url, headers=headers)
        try:
            with urllib.request.urlopen(req, timeout=120) as r, \
                    open(part, "ab") as f:
                while True:
                    chunk = r.read(C.DOWNLOAD_CHUNK)
                    if not chunk:
                        break
                    f.write(chunk)
            attempt = 0
        except Exception as e:  # noqa: BLE001 - retry any transient failure
            attempt += 1
            if attempt > C.DOWNLOAD_MAX_RETRIES:
                raise RuntimeError(f"download failed after {attempt} attempts: {e}")
            wait = C.DOWNLOAD_BACKOFF_BASE_S ** attempt
            print(f"[download] error: {e}; retry {attempt} in {wait:.0f}s", flush=True)
            time.sleep(wait)
    got = os.path.getsize(part)
    remote = _remote_size(url)
    if got != remote or got != expected_bytes:
        raise RuntimeError(f"size mismatch: got {got}, remote {remote}, expected {expected_bytes}")
    os.replace(part, dest)
    print(f"[download] complete: {dest} ({got} bytes, month {C.LICHESS_MONTH})", flush=True)


# --------------------------------------------------------------------------
# PGN stream parsing
# --------------------------------------------------------------------------

CLK_RE = re.compile(r"\[%clk (\d+):(\d+):(\d+(?:\.\d+)?)\]")
NAG_RE = re.compile(r"^\$\d+$")
RESULT_TOKENS = {"1-0", "0-1", "1/2-1/2", "*"}


def _parse_clk(comment: str) -> float | None:
    m = CLK_RE.search(comment)
    if not m:
        return None
    h, mnt, s = int(m.group(1)), int(m.group(2)), float(m.group(3))
    return h * 3600 + mnt * 60 + s


def tokenize_movetext(line: str):
    """Yield (kind, value): ('move', san) or ('clk', seconds). Skips move
    numbers, NAGs, results, non-clock comments."""
    tokens = line.split()
    i = 0
    while i < len(tokens):
        tok = tokens[i]
        if tok.startswith("{"):
            comment = tok
            while not tok.endswith("}") and i + 1 < len(tokens):
                i += 1
                tok = tokens[i]
                comment += " " + tok
            clk = _parse_clk(comment)
            if clk is not None:
                yield ("clk", clk)
        elif tok.endswith(".") or tok.endswith("..."):  # move number
            pass
        elif tok in RESULT_TOKENS or NAG_RE.match(tok):
            pass
        else:
            yield ("move", tok.rstrip("!?"))
        i += 1


def parse_time_control(tc: str) -> tuple[int, int] | None:
    """'180+2' -> (180, 2). Returns None for correspondence/no-clock."""
    if not tc or tc == "-" or "/" in tc or tc == "∞":
        return None
    m = re.match(r"^(\d+)\+(\d+)$", tc)
    if not m:
        return None
    return int(m.group(1)), int(m.group(2))


def bracket_index(elo: int) -> int | None:
    for i, (lo, hi) in enumerate(C.ELO_BRACKETS):
        if lo <= elo < hi:
            return i
    return None


MOVES_SCHEMA = pa.schema([
    ("game_id", pa.int64()),
    ("ply", pa.int16()),
    ("elo_bracket", pa.int8()),
    ("initial_clock_s", pa.int32()),
    ("increment_s", pa.int16()),
    ("clock_remaining_s", pa.float32()),
    ("move_number", pa.int16()),
    ("think_time_s", pa.float32()),
])

GAMES_SCHEMA = pa.schema([
    ("game_id", pa.int64()),
    ("movetext", pa.string()),
    ("result", pa.string()),
    ("termination", pa.string()),
    ("white_elo", pa.int16()),
    ("black_elo", pa.int16()),
    ("initial_clock_s", pa.int32()),
    ("increment_s", pa.int16()),
])


class Pipeline:
    def __init__(self):
        self.games_parsed = 0
        self.moves_kept = 0
        # per-filter drop counters (game-level unless noted)
        self.drops = {
            "no_or_bad_timecontrol": 0,
            "missing_elo": 0,
            "elo_out_of_range": 0,
            "excluded_termination": 0,
            "berserk": 0,
            "incomplete_clocks": 0,
            "inconsistent_clocks": 0,   # game dropped: negative beyond tolerance
        }
        self.moves_dropped_premove = 0
        self.bracket_moves = [0] * len(C.ELO_BRACKETS)
        # flag accounting: games per bracket (by player), flagged losses per bracket
        self.bracket_games = [0] * len(C.ELO_BRACKETS)
        self.bracket_flags = [0] * len(C.ELO_BRACKETS)
        self._moves_buf: list[dict] = []
        self._games_buf: list[dict] = []
        self._game_id = 0
        self._moves_writer: pq.ParquetWriter | None = None
        self._games_writer: pq.ParquetWriter | None = None
        self._t0 = time.time()

    # -- flushing ----------------------------------------------------------
    def _flush(self, force=False):
        if len(self._moves_buf) >= C.PARQUET_BATCH_ROWS or (force and self._moves_buf):
            table = pa.Table.from_pylist(self._moves_buf, schema=MOVES_SCHEMA)
            if self._moves_writer is None:
                self._moves_writer = pq.ParquetWriter(
                    C.MOVES_PARQUET, MOVES_SCHEMA, compression="zstd")
            self._moves_writer.write_table(table)
            self._moves_buf = []
        if len(self._games_buf) >= C.PARQUET_BATCH_ROWS or (force and self._games_buf):
            table = pa.Table.from_pylist(self._games_buf, schema=GAMES_SCHEMA)
            if self._games_writer is None:
                self._games_writer = pq.ParquetWriter(
                    C.GAMES_PARQUET, GAMES_SCHEMA, compression="zstd")
            self._games_writer.write_table(table)
            self._games_buf = []

    def close(self):
        self._flush(force=True)
        for w in (self._moves_writer, self._games_writer):
            if w is not None:
                w.close()

    # -- per-game handling ---------------------------------------------------
    def process_game(self, headers: dict[str, str], movetext_lines: list[str]) -> None:
        self.games_parsed += 1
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

        # tokenize movetext
        events = []
        for line in movetext_lines:
            events.extend(tokenize_movetext(line))
        sans = [v for k, v in events if k == "move"]
        clks = [v for k, v in events if k == "clk"]
        if not sans or len(sans) != len(clks):
            self.drops["incomplete_clocks"] += 1
            return

        # berserk inference: halved initial clock (check either side's first move)
        if clks[0] < base_s * C.BERSERK_CLOCK_FRACTION or (
                len(clks) > 1 and clks[1] < base_s * C.BERSERK_CLOCK_FRACTION):
            self.drops["berserk"] += 1
            return

        # Per-move think times. Lichess [%clk] values are the moving player's
        # clock AFTER the move, increment already included. White and Black
        # have SEPARATE clocks, so (§2.2):
        #   think_i = clock_after[i-2] - clock_after[i] + increment
        # with clock_after[-1] = clock_after[-2] = base_s.
        kept_moves = []
        kept_brackets: list[int] = []
        premoves_here = 0
        before = [float(base_s), float(base_s)]  # per side: white, black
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
        # commit only after the whole game validated
        self.moves_dropped_premove += premoves_here
        for b in kept_brackets:
            self.bracket_moves[b] += 1
        if not kept_moves:
            self.drops["incomplete_clocks"] += 1
            return

        result = headers.get("Result", "*")
        # flag accounting (Time forfeit = someone flagged; loser = side that lost)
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
        self._moves_buf.extend(kept_moves)
        self.moves_kept += len(kept_moves)
        self._game_id += 1
        self._flush()

    def brackets_full(self) -> bool:
        return all(self.bracket_moves[i] >= C.STOP_MOVES_PER_BRACKET
                   for i in C.BOT_BRACKET_INDICES)


def parse_archive(path: str, pipe: Pipeline) -> None:
    """Stream-decompress and parse. Never materializes the decompressed data."""
    dctx = zstd.ZstdDecompressor(max_window_size=2**31)
    headers: dict[str, str] = {}
    movetext: list[str] = []
    with open(path, "rb") as fh:
        reader = dctx.stream_reader(fh)
        text = io.TextIOWrapper(reader, encoding="utf-8", errors="replace")
        for line in text:
            line = line.rstrip("\n")
            if not line:
                if movetext:
                    pipe.process_game(headers, movetext)
                    headers, movetext = {}, []
                continue
            if line.startswith("["):
                if movetext:  # header of next game without blank separator
                    pipe.process_game(headers, movetext)
                    headers, movetext = {}, []
                m = re.match(r'\[(\w+) "(.*)"\]$', line)
                if m:
                    headers[m.group(1)] = m.group(2)
            else:
                movetext.append(line)
            if pipe.games_parsed and pipe.games_parsed % C.PROGRESS_EVERY_GAMES == 0:
                _progress(pipe)
            if pipe.brackets_full():
                break
        if movetext and not pipe.brackets_full():
            pipe.process_game(headers, movetext)


def _progress(pipe: Pipeline) -> None:
    el = time.time() - pipe._t0
    rate = pipe.games_parsed / max(el, 1e-9)
    print(f"[parse] {pipe.games_parsed:,} games ({rate:,.0f}/s), "
          f"{pipe.moves_kept:,} moves kept, brackets="
          f"{ {C.BRACKET_LABELS[i]: pipe.bracket_moves[i] for i in range(8)} }",
          flush=True)


# --------------------------------------------------------------------------
# Report
# --------------------------------------------------------------------------

def build_report(pipe: Pipeline, stopped_early: bool) -> dict:
    games = max(pipe.games_parsed, 1)
    drop_rates = {k: v / games for k, v in pipe.drops.items()}
    per_bracket = {}
    for i, label in enumerate(C.BRACKET_LABELS):
        per_bracket[label] = {
            "moves": pipe.bracket_moves[i],
            "games": pipe.bracket_games[i],
            "flag_rate": (pipe.bracket_flags[i] / pipe.bracket_games[i])
            if pipe.bracket_games[i] else None,
        }
    return {
        "source": {"month": C.LICHESS_MONTH, "url": C.LICHESS_URL,
                   "compressed_bytes": C.LICHESS_EXPECTED_BYTES},
        "stopped_early_all_brackets_full": stopped_early,
        "games_parsed": pipe.games_parsed,
        "games_kept": pipe._game_id,
        "moves_kept": pipe.moves_kept,
        "moves_dropped_premove": pipe.moves_dropped_premove,
        "drop_counts": pipe.drops,
        "drop_rates": drop_rates,
        "per_bracket": per_bracket,
        "clock_band_medians": _clock_band_medians(),
    }


def _clock_band_medians() -> dict:
    """Per-bracket median think time at the 3 clock bands, from the parquet."""
    import pyarrow.compute as pc
    table = pq.read_table(C.MOVES_PARQUET,
                          columns=["elo_bracket", "clock_remaining_s", "think_time_s"])
    out = {}
    for i, label in enumerate(C.BRACKET_LABELS):
        sub = table.filter(pc.equal(table["elo_bracket"], i))
        bands = {}
        for lo, hi, name in C.CLOCK_BANDS:
            mask = pc.greater(sub["clock_remaining_s"], lo)
            if hi is not None:
                mask = pc.and_(mask, pc.less_equal(sub["clock_remaining_s"], hi))
            vals = sub.filter(mask)["think_time_s"]
            bands[name] = float(pc.approximate_median(vals).as_py()) if len(vals) else None
        out[label] = bands
    return out


def write_reports(report: dict) -> None:
    os.makedirs(C.OUTPUT_DIR, exist_ok=True)
    with open(C.DATASET_REPORT_JSON, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    lines = [
        "# Dataset Report — Lichess " + report["source"]["month"],
        "",
        f"- Source: `{report['source']['url']}` "
        f"({report['source']['compressed_bytes']:,} bytes compressed)",
        f"- Stopped early (all bot brackets >= {C.STOP_MOVES_PER_BRACKET:,} moves): "
        f"**{report['stopped_early_all_brackets_full']}**",
        f"- Games parsed: **{report['games_parsed']:,}** — kept: **{report['games_kept']:,}**",
        f"- Moves kept: **{report['moves_kept']:,}** "
        f"(premove-dropped: {report['moves_dropped_premove']:,})",
        "",
        "## Filter drop rates (share of parsed games)",
        "",
        "| Filter | Dropped | Rate |",
        "|---|---|---|",
    ]
    for k, v in report["drop_counts"].items():
        lines.append(f"| {k} | {v:,} | {report['drop_rates'][k]:.1%} |")
    lines += [
        "",
        "## Per-bracket stats",
        "",
        "| Bracket | Moves | Games | Flag rate |",
        "|---|---|---|---|",
    ]
    for label, d in report["per_bracket"].items():
        fr = f"{d['flag_rate']:.2%}" if d["flag_rate"] is not None else "n/a"
        lines.append(f"| {label} | {d['moves']:,} | {d['games']:,} | {fr} |")
    lines += [
        "",
        "## Median think time by clock band (seconds)",
        "",
        "| Bracket | >60s | 10-60s | <10s |",
        "|---|---|---|---|",
    ]
    for label, bands in report["clock_band_medians"].items():
        fmt = lambda x: f"{x:.2f}" if x is not None else "n/a"  # noqa: E731
        lines.append(f"| {label} | {fmt(bands['>60s'])} | {fmt(bands['10-60s'])} | {fmt(bands['<10s'])} |")
    with open(C.DATASET_REPORT_MD, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print(f"[report] wrote {C.DATASET_REPORT_JSON} and {C.DATASET_REPORT_MD}", flush=True)


def self_validate(report: dict) -> bool:
    """§2.4 gate: every bot bracket >= target AND no filter dropped >40%."""
    ok = True
    for i in C.BOT_BRACKET_INDICES:
        label = C.BRACKET_LABELS[i]
        n = report["per_bracket"][label]["moves"]
        if n < C.TARGET_MOVES_PER_BRACKET:
            print(f"[gate] FAIL: bracket {label} has {n:,} < {C.TARGET_MOVES_PER_BRACKET:,}")
            ok = False
    for k, rate in report["drop_rates"].items():
        if rate > C.MAX_FILTER_DROP_RATE:
            print(f"[gate] FAIL: filter {k} dropped {rate:.1%} > {C.MAX_FILTER_DROP_RATE:.0%}")
            ok = False
    if ok:
        print("[gate] PASS: all brackets >= target, all drop rates <= 40%", flush=True)
    return ok


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-download", action="store_true")
    args = ap.parse_args()

    print(f"[pipeline] month={C.LICHESS_MONTH} size={C.LICHESS_EXPECTED_BYTES:,} bytes", flush=True)
    if not args.skip_download:
        download(C.LICHESS_URL, C.ARCHIVE_PATH, C.LICHESS_EXPECTED_BYTES)
    elif not os.path.exists(C.ARCHIVE_PATH):
        print("archive missing and --skip-download given", file=sys.stderr)
        return 2

    pipe = Pipeline()
    try:
        parse_archive(C.ARCHIVE_PATH, pipe)
    finally:
        pipe.close()
    stopped_early = pipe.brackets_full()
    print(f"[parse] done: {pipe.games_parsed:,} games parsed, "
          f"{pipe.moves_kept:,} moves kept, stopped_early={stopped_early}", flush=True)

    report = build_report(pipe, stopped_early)
    write_reports(report)
    return 0 if self_validate(report) else 3


if __name__ == "__main__":
    raise SystemExit(main())
