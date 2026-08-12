"""Phase 4, Workstream F (data) — mine per-bracket opening distributions.

From the Phase 3 dataset's movetext: normalize the first 8 plies of every
game, name the line via longest-prefix match against the bundled ECO table
(lichess-org/chess-openings TSVs), and aggregate per Elo bracket — White
openings attributed to White's bracket, Black defenses to Black's.

Deliverable (§7): per-bracket top-50 openings for White and for Black with
frequencies -> public/repertoires/openings.json (bundled with the app like
the Phase 2 opening book) + a mining report.

No engine evals, no replay — pure movetext processing (fast).

Usage: python training/mine_openings.py
"""

from __future__ import annotations

import json
import os
import sys
from collections import Counter

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from training import config as C  # noqa: E402

ECO_DIR = f"{C.DATA_DIR}/eco"
OUT_JSON = "public/repertoires/openings.json"
REPORT_MD = f"{C.OUTPUT_DIR}/openings_mining.md"
FIRST_PLIES = 8
TOP_N = 50


def load_eco() -> list[tuple[tuple[str, ...], str]]:
    """Return [(san_prefix_tuple, name)] sorted longest-prefix-first."""
    entries: list[tuple[tuple[str, ...], str]] = []
    for letter in "abcde":
        path = os.path.join(ECO_DIR, f"{letter}.tsv")
        with open(path, encoding="utf-8") as f:
            next(f)  # header
            for line in f:
                parts = line.rstrip("\n").split("\t")
                if len(parts) < 3:
                    continue
                _, name, pgn = parts[0], parts[1], parts[2]
                sans = san_tokens(pgn)
                if sans:
                    entries.append((tuple(sans), name))
    entries.sort(key=lambda e: -len(e[0]))
    return entries


def san_tokens(pgn: str) -> list[str]:
    """'1. e4 e5 2. Nf3 Nc6' -> ['e4','e5','Nf3','Nc6'] (strips move numbers,
    results, NAGs, annotation suffixes)."""
    out = []
    for tok in pgn.split():
        if tok.endswith(".") or tok in ("1-0", "0-1", "1/2-1/2", "*") or tok.startswith("$"):
            continue
        out.append(tok.rstrip("!?"))
    return out


def name_line(sans: tuple[str, ...], eco) -> str:
    for prefix, name in eco:
        if len(prefix) <= len(sans) and sans[: len(prefix)] == prefix:
            return name
    return "Other"


def main() -> int:
    import pyarrow.parquet as pq

    eco = load_eco()
    print(f"[openings] {len(eco)} ECO lines loaded", flush=True)
    games = pq.read_table(
        C.GAMES_PARQUET,
        columns=["movetext", "white_elo", "black_elo"],
    ).to_pandas()
    print(f"[openings] {len(games):,} games", flush=True)

    def bracket_of(elo):
        for i, (lo, hi) in enumerate(C.ELO_BRACKETS):
            if lo <= elo < hi:
                return i
        return None

    # counters per bracket per side: Counter({line_tuple: count})
    white_counts = {b: Counter() for b in range(8)}
    black_counts = {b: Counter() for b in range(8)}
    for g in games.itertuples(index=False):
        sans = tuple(g.movetext.split()[:FIRST_PLIES])
        if len(sans) < 4:
            continue
        wb, bb = bracket_of(g.white_elo), bracket_of(g.black_elo)
        if wb is not None:
            white_counts[wb][sans] += 1
        if bb is not None:
            black_counts[bb][sans] += 1

    out: dict[str, dict] = {}
    report_rows = []
    for b in range(8):
        label = C.BRACKET_LABELS[b]
        entry = {"white": [], "black": []}
        for side, counts in (("white", white_counts[b]), ("black", black_counts[b])):
            total = sum(counts.values())
            for sans, n in counts.most_common(TOP_N):
                entry[side].append({
                    "name": name_line(sans, eco),
                    "sans": " ".join(sans),
                    "count": n,
                    "freq": round(n / total, 6),
                })
            top = counts.most_common(5)
            report_rows.append((label, side, total,
                                [(name_line(s, eco), n, n / total) for s, n in top]))
        out[label] = entry

    os.makedirs(os.path.dirname(OUT_JSON), exist_ok=True)
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump({
            "meta": {
                "source": f"lichess_db_standard_rated_{C.LICHESS_MONTH}",
                "first_plies": FIRST_PLIES,
                "top_n": TOP_N,
                "eco": "lichess-org/chess-openings",
                "generated": __import__("time").strftime("%Y-%m-%d"),
            },
            "brackets": out,
        }, f)
    print(f"[openings] wrote {OUT_JSON} ({os.path.getsize(OUT_JSON):,} bytes)", flush=True)

    L = ["# Opening Mining Report", "",
         f"Source: {C.LICHESS_MONTH} dataset · first {FIRST_PLIES} plies · "
         f"top {TOP_N} per bracket per side", ""]
    for label, side, total, top in report_rows:
        L.append(f"## {label} — {side} ({total:,} games)")
        for name, n, fr in top:
            L.append(f"- {name}: {n:,} ({fr:.1%})")
        L.append("")
    with open(REPORT_MD, "w", encoding="utf-8") as f:
        f.write("\n".join(L))
    print(f"[openings] wrote {REPORT_MD}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
