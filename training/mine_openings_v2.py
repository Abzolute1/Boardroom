"""Consolidation Workstream C — mine per-bracket opening distributions, v2.

Rebuilds the character-repertoire source pools from OUR OWN parsed datasets
(2017-06 + 2026-06 games.parquet; 2026-05 contributes no general games
parquet — its parse was scoped to premove rows, see extract_instant_v3_m05.py),
fixing the Phase-4 pool's two measured weaknesses:

  - first 10 plies (was 8) — the complaint lines (e.g. Exchange French)
    resolve into their real variations two plies deeper;
  - frequencies from BOTH datasets combined (2017 gives volume at low
    brackets, 2026-06 gives the current meta at high brackets).

Method identical to mine_openings.py: normalize the first N plies of every
game, name the line via longest-prefix ECO match, aggregate per Elo bracket
(White openings to White's bracket, Black defenses to Black's).

Deliverable: public/repertoires/openings_v2.json (top 100 per bracket per
side — the app samples 4–8-line character pools from this; incumbent
openings.json untouched) + training/output/openings_mining_v2.md.

No engine evals, no replay — pure movetext processing.

Usage: python training/mine_openings_v2.py
"""

from __future__ import annotations

import json
import os
import sys
from collections import Counter

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from training import config as C  # noqa: E402
from training.mine_openings import load_eco, name_line  # noqa: E402

OUT_JSON = "public/repertoires/openings_v2.json"
REPORT_MD = f"{C.OUTPUT_DIR}/openings_mining_v2.md"
FIRST_PLIES = 10
TOP_N = 100
SOURCES = [
    ("training/data/games.parquet", "lichess_db_standard_rated_2017-06"),
    ("training/data/v3/games.parquet", "lichess_db_standard_rated_2026-06"),
]


def main() -> int:
    import pyarrow.parquet as pq

    eco = load_eco()
    print(f"[openings-v2] {len(eco)} ECO lines loaded", flush=True)

    def bracket_of(elo):
        for i, (lo, hi) in enumerate(C.ELO_BRACKETS):
            if lo <= elo < hi:
                return i
        return None

    white_counts = {b: Counter() for b in range(8)}
    black_counts = {b: Counter() for b in range(8)}
    for path, label in SOURCES:
        games = pq.read_table(
            path, columns=["movetext", "white_elo", "black_elo"]
        ).to_pandas()
        print(f"[openings-v2] {label}: {len(games):,} games", flush=True)
        for g in games.itertuples(index=False):
            sans = tuple(g.movetext.split()[:FIRST_PLIES])
            if len(sans) < 4:
                continue
            wb, bb = bracket_of(g.white_elo), bracket_of(g.black_elo)
            if wb is not None:
                white_counts[wb][sans] += 1
            if bb is not None:
                black_counts[bb][sans] += 1
        del games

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
                "source": "+".join(label for _, label in SOURCES),
                "first_plies": FIRST_PLIES,
                "top_n": TOP_N,
                "eco": "lichess-org/chess-openings",
                "generated": __import__("time").strftime("%Y-%m-%d"),
            },
            "brackets": out,
        }, f)
    print(f"[openings-v2] wrote {OUT_JSON} ({os.path.getsize(OUT_JSON):,} bytes)",
          flush=True)

    L = ["# Opening Mining Report v2 (consolidation Workstream C)", "",
         f"Sources: {' + '.join(label for _, label in SOURCES)} · "
         f"first {FIRST_PLIES} plies · top {TOP_N} per bracket per side", ""]
    for label, side, total, top in report_rows:
        L.append(f"## {label} — {side} ({total:,} games)")
        for name, n, fr in top:
            L.append(f"- {name}: {n:,} ({fr:.1%})")
        L.append("")
    with open(REPORT_MD, "w", encoding="utf-8") as f:
        f.write("\n".join(L))
    print(f"[openings-v2] wrote {REPORT_MD}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
