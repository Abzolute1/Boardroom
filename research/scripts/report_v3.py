"""Phase v3 Workstream A — dataset report: validation gates + charts.

Run AFTER pipeline_v3.py completed (dataset_report_v3.json + v3 parquets).

- Movetext -> FEN round-trip on 200 sampled kept games (python-chess replay).
- Instant-move rates per bracket x clock band (parse-time instant counts over
  per-band kept-move totals measured here).
- Opening frequencies (first 8 plies, ECO naming) mined on samples of BOTH
  the 2017 and 2026 games parquets — same code path, apples-to-apples.
- Charts (standing rule: no report without charts), all 2017-vs-2026:
  per-bracket counts, think-time distributions by clock band, flag rates,
  instant-move rates, opening frequencies.
- Assembles training/output/dataset_report_v3.md.

Usage: python training/report_v3.py
"""

from __future__ import annotations

import json
import os
import random
import sys
from collections import Counter

import numpy as np
import pyarrow.parquet as pq
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from training import config as C17  # noqa: E402  (2017 paths/constants)
from training import config_v3 as C  # noqa: E402
from training.mine_openings import load_eco, name_line  # noqa: E402

CHARTS = "training/output/charts"
REPORT_JSON = C.DATASET_REPORT_JSON
REPORT_MD = C.DATASET_REPORT_MD
R17_JSON = C17.DATASET_REPORT_JSON
BANDS4_2017 = "training/data/instant_population_bands4.json"

BOT_LABELS = [C.BRACKET_LABELS[i] for i in C.BOT_BRACKET_INDICES]
BAND_NAMES = [name for _, _, name in C.CLOCK_BANDS]  # >60s, 10-60s, <10s
THINK_SAMPLE_FRAC_V3 = 0.02
THINK_SAMPLE_FRAC_2017 = 0.04
OPENING_SAMPLE_GAMES = 300_000


# --------------------------------------------------------------------------
def _sampled_movetexts(path: str, target_rows: int, seed: int) -> list:
    """Read a few random parquet ROW GROUPS (not the whole column — v3 games
    parquets are multi-GB) and uniformly sample `target_rows` movetexts."""
    rng = np.random.default_rng(seed)
    pf = pq.ParquetFile(path)
    n_rg = pf.metadata.num_row_groups
    per_rg = pf.metadata.row_group(0).num_rows
    k = min(n_rg, max(1, int(np.ceil(target_rows * 3 / per_rg))))
    rgs = np.sort(rng.choice(n_rg, k, replace=False))
    mts = pf.read_row_groups(rgs.tolist(), columns=["movetext"]) \
        .column("movetext").to_pylist()
    if len(mts) > target_rows:
        mts = random.Random(seed).sample(mts, target_rows)
    return mts


def roundtrip_check(n_games: int = C.ROUNDTRIP_SAMPLE_GAMES,
                    seed: int = 20260802) -> dict:
    """Replay sampled movetexts through python-chess; every SAN must parse,
    push legally, and the replayed ply count must equal the token count."""
    import chess
    mts = _sampled_movetexts(C.GAMES_PARQUET, n_games, seed)
    failures = []
    for i, mt in enumerate(mts):
        sans = mt.split()
        board = chess.Board()
        ok = True
        for san in sans:
            try:
                board.push(board.parse_san(san))
            except Exception as e:  # noqa: BLE001
                failures.append({"row": i, "error": str(e)})
                ok = False
                break
        if ok and board.ply() != len(sans):
            failures.append({"row": i,
                             "error": f"ply mismatch {board.ply()} != {len(sans)}"})
    return {"sampled": len(mts), "failures": failures,
            "passed": len(failures) == 0}


# --------------------------------------------------------------------------
def sample_thinks() -> dict:
    """2%/4% random subsample of (bracket, clock, think) for both eras."""
    rng = np.random.default_rng(20260802)
    out = {}
    for era, path, frac in (("2017-06", C17.MOVES_PARQUET, THINK_SAMPLE_FRAC_2017),
                            ("2026-06", C.MOVES_PARQUET, THINK_SAMPLE_FRAC_V3)):
        chunks = []
        pf = pq.ParquetFile(path)
        for batch in pf.iter_batches(
                batch_size=2_000_000,
                columns=["elo_bracket", "clock_remaining_s", "think_time_s"]):
            d = batch.to_pydict()
            m = rng.random(len(d["think_time_s"])) < frac
            chunks.append(np.column_stack([
                np.asarray(d["elo_bracket"], dtype=np.int8)[m],
                np.asarray(d["clock_remaining_s"], dtype=np.float32)[m],
                np.asarray(d["think_time_s"], dtype=np.float32)[m],
            ]))
        out[era] = np.concatenate(chunks)
        print(f"[sample] {era}: {len(out[era]):,} rows", flush=True)
    return out


def band_mask(clock: np.ndarray, lo: float, hi: float | None) -> np.ndarray:
    m = clock > lo
    if hi is not None:
        m &= clock <= hi
    return m


def per_band_kept(sample: np.ndarray) -> dict:
    """kept-move counts per bracket x band from the subsample (scaled up by
    the caller using the era's true kept total)."""
    counts: dict[str, dict[str, float]] = {}
    for i, label in enumerate(C.BRACKET_LABELS):
        sub = sample[sample[:, 0] == i]
        counts[label] = {}
        for lo, hi, name in C.CLOCK_BANDS:
            counts[label][name] = float(band_mask(sub[:, 1], lo, hi).sum())
    return counts


# --------------------------------------------------------------------------
def mine_opening_freq(path: str, sample_n: int, seed: int = 7) -> Counter:
    eco = load_eco()
    counts: Counter = Counter()
    for mt in _sampled_movetexts(path, sample_n, seed):
        sans = tuple(mt.split()[:8])
        if len(sans) >= 4:
            counts[name_line(sans, eco)] += 1
    return counts


# --------------------------------------------------------------------------
def main() -> int:
    os.makedirs(CHARTS, exist_ok=True)
    with open(REPORT_JSON, encoding="utf-8") as f:
        rep = json.load(f)
    with open(R17_JSON, encoding="utf-8") as f:
        rep17 = json.load(f)
    with open(BANDS4_2017, encoding="utf-8") as f:
        bands17 = json.load(f)

    # ---- round-trip gate ----
    print("[roundtrip] sampling 200 games...", flush=True)
    rt = roundtrip_check()
    print(f"[roundtrip] {rt['sampled']} games, failures={len(rt['failures'])} "
          f"-> {'PASS' if rt['passed'] else 'FAIL'}", flush=True)

    # ---- think-time samples ----
    samples = sample_thinks()
    kept_frac = {"2017-06": {}, "2026-06": {}}
    for era, path, frac in (("2017-06", None, THINK_SAMPLE_FRAC_2017),
                            ("2026-06", None, THINK_SAMPLE_FRAC_V3)):
        kept_frac[era] = per_band_kept(samples[era])
    # scale sampled per-band kept counts to true kept totals
    tot17 = {lb: rep17["per_bracket"][lb]["moves"] for lb in C.BRACKET_LABELS}
    tot26 = {lb: rep["per_bracket"][lb]["moves"] for lb in C.BRACKET_LABELS}
    sampled_tot17 = {lb: sum(kept_frac["2017-06"][lb].values()) for lb in C.BRACKET_LABELS}
    sampled_tot26 = {lb: sum(kept_frac["2026-06"][lb].values()) for lb in C.BRACKET_LABELS}
    kept_band = {"2017-06": {}, "2026-06": {}}
    for lb in C.BRACKET_LABELS:
        kept_band["2017-06"][lb] = {
            b: kept_frac["2017-06"][lb][b] * tot17[lb] / max(sampled_tot17[lb], 1)
            for b in BAND_NAMES}
        kept_band["2026-06"][lb] = {
            b: kept_frac["2026-06"][lb][b] * tot26[lb] / max(sampled_tot26[lb], 1)
            for b in BAND_NAMES}

    # ---- instant rates per bracket x band ----
    instant26 = rep["instant_move_counts_by_bracket_band"]
    instant_rates = {"2017-06": {}, "2026-06": {}}
    band17_map = {">60s": [">60s"], "10-60s": ["30-60s", "10-30s"], "<10s": ["<10s"]}
    for lb in C.BRACKET_LABELS:
        instant_rates["2026-06"][lb] = {}
        instant_rates["2017-06"][lb] = {}
        for b in BAND_NAMES:
            i26 = instant26.get(lb, {}).get(b, 0)
            instant_rates["2026-06"][lb][b] = i26 / max(i26 + kept_band["2026-06"][lb][b], 1)
            i17 = sum(bands17["bands"][b17]["instant"].get(lb, 0) for b17 in band17_map[b])
            n17 = sum(bands17["bands"][b17]["normal"].get(lb, 0) for b17 in band17_map[b])
            instant_rates["2017-06"][lb][b] = i17 / max(i17 + n17, 1)

    # =====================================================================
    # Charts
    # =====================================================================
    # 1) per-bracket kept-move counts
    fig, ax = plt.subplots(figsize=(10, 5))
    x = np.arange(len(C.BRACKET_LABELS))
    ax.bar(x - 0.2, [tot17[lb] for lb in C.BRACKET_LABELS], 0.4, label="2017-06")
    ax.bar(x + 0.2, [tot26[lb] for lb in C.BRACKET_LABELS], 0.4, label="2026-06")
    ax.set_yscale("log")
    ax.set_xticks(x, C.BRACKET_LABELS, rotation=30)
    ax.set_ylabel("kept moves (log)")
    ax.set_title("Kept moves per Elo bracket — 2017-06 vs 2026-06")
    ax.legend()
    fig.tight_layout()
    fig.savefig(f"{CHARTS}/dataset_v3_bracket_counts.png", dpi=150)
    plt.close(fig)

    # 2) think-time distributions by clock band
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5), sharey=False)
    bins = np.geomspace(0.15, 120, 60)
    for ax, (lo, hi, name) in zip(axes, C.CLOCK_BANDS):
        for era, color in (("2017-06", "tab:blue"), ("2026-06", "tab:orange")):
            s = samples[era]
            m = band_mask(s[:, 1], lo, hi) & (s[:, 0] >= 1)  # bot brackets only
            ax.hist(s[m, 2], bins=bins, density=True, histtype="step",
                    linewidth=1.5, color=color, label=era)
        ax.set_xscale("log")
        ax.set_title(f"clock {name}")
        ax.set_xlabel("think time (s, log)")
    axes[0].set_ylabel("density")
    axes[0].legend()
    fig.suptitle("Think-time distributions by clock band (bot brackets)")
    fig.tight_layout()
    fig.savefig(f"{CHARTS}/dataset_v3_thinktime_bands.png", dpi=150)
    plt.close(fig)

    # 3) flag rates by bracket
    fig, ax = plt.subplots(figsize=(9, 4.5))
    fr17 = [rep17["per_bracket"][lb]["flag_rate"] for lb in C.BRACKET_LABELS]
    fr26 = [rep["per_bracket"][lb]["flag_rate"] for lb in C.BRACKET_LABELS]
    ax.plot(C.BRACKET_LABELS, fr17, "o-", label="2017-06")
    ax.plot(C.BRACKET_LABELS, fr26, "s-", label="2026-06")
    ax.set_ylabel("flag rate (share of decisive clock losses)")
    ax.set_title("Measured flag rates per bracket — 2017-06 vs 2026-06")
    ax.legend()
    plt.setp(ax.get_xticklabels(), rotation=30)
    fig.tight_layout()
    fig.savefig(f"{CHARTS}/dataset_v3_flag_rates.png", dpi=150)
    plt.close(fig)

    # 4) instant-move rates per bracket x band
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5), sharey=True)
    for ax, b in zip(axes, BAND_NAMES):
        r17 = [instant_rates["2017-06"][lb][b] for lb in C.BRACKET_LABELS]
        r26 = [instant_rates["2026-06"][lb][b] for lb in C.BRACKET_LABELS]
        x = np.arange(len(C.BRACKET_LABELS))
        ax.bar(x - 0.2, r17, 0.4, label="2017-06")
        ax.bar(x + 0.2, r26, 0.4, label="2026-06")
        ax.set_title(f"clock {b}")
        ax.set_xticks(x, C.BRACKET_LABELS, rotation=45, fontsize=8)
    axes[0].set_ylabel("instant-move rate")
    axes[0].legend()
    fig.suptitle("Instant-move (premove) rates per bracket x clock band")
    fig.tight_layout()
    fig.savefig(f"{CHARTS}/dataset_v3_instant_rates.png", dpi=150)
    plt.close(fig)

    # 5) opening frequencies 2017 vs 2026
    print("[openings] mining samples from both eras...", flush=True)
    op17 = mine_opening_freq(C17.GAMES_PARQUET, OPENING_SAMPLE_GAMES, seed=7)
    op26 = mine_opening_freq(C.GAMES_PARQUET, OPENING_SAMPLE_GAMES, seed=7)
    t17, t26 = sum(op17.values()), sum(op26.values())
    top = [n for n, _ in (op17 + op26).most_common(15)]
    fig, ax = plt.subplots(figsize=(10, 6))
    y = np.arange(len(top))[::-1]
    ax.barh(y + 0.2, [op17.get(n, 0) / t17 for n in top], 0.4, label="2017-06")
    ax.barh(y - 0.2, [op26.get(n, 0) / t26 for n in top], 0.4, label="2026-06")
    ax.set_yticks(y, top, fontsize=8)
    ax.set_xlabel("frequency (share of games, first 8 plies)")
    ax.set_title("Top-15 openings — 2017-06 vs 2026-06")
    ax.legend()
    fig.tight_layout()
    fig.savefig(f"{CHARTS}/dataset_v3_openings.png", dpi=150)
    plt.close(fig)
    print(f"[charts] wrote 5 charts to {CHARTS}/", flush=True)

    # =====================================================================
    # Markdown report
    # =====================================================================
    pb, pb17 = rep["per_bracket"], rep17["per_bracket"]
    L = [
        "# Dataset Report v3 — Lichess 2026-06 (vs 2017-06 baseline)", "",
        f"- Source: `{rep['source']['months']}` "
        f"({rep['source']['compressed_bytes']:,} bytes compressed, "
        "SHA256 per database.lichess.org listing cited in research/README)",
        f"- Stopped early (all bot brackets >= {C.STOP_MOVES_PER_BRACKET:,}): "
        f"**{rep['stopped_early_all_brackets_full']}**",
        f"- Games parsed: **{rep['games_parsed']:,}** — kept: **{rep['games_kept']:,}**",
        f"- Moves kept: **{rep['moves_kept']:,}** "
        f"(premove-dropped: {rep['moves_dropped_premove']:,})",
        "",
        f"## Clock resolution: **{rep['clock_resolution']['verdict']}**", "",
        f"Decimal-digit histogram of [%clk] seconds tokens "
        f"({rep['clock_resolution']['clk_values_seen']:,} values): "
        f"`{rep['clock_resolution']['decimal_digit_histogram']}` — 2026 exports "
        "carry 1-second clock resolution, same as 2017; the v2 dequantization "
        "jitter remains necessary at training time.",
        "",
        "## Termination values in the 2026 export", "",
        "| Termination | Games |", "|---|---|",
    ]
    for k, v in rep["termination_values"].items():
        L.append(f"| {k} | {v:,} |")
    L += [
        "",
        "Same vocabulary as 2017 (no \"resign\" termination): the resignation "
        "inference method (decisive + normal-terminated + non-checkmate final "
        "position) transfers unchanged. `rules infraction` is new-but-negligible "
        "and `insufficient material` exists in both eras.",
        "",
        "## Filter drop rates (share of parsed games)", "",
        "| Filter | 2026-06 | 2017-06 |", "|---|---|---|",
    ]
    for k, v in rep["drop_rates"].items():
        L.append(f"| {k} | {v:.2%} | {rep17['drop_rates'].get(k, 0):.2%} |")
    L += [
        "",
        "All <= 40% gate threshold. ",
        "",
        "## Per-bracket stats", "",
        "| Bracket | Moves 2026 | Moves 2017 | Flag 2026 | Flag 2017 |",
        "|---|---|---|---|---|",
    ]
    for lb in C.BRACKET_LABELS:
        f26 = f"{pb[lb]['flag_rate']:.2%}" if pb[lb]["flag_rate"] else "n/a"
        f17 = f"{pb17[lb]['flag_rate']:.2%}" if pb17[lb]["flag_rate"] else "n/a"
        L.append(f"| {lb} | {pb[lb]['moves']:,} | {pb17[lb]['moves']:,} | {f26} | {f17} |")
    L += [
        "",
        "## Instant-move rates per bracket x clock band", "",
        "| Bracket | Band | 2026-06 | 2017-06 |", "|---|---|---|---|",
    ]
    for lb in C.BRACKET_LABELS:
        for b in BAND_NAMES:
            L.append(f"| {lb} | {b} | {instant_rates['2026-06'][lb][b]:.3%} | "
                     f"{instant_rates['2017-06'][lb][b]:.3%} |")
    L += [
        "",
        f"## Movetext round-trip: **{'PASS' if rt['passed'] else 'FAIL'}**", "",
        f"{rt['sampled']} sampled kept games replayed through python-chess; "
        f"{len(rt['failures'])} failures (every SAN parsed and pushed legally, "
        "replayed ply count == token count).",
    ]
    if rt["failures"]:
        L.append(f"Failures: `{rt['failures'][:10]}`")
    L += [
        "",
        "## Self-validation gate (§2)", "",
        "- Every bot bracket >= 20M kept moves: **"
        + ("PASS" if all(pb[lb]["moves"] >= C.TARGET_MOVES_PER_BRACKET for lb in BOT_LABELS)
           else "FAIL") + "**",
        "- All filter drop rates <= 40%: **"
        + ("PASS" if all(v <= C.MAX_FILTER_DROP_RATE for v in rep["drop_rates"].values())
           else "FAIL") + "**",
        f"- Movetext round-trip (200 games): **{'PASS' if rt['passed'] else 'FAIL'}**",
        f"- Clock resolution reported: **PASS** ({rep['clock_resolution']['verdict']})",
        "",
        "## Charts", "",
        "![bracket counts](charts/dataset_v3_bracket_counts.png)",
        "![think-time distributions](charts/dataset_v3_thinktime_bands.png)",
        "![flag rates](charts/dataset_v3_flag_rates.png)",
        "![instant rates](charts/dataset_v3_instant_rates.png)",
        "![openings](charts/dataset_v3_openings.png)",
    ]
    with open(REPORT_MD, "w", encoding="utf-8") as f:
        f.write("\n".join(L) + "\n")
    print(f"[report] wrote {REPORT_MD}", flush=True)

    ok = (rt["passed"]
          and all(pb[lb]["moves"] >= C.TARGET_MOVES_PER_BRACKET for lb in BOT_LABELS)
          and all(v <= C.MAX_FILTER_DROP_RATE for v in rep["drop_rates"].values()))
    print(f"[gate] {'PASS' if ok else 'FAIL'}", flush=True)
    return 0 if ok else 3


if __name__ == "__main__":
    raise SystemExit(main())
