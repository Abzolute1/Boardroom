"""Consolidation Workstream B — premove calibration refit on the 2026-05 span
(the v3c >60s asterisk: 18.5% predicted vs 11.6% reference in the Viktor 10+0
replay, out of the ±20% band).

Refits the CALIBRATION LAYER ONLY (per-(bracket × band × move-bucket) logit
shifts for normal rows, per-(bracket × band) for recaptures) on the merged
2026-06 + 2026-05 cells — the base v3 classifier is NEVER retrained or
modified. Same fit method, thin-cell policy and ±3.0 clip as
calibrate_premove_v3.py; the only change is the data: population cells and
feature rows from both months (game_id offset by 1e8 for 2026-05 so the
held-out hash split stays consistent per game).

Writes a NEW artifact training/output/premove_model_v3d.json (the incumbent
v3c — premove_model_v3.json — is byte-untouched) + report + charts.

Crown rule (consolidation §2.3): adopt v3d only if equal-or-better in ≥90%
of the 28 held-out (bracket × band) cells against v3c AND the Viktor 10+0
replay >60s rate lands within ±20% of the 11.6% reference. Otherwise v3c
stays and this file documents the tradeoff.

Usage: python training/refit_premove_v3d.py
"""

from __future__ import annotations

import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from training import config as C  # noqa: E402
from training.train_premove_model_v2 import (  # noqa: E402
    BANDS, MOVE_BUCKETS, WEIGHT_CAP, VAL_HASH_FRAC, RATE_TOL,
    band_of, bucket_of, numeric_matrix, build_xy, logit,
    v1_predict, replay_viktor_game,
)
from training.train_premove_model_v3 import V3_JSON, V2C_JSON  # noqa: E402

V3D_JSON = f"{C.OUTPUT_DIR}/premove_model_v3d.json"
REPORT_MD = f"{C.OUTPUT_DIR}/premove_v3d_refit.md"
CHART_CELLS = f"{C.OUTPUT_DIR}/charts/premove_v3d_cells.png"
CHART_REPLAY = f"{C.OUTPUT_DIR}/charts/premove_v3d_replay.png"
POP_V3 = "training/data/v3/instant_population_bands4.json"
POP_M05 = "training/data/v3_m05/instant_population_bands4.json"
M05_GAME_OFFSET = 100_000_000
REPLAY_REFERENCE = 0.116  # the Viktor 10+0 replay >60s reference rate (v3 report)


def merge_populations() -> dict:
    pops = [json.load(open(p, encoding="utf-8")) for p in (POP_V3, POP_M05)]
    out = {"games_parsed": sum(p["games_parsed"] for p in pops),
           "move_buckets": pops[0]["move_buckets"], "bands": {}, "band_move": {}}
    for band_name, sides in pops[0]["bands"].items():
        out["bands"][band_name] = {
            k: {label: sum(p["bands"][band_name][k][label] for p in pops)
                for label in sides[k]}
            for k in ("instant", "normal")}
    for label in C.BRACKET_LABELS:
        out["band_move"][label] = {}
        for cell, sides in pops[0]["band_move"][label].items():
            out["band_move"][label][cell] = {
                k: sum(p["band_move"][label][cell][k] for p in pops)
                for k in ("instant", "normal")}
    out["instant_rate"] = {}
    for i, label in enumerate(C.BRACKET_LABELS):
        pos = sum(p["instant_per_bracket"][label] for p in pops)
        neg = sum(p["normal_per_bracket"][label] for p in pops)
        out["instant_rate"][label] = pos / max(pos + neg, 1)
    return out


def main() -> int:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import pandas as pd
    import pyarrow.parquet as pq

    pop = merge_populations()
    art = json.load(open(V3_JSON, encoding="utf-8"))
    band_names = [n for _, _, n in BANDS]

    cols = ["game_id", "elo_bracket", "initial_clock_s", "increment_s",
            "clock_remaining_s", "move_number", "instant",
            "legal_moves", "in_check", "recapture_available"]
    parts = [pq.read_table("training/data/v3/instant_features.parquet", columns=cols).to_pandas(),
             pq.read_table("training/data/v3/lowclock_negatives.parquet", columns=cols).to_pandas(),
             pq.read_table("training/data/v3/midgame_negatives.parquet", columns=cols).to_pandas()]
    m05 = pq.read_table("training/data/v3_m05/instant_features.parquet", columns=cols).to_pandas()
    m05["game_id"] += M05_GAME_OFFSET
    parts.append(m05)
    df = pd.concat(parts, ignore_index=True)
    del parts, m05
    print(f"[v3d] {len(df):,} merged rows (2026-06 incl. negatives + 2026-05)",
          flush=True)

    brackets = df["elo_bracket"].to_numpy()
    bands = band_of(df["clock_remaining_s"].to_numpy())
    buckets = np.array([bucket_of(mn) for mn in df["move_number"]])
    recaps = df["recapture_available"].to_numpy()
    yb = df["instant"].to_numpy()

    weights_all = np.ones(len(df))
    for b in range(8):
        for bi, name in enumerate(band_names):
            for cls, key in ((True, "instant"), (False, "normal")):
                m = (brackets == b) & (bands == bi) & (yb == cls)
                s = m.sum()
                if not s:
                    continue
                weights_all[m] = min(pop["bands"][name][key][C.BRACKET_LABELS[b]] / s,
                                     WEIGHT_CAP)
    weights_bucket = np.ones(len(df))
    for b in range(8):
        label = C.BRACKET_LABELS[b]
        for bi, bname in enumerate(band_names):
            for ki, kb in enumerate(MOVE_BUCKETS):
                cell = pop["band_move"][label][f"{bname}|{kb}"]
                for cls, key in ((True, "instant"), (False, "normal")):
                    m = (brackets == b) & (bands == bi) & (buckets == ki) & (yb == cls)
                    s = m.sum()
                    if not s:
                        continue
                    weights_bucket[m] = min(cell[key] / s, WEIGHT_CAP)
    weights_all /= weights_all.mean()
    weights_bucket /= weights_bucket.mean()

    h = (df["game_id"].to_numpy() * 2_654_435_761) % 1_000_000
    val = h < int(VAL_HASH_FRAC * 1_000_000)

    # Base v3 model predictions (NO calibration shifts) — the refit only ever
    # touches the shift layer.
    mean = np.array(art["mean"])
    std = np.array(art["std"])
    x, _y = build_xy(df, mean, std)
    logits_all = x @ np.array(art["weights"]) + art["bias"] \
        + np.array(art["bracket_bias"])[brackets]
    p_base = 1 / (1 + np.exp(-logits_all))

    # ---- refit shifts on the MERGED cells (exact v3c method) ----------------
    shift_normal = np.zeros((8, len(BANDS), len(MOVE_BUCKETS)))
    shift_recap = np.zeros((8, len(BANDS)))
    for b in range(8):
        label = C.BRACKET_LABELS[b]
        for bi, bname in enumerate(band_names):
            for ki, bucket in enumerate(MOVE_BUCKETS):
                m = (brackets == b) & (bands == bi) & (buckets == ki) & ~recaps & ~val
                if m.sum() < 50:
                    continue
                cell = pop["band_move"][label][f"{bname}|{bucket}"]
                measured = cell["instant"] / max(cell["instant"] + cell["normal"], 1)
                n_val = ((brackets == b) & (bands == bi) & (buckets == ki)
                         & ~recaps & val).sum()
                if n_val < 1000:
                    m = (brackets == b) & (bands == bi) & (buckets == ki) & ~recaps
                pred = float((p_base[m] * weights_bucket[m]).sum() / weights_bucket[m].sum())
                shift_normal[b, bi, ki] = np.clip(logit(measured) - logit(pred), -3.0, 3.0)
            mr = (brackets == b) & (bands == bi) & recaps & ~val
            if mr.sum() < 50:
                continue
            if mr.sum() - ((brackets == b) & (bands == bi) & recaps & val).sum() < 200:
                mr = (brackets == b) & (bands == bi) & recaps
            measured_r = float((yb[mr] * weights_all[mr]).sum() / weights_all[mr].sum())
            pred_r = float((p_base[mr] * weights_all[mr]).sum() / weights_all[mr].sum())
            shift_recap[b, bi] = np.clip(logit(measured_r) - logit(pred_r), -3.0, 3.0)

    shift_rows = np.where(recaps, shift_recap[brackets, bands],
                          shift_normal[brackets, bands, buckets])
    p_v3d = 1 / (1 + np.exp(-(logits_all + shift_rows)))

    # Incumbent v3c predictions (its calibration block, unchanged).
    sn_c = np.zeros((8, len(BANDS), len(MOVE_BUCKETS)))
    sr_c = np.zeros((8, len(BANDS)))
    for b in range(8):
        lb = C.BRACKET_LABELS[b]
        sn_c[b] = np.array(art["calibration"]["shift_normal"][lb])
        sr_c[b] = np.array(art["calibration"]["shift_recapture"][lb])
    shift_rows_c = np.where(recaps, sr_c[brackets, bands],
                            sn_c[brackets, bands, buckets])
    p_v3c = 1 / (1 + np.exp(-(logits_all + shift_rows_c)))

    # ---- validation: 28 held-out cells vs merged truth ----------------------
    cells = []
    wins = 0
    for b in C.BOT_BRACKET_INDICES:
        for bi, bname in enumerate(band_names):
            m = (brackets == b) & (bands == bi) & ~recaps & val
            if m.sum() < 50:
                continue
            pos_t = pop["bands"][bname]["instant"][C.BRACKET_LABELS[b]]
            neg_t = pop["bands"][bname]["normal"][C.BRACKET_LABELS[b]]
            true_rate = pos_t / max(pos_t + neg_t, 1)
            w2 = weights_bucket[m]
            pc = float((p_v3c[m] * w2).sum() / w2.sum())
            pd_ = float((p_v3d[m] * w2).sum() / w2.sum())
            devc = abs(pc - true_rate) / max(true_rate, 1e-9)
            devd = abs(pd_ - true_rate) / max(true_rate, 1e-9)
            wins += devd <= devc
            cells.append({"bracket": C.BRACKET_LABELS[b], "band": bname,
                          "true": true_rate, "v3c": pc, "v3d": pd_,
                          "devc": devc, "devd": devd, "v3d_wins": devd <= devc})

    # ---- recapture carve-out at >60s ----------------------------------------
    recs = []
    for b in range(8):
        m = (brackets == b) & (bands == 0) & recaps & val
        if m.sum() < 50:
            continue
        wm = weights_all[m]
        measured = float((yb[m] * wm).sum() / wm.sum())
        predc = float((p_v3c[m] * wm).sum() / wm.sum())
        predd = float((p_v3d[m] * wm).sum() / wm.sum())
        recs.append({"bracket": C.BRACKET_LABELS[b], "n": int(m.sum()),
                     "measured": measured, "v3c": predc, "v3d": predd})

    # ---- Viktor 10+0 replay, v3c vs v3d -------------------------------------
    v1 = json.load(open(f"{C.OUTPUT_DIR}/premove_model.json", encoding="utf-8"))
    replay_c = replay_viktor_game(v1, {
        "mean": mean, "std": std, "w": np.array(art["weights"]), "b": art["bias"],
        "bracket_bias": np.array(art["bracket_bias"]),
        "shift_normal": sn_c, "shift_recap": sr_c,
    })
    replay_d = replay_viktor_game(v1, {
        "mean": mean, "std": std, "w": np.array(art["weights"]), "b": art["bias"],
        "bracket_bias": np.array(art["bracket_bias"]),
        "shift_normal": shift_normal, "shift_recap": shift_recap,
    })
    ref = REPLAY_REFERENCE
    in_band = abs(replay_d["v2_rate"] - ref) / ref <= RATE_TOL
    adopt = (wins / len(cells) >= 0.90) and in_band
    print(f"[v3d] cells {wins}/{len(cells)}, replay>60s v3c "
          f"{replay_c['v2_rate']:.3f} -> v3d {replay_d['v2_rate']:.3f} "
          f"(reference {ref}, in band: {in_band}) -> {'ADOPT' if adopt else 'KEEP v3c'}",
          flush=True)

    # ---- artifact (v3c file untouched) ---------------------------------------
    art_d = json.loads(json.dumps(art))  # deep copy
    art_d["calibration"] = {
        "bands": band_names,
        "move_buckets": MOVE_BUCKETS,
        "shift_normal": {C.BRACKET_LABELS[b]: shift_normal[b].round(4).tolist()
                         for b in range(8)},
        "shift_recapture": {C.BRACKET_LABELS[b]: shift_recap[b].round(4).tolist()
                            for b in range(8)},
        "source": "merged data/v3 + data/v3_m05 population cells (2026-06 + "
                  "2026-05 span, consolidation Workstream B; v3c method)",
    }
    art_d["variant"] = "v2_blueprint_v3data_calibrated_2026-05_span"
    with open(V3D_JSON, "w", encoding="utf-8") as f:
        json.dump(art_d, f, indent=2)
    print(f"[v3d] wrote {V3D_JSON} (incumbent {V3_JSON} untouched)", flush=True)

    # ---- charts ---------------------------------------------------------------
    os.makedirs(os.path.dirname(CHART_CELLS), exist_ok=True)
    fig, ax = plt.subplots(figsize=(11, 5))
    xs = np.arange(len(cells))
    ax.plot(xs, [c["true"] for c in cells], "k-o", ms=4, label="true (merged 2026-06+05)")
    ax.plot(xs, [c["v3c"] for c in cells], "s--", ms=4, label=f"v3c (incumbent)")
    ax.plot(xs, [c["v3d"] for c in cells], "^-", ms=4, label="v3d (2026-05 span refit)")
    ax.set_xticks(xs, [f"{c['bracket'][:7]}\n{c['band']}" for c in cells],
                  fontsize=6, rotation=90)
    ax.set_ylabel("instant rate (held-out)")
    ax.set_title(f"Premove calibration refit — v3d wins {wins}/{len(cells)} cells")
    ax.legend()
    fig.tight_layout()
    fig.savefig(CHART_CELLS, dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6, 4))
    labels = ["v3c (incumbent)", "v3d (refit)"]
    vals = [replay_c["v2_rate"], replay_d["v2_rate"]]
    ax.bar(labels, vals, color=["tab:blue", "tab:orange"])
    ax.axhline(ref, color="k", lw=2, label=f"reference {ref:.1%}")
    ax.axhspan(ref * 0.8, ref * 1.2, color="k", alpha=0.12, label="±20% band")
    for i, v in enumerate(vals):
        ax.text(i, v, f"{v:.1%}", ha="center", va="bottom")
    ax.set_ylabel("instant rate at >60s (Viktor 10+0 replay)")
    ax.set_title("Replay asterisk: v3c vs v3d (>60s)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(CHART_REPLAY, dpi=150)
    plt.close(fig)

    # ---- report -----------------------------------------------------------------
    L = [
        "# Premove Calibration Refit v3d — 2026-06 + 2026-05 span (Workstream B)",
        "",
        "Refit of the CALIBRATION LAYER ONLY (base v3 classifier untouched) on",
        f"merged population cells ({pop['games_parsed']:,} games: 4,833,508 + "
        "2,641,114). Same method/thin-cell policy/±3.0 clip as v3c.",
        "",
        f"## Crown-rule decision: **{'ADOPT v3d' if adopt else 'KEEP v3c (v3d documented only)'}**",
        "",
        f"- Cells equal-or-better: **{wins}/{len(cells)}** (need ≥90% = 26/28)",
        f"- Replay >60s: v3c {replay_c['v2_rate']:.1%} → v3d "
        f"**{replay_d['v2_rate']:.1%}** (reference {ref:.1%} ± 20% = "
        f"[{ref*0.8:.1%}, {ref*1.2:.1%}]; in band: {in_band})",
        f"- Replay conditional (measured) rate for the game's move mix: "
        f"{replay_d['conditional_rate']:.3f}",
        "",
        "## Per-cell instant rates (held-out, merged truth)",
        "",
        "| Bracket | Band | True | v3c | v3d | v3c dev | v3d dev | v3d wins |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for r in cells:
        L.append(f"| {r['bracket']} | {r['band']} | {r['true']:.3f} | {r['v3c']:.3f} "
                 f"| {r['v3d']:.3f} | {r['devc']:.0%} | {r['devd']:.0%} | "
                 f"{'✅' if r['v3d_wins'] else '❌'} |")
    L += ["", "## Recapture carve-out rate at >60s", "",
          "| Bracket | n | Measured | v3c | v3d |", "|---|---|---|---|---|"]
    for r in recs:
        L.append(f"| {r['bracket']} | {r['n']} | {r['measured']:.3f} | {r['v3c']:.3f} "
                 f"| {r['v3d']:.3f} |")
    L += ["", f"![cells](charts/premove_v3d_cells.png)", "",
          f"![replay](charts/premove_v3d_replay.png)"]
    with open(REPORT_MD, "w", encoding="utf-8") as f:
        f.write("\n".join(L) + "\n")
    print(f"[v3d] wrote {REPORT_MD} + charts", flush=True)
    return 0 if adopt else 3


if __name__ == "__main__":
    raise SystemExit(main())
