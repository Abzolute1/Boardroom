"""Truth Pass §1 gate — root-cause report: natural error profiles vs measured
humans, depth-10-vs-14 audit, charts.

Inputs (all on disk):
  - checkpoints/v3_truth/{positions,selections_maia,selections_sf,evals,depth14}.jsonl
  - checkpoints/v3_error/results_{bracket}.jsonl (measured-human depth-10 cpl)
Outputs:
  - training/output/truth_natural_errors.md
  - training/output/charts/truth_rates_vs_human.png
  - training/output/charts/truth_sizes_vs_temp.png
  - training/output/charts/truth_depth_audit.png

Usage: python training/report_natural_errors.py
"""

from __future__ import annotations

import json
import os
import sys
from collections import defaultdict

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from training import config as C  # noqa: E402
from training.measure_natural_errors import (  # noqa: E402
    CKPT, POSITIONS_JSONL, SEL_MAIA_JSONL, SEL_SF_JSONL, EVALS_JSONL,
    DEPTH14_JSONL, MAIA_RATINGS, TEMPS, SF_SETTINGS, SF_SETTINGS_EXTRA,
    ERROR_CPL, OUT_MD,
)

CHARTS = "training/output/charts"
INFLATION_FLAG = 0.10   # >10% d10 inflation -> recompute corrected targets


def load():
    positions = [json.loads(l) for l in open(POSITIONS_JSONL, encoding="utf-8")]
    evals = {}
    for line in open(EVALS_JSONL, encoding="utf-8"):
        r = json.loads(line)
        evals[r["key"]] = r["rel"]
    sel_maia = [json.loads(l) for l in open(SEL_MAIA_JSONL, encoding="utf-8")]
    sel_sf = [json.loads(l) for l in open(SEL_SF_JSONL, encoding="utf-8")]
    d14 = {json.loads(l)["i"]: json.loads(l)["cpl14"]
           for l in open(DEPTH14_JSONL, encoding="utf-8")}
    human = {}   # (bracket, src_idx) -> d10 cpl
    for b in C.BOT_BRACKET_INDICES:
        label = C.BRACKET_LABELS[b]
        path = f"training/checkpoints/v3_error/results_{label}.jsonl"
        for line in open(path, encoding="utf-8"):
            r = json.loads(line)
            human[(label, r["i"])] = r["cpl"]
    return positions, evals, sel_maia, sel_sf, d14, human


def cpl_of(evals, i, uci):
    b, a = evals.get(f"B|{i}"), evals.get(f"A|{i}|{uci}")
    if b is None or a is None:
        return None
    return max(0, b + a)


def rate(cpls):
    vals = [c for c in cpls if c is not None]
    if not vals:
        return None, 0
    return float(np.mean([c > ERROR_CPL for c in vals])), len(vals)


def main() -> int:
    os.makedirs(CHARTS, exist_ok=True)
    positions, evals, sel_maia, sel_sf, d14, human = load()
    pos_by_i = {r["i"]: r for r in positions}

    # ---- human targets (d10) per bracket, on the sampled positions ---------
    human_rates, human_err_sizes = {}, {}
    for b in C.BOT_BRACKET_INDICES:
        label = C.BRACKET_LABELS[b]
        cpls = [human.get((label, r["src_idx"])) for r in positions
                if r["bracket"] == label]
        vals = [c for c in cpls if c is not None]
        human_rates[label] = float(np.mean([c > ERROR_CPL for c in vals]))
        errs = [c for c in vals if c > ERROR_CPL]
        human_err_sizes[label] = (float(np.median(errs)) if errs else None,
                                  float(np.percentile(errs, 90)) if errs else None)

    # ---- depth-14 audit -----------------------------------------------------
    d10_cpl, d14_cpl, d14_bracket = [], [], []
    for i, c14 in d14.items():
        r = pos_by_i[i]
        c10 = human.get((r["bracket"], r["src_idx"]))
        if c10 is None:
            continue
        d10_cpl.append(c10)
        d14_cpl.append(c14)
        d14_bracket.append(r["bracket"])
    d10_cpl, d14_cpl = np.array(d10_cpl), np.array(d14_cpl)
    err10 = d10_cpl > ERROR_CPL
    survival = {}
    for b in C.BOT_BRACKET_INDICES:
        label = C.BRACKET_LABELS[b]
        m = np.array([x == label for x in d14_bracket]) & err10
        survival[label] = (float((d14_cpl[m] > ERROR_CPL).mean())
                           if m.sum() else None)
    surv_total = float((d14_cpl[err10] > ERROR_CPL).mean())
    inflation = 1.0 - surv_total
    # corrected human curve on the d14 subsample
    human_rates_d14 = {}
    for b in C.BOT_BRACKET_INDICES:
        label = C.BRACKET_LABELS[b]
        m = np.array([x == label for x in d14_bracket])
        human_rates_d14[label] = float((d14_cpl[m] > ERROR_CPL).mean()) \
            if m.sum() else None

    # ---- natural rates ------------------------------------------------------
    maia_rates = {t: {} for t in TEMPS}     # temp -> cond -> (rate, n)
    maia_sizes = {t: {} for t in TEMPS}     # temp -> cond -> (median, p90)
    for r in sel_maia:
        i, cond = r["i"], r["cond"]
        for ts, uci in r["picks"].items():
            t = float(ts)
            c = cpl_of(evals, i, uci)
            if c is None:
                continue
            maia_rates[t].setdefault(cond, []).append(c)
    for t in TEMPS:
        for cond in MAIA_RATINGS:
            vals = maia_rates[t].pop(cond, [])
            if not vals:
                maia_rates[t][cond] = (None, 0)
                maia_sizes[t][cond] = (None, None)
                continue
            maia_rates[t][cond] = (float(np.mean([v > ERROR_CPL for v in vals])),
                                   len(vals))
            errs = [v for v in vals if v > ERROR_CPL]
            maia_sizes[t][cond] = (float(np.median(errs)) if errs else None,
                                   float(np.percentile(errs, 90)) if errs else None)

    sf_rates, sf_sizes = {}, {}
    sf_by_elo = defaultdict(list)
    for r in sel_sf:
        c = cpl_of(evals, r["i"], r["uci"])
        if c is not None:
            sf_by_elo[r["elo"]].append(c)
    for elo, _mt in SF_SETTINGS + SF_SETTINGS_EXTRA:
        vals = sf_by_elo[elo]
        sf_rates[elo] = float(np.mean([v > ERROR_CPL for v in vals])) if vals else None
        errs = [v for v in vals if v > ERROR_CPL]
        sf_sizes[elo] = (float(np.median(errs)) if errs else None,
                         float(np.percentile(errs, 90)) if errs else None)

    # ---- chart 1: rates vs human -------------------------------------------
    midpoints = {"1000-1200": 1100, "1200-1400": 1300, "1400-1600": 1500,
                 "1600-1800": 1700, "1800-2000": 1900, "2000-2200": 2100,
                 "2200+": 2300}
    labels7 = [C.BRACKET_LABELS[b] for b in C.BOT_BRACKET_INDICES]
    xs = [midpoints[l] for l in labels7]
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.plot(xs, [human_rates[l] for l in labels7], "k-o", lw=2.5,
            label="measured HUMAN (depth 10)")
    ax.plot(xs, [human_rates_d14[l] for l in labels7], "k--s", lw=1.5,
            label=f"human re-measured @depth14 (survival {surv_total:.0%})")
    for t, style in zip(TEMPS, ["-^", "-d", "-v", "-x"]):
        ys = [maia_rates[t][c][0] for c in MAIA_RATINGS]
        label = "Maia argmax" if t == 0.0 else f"Maia T={t}"
        ax.plot(MAIA_RATINGS, ys, style, ms=5, label=label + (" (CURRENT)" if t == 1.0 else ""))
    for elo, _ in SF_SETTINGS + SF_SETTINGS_EXTRA:
        ax.plot([elo], [sf_rates[elo]], "r*", ms=14,
                label="Stockfish UCI_Elo (measured)" if elo == SF_SETTINGS[0][0] else None)
    ax.set_xlabel("rating / conditioning")
    ax.set_ylabel(f"P(cp loss > {ERROR_CPL})")
    ax.set_title("Natural error rates: engines vs measured humans (injection OFF)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(f"{CHARTS}/truth_rates_vs_human.png", dpi=150)
    plt.close(fig)

    # ---- chart 2: error SIZE vs temperature --------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(13, 5), sharey=False)
    for ax, (metric, mi, title) in zip(axes, [(0, 0, "median error size (cp)"),
                                              (1, 1, "p90 error size (cp)")]):
        for t, style in zip(TEMPS, ["-^", "-d", "-v", "-x"]):
            ys = [maia_sizes[t][c][mi] for c in MAIA_RATINGS]
            ax.plot(MAIA_RATINGS, ys, style, ms=5,
                    label=("argmax" if t == 0.0 else f"T={t}"))
        ys_h = [human_err_sizes[l][mi] for l in labels7]
        ax.plot(xs, ys_h, "k-o", lw=2, label="human")
        ax.set_xlabel("rating / conditioning")
        ax.set_ylabel(title)
        ax.set_title(f"Error {title} vs temperature")
    axes[0].legend(fontsize=8)
    fig.suptitle("Maia natural error sizes by sampling temperature vs humans")
    fig.tight_layout()
    fig.savefig(f"{CHARTS}/truth_sizes_vs_temp.png", dpi=150)
    plt.close(fig)

    # ---- chart 3: depth audit ----------------------------------------------
    fig, ax = plt.subplots(figsize=(9, 5))
    x = np.arange(len(labels7))
    ax.bar(x - 0.2, [human_rates[l] for l in labels7], 0.4,
           label="d10 error rate (adopted targets)")
    ax.bar(x + 0.2, [human_rates_d14[l] for l in labels7], 0.4,
           label="d14 re-measurement")
    for xi, l in zip(x, labels7):
        s = survival[l]
        if s is not None:
            ax.text(xi + 0.2, human_rates_d14[l] + 0.003, f"{s:.0%} surv",
                    ha="center", fontsize=7)
    ax.set_xticks(x, labels7, rotation=30)
    ax.set_ylabel(f"P(cp loss > {ERROR_CPL})")
    ax.set_title(f"Depth-10 vs depth-14 audit — total survival {surv_total:.0%} "
                 f"(inflation {inflation:.1%})")
    ax.legend()
    fig.tight_layout()
    fig.savefig(f"{CHARTS}/truth_depth_audit.png", dpi=150)
    plt.close(fig)

    # ---- report --------------------------------------------------------------
    def f(v, nd=3):
        return "n/a" if v is None else f"{v:.{nd}f}"

    L = ["# Truth Pass §1 — Natural Error Profiles & Root-Cause Report", "",
         "Injection OFF for every engine row. Positions: 45,003 stratified from "
         "the v3 error-calibration set; after-evals at depth 10 (calibration "
         "convention); depth-14 audit on 20,000.", "",
         "## Verdicts (numbers below)", "",
         f"1. **Double-counting (Stockfish bots):** Stockfish UCI_Elo 2100 "
         f"natural rate = {f(sf_rates.get(2100))}, UCI_Elo 2400 = "
         f"{f(sf_rates.get(2400))} vs human targets "
         f"{f(human_rates['2000-2200'])}/{f(human_rates['2200+'])}. Injection "
         "probability in the app is the FULL measured human rate, un-netted "
         "(verbatim audit, errorModel.ts computeInjectionProbability) — see "
         "the top-up decision in the §2 report.",
         f"2. **Maia natural vs human (the Viktor question):** at 1900/T=1.0, "
         f"Maia's natural rate = {f(maia_rates[1.0][1900][0])} vs human "
         f"{f(human_rates['1800-2000'])}; size profile in the size table. "
         "Viktor's collapse must be read against THIS curve — no injection "
         "path exists for Maia bots.",
         f"3. **Depth-10 inflation:** {inflation:.1%} of d10 '>100cp losses' "
         f"do NOT survive depth 14 (survival {surv_total:.1%}). "
         + ("Exceeds the 10% threshold — depth-corrected targets are used "
            "downstream." if inflation > INFLATION_FLAG else
            "Within the 10% threshold — d10 targets stand."),
         "4. **Move-8 (playtest) resolved:** 8...Ne4?? was a natural Maia "
         "policy-sampled move on a normal 1.40s sampled-think path; no "
         "premove possible at 586s (10s arming threshold); the 0.25s "
         "'instant' entry is a phantom from a superseded duplicate botTurn "
         "(logThinkTime fires before the botGen check) — instrumentation bug, "
         "fixed in §3.", "",
         "## Natural error rates (P(cpl>100))", "",
         "| Engine / temp | 1100 | 1300 | 1500 | 1700 | 1900 |",
         "|---|---|---|---|---|---|"]
    for t in TEMPS:
        name = "Maia argmax" if t == 0.0 else f"Maia T={t}"
        L.append(f"| {name} | {f(maia_rates[t][1100][0])} | {f(maia_rates[t][1300][0])} "
                 f"| {f(maia_rates[t][1500][0])} | {f(maia_rates[t][1700][0])} "
                 f"| {f(maia_rates[t][1900][0])} |")
    L += [f"| **Human (d10)** | {f(human_rates['1000-1200'])} | {f(human_rates['1200-1400'])} "
          f"| {f(human_rates['1400-1600'])} | {f(human_rates['1600-1800'])} | {f(human_rates['1800-2000'])} |",
          f"| **Human (d14)** | {f(human_rates_d14['1000-1200'])} | {f(human_rates_d14['1200-1400'])} "
          f"| {f(human_rates_d14['1400-1600'])} | {f(human_rates_d14['1600-1800'])} | {f(human_rates_d14['1800-2000'])} |",
          "",
          "| Stockfish | rate | n |", "|---|---|---|"]
    for elo, _ in SF_SETTINGS + SF_SETTINGS_EXTRA:
        L.append(f"| UCI_Elo {elo} | {f(sf_rates.get(elo))} | {len(sf_by_elo[elo]):,} |")
    L += ["", "## Error sizes (median / p90 cp loss of errors)", "",
          "| Engine / temp | 1100 | 1500 | 1900 |", "|---|---|---|---|"]
    for t in TEMPS:
        name = "Maia argmax" if t == 0.0 else f"Maia T={t}"
        row = f"| {name} |"
        for cond in (1100, 1500, 1900):
            med, p90 = maia_sizes[t][cond]
            row += f" {f(med,0)} / {f(p90,0)} |"
        L.append(row)
    row = "| **Human** |"
    for l in ("1000-1200", "1400-1600", "1800-2000"):
        med, p90 = human_err_sizes[l]
        row += f" {f(med,0)} / {f(p90,0)} |"
    L.append(row)
    L += ["", "## Depth-14 audit per bracket", "",
          "| Bracket | d10 rate | d14 rate | d10-error survival |", "|---|---|---|---|"]
    for l in labels7:
        L.append(f"| {l} | {f(human_rates[l])} | {f(human_rates_d14[l])} | {f(survival[l],2)} |")
    L += ["", "## Charts", "",
          "![rates](charts/truth_rates_vs_human.png)",
          "![sizes](charts/truth_sizes_vs_temp.png)",
          "![depth](charts/truth_depth_audit.png)"]
    with open(OUT_MD, "w", encoding="utf-8") as fh:
        fh.write("\n".join(L) + "\n")
    print(f"[report] wrote {OUT_MD}", flush=True)
    # machine-readable summary for §2
    summary = {
        "human_rates_d10": human_rates, "human_rates_d14": human_rates_d14,
        "survival_total": surv_total, "inflation": inflation,
        "maia_rates": {str(t): {str(c): maia_rates[t][c][0] for c in MAIA_RATINGS}
                       for t in TEMPS},
        "sf_rates": {str(k): v for k, v in sf_rates.items()},
        "maia_sizes": {str(t): {str(c): maia_sizes[t][c] for c in MAIA_RATINGS}
                       for t in TEMPS},
        "sf_sizes": {str(k): v for k, v in sf_sizes.items()},
        "human_err_sizes": human_err_sizes,
    }
    with open(f"{CKPT}/summary.json", "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)
    print(f"[report] wrote {CKPT}/summary.json", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
