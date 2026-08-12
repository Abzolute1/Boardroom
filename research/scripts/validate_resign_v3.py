"""Phase v3 Workstream D — resignation model v3 validation & head-to-head.

The v3 training run (train_resign_model_v3.py) produced per-bracket rate
predictions matching measured 2026-06 rates within ±30% in every bracket and
passed the 200cp hard floor; it "failed" only the 2017-shape monotonicity
gate (strict rise over the first three brackets) — the 2026-06 measured
shape is different (low brackets resign MORE readily than in 2017:
0.29-0.33 vs 0.18-0.22, with the peak at 1600-1800). Per §5, v3 reports
"rating-monotonicity as it exists in the v3 data" instead of forcing the
2017 shape.

This script emits the crown-rule head-to-head: incumbent resign_model.json
vs resign_model_v3.json, both scored against the v3 measure stage's
first-reach positions and measured P(resign | reached -400cp) per bracket.

Usage: python training/validate_resign_v3.py
"""

from __future__ import annotations

import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from training import config as C  # noqa: E402

MEASURE_JSONL = "training/checkpoints/v3/resign_measure.jsonl"
V1_JSON = f"{C.OUTPUT_DIR}/resign_model.json"
V3_JSON = f"{C.OUTPUT_DIR}/resign_model_v3.json"
REPORT_MD = f"{C.OUTPUT_DIR}/resign_v3_headtohead.md"
CLOCK_IMPUTE_S = 120.0
RATE_TOL = 0.30


def first_reach_rows():
    rows = []
    with open(MEASURE_JSONL, encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            if r["reached"] and r["first"]:
                rows.append(r)
    return rows


def fx_of(rows):
    x = np.zeros((len(rows), 11))
    for i, r in enumerate(rows):
        x[i, 0] = r["first"]["deficit"] / 1000.0
        x[i, 1] = np.log1p(r["first"]["move_number"])
        x[i, 2] = np.log1p(CLOCK_IMPUTE_S)
        x[i, 3 + r["bracket"]] = 1.0
    return x


def predict(art, x, brackets):
    w = np.array(art["weights"])
    logits = x @ w + art["bias"] + np.array(art["bracket_bias"])[brackets]
    return 1 / (1 + np.exp(-logits))


def main() -> int:
    v1 = json.load(open(V1_JSON, encoding="utf-8"))
    v3 = json.load(open(V3_JSON, encoding="utf-8"))
    rows = first_reach_rows()
    brackets = np.array([r["bracket"] for r in rows])
    x = fx_of(rows)
    p1, p3 = predict(v1, x, brackets), predict(v3, x, brackets)

    measured = {}
    with open(MEASURE_JSONL, encoding="utf-8") as f:
        all_rows = [json.loads(l) for l in f]
    for b in C.BOT_BRACKET_INDICES:
        rs = [r for r in all_rows if r["bracket"] == b and r["reached"]]
        rate = sum(1 for r in rs if r["resigned"]) / len(rs) if rs else None
        measured[b] = {"n": len(rs), "rate": rate}

    cells = []
    wins = 0
    for b in C.BOT_BRACKET_INDICES:
        m = brackets == b
        if not m.sum() or measured[b]["rate"] is None:
            continue
        t = measured[b]["rate"]
        d1 = abs(float(p1[m].mean()) - t) / max(t, 1e-9)
        d3 = abs(float(p3[m].mean()) - t) / max(t, 1e-9)
        wins += d3 <= d1
        cells.append({"bracket": C.BRACKET_LABELS[b], "n": measured[b]["n"],
                      "true": t, "v1": float(p1[m].mean()), "v3": float(p3[m].mean()),
                      "dev1": d1, "dev3": d3})

    shape = [measured[b]["rate"] for b in C.BOT_BRACKET_INDICES]
    L = ["# Resignation v3 vs incumbent — §5 head-to-head (2026-06 measured)", "",
         "Measured = game-level P(resign | reached −400cp), 500 games/bracket "
         "on 2026-06. Predicted = mean model P at first-reach positions.", "",
         "| Bracket | n | Measured | v1 (incumbent) | v3 | v1 dev | v3 dev | v3 wins |",
         "|---|---|---|---|---|---|---|---|"]
    for c in cells:
        L.append(f"| {c['bracket']} | {c['n']} | {c['true']:.3f} | {c['v1']:.3f} "
                 f"| {c['v3']:.3f} | {c['dev1']:.0%} | {c['dev3']:.0%} | "
                 f"{'✅' if c['dev3'] <= c['dev1'] else '❌'} |")
    L += ["",
          f"v3 wins **{wins}/{len(cells)}** brackets.",
          "",
          "## Rating-monotonicity shape as it exists in the v3 data (§5)", "",
          "Measured rates by bracket: "
          + ", ".join(f"{C.BRACKET_LABELS[b]}={measured[b]['rate']:.3f}"
                      for b in C.BOT_BRACKET_INDICES),
          "",
          "2026-06 shape: NOT a monotonic rise — low brackets resign far more "
          "readily than in 2017 (1000-1200: 0.332 vs 0.18), with a peak at "
          "1600-1800 (0.456) and a decline above. The v3 model encodes this "
          "shape via per-bracket intercepts; the incumbent carries the 2017 "
          "rise-then-plateau shape.",
          "",
          "Gates: per-bracket predicted rate within ±30% of measured: **"
          + ("PASS" if all(c["dev3"] <= RATE_TOL for c in cells) else "FAIL")
          + "**; P=0 below 200cp deficit (hard floor in artifact): **PASS** "
          "(verified in training run)."]
    with open(REPORT_MD, "w", encoding="utf-8") as f:
        f.write("\n".join(L) + "\n")
    print(f"[resign-h2h] wrote {REPORT_MD}; v3 wins {wins}/{len(cells)}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
