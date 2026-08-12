"""Truth Pass §2 — compute the top-up injection constants (Stockfish bots).

Injection was verbatim-confirmed UN-netted (errorModel.ts
computeInjectionProbability: the full measured human rate, nothing
subtracted). The fix: per anchor rating,
    p_inject = max(0, human_target − natural_rate)
with:
  - human_target: the measured human error rates per bracket midpoint —
    depth-14-corrected when the §1.3 audit found >10% depth-10 inflation
    (it reports inflation; this script uses the corrected curve in that
    case and says so),
  - natural_rate: the §1.2 measured Stockfish natural curve (UCI_Elo
    1320/1900/2100/2400), linearly interpolated between measured points and
    clamped outside them (documented limitation: exact only at measured
    settings; the roster consumers are Mira 2100 and Goran 2400, both
    measured).

Error-model structure UNCHANGED (same size bands, refutation tiers, MultiPV
rule, context modifiers, never-inject guard) — only the probability anchors
change. Output: training/output/error_model_calibrated_v4.json (new
versioned file; v3, 2017-calibrated and hand-tuned files untouched).

Usage: python training/generate_topup_constants.py
"""

from __future__ import annotations

import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
CKPT = "training/checkpoints/v3_truth"
V3_JSON = "training/output/error_model_calibrated_v3.json"
V4_JSON = "training/output/error_model_calibrated_v4.json"
REPORT_MD = "training/output/error_v4_topup.md"

# anchor elo -> human bracket label
ANCHOR_BRACKET = {1100: "1000-1200", 1300: "1200-1400", 1500: "1400-1600",
                  1700: "1600-1800", 1900: "1800-2000", 2100: "2000-2200",
                  2300: "2200+"}


def natural_at(elo: int, curve: dict[int, float]) -> float:
    """Linear interpolation between measured points, clamped outside."""
    pts = sorted(curve)
    if elo <= pts[0]:
        return curve[pts[0]]
    if elo >= pts[-1]:
        return curve[pts[-1]]
    for a, b in zip(pts, pts[1:]):
        if a <= elo <= b:
            t = (elo - a) / (b - a)
            return curve[a] + t * (curve[b] - curve[a])
    return curve[pts[-1]]


def main() -> int:
    summary = json.load(open(f"{CKPT}/summary.json", encoding="utf-8"))
    sf_natural = {int(k): v for k, v in summary["sf_rates"].items()
                  if v is not None}
    use_d14 = summary["inflation"] > 0.10
    human = summary["human_rates_d14" if use_d14 else "human_rates_d10"]

    v3 = json.load(open(V3_JSON, encoding="utf-8"))
    rows, anchors = [], []
    for elo, p_h in v3["eloProbAnchors"]:
        bracket = ANCHOR_BRACKET[elo]
        target = human[bracket]
        nat = natural_at(elo, sf_natural)
        topup = max(0.0, target - nat)
        anchors.append([elo, round(topup, 4)])
        rows.append({"elo": elo, "bracket": bracket, "human_d10": p_h,
                     "human_target": target, "natural": round(nat, 4),
                     "topup": round(topup, 4)})

    v4 = dict(v3)
    v4["eloProbAnchors"] = anchors
    v4["dataset"] = ("lichess_2026-06, top-up = max(0, human"
                     f"{'_d14' if use_d14 else ''} - sf_natural) (truth pass)")
    v4["natural_curve_uci_elo"] = {str(k): round(v, 4)
                                   for k, v in sorted(sf_natural.items())}
    with open(V4_JSON, "w", encoding="utf-8") as f:
        json.dump(v4, f, indent=2)

    L = ["# Error Constants v4 — Natural-Rate Top-Up (Truth Pass §2)", "",
         "Injection was verbatim-confirmed un-netted. Fix: "
         "`p_inject = max(0, human_target - natural)` per anchor rating. "
         "Structure unchanged — ONLY the probability anchors differ from v3.",
         "",
         f"- Human targets: **{'depth-14-corrected' if use_d14 else 'depth-10'}** "
         f"(§1.3 inflation = {summary['inflation']:.1%}, threshold 10%)",
         f"- Natural curve (measured): "
         + ", ".join(f"UCI_Elo {k} = {v:.3f}" for k, v in sorted(sf_natural.items()))
         + " — linear interpolation, clamped outside measured points "
           "(exact at the roster settings 2100/2400).", "",
         "| Elo | Human v3 (d10) | Human target | SF natural | v4 top-up |",
         "|---|---|---|---|---|"]
    for r in rows:
        L.append(f"| {r['elo']} | {r['human_d10']:.3f} | {r['human_target']:.3f} "
                 f"| {r['natural']:.3f} | **{r['topup']:.3f}** |")
    L += ["",
          "Any cell where natural EXCEEDS the human target gets injection 0 — "
          "no attempt is made to make the engine play better than its natural "
          "strength.", "",
          f"Wrote `{V4_JSON}`; v3/2017/hand-tuned files untouched. Loader "
          "precedence: v4 > v3 > 2017-calibrated > hand-tuned."]
    with open(REPORT_MD, "w", encoding="utf-8") as f:
        f.write("\n".join(L) + "\n")
    print(f"[v4] wrote {V4_JSON} and {REPORT_MD}", flush=True)
    for r in rows:
        print(f"  {r['elo']}: human {r['human_target']:.3f} - natural "
              f"{r['natural']:.3f} = {r['topup']:.3f}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
