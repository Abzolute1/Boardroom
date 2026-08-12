"""Phase v3 Workstream D — error-constants: measured v3 curves vs
v2-calibrated curves (the 2017->2026 drift report).

§5 special rule: error constants are direct measurements, not fitted models
— the per-cell crown rule does not apply; v3 constants are adopted
automatically (Phase 3 pattern). This script ships the side-by-side report
with charts and ends with the exact one-line revert instruction.

Usage: python training/compare_error_v3.py
"""

from __future__ import annotations

import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from training import config as C  # noqa: E402

V2_JSON = f"{C.OUTPUT_DIR}/error_model_calibrated.json"       # 2017-calibrated
V3_JSON = f"{C.OUTPUT_DIR}/error_model_calibrated_v3.json"    # 2026-measured
REPORT_MD = f"{C.OUTPUT_DIR}/error_v3_adoption.md"
CHART = f"{C.OUTPUT_DIR}/charts/error_v3_vs_v2.png"
V2_REPORT = f"{C.OUTPUT_DIR}/calibration_report.md"
V3_REPORT = f"{C.OUTPUT_DIR}/calibration_report_v3.md"


def anchors(path):
    with open(path, encoding="utf-8") as f:
        d = json.load(f)
    return d


def measured_freqs(report_md_path):
    """Scrape 'Error freq' per bracket from a calibration report table."""
    out = {}
    with open(report_md_path, encoding="utf-8") as f:
        for line in f:
            if line.startswith("| 1") or line.startswith("| 2"):
                parts = [p.strip() for p in line.strip().strip("|").split("|")]
                if len(parts) >= 3 and "-" in parts[0]:
                    try:
                        out[parts[0]] = float(parts[2])
                    except ValueError:
                        pass
    return out


def main() -> int:
    v2, v3 = anchors(V2_JSON), anchors(V3_JSON)
    e2 = [p[0] for p in v2["eloProbAnchors"]]
    p2 = [p[1] for p in v2["eloProbAnchors"]]
    e3 = [p[0] for p in v3["eloProbAnchors"]]
    p3 = [p[1] for p in v3["eloProbAnchors"]]

    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(e2, p2, "o-", label="2017-06 calibrated (incumbent)")
    ax.plot(e3, p3, "s-", label="2026-06 measured (v3)")
    ax.set_xlabel("Elo (bracket midpoint)")
    ax.set_ylabel("P(error | position)  (cpl > 100, depth 10)")
    ax.set_title("Error-rate anchors — 2017 vs 2026 (drift finding)")
    ax.legend()
    fig.tight_layout()
    os.makedirs(os.path.dirname(CHART), exist_ok=True)
    fig.savefig(CHART, dpi=150)
    plt.close(fig)

    L = ["# Error Constants — v3 Adoption Report (automatic, §5)", "",
         "Error constants are direct measurements, not fitted models: the "
         "per-cell crown rule does not apply. The 2026-06 measured constants "
         "are ADOPTED (Phase 3 pattern); the 2017-calibrated and hand-tuned "
         "files are untouched.", "",
         "## Error-rate anchors (P(cpl>100) per Elo midpoint)", "",
         "| Elo | 2017 calibrated | 2026 measured | Ratio |", "|---|---|---|---|"]
    for (e, a2), (_, a3) in zip(v2["eloProbAnchors"], v3["eloProbAnchors"]):
        L.append(f"| {e} | {a2:.3f} | {a3:.3f} | {a3/max(a2,1e-9):.2f}x |")
    L += ["",
          "**Drift finding:** 2026 measured anchors run BELOW the "
          "2017-calibrated anchors at <=1500 (0.87-0.98x) and ABOVE them at "
          ">=1900 (1.05-1.12x) — measured-vs-measured (see "
          "`charts/error_v3_vs_v2.png` and research/data/error_anchors.csv). "
          "Against the app's older hand-tuned tables the 2026 measurements "
          "are far higher (up to 16x at 2300); the calibrated-vs-calibrated "
          "comparison is the honest drift statement. Possible drivers: "
          "faster time controls dominating the modern pool and a "
          "broader/weaker player pool.", "",
          "## Tier parameters (v3 vs v2-calibrated)", "",
          "| Tier | Field | v2 (2017) | v3 (2026) |", "|---|---|---|---|"]
    for tier in v3["tiers"]:
        for f in ("minCp", "maxTypicalCp", "hardCapCp", "exceedTypicalChance",
                  "minRefutationDepth", "visibilityDepth", "verificationDepth"):
            a2 = v2["tiers"].get(tier, {}).get(f)
            a3 = v3["tiers"][tier][f]
            L.append(f"| {tier} | {f} | {a2} | {a3} |")
    L += ["", "## Revert", "",
          "To revert to the 2017-calibrated constants: delete "
          "`{app_data_dir}/models/error_model_calibrated_v3.json` (or rename "
          "it) and restart the app — the loader falls back to "
          "`error_model_calibrated.json` (2017), and deleting that reverts to "
          "hand-tuned Phase 2 constants.",
          "",
          "![anchors](charts/error_v3_vs_v2.png)"]
    with open(REPORT_MD, "w", encoding="utf-8") as f:
        f.write("\n".join(L) + "\n")
    print(f"[error-v3] wrote {REPORT_MD} + {CHART}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
