"""Consolidation Workstream C — repertoire simulation charts + report
(standing rule: no validation without charts).

Reads training/output/repertoire_simulation.json (from
src/__tests__/repertoire-simulation.test.ts); writes per-color distribution
charts (observed vs pool-weight shares per character) and
training/output/repertoire_simulation.md.

Usage: python training/report_repertoires.py
"""

from __future__ import annotations

import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

SIM_JSON = "training/output/repertoire_simulation.json"
REPORT_MD = "training/output/repertoire_simulation.md"
CHART = "training/output/charts/repertoire_simulation.png"


def main() -> int:
    sim = json.load(open(SIM_JSON, encoding="utf-8"))
    chars = sim["characters"]
    os.makedirs(os.path.dirname(CHART), exist_ok=True)

    fig, axes = plt.subplots(len(chars), 2, figsize=(12, 2.2 * len(chars)))
    for row, (cid, data) in enumerate(chars.items()):
        for col, side in enumerate(("white", "black")):
            ax = axes[row][col]
            rows = data[side]
            labels = [r["line"] for r in rows]
            x = np.arange(len(labels))
            w = 0.38
            ax.bar(x - w / 2, [r["expected"] for r in rows], w, label="pool weight", color="gray")
            ax.bar(x + w / 2, [r["observed"] for r in rows], w, label="observed (200 starts)", color="tab:blue")
            ax.set_xticks(x, [l[:18] for l in labels], fontsize=5, rotation=45, ha="right")
            ax.set_title(f"{cid} as {side}", fontsize=8)
            if row == 0 and col == 0:
                ax.legend(fontsize=6)
    fig.suptitle("Opening-line distribution vs pool weights (≥200 seeded game starts per character per color)")
    fig.tight_layout()
    fig.savefig(CHART, dpi=150)
    plt.close(fig)

    L = ["# Repertoire Simulation (Workstream C)", "",
         f"{sim['gameStarts']} seeded game starts per Maia character per color,",
         "real `public/repertoires/openings_v2.json`, per-game seeded picks.",
         ""]
    for cid, data in chars.items():
        L.append(f"## {cid}")
        for side in ("white", "black"):
            L.append(f"- as **{side}** (pool {len(data['pool' + side.capitalize()])} lines):")
            for r in data[side]:
                L.append(f"  - {r['line']}: expected {r['expected']:.1%}, observed {r['observed']:.1%}")
            if side == "black":
                L.append(f"  - (off-pool exits): {data['blackOffPool']:.1%}")
        L.append("")
    L.append(f"![distributions](charts/repertoire_simulation.png)")
    with open(REPORT_MD, "w", encoding="utf-8") as f:
        f.write("\n".join(L) + "\n")
    print(f"[repertoires] wrote {REPORT_MD} + {CHART}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
