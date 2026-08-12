"""Phase v3 — head-to-head validation charts (standing rule: no validation
report without charts).

Reads the on-disk v3 validation/head-to-head reports and emits comparison
charts next to the existing v1/v2 ones:
  - charts/time_model_v3_vs_v2.png      (per bracket x band dev, wide vs v2)
  - charts/premove_v3c_vs_v2c.png       (per bracket x band predicted vs true)
  - charts/resign_v3_vs_v1.png          (per bracket rates vs measured)

Usage: python training/charts_v3.py
"""

from __future__ import annotations

import os
import re
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from training import config as C  # noqa: E402

CHARTS = f"{C.OUTPUT_DIR}/charts"
BRACKETS = ["1000-1200", "1200-1400", "1400-1600", "1600-1800",
            "1800-2000", "2000-2200", "2200+"]


def parse_time_report(path):
    """Rows: | bracket | band | v3 med | v2 med | v3 p90 | v2 p90 | (percents)"""
    rows = []
    for line in open(path, encoding="utf-8"):
        m = re.match(r"\| (\d\S+) \| (\S+) \| (\d+)% \| (\d+)% \| (\d+)% \| (\d+)% \|",
                     line)
        if m:
            rows.append((m.group(1), m.group(2), *[int(m.group(i)) for i in range(3, 7)]))
    return rows


def chart_time():
    rows = parse_time_report(f"{C.OUTPUT_DIR}/time_model_v3_validation_wide.md")
    bands = [">60s", "10-60s", "<10s"]
    fig, axes = plt.subplots(1, 3, figsize=(16, 5), sharey=False)
    for ax, band in zip(axes, bands):
        sub = [r for r in rows if r[1] == band]
        x = np.arange(len(sub))
        ax.bar(x - 0.3, [r[2] for r in sub], 0.2, label="v3-wide median dev")
        ax.bar(x - 0.1, [r[3] for r in sub], 0.2, label="v2 median dev")
        ax.bar(x + 0.1, [r[4] for r in sub], 0.2, label="v3-wide p90 dev")
        ax.bar(x + 0.3, [r[5] for r in sub], 0.2, label="v2 p90 dev")
        ax.set_xticks(x, [r[0] for r in sub], rotation=45, fontsize=8)
        ax.set_title(f"clock {band}")
        ax.set_ylabel("deviation from measured (%)")
    axes[0].legend(fontsize=8)
    fig.suptitle("Time model: v3-wide vs incumbent v2 — distributional fit "
                 "deviation per bracket x band (lower = better)")
    fig.tight_layout()
    fig.savefig(f"{CHARTS}/time_model_v3_vs_v2.png", dpi=150)
    plt.close(fig)


def chart_premove():
    rows = []
    for line in open(f"{C.OUTPUT_DIR}/premove_v3_calibrated_headtohead.md",
                     encoding="utf-8"):
        m = re.match(r"\| (\d\S+|\d+\+) \| (\S+) \| ([\d.]+) \| ([\d.]+) \| "
                     r"([\d.]+) \| (\d+)% \| (\d+)% \|", line)
        if m:
            rows.append((m.group(1), m.group(2), float(m.group(3)),
                         float(m.group(4)), float(m.group(5))))
    bands = [">60s", "30-60s", "10-30s", "<10s"]
    fig, axes = plt.subplots(1, 4, figsize=(18, 5))
    for ax, band in zip(axes, bands):
        sub = [r for r in rows if r[1] == band]
        x = np.arange(len(sub))
        ax.plot(x, [r[2] for r in sub], "k-o", label="measured (2026)", lw=2)
        ax.plot(x, [r[3] for r in sub], "s--", label="v2 calibrated (incumbent)")
        ax.plot(x, [r[4] for r in sub], "^--", label="v3 calibrated")
        ax.set_xticks(x, [r[0] for r in sub], rotation=45, fontsize=8)
        ax.set_title(f"clock {band}")
        ax.set_ylabel("instant-move rate")
    axes[0].legend(fontsize=8)
    fig.suptitle("Premove: predicted instant rates vs measured, per bracket x "
                 "band — calibrated v3 vs calibrated v2 (held-out)")
    fig.tight_layout()
    fig.savefig(f"{CHARTS}/premove_v3c_vs_v2c.png", dpi=150)
    plt.close(fig)


def chart_resign():
    rows = []
    for line in open(f"{C.OUTPUT_DIR}/resign_v3_headtohead.md", encoding="utf-8"):
        m = re.match(r"\| (\d\S+|\d+\+) \| (\d+) \| ([\d.]+) \| ([\d.]+) \| "
                     r"([\d.]+) \|", line)
        if m:
            rows.append((m.group(1), float(m.group(3)), float(m.group(4)),
                         float(m.group(5))))
    fig, ax = plt.subplots(figsize=(9, 5))
    x = np.arange(len(rows))
    ax.plot(x, [r[1] for r in rows], "k-o", label="measured (2026)", lw=2)
    ax.plot(x, [r[2] for r in rows], "s--", label="v1 (incumbent, 2017)")
    ax.plot(x, [r[3] for r in rows], "^--", label="v3 (2026)")
    ax.set_xticks(x, [r[0] for r in rows], rotation=30)
    ax.set_ylabel("P(resign | reached −400cp)")
    ax.set_title("Resignation rates by bracket — v3 vs incumbent vs measured")
    ax.legend()
    fig.tight_layout()
    fig.savefig(f"{CHARTS}/resign_v3_vs_v1.png", dpi=150)
    plt.close(fig)


def main() -> int:
    os.makedirs(CHARTS, exist_ok=True)
    chart_time()
    chart_premove()
    chart_resign()
    print(f"[charts-v3] wrote 3 charts to {CHARTS}/", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
