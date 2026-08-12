"""Phase v3 Workstream E — export the underlying numbers of every v3 claim
as CSVs into research/data/ (so anyone can verify without rerunning anything).

Sources: the on-disk v3 reports (dataset_report_v3.json, the three
head-to-head markdowns, error_v3_adoption.md, both instant_population
bands4 JSONs). Also writes a ~100k-row sample of the v3 moves dataset
(§6.7: no full derived dataset, no usernames — moves.parquet carries no
identity columns).

Usage: python training/export_research.py
"""

from __future__ import annotations

import csv
import json
import os
import re
import sys

import numpy as np
import pyarrow.parquet as pq

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from training import config as C  # noqa: E402
from training import config_v3 as CV3  # noqa: E402

OUT = "research/data"
BRACKETS = C.BRACKET_LABELS


def write_csv(name, header, rows):
    os.makedirs(OUT, exist_ok=True)
    with open(f"{OUT}/{name}", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)
    print(f"[export] {name} ({len(rows)} rows)", flush=True)


def dataset_summary():
    rep26 = json.load(open(CV3.DATASET_REPORT_JSON, encoding="utf-8"))
    rep17 = json.load(open("training/output/dataset_report.json", encoding="utf-8"))
    rows = []
    for lb in BRACKETS:
        p26, p17 = rep26["per_bracket"][lb], rep17["per_bracket"][lb]
        rows.append([lb, p26["moves"], p17["moves"], p26["games"], p17["games"],
                     round(p26["flag_rate"], 5), round(p17["flag_rate"], 5)])
    write_csv("dataset_summary.csv",
              ["bracket", "moves_2026", "moves_2017", "games_2026", "games_2017",
               "flag_rate_2026", "flag_rate_2017"], rows)


def instant_rates():
    b26 = json.load(open("training/data/v3/instant_population_bands4.json",
                         encoding="utf-8"))
    b17 = json.load(open("training/data/instant_population_bands4.json",
                         encoding="utf-8"))
    rows = []
    for lb in BRACKETS:
        for band in [">60s", "30-60s", "10-30s", "<10s"]:
            i26 = b26["bands"][band]["instant"][lb]
            n26 = b26["bands"][band]["normal"][lb]
            i17 = b17["bands"][band]["instant"][lb]
            n17 = b17["bands"][band]["normal"][lb]
            rows.append([lb, band, i26, n26, round(i26 / max(i26 + n26, 1), 5),
                         i17, n17, round(i17 / max(i17 + n17, 1), 5)])
    write_csv("instant_rates_by_band.csv",
              ["bracket", "band", "instant_2026", "normal_2026", "rate_2026",
               "instant_2017", "normal_2017", "rate_2017"], rows)


def time_model_cells():
    rows = []
    for line in open("training/output/time_model_v3_validation_wide.md",
                     encoding="utf-8"):
        m = re.match(r"\| (\d\S+) \| (\S+) \| (\d+)% \| (\d+)% \| (\d+)% \| (\d+)% \|",
                     line)
        if m:
            rows.append([m.group(1), m.group(2)] + [int(m.group(i)) for i in range(3, 7)])
    write_csv("time_model_fit_cells.csv",
              ["bracket", "band", "v3wide_median_dev_pct", "v2_median_dev_pct",
               "v3wide_p90_dev_pct", "v2_p90_dev_pct"], rows)


def premove_cells():
    rows = []
    for line in open("training/output/premove_v3_calibrated_headtohead.md",
                     encoding="utf-8"):
        m = re.match(r"\| (\d\S+|\d+\+) \| (\S+) \| ([\d.]+) \| ([\d.]+) \| "
                     r"([\d.]+) \| (\d+)% \| (\d+)% \|", line)
        if m:
            rows.append([m.group(1), m.group(2), m.group(3), m.group(4),
                         m.group(5), m.group(6), m.group(7)])
    write_csv("premove_cells.csv",
              ["bracket", "band", "true_rate_2026", "v2_calibrated",
               "v3_calibrated", "v2c_dev_pct", "v3c_dev_pct"], rows)


def resign_rates():
    rows = []
    for line in open("training/output/resign_v3_headtohead.md", encoding="utf-8"):
        m = re.match(r"\| (\d\S+|\d+\+) \| (\d+) \| ([\d.]+) \| ([\d.]+) \| "
                     r"([\d.]+) \| (\d+)% \| (\d+)% \|", line)
        if m:
            rows.append([m.group(1), m.group(2), m.group(3), m.group(4),
                         m.group(5), m.group(6), m.group(7)])
    write_csv("resign_rates.csv",
              ["bracket", "n_reached", "measured_2026", "v1_incumbent",
               "v3", "v1_dev_pct", "v3_dev_pct"], rows)


def error_anchors():
    v2 = json.load(open("training/output/error_model_calibrated.json",
                        encoding="utf-8"))
    v3 = json.load(open("training/output/error_model_calibrated_v3.json",
                        encoding="utf-8"))
    rows = []
    for (e, a2), (_, a3) in zip(v2["eloProbAnchors"], v3["eloProbAnchors"]):
        rows.append([e, a2, a3, round(a3 / max(a2, 1e-9), 3)])
    write_csv("error_anchors.csv",
              ["elo", "p_error_2017", "p_error_2026", "ratio"], rows)


def moves_sample(n=100_000, seed=20260802):
    """Uniform ~100k-row sample of v3 moves.parquet (no identity columns)."""
    rng = np.random.default_rng(seed)
    pf = pq.ParquetFile(CV3.MOVES_PARQUET)
    total = pf.metadata.num_rows
    take_per_batch = n / total
    parts = []
    for batch in pf.iter_batches(batch_size=2_000_000):
        mask = rng.random(batch.num_rows) < take_per_batch * 1.05
        sub = batch.filter(mask)
        if sub.num_rows:
            parts.append(sub)
    import pyarrow as pa
    table = pa.Table.from_batches(parts)
    if table.num_rows > n:
        idx = np.sort(rng.choice(table.num_rows, n, replace=False))
        table = table.take(pa.array(idx))
    os.makedirs(OUT, exist_ok=True)
    pq.write_table(table, f"{OUT}/moves_sample_100k.parquet", compression="zstd")
    print(f"[export] moves_sample_100k.parquet ({table.num_rows:,} rows)", flush=True)


def main() -> int:
    dataset_summary()
    instant_rates()
    time_model_cells()
    premove_cells()
    resign_rates()
    error_anchors()
    moves_sample()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
