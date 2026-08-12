"""Consolidation Workstream A — v5 error constants: delivery-corrected top-up.

The v4 top-up assumed every passed roll delivers an error (p_inject =
max(0, human_d14 − natural)). The repaired-gate measurement
(src/__tests__/truth-headtohead.test.ts) shows the real pipeline delivers
only a fraction of p: humans blunder with moves OUTSIDE the engine's
MultiPV-5, so most positions offer no in-band candidate, and the refutation
check rejects mis-sized or obvious candidates. v5 corrects the anchors by
the empirically measured delivery ratio through the real maybeInjectError:

    k(rating)      = target_delivery / measured_delivery  (from the v4 run)
    p_v5(elo)      = clip(p_v4(elo) × k(elo), 0, P_MAX)

Because the measured delivery scales linearly with the anchors (p_i is
proportional to the anchor and the funnel downstream is anchor-independent),
this lands the DELIVERED rate on the depth-14-corrected human targets —
all context-modifier and funnel effects are inside the measurement. Where
the correction would exceed P_MAX the residual under-delivery is documented
(better a documented shortfall than an error model that hunts for errors on
nearly every move).

Size tiers are IDENTICAL to v3/v4 (error SIZES are unchanged); only the
probability anchors differ. Reads:
  training/output/error_model_calibrated_v4.json  (top-up anchors + tiers)
  training/output/truth_headtohead.json           (measured v4 delivery)
Writes:
  training/output/error_model_calibrated_v5.json
  training/output/error_v5_delivery_correction.md

Usage: python training/generate_topup_constants_v5.py
"""

from __future__ import annotations

import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

V4_JSON = "training/output/error_model_calibrated_v4.json"
HH_JSON = "training/output/truth_headtohead.json"
V5_JSON = "training/output/error_model_calibrated_v5.json"
REPORT_MD = "training/output/error_v5_delivery_correction.md"

# Cap on corrected anchors (documented design choice): above this the model
# would hunt for an error on most moves, paying the MultiPV + refutation
# engine cost nearly every move for little marginal delivery.
P_MAX = 0.50

# Delivery is measured at these ratings; the correction factor k is
# interpolated linearly between them and clamped outside (same convention
# as the v4 natural curve).
MEASURED = (1900, 2100, 2400)


def main() -> int:
    v4 = json.load(open(V4_JSON, encoding="utf-8"))
    hh = json.load(open(HH_JSON, encoding="utf-8"))

    # Delivery slope m per rating: measured delivery per unit anchor
    # (forced-roll estimator, app-faithful engines). m < 1 because most
    # positions offer no in-band MultiPV-5 candidate and the refutation check
    # rejects mis-sized/obvious candidates.
    v4_anchor = dict((elo, p) for elo, p in v4["eloProbAnchors"])
    m = {}
    for r in MEASURED:
        delivered = hh["new"][str(r)]["estInjectedRate"]
        base = v4_anchor.get(r, v4_anchor[2300])  # 2400 clamps to the 2300 anchor
        m[r] = delivered / base

    # Per-elo delivery targets: max(0, human_d14 − natural) — the v4 top-up
    # table, plus an explicit 2400 anchor so Goran no longer clamps to the
    # 2300 value (v4's own table under-targeted 2400 for the same reason).
    human_d14 = {1100: 0.255, 1300: 0.230, 1500: 0.215, 1700: 0.197,
                 1900: 0.189, 2100: 0.183, 2300: 0.160, 2400: 0.160}
    natural = {1100: 0.261, 1300: 0.261, 1500: 0.235, 1700: 0.206,
               1900: 0.177, 2100: 0.161, 2300: 0.131, 2400: 0.116}
    targets = {elo: max(0.0, human_d14[elo] - natural[elo]) for elo in human_d14}

    def m_at(elo: float) -> float:
        if elo <= MEASURED[0]:
            return m[MEASURED[0]]
        if elo >= MEASURED[-1]:
            return m[MEASURED[-1]]
        for a, b in zip(MEASURED, MEASURED[1:]):
            if a <= elo <= b:
                t = (elo - a) / (b - a)
                return m[a] + t * (m[b] - m[a])
        return m[MEASURED[-1]]

    anchors = []
    rows = []
    for elo in sorted(targets):
        target = targets[elo]
        if target <= 0:
            anchors.append([elo, 0.0])
            rows.append((elo, 0.0, None, 0.0, "zero (natural >= human)"))
            continue
        uncapped = target / m_at(elo)
        p5 = min(uncapped, P_MAX)
        anchors.append([elo, round(p5, 4)])
        note = "ok" if uncapped <= P_MAX else f"CAPPED at {P_MAX} (residual under-delivery)"
        rows.append((elo, target, m_at(elo), p5, note))

    out = {
        "version": 1,
        "source": "calibrated",
        "dataset": v4["dataset"] + " | v5: delivery-corrected anchors (target / measured slope)",
        "generatedAt": __import__("datetime").datetime.now(__import__("datetime").UTC).isoformat(),
        "eloProbAnchors": anchors,
        "tiers": v4["tiers"],
        "natural_curve_uci_elo": v4.get("natural_curve_uci_elo"),
        "delivery_slope_measured": {str(r): round(m[r], 4) for r in MEASURED},
    }
    with open(V5_JSON, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)

    L = [
        "# Error Constants v5 — Delivery-Corrected Top-Up (consolidation Workstream A)", "",
        "v4 assumed roll-pass ⇒ delivery. Measured through the real pipeline",
        "(forced-roll estimator, app-faithful engines), delivery per unit anchor",
        "(slope m) is far below 1 — most positions offer no in-band MultiPV-5",
        "candidate, and the refutation check rejects mis-sized/obvious candidates.",
        "v5 anchors = delivery target / m (targets: max(0, human_d14 − natural),",
        "plus an explicit 2400 anchor so Goran no longer clamps to 2300):",
        "",
        "| Elo | delivery target | measured slope m | v5 anchor | note |",
        "|---|---|---|---|---|",
    ]
    for elo, target, mm, p5, note in rows:
        L.append(f"| {elo} | {target:.4f} | {mm if mm is None else f'{mm:.3f}'} | {p5:.4f} | {note} |")
    L += [
        "",
        f"Cap P_MAX = {P_MAX} (anchors above the cap are documented as residual",
        "under-delivery). Size tiers identical to v3/v4 — only probability anchors",
        "change. Loader precedence: v5 > v4 > v3 > 2017 > hand-tuned",
        "(errorModel.ts). Crown-rule decision in truth_headtohead.md.",
    ]
    with open(REPORT_MD, "w", encoding="utf-8") as f:
        f.write("\n".join(L) + "\n")
    print(f"[v5] wrote {V5_JSON} and {REPORT_MD}", flush=True)
    for r in rows:
        print(f"[v5] {r[0]}: {r[1]:.4f} -> {r[3]:.4f} ({r[4]})", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
