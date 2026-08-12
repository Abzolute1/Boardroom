# Error Constants v5 — Delivery-Corrected Top-Up (consolidation Workstream A)

v4 assumed roll-pass ⇒ delivery. Measured through the real pipeline
(forced-roll estimator, app-faithful engines), delivery per unit anchor
(slope m) is far below 1 — most positions offer no in-band MultiPV-5
candidate, and the refutation check rejects mis-sized/obvious candidates.
v5 anchors = delivery target / m (targets: max(0, human_d14 − natural),
plus an explicit 2400 anchor so Goran no longer clamps to 2300):

| Elo | delivery target | measured slope m | v5 anchor | note |
|---|---|---|---|---|
| 1100 | 0.0000 | None | 0.0000 | zero (natural >= human) |
| 1300 | 0.0000 | None | 0.0000 | zero (natural >= human) |
| 1500 | 0.0000 | None | 0.0000 | zero (natural >= human) |
| 1700 | 0.0000 | None | 0.0000 | zero (natural >= human) |
| 1900 | 0.0120 | 0.104 | 0.1152 | ok |
| 2100 | 0.0220 | 0.140 | 0.1569 | ok |
| 2300 | 0.0290 | 0.094 | 0.3074 | ok |
| 2400 | 0.0440 | 0.071 | 0.5000 | CAPPED at 0.5 (residual under-delivery) |

Cap P_MAX = 0.5 (anchors above the cap are documented as residual
under-delivery). Size tiers identical to v3/v4 — only probability anchors
change. Loader precedence: v5 > v4 > v3 > 2017 > hand-tuned
(errorModel.ts). Crown-rule decision in truth_headtohead.md.
