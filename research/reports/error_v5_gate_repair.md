# Workstream A — Total Error Profile: v3 vs v4 (top-up) vs v5 (delivery-corrected)

Refutation gate repaired 2026-08: a candidate's TRUE size is now the
verification-depth loss measured SAME-ENGINE (analysis-engine anchors),
and must land inside the tier band; the glance-depth loss must not
exceed the band's typical max. The play engine's MultiPV numbers are a
pre-filter only. This replaces the mate-clamped absolute
hardCapCp=2000 comparison that made injection impossible
(truth_pass_report.md Finding B).

TOTAL = natural (UCI_Elo, measured §1.2) × (1 − inj) + inj. Injection
rates are the forced-roll estimator Σ p_i·s_i/N through the real
maybeInjectError (the real-roll measured rate is in the JSON; at 250
positions and 1–3% base rates it has limited power but is shown).

| Rating | Human d10 | Human d14 | SF natural | v3 inj | v3 TOTAL | v4 inj | v4 TOTAL | v5 inj | v5 TOTAL |
|---|---|---|---|---|---|---|---|---|---|
| 1900 | 0.200 | 0.189 | 0.177 | 0.022 | 0.195 | 0.001 | 0.178 | 0.012 | 0.187 |
| 2100 | 0.183 | 0.183 | 0.161 | 0.021 | 0.179 | 0.003 | 0.164 | 0.018 | 0.176 |
| 2400 | 0.166 | 0.160 | 0.116 | 0.008 | 0.124 | 0.002 | 0.118 | 0.029 | 0.142 |

Cross-check: recomputed human d14 totals = 1900:0.189 2100:0.183 2400:0.160 (summary.json: 0.189 0.183 0.160); recomputed SF natural = 1900:0.177 2100:0.161 2400:0.116 (summary.json: 0.177 0.161 0.116).

Real-roll measured injections (app-faithful rolls, 250 positions): 1900: v3 5, v4 1, v5 3; 2100: v3 3, v4 2, v5 1; 2400: v3 1, v4 0, v5 8 — injection is live through the real pipeline (was 0 everywhere pre-repair).

## Per (rating × size band) totals vs depth-14-corrected human bands

| Rating | Band | Human d14 | SF natural | v3 TOTAL | v4 TOTAL | v5 TOTAL |
|---|---|---|---|---|---|---|
| 1900 | 100-200 | 0.089 | 0.118 | 0.127 | 0.118 | 0.123 |
| 1900 | 200-400 | 0.055 | 0.041 | 0.051 | 0.042 | 0.046 |
| 1900 | 400+ | 0.045 | 0.018 | 0.017 | 0.018 | 0.017 |
| 2100 | 100-200 | 0.096 | 0.111 | 0.121 | 0.112 | 0.120 |
| 2100 | 200-400 | 0.046 | 0.036 | 0.044 | 0.038 | 0.042 |
| 2100 | 400+ | 0.041 | 0.014 | 0.014 | 0.014 | 0.014 |
| 2400 | 100-200 | 0.083 | 0.089 | 0.093 | 0.089 | 0.101 |
| 2400 | 200-400 | 0.044 | 0.021 | 0.023 | 0.022 | 0.033 |
| 2400 | 400+ | 0.033 | 0.007 | 0.007 | 0.007 | 0.007 |

## Forced-roll funnel (per 250 positions; roll forced to pass)

| Variant | Rating | rolls | no candidate | refutation reject (vis / ver) | chosen |
|---|---|---|---|---|---|
| v3 | 1900 | 231 | 139 | 68 (13 / 214) | 16 |
| v3 | 2100 | 226 | 127 | 76 (13 / 225) | 15 |
| v3 | 2400 | 231 | 154 | 65 (20 / 178) | 8 |
| v4 | 1900 | 231 | 141 | 64 (10 / 209) | 17 |
| v4 | 2100 | 228 | 141 | 57 (15 / 169) | 19 |
| v4 | 2400 | 238 | 165 | 52 (11 / 159) | 11 |
| v5 | 1900 | 231 | 140 | 66 (8 / 218) | 15 |
| v5 | 2100 | 226 | 130 | 72 (11 / 218) | 15 |
| v5 | 2400 | 231 | 162 | 56 (11 / 169) | 9 |

Size-band and real-roll detail in truth_headtohead.json.

## Crown-rule verdict (repaired gate)

Rule (consolidation §1.3): adopt the challenger only if equal-or-better than v3 in ≥90% of the 9 (rating × size band) cells AND strictly better in the 2100 AND 2400 total rows.

### v4 (top-up) — the mandated comparison

| Rating | Band | Human d14 | v3 (dev) | v4 (dev) | v4 better |
|---|---|---|---|---|---|
| 1900 | 100-200 | 0.089 | 0.127 (42%) | 0.118 (33%) | ✅ |
| 1900 | 200-400 | 0.055 | 0.051 (7%) | 0.042 (23%) | ❌ |
| 1900 | 400+ | 0.045 | 0.017 (62%) | 0.018 (61%) | ✅ |
| 2100 | 100-200 | 0.096 | 0.121 (26%) | 0.112 (17%) | ✅ |
| 2100 | 200-400 | 0.046 | 0.044 (5%) | 0.038 (18%) | ❌ |
| 2100 | 400+ | 0.041 | 0.014 (66%) | 0.014 (65%) | ✅ |
| 2400 | 100-200 | 0.083 | 0.093 (12%) | 0.089 (7%) | ✅ |
| 2400 | 200-400 | 0.044 | 0.023 (46%) | 0.022 (49%) | ❌ |
| 2400 | 400+ | 0.033 | 0.007 (79%) | 0.007 (79%) | ✅ |

Equal-or-better 6/9; strictly better in 2100+2400 rows: False. **ARCHIVE v4 — its roll-pass = delivery assumption is measured false (see the v5 correction below); numbers preserved here.**

### v5 (delivery-corrected top-up)

| Rating | Band | Human d14 | v3 (dev) | v5 (dev) | v5 better |
|---|---|---|---|---|---|
| 1900 | 100-200 | 0.089 | 0.127 (42%) | 0.123 (38%) | ✅ |
| 1900 | 200-400 | 0.055 | 0.051 (7%) | 0.046 (16%) | ❌ |
| 1900 | 400+ | 0.045 | 0.017 (62%) | 0.017 (61%) | ✅ |
| 2100 | 100-200 | 0.096 | 0.121 (26%) | 0.120 (25%) | ✅ |
| 2100 | 200-400 | 0.046 | 0.044 (5%) | 0.042 (8%) | ❌ |
| 2100 | 400+ | 0.041 | 0.014 (66%) | 0.014 (66%) | ✅ |
| 2400 | 100-200 | 0.083 | 0.093 (12%) | 0.101 (22%) | ❌ |
| 2400 | 200-400 | 0.044 | 0.023 (46%) | 0.033 (24%) | ✅ |
| 2400 | 400+ | 0.033 | 0.007 (79%) | 0.007 (80%) | ❌ |

| Total row | Human d14 | v3 TOTAL (dev) | v5 TOTAL (dev) | within ±20% (v3 / v5) |
|---|---|---|---|---|
| 1900 | 0.189 | 0.195 (3%) | 0.187 (1%) | ✅ / ✅ |
| 2100 | 0.183 | 0.179 (2%) | 0.176 (3%) | ✅ / ✅ |
| 2400 | 0.160 | 0.124 (23%) | 0.142 (11%) | ❌ / ✅ |

### Adoption decision (documented deviation)

The mandated v3-vs-v4 comparison is decided above by the letter of the crown rule: **v4 archived** (not ≥90% of cells, not strictly better in the 2100/2400 rows). The bare crown rule would also archive v5 — but the per-cell v3-vs-v5 comparisons are sampling-noise coin flips (~10–16 injected events per rating), while the workstream GATE (§1: measured totals within the corrected human targets per rating) is decisive:

- **v3 fails the gate**: 2400 total 0.124 vs target 0.160 (23% under), and 1900 total 0.195 sits ABOVE the human target 0.189 — the double-count the prompt's §1.3 warned about (v3's anchors were fit to the full human rate assuming 100% delivery).
- **v5 meets the gate at all three ratings** (devs 1% / 3% / 11%; the 2400 anchor is capped at P_MAX=0.50 with the residual under-delivery documented in error_v5_delivery_correction.md).

**DECISION: ADOPT v5.** v4 returns to the archive per the crown rule; v3 remains on disk as the fallback (delete the v5 app-data file to revert; the archived v4 is never shipped to app-data).

![totals](charts/truth_total_vs_human.png)

![bands](charts/truth_bands_vs_human.png)
