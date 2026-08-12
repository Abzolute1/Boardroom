# Error Constants — v3 Adoption Report (automatic, §5)

Error constants are direct measurements, not fitted models: the per-cell crown rule does not apply. The 2026-06 measured constants are ADOPTED (Phase 3 pattern); the 2017-calibrated and hand-tuned files are untouched.

## Error-rate anchors (P(cpl>100) per Elo midpoint)

| Elo | 2017 calibrated | 2026 measured | Ratio |
|---|---|---|---|
| 1100 | 0.305 | 0.265 | 0.87x |
| 1300 | 0.270 | 0.249 | 0.93x |
| 1500 | 0.235 | 0.230 | 0.98x |
| 1700 | 0.212 | 0.214 | 1.01x |
| 1900 | 0.189 | 0.198 | 1.05x |
| 2100 | 0.166 | 0.186 | 1.12x |
| 2300 | 0.150 | 0.165 | 1.10x |

**Drift finding:** 2026 measured anchors run BELOW the 2017-calibrated anchors at <=1500 (0.87-0.98x) and ABOVE them at >=1900 (1.05-1.12x) — measured-vs-measured (see `charts/error_v3_vs_v2.png` and research/data/error_anchors.csv). Against the app's older hand-tuned tables the 2026 measurements are far higher (up to 16x at 2300); the calibrated-vs-calibrated comparison is the honest drift statement. Possible drivers: faster time controls dominating the modern pool and a broader/weaker player pool.

## Tier parameters (v3 vs v2-calibrated)

| Tier | Field | v2 (2017) | v3 (2026) |
|---|---|---|---|
| below1300 | minCp | 100 | 100 |
| below1300 | maxTypicalCp | 410 | 380 |
| below1300 | hardCapCp | None | None |
| below1300 | exceedTypicalChance | 0.25 | 0.25 |
| below1300 | minRefutationDepth | 2 | 3 |
| below1300 | visibilityDepth | 8 | 10 |
| below1300 | verificationDepth | 16 | 18 |
| u1600 | minCp | 100 | 100 |
| u1600 | maxTypicalCp | 360 | 340 |
| u1600 | hardCapCp | 2000 | 2000 |
| u1600 | exceedTypicalChance | 0.2 | 0.2 |
| u1600 | minRefutationDepth | 3 | 3 |
| u1600 | visibilityDepth | 10 | 10 |
| u1600 | verificationDepth | 18 | 18 |
| u1900 | minCp | 100 | 100 |
| u1900 | maxTypicalCp | 320 | 320 |
| u1900 | hardCapCp | 2000 | 2000 |
| u1900 | exceedTypicalChance | 0.2 | 0.2 |
| u1900 | minRefutationDepth | 3 | 3 |
| u1900 | visibilityDepth | 10 | 10 |
| u1900 | verificationDepth | 18 | 18 |
| u2100 | minCp | 100 | 100 |
| u2100 | maxTypicalCp | 300 | 320 |
| u2100 | hardCapCp | 2000 | 2000 |
| u2100 | exceedTypicalChance | 0.2 | 0.2 |
| u2100 | minRefutationDepth | 3 | 3 |
| u2100 | visibilityDepth | 10 | 10 |
| u2100 | verificationDepth | 18 | 18 |
| elite | minCp | 100 | 100 |
| elite | maxTypicalCp | 280 | 300 |
| elite | hardCapCp | 2000 | 2000 |
| elite | exceedTypicalChance | 0.2 | 0.2 |
| elite | minRefutationDepth | 3 | 3 |
| elite | visibilityDepth | 10 | 10 |
| elite | verificationDepth | 18 | 18 |

## Revert

To revert to the 2017-calibrated constants: delete `{app_data_dir}/models/error_model_calibrated_v3.json` (or rename it) and restart the app — the loader falls back to `error_model_calibrated.json` (2017), and deleting that reverts to hand-tuned Phase 2 constants.

![anchors](charts/error_v3_vs_v2.png)
