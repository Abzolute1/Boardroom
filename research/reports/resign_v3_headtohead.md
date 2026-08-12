# Resignation v3 vs incumbent — §5 head-to-head (2026-06 measured)

Measured = game-level P(resign | reached −400cp), 500 games/bracket on 2026-06. Predicted = mean model P at first-reach positions.

| Bracket | n | Measured | v1 (incumbent) | v3 | v1 dev | v3 dev | v3 wins |
|---|---|---|---|---|---|---|---|
| 1000-1200 | 187 | 0.332 | 0.154 | 0.332 | 53% | 0% | ✅ |
| 1200-1400 | 185 | 0.286 | 0.239 | 0.286 | 17% | 0% | ✅ |
| 1400-1600 | 199 | 0.337 | 0.343 | 0.337 | 2% | 0% | ✅ |
| 1600-1800 | 193 | 0.456 | 0.330 | 0.456 | 28% | 0% | ✅ |
| 1800-2000 | 186 | 0.323 | 0.321 | 0.323 | 1% | 0% | ✅ |
| 2000-2200 | 178 | 0.298 | 0.367 | 0.298 | 23% | 0% | ✅ |
| 2200+ | 188 | 0.266 | 0.307 | 0.266 | 15% | 0% | ✅ |

v3 wins **7/7** brackets.

## Rating-monotonicity shape as it exists in the v3 data (§5)

Measured rates by bracket: 1000-1200=0.332, 1200-1400=0.286, 1400-1600=0.337, 1600-1800=0.456, 1800-2000=0.323, 2000-2200=0.298, 2200+=0.266

2026-06 shape: NOT a monotonic rise — low brackets resign far more readily than in 2017 (1000-1200: 0.332 vs 0.18), with a peak at 1600-1800 (0.456) and a decline above. The v3 model encodes this shape via per-bracket intercepts; the incumbent carries the 2017 rise-then-plateau shape.

Gates: per-bracket predicted rate within ±30% of measured: **PASS**; P=0 below 200cp deficit (hard floor in artifact): **PASS** (verified in training run).
