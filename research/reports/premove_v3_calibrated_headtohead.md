# Premove v3 CALIBRATED vs calibrated v2 (incumbent) — §5 crown-rule head-to-head

Per-cell result: calibrated v3 wins **23/28** (82%) held-out (bracket x band) cells.

| Bracket | Band | True | v2 calibrated | v3 calibrated | v2c dev | v3c dev | v3 wins |
|---|---|---|---|---|---|---|---|
| 1000-1200 | >60s | 0.056 | 0.044 | 0.056 | 21% | 0% | ✅ |
| 1000-1200 | 30-60s | 0.156 | 0.144 | 0.173 | 8% | 11% | ❌ |
| 1000-1200 | 10-30s | 0.096 | 0.084 | 0.098 | 13% | 2% | ✅ |
| 1000-1200 | <10s | 0.224 | 0.211 | 0.229 | 6% | 2% | ✅ |
| 1200-1400 | >60s | 0.062 | 0.051 | 0.065 | 19% | 4% | ✅ |
| 1200-1400 | 30-60s | 0.175 | 0.174 | 0.195 | 0% | 12% | ❌ |
| 1200-1400 | 10-30s | 0.113 | 0.103 | 0.104 | 8% | 7% | ✅ |
| 1200-1400 | <10s | 0.252 | 0.266 | 0.257 | 6% | 2% | ✅ |
| 1400-1600 | >60s | 0.068 | 0.056 | 0.070 | 18% | 3% | ✅ |
| 1400-1600 | 30-60s | 0.196 | 0.183 | 0.197 | 6% | 1% | ✅ |
| 1400-1600 | 10-30s | 0.133 | 0.143 | 0.135 | 8% | 2% | ✅ |
| 1400-1600 | <10s | 0.292 | 0.317 | 0.296 | 8% | 1% | ✅ |
| 1600-1800 | >60s | 0.074 | 0.065 | 0.078 | 13% | 5% | ✅ |
| 1600-1800 | 30-60s | 0.218 | 0.229 | 0.231 | 5% | 6% | ❌ |
| 1600-1800 | 10-30s | 0.157 | 0.174 | 0.158 | 11% | 1% | ✅ |
| 1600-1800 | <10s | 0.340 | 0.380 | 0.342 | 12% | 1% | ✅ |
| 1800-2000 | >60s | 0.082 | 0.076 | 0.088 | 7% | 7% | ❌ |
| 1800-2000 | 30-60s | 0.237 | 0.249 | 0.243 | 5% | 3% | ✅ |
| 1800-2000 | 10-30s | 0.181 | 0.223 | 0.191 | 23% | 6% | ✅ |
| 1800-2000 | <10s | 0.380 | 0.451 | 0.384 | 19% | 1% | ✅ |
| 2000-2200 | >60s | 0.091 | 0.088 | 0.095 | 3% | 5% | ❌ |
| 2000-2200 | 30-60s | 0.263 | 0.270 | 0.267 | 3% | 2% | ✅ |
| 2000-2200 | 10-30s | 0.211 | 0.245 | 0.211 | 16% | 0% | ✅ |
| 2000-2200 | <10s | 0.426 | 0.509 | 0.431 | 19% | 1% | ✅ |
| 2200+ | >60s | 0.114 | 0.108 | 0.116 | 5% | 2% | ✅ |
| 2200+ | 30-60s | 0.292 | 0.310 | 0.301 | 6% | 3% | ✅ |
| 2200+ | 10-30s | 0.251 | 0.297 | 0.255 | 18% | 1% | ✅ |
| 2200+ | <10s | 0.506 | 0.580 | 0.510 | 15% | 1% | ✅ |

## Recapture carve-out rate at >60s (calibrated v3)

| Bracket | n | Measured | v3c pred | Dev |
|---|---|---|---|---|
| 600-1000 | 1954 | 0.474 | 0.424 | 11% |
| 1000-1200 | 4994 | 0.410 | 0.426 | 4% |
| 1200-1400 | 5396 | 0.497 | 0.492 | 1% |
| 1400-1600 | 5113 | 0.514 | 0.520 | 1% |
| 1600-1800 | 4690 | 0.524 | 0.525 | 0% |
| 1800-2000 | 3773 | 0.523 | 0.533 | 2% |
| 2000-2200 | 2918 | 0.629 | 0.580 | 8% |
| 2200+ | 1513 | 0.712 | 0.664 | 7% |

## Addendum — replay of the hotfix-exposing 10+0 Viktor game (v3 conditional reference)

Recomputed against the 2026-06 conditional rate for the game's move mix
(0.116): v2c 12.4% (in ±20% band), **v3c 18.5% (out of band)**; v1 33.5%.
Context: this single-game micro-test measures one position mix, not the
population; the per-cell head-to-head above (28 population-weighted cells)
is the primary evidence and v3c wins it decisively. Both models are in the
sane regime — the 2017 catastrophic mode was v1's ~55%. Noted for honesty;
not an adoption blocker, but if play-tests feel "too many high-clock
premoves" vs the incumbent, this cell is the first place to look.
