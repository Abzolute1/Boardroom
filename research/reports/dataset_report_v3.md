# Dataset Report v3 — Lichess 2026-06 (vs 2017-06 baseline)

- Source: `['lichess_db_standard_rated_2026-06.pgn.zst']` (28,241,946,492 bytes compressed, SHA256 per database.lichess.org listing cited in research/README)
- Stopped early (all bot brackets >= 20,000,000): **True**
- Games parsed: **4,833,508** — kept: **4,691,167**
- Moves kept: **268,827,366** (premove-dropped: 42,399,181)

## Clock resolution: **1s (integer)**

Decimal-digit histogram of [%clk] seconds tokens (317,665,422 values): `{'0': 317665422}` — 2026 exports carry 1-second clock resolution, same as 2017; the v2 dequantization jitter remains necessary at training time.

## Termination values in the 2026 export

| Termination | Games |
|---|---|
| normal | 3,266,876 |
| time forfeit | 1,552,829 |
| abandoned | 12,429 |
| insufficient material | 791 |
| unterminated | 434 |
| rules infraction | 149 |

Same vocabulary as 2017 (no "resign" termination): the resignation inference method (decisive + normal-terminated + non-checkmate final position) transfers unchanged. `rules infraction` is new-but-negligible and `insufficient material` exists in both eras.

## Filter drop rates (share of parsed games)

| Filter | 2026-06 | 2017-06 |
|---|---|---|
| no_or_bad_timecontrol | 0.65% | 1.18% |
| missing_elo | 0.00% | 0.00% |
| elo_out_of_range | 0.09% | 0.00% |
| excluded_termination | 0.26% | 0.44% |
| berserk | 1.59% | 3.26% |
| incomplete_clocks | 0.15% | 0.28% |
| inconsistent_clocks | 0.22% | 0.48% |

All <= 40% gate threshold. 

## Per-bracket stats

| Bracket | Moves 2026 | Moves 2017 | Flag 2026 | Flag 2017 |
|---|---|---|---|---|
| 600-1000 | 12,986,172 | 543,960 | 14.53% | 23.96% |
| 1000-1200 | 21,891,233 | 3,409,938 | 14.48% | 18.76% |
| 1200-1400 | 34,744,884 | 10,398,354 | 14.59% | 16.57% |
| 1400-1600 | 47,805,537 | 18,872,274 | 14.85% | 16.47% |
| 1600-1800 | 53,763,113 | 21,479,337 | 15.37% | 15.95% |
| 1800-2000 | 48,209,352 | 15,171,374 | 16.35% | 15.94% |
| 2000-2200 | 29,426,986 | 6,270,562 | 17.69% | 14.76% |
| 2200+ | 20,000,089 | 2,000,002 | 17.39% | 12.39% |

## Instant-move rates per bracket x clock band

| Bracket | Band | 2026-06 | 2017-06 |
|---|---|---|---|
| 600-1000 | >60s | 4.973% | 4.914% |
| 600-1000 | 10-60s | 11.439% | 9.801% |
| 600-1000 | <10s | 18.247% | 17.535% |
| 1000-1200 | >60s | 5.609% | 4.618% |
| 1000-1200 | 10-60s | 13.657% | 11.861% |
| 1000-1200 | <10s | 21.688% | 21.866% |
| 1200-1400 | >60s | 6.258% | 4.775% |
| 1200-1400 | 10-60s | 15.517% | 14.001% |
| 1200-1400 | <10s | 24.303% | 27.077% |
| 1400-1600 | >60s | 6.825% | 5.268% |
| 1400-1600 | 10-60s | 17.604% | 16.760% |
| 1400-1600 | <10s | 28.181% | 32.609% |
| 1600-1800 | >60s | 7.446% | 5.993% |
| 1600-1800 | 10-60s | 19.871% | 20.409% |
| 1600-1800 | <10s | 33.005% | 38.994% |
| 1800-2000 | >60s | 8.188% | 6.957% |
| 1800-2000 | 10-60s | 21.878% | 24.130% |
| 1800-2000 | <10s | 36.774% | 45.251% |
| 2000-2200 | >60s | 9.081% | 8.528% |
| 2000-2200 | 10-60s | 24.568% | 27.048% |
| 2000-2200 | <10s | 41.822% | 50.868% |
| 2200+ | >60s | 11.401% | 10.955% |
| 2200+ | 10-60s | 27.862% | 30.984% |
| 2200+ | <10s | 49.451% | 57.274% |

## Movetext round-trip: **PASS**

200 sampled kept games replayed through python-chess; 0 failures (every SAN parsed and pushed legally, replayed ply count == token count).

## Self-validation gate (§2)

- Every bot bracket >= 20M kept moves: **PASS**
- All filter drop rates <= 40%: **PASS**
- Movetext round-trip (200 games): **PASS**
- Clock resolution reported: **PASS** (1s (integer))

## Charts

![bracket counts](charts/dataset_v3_bracket_counts.png)
![think-time distributions](charts/dataset_v3_thinktime_bands.png)
![flag rates](charts/dataset_v3_flag_rates.png)
![instant rates](charts/dataset_v3_instant_rates.png)
![openings](charts/dataset_v3_openings.png)
