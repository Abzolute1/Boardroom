# Demo — expected output

CPU-only, no app, no GPU. Tested with Python 3.13, `onnxruntime==1.28.0`,
`numpy==2.5.1` (any recent versions work; the models are tiny).

```bash
pip install onnxruntime numpy
python demo.py
```

Expected output (deterministic — fixed RNG seed for the samples):

```
== time_model_v3.onnx (think-time quantiles, seconds) ==
  1400-1600, 3+0 blitz, move 12, quiet middlegame
    q05=1.01 q25=2.58 median=4.36 q75=7.20 q95=12.93  samples=[10.25, 4.26, 13.66]
  1400-1600, same position but big swing just happened (-350cp)
    q05=1.18 q25=3.11 median=5.31 q75=8.70 q95=15.40  samples=[12.28, 5.18, 16.22]
  2200+, 1+0 bullet, 8s left, time scramble
    q05=0.57 q25=0.95 median=1.31 q75=1.73 q95=2.49  samples=[2.15, 1.29, 2.57]
== premove_model_v3.json (P(instant reply)) ==
  1800-2000, 10+0 game, 500s left, move 20, quiet: P = 0.035
  1800-2000, same but 6s left (scramble): P = 0.771
  1800-2000, 500s left, recapture available (carve-out): P = 0.513
== resign_model_v3.json (P(resign this position)) ==
  1400-1600, -450cp, move 30, 90s left: P = 0.201
  1400-1600, -150cp (below 200cp floor): P = 0.000
  2200+, -450cp, move 30, 90s left: P = 0.175
== error_model_calibrated_v3.json (P(error|cpl>100) by Elo) ==
  elo ~1200: P = 0.265
  elo ~1500: P = 0.230
  elo ~1900: P = 0.198
  elo ~2300: P = 0.165
== error_model_calibrated_v5.json (delivery-corrected injection anchors) ==
  elo 1100: anchor = 0.0000
  elo 1300: anchor = 0.0000
  elo 1500: anchor = 0.0000
  elo 1700: anchor = 0.0000
  elo 1900: anchor = 0.1152
  elo 2100: anchor = 0.1569
  elo 2300: anchor = 0.3074
  elo 2400: anchor = 0.5000
```

Things to notice:

- The time model thinks longer after a big eval swing (median 4.36s → 5.31s)
  — the "critical-moment" stakes response, validated to within ±25% of the
  measured human gradient.
- The premove model says 3.5% at high clock in a quiet midgame (the 2017-era
  v1 model said ~55% there — the documented extrapolation bug), 77% in a
  6-second scramble, and preserves high-clock recapture premoves (51%) as a
  separate behavioral class.
- The resignation model is exactly 0 below the 200cp deficit floor.
- The v5 error anchors are **zero below ~1800** (the strength-limited
  engine's natural error rate already meets or exceeds the human target
  there — injecting would double-count) and rise steeply above it: they are
  delivery-corrected, i.e. much larger than the target rates, because the
  app's candidate funnel (MultiPV-5 availability + refutation check)
  delivers only ~7–14% of a rolled error. See
  `../reports/error_v5_gate_repair.md`.
