# Boardroom Human-Behavior Models — v3 Research Release

Small, fast, interpretable models of **how humans actually play chess at
different skill levels**: how long they think, when they premove, when they
resign, and how often they blunder. Trained on 268.8M moves from the
Lichess 2026-06 database export and validated head-to-head, per cell,
against the previous (2017-06) generation they replaced.

These are the production models of the Boardroom app's bot realism stack,
released so others can study, reuse, and build on them. Everything needed to
verify every number in this README ships in this repository.

- **License:** Apache 2.0 (see `LICENSE`) — chosen over MIT for its explicit
  patent grant, the better fit for model weights. It covers this repo's code
  and trained weights only (see Provenance for third-party terms). If you
  prefer MIT, it is a one-file swap — the authors place no additional
  constraints.
- **Models:** `models/` — five artifacts + pace tables (total < 1 MB)
- **Demo:** `demo/` — CPU-only, `pip install onnxruntime numpy`, pinned
  expected outputs
- **Numbers:** `data/` — per-cell CSVs behind every table and chart here
- **Charts:** `charts/` — publication PNGs, including the 2017-vs-2026 drift
- **Reproduction:** `configs/environment.md` + `scripts/` (the exact pipeline)

---

## Provenance & attribution

- **Training data** derives from the [Lichess database](https://database.lichess.org)
  standard-games exports, released by Lichess under **CC0** — legal for
  research, commercial use, and redistribution; no copyleft.
  - v3 (this release): `lichess_db_standard_rated_2026-06.pgn.zst`
    — 28,241,946,492 bytes; SHA256 (from the
    [listing](https://database.lichess.org/standard/sha256sums.txt)):
    `8fd81071f56511e7546cb77e38db5cf32f7e8a437fb906e26959cc064d8b1f79`
  - v2 baseline (comparisons): `lichess_db_standard_rated_2017-06.pgn.zst`
  - **Extraction filters** (identical for both months): rated games only by
    construction; time controls `base+inc` with base ≥ 15s (no
    correspondence/ultrashort); both players' Elos in 600–2200+; terminations
    `abandoned`/`unterminated` excluded; berserked games excluded (move-1
    clock < 55% of base); games with incomplete or inconsistent clock
    annotations excluded (~0.2–0.5%); moves with derived think time < 0.15s
    counted as premoves (separated, not mixed into think-time training).
- **Stockfish 18** (GPLv3, by the Stockfish developers) was used **only as an
  annotation tool** (depth-10 position evaluations). Its eval output is tool
  output; **no Stockfish binaries or source are included** in this release.
- **Maia is not included.** The Maia weights used by the Boardroom app are
  third-party weights from the CSSLab authors, out of scope for this release
  and unmodified by our pipeline.
- **Privacy:** game-level identity/session fields (Lichess usernames,
  datetimes) were extracted for a future internal phase and are
  **deliberately not part of this release**. `data/moves_sample_100k.parquet`
  contains no identity columns.

## Training data (v3)

Parsed 4,833,508 games (stopped early once every bot-relevant bracket was
full) → **268,827,366 kept moves** + 42.4M premoves counted separately.

| Bracket | Kept moves (2026) | Kept moves (2017) | Flag rate 2026 | Flag rate 2017 |
|---|---|---|---|---|
| 600-1000 | 12,986,172 | 543,960 | 14.5% | 24.0% |
| 1000-1200 | 21,891,233 | 3,409,938 | 14.5% | 18.8% |
| 1200-1400 | 34,744,884 | 10,398,354 | 14.6% | 16.6% |
| 1400-1600 | 47,805,537 | 18,872,274 | 14.9% | 16.5% |
| 1600-1800 | 53,763,113 | 21,479,337 | 15.4% | 16.0% |
| 1800-2000 | 48,209,352 | 15,171,374 | 16.4% | 15.9% |
| 2000-2200 | 29,426,986 | 6,270,562 | 17.7% | 14.8% |
| 2200+ | 20,000,089 | 2,000,002 | 17.4% | 12.4% |

Annotation subsets (Stockfish 18, depth 10): 2,000,000 time-model positions
(before/after evals, uniform across the 7 bot brackets, moves 8–70), 150k
inferred-resignation finals + 150k play-continued negatives, 315k
error-calibration positions. Clock annotations in both months have **1-second
resolution** (measured; dequantization jitter is applied at training time).

## The models

### 1. Time-management model — `models/time_model_v3.onnx` (413 KB, opset 17)

Predicts the **distribution of think time** for a human of a given rating in
a given position/clock state, as 10 quantiles (q05…q95, monotone via
cumulative softplus; sampling interpolates the quantile function, clamped to
[q05, q95] — no tail extrapolation). MLP 18→256→256→128→10, pinball loss,
train/val split **by game**. This is the 2×-width capacity variant: it beat
both the normal-width retrain and the incumbent per-cell, exactly in the
sparse high-clock/high-Elo cells (see Adoption). A per-game latent **pace
factor** `g = shift·exp(σ·z)` (per-bracket tables in
`models/pace_sigma_v3_wide.json`) is drawn once per game at runtime so
simulated flag rates match measured human rates.

Features `[0..17]`: `[0..7]` Elo-bracket one-hot; `[8] ln1p(initial_clock)/8`;
`[9] ln1p(clock_remaining)/8`; `[10] increment/30`; `[11] ln1p(move_number)/8`;
`[12] legal_moves/64`; `[13] pieces/64`; `[14] in_check`;
`[15] captures/64`; `[16] clamp(eval,±1000)/1000` (White-relative);
`[17] clamp(eval_swing,±2000)/1000` (across the opponent's last move).

### 2. Premove classifier — `models/premove_model_v3.json`

P(a human replies **instantly** (<0.15s)) — used for instant moves and true
premoves. Logistic regression (14 features), plus per-bracket intercepts and
a **conditional calibration layer**: per-(bracket × clock-band ×
move-number-bucket) logit shifts for normal rows, per-(bracket × band)
shifts for recaptures (a separate behavioral class — high-clock recapture
premoves are preserved).

Features `[0..7]` bracket one-hot; then standardized `[ln1p(clock_remaining),
increment, legal_moves, in_check, recapture_available, ln1p(initial_clock)]`.

**Excluded features, and why (the failure story):** raw `move_number` and
`clock_fraction` are deliberately **not** features. The 2017-era model
included `ln1p(move_number)` and extrapolated ~0.7 instant probability to
late moves *regardless of clock* (~55% predicted instants at high clock in a
10+0 game vs a ~7–15% true rate) — the training data's late moves were
mostly low-clock, so the feature became a clock proxy that broke out of
distribution. A clock-fraction replacement failed its own runtime contract
test (at 5s left in a long game, fraction→0 drove P *below* the high-clock
value). The final blueprint carries absolute + initial clock only. Documented
because this is exactly the class of bug a research release should surface.

### 3. Resignation model — `models/resign_model_v3.json`

P(resign | deficit, move_number, clock, bracket). Logistic regression
(`[deficit_cp/1000, ln1p(move_number), ln1p(clock), 8×bracket one-hot]` +
per-bracket intercepts calibrated to measured game-level rates), with a hard
floor: **P = 0 below 200cp deficit** ("nobody resigns equal positions").
Labels are *inferred*: a resignation is a decisive, normal-terminated game
whose final position is not checkmate (Lichess exports have no "resign"
termination — same method both eras).

### 4. Error calibration — `models/error_model_calibrated_v3.json` + `models/error_model_calibrated_v5.json`

Two layers, both shipped:

- **v3 (measured):** error-rate anchors P(centipawn-loss > 100) per Elo
  midpoint, plus tier error-size bands (typical/max error magnitude,
  refutation-depth parameters), from 315k annotated positions. The honest
  description of the *measured* human error distribution.
- **v5 (adopted for injection):** the same tiers with delivery-corrected
  probability anchors. Natural engine error rates were measured per
  strength setting; the injection top-up is `max(0, human_target − natural)`
  (depth-14-corrected targets) — **zero below ~1800**, where the engine's
  natural error rate already meets or exceeds the human curve — divided by
  the *measured delivery slope* of the app's candidate funnel (only ~7–14%
  of a rolled error survives MultiPV-5 candidate availability + the
  refutation check; humans blunder with moves outside the engine's top-5).
  Full story in `reports/error_v5_gate_repair.md`; anchors in
  `data/error_v5_anchors.csv`.

## Evaluation (head-to-head vs the 2017 incumbents, per cell)

The standing rule ("crown rule"): a challenger displaces an incumbent only
if it is **equal or better in ≥ 90% of cells** and better in the cells that
failed in 2017. All numbers: `data/*.csv`; charts: `charts/`.

| Artifact | Head-to-head | Outcome |
|---|---|---|
| Time v3 (normal width) | Medians 0% dev in 21/21 cells, but p90 >0.10 behind v2 in 8 cells | **Archived** (shipped in the Boardroom repo, not adopted) |
| **Time v3-wide (2×)** | Equal-or-better in **21/21** cells; wins the sparse >60s/high-Elo cells; flag sim tracks 2026 measured rates (all within ±50%, most within ±10%) | **Adopted** |
| Premove v3 raw | 21/28 cells; >60s band fixed (14% replay rate vs ~10% conditional) | Superseded by calibrated v3 |
| **Premove v3 calibrated** | **23/28** cells strict, 27/28 with the established ±5-point noise slack; better in the >60s band (the 2017 failure mode); recapture carve-out within 0–8% | **Adopted** |
| Premove v3d (2026-05 span refit) | 12/28 cells vs v3c; replay >60s 15.1% → 15.2% vs 11.6% reference | **Not adopted** — the months agree almost exactly; the >60s replay asterisk is not a cell-sparsity problem (`reports/premove_v3d_refit.md`) |
| **Resign v3** | **7/7** brackets vs measured 2026 rates (incumbent devs up to 53%) | **Adopted** |
| Error constants v3 | Direct measurement — crown rule n/a | **Adopted** (automatic) |
| Error constants v4 (top-up) | 5/9 cells vs v3; roll-pass = delivery assumption measured false | **Archived** (`reports/error_v5_gate_repair.md`) |
| **Error constants v5 (delivery-corrected)** | Total error rate within ±20% of the corrected human targets at all three measured ratings (1%/3%/11% dev); v3 fails 2400 (−23%) and overshoots 1900 | **Adopted** |

Validation batteries (full details in the Boardroom repo's
`training/output/*v3*.md`): distributional fit per bracket × clock band
(median ±20%, p90 ±30% of measured, quantization-noise aware), absurd-output
rate (<0.1%), critical-moment ratio (model stakes gradient within ±25% of
measured), replay flag simulation (500 blitz games/bracket × 5 replications),
ONNX/PyTorch parity (1000 inputs, max diff 3.1e-05), and a load+inference
smoke test inside the app's Rust ONNX Runtime.

## 2017 → 2026 drift findings (the research result)

Nine years of behavior change, measured on identical pipelines:

- **Flag-rate gradient inverted.** 2017: 24% → 12% declining with rating.
  2026: 14.5% → 17.4% *rising* with rating (`charts/dataset_v3_flag_rates.png`).
- **Premoves moved earlier.** Instant rates are *higher* in the >60s band
  (5.6–11.4% vs 4.6–11.0%) and *lower* in <10s scrambles (21.7–49.5% vs
  21.9–57.3%) (`charts/premove_v3c_vs_v2c.png`).
- **Weak players resign much more readily.** P(resign | reached −400cp) at
  1000-1200: 0.33 (2026) vs 0.18 (2017). The 2026 shape peaks at 1600-1800
  (0.456) then declines (`charts/resign_v3_vs_v1.png`).
- **Error rates: down at low Elo, up at high Elo.** Measured 2026 anchors vs
  the 2017-calibrated anchors: 0.87–0.98× at ≤1500, rising to 1.05–1.12× at
  ≥1900 (e.g. 2300: 0.165 vs 0.151). Against the app's older *hand-tuned*
  tables the 2026 measurements run as high as 16× at the top — the measured
  curves in `data/error_anchors.csv` are the honest comparison.
- **Openings shifted:** Caro-Kann and Accelerated London sharply up;
  Horwitz/Van't Kruijs down (`charts/dataset_v3_openings.png`).
- Think-time *distributions* themselves barely moved
  (`charts/dataset_v3_thinktime_bands.png`).

## Limitations (read before reusing)

- **Inferred resignation labels.** No resignation flag exists in the exports;
  "decisive + normal-terminated + not checkmate" also covers disconnects and
  some mutual-oblivion positions. Rates are behavioral, not intentional.
- **Depth-10 annotation noise.** Evals come from Stockfish 18 at depth 10 —
  strong but not infallible; swing features inherit that noise (≈±30cp in
  tactical positions).
- **Perception gap remains.** Bots using these models may still resign
  positions a human would consider holdable (labels are outcome-based), and
  premove calibration is per-bucket — within-bucket heterogeneity is real
  (a post-hoc-only calibration failed the replay gate in 2017 for this
  reason; the calibrated-v3 shifts are fitted the same way and carry the
  same caveat).
- **No tilt/lure modeling.** Identity/session data exists for that future
  phase; these models are per-position and per-game independent except the
  per-game pace factor.
- **Drift findings are one month-pair.** 2017-06 vs 2026-06, Lichess only;
  time-control mix and player pool differ across eras, so some "behavior
  change" is composition change (see dataset reports).
- **1-second clock resolution** in both exports; sub-second behavior is
  modeled only through dequantization jitter, not measured.
- **The error-injection gate was silently dead for a full phase (found in
  the 2026-08 truth pass, repaired in the consolidation).** The calibrated
  tier `hardCapCp` values (p95 of the mate-clamped distribution,
  effectively 2000) made the runtime refutation gate (post-error eval ≤
  −hardCapCp) unreachable for band-sized candidates: measured injection
  rate was 0.000 through the real pipeline, so v3-era bots played with
  natural-only errors despite the constants being installed. The gate was
  repaired (candidate size now measured at the verification depth,
  same-engine, and required to land in the tier band), and the v5 anchors
  correct for the measured delivery funnel (~7–14% of a rolled error is
  delivered). This belongs here, not in a changelog: a calibration is only
  as good as the mechanism consuming it. Full numbers:
  `reports/error_v5_gate_repair.md`.
- **Premove >60s replay asterisk (carried over honestly).** The calibrated
  v3 premove model predicts 15.1% instants at >60s in a 10+0 replay vs a
  11.6% measured conditional reference (outside the ±20% validation band).
  The sanctioned fix — spanning 2026-05 into the calibration cells and
  refitting the shift layer — was executed and did **not** resolve it
  (15.1% → 15.2%; the two months' population rates are nearly identical),
  so the incumbent calibration stays and the asterisk is documented as a
  single-game conditional-mix artifact, not cell miscalibration
  (per-cell >60s devs are 1–7% on merged truth; `reports/premove_v3d_refit.md`).
- **Blitz/bullet-centric.** Classical time controls are thin in the source
  pool; think-time fits above ~120s are winsorized.

## Repository layout

```
LICENSE                 Apache 2.0
README.md               this file
models/                 the five adopted artifacts + pace tables
charts/                 validation + drift charts (PNG)
data/                   per-cell CSVs + 100k-row moves sample (no identities)
demo/                   CPU-only demo with pinned expected outputs
configs/                environment spec, seeds, exact commands
scripts/                the complete pipeline (parse -> annotate -> train ->
                        validate), exact files as run
```

Citation suggestion: *Boardroom Human-Behavior Models v3 (2026). Trained on
Lichess database exports 2026-06 (CC0). Apache 2.0.*
