import { Chess } from "chess.js";
import { reportDebug } from "./debug";
import { readJson } from "./persistence";
import type { MultiPvResult } from "./engine";

/**
 * Organic error model (Phase 2, §3) — the project's single tuning file.
 *
 * Every numeric constant lives at the top of this file with an explanatory
 * comment; tune bot "human-ness" here and nowhere else.
 *
 * Calibration (Phase 3): the tuning tables (ELO_PROB_ANCHORS and the tier
 * bands behind BAND_ANCHORS) live in a mutable module-level config that
 * defaults to the hand-tuned constants below. At startup,
 * initErrorModelCalibration() looks for a calibrated override in the app
 * data dir (produced by the offline Python calibration job); when present
 * and valid it replaces the defaults for the session. Source precedence:
 *   error_model_calibrated_v5.json (delivery-corrected top-up)  >
 *   error_model_calibrated_v4.json (truth-pass top-up)  >
 *   error_model_calibrated_v3.json (2026-06)  >  error_model_calibrated.json
 *   (2017-06)  >  hand-tuned defaults (this file).
 * Revert rule: delete `error_model_calibrated_v5.json` to fall back to v4;
 * delete that for v3; delete that for the 2017 file; delete that too →
 * hand-tuned tables below.
 *
 * Design: pure and dependency-injected. Engine access is a passed-in
 * callback (`getMultiPv`, `analyzeCp`) so vitest can mock it and a future
 * Maia backend can reuse the same plausibility logic. (The one exception is
 * the startup calibration loader, which reads app-data JSON via
 * persistence.ts and never touches the engine.)
 *
 * Score convention: engine scores arrive White-relative (centipawns). All
 * internal comparisons are converted to BOT-relative cp (positive = good for
 * the bot) by flipping the sign when the bot plays Black.
 */

// ---------------------------------------------------------------------------
// §3.1 — Base error probability anchors (elo → probability of injecting an
// error on any given bot move, before context modifiers). Linear
// interpolation between anchors; clamped outside [1100, 2400].
// ---------------------------------------------------------------------------
const ELO_PROB_ANCHORS: ReadonlyArray<readonly [number, number]> = [
  [1100, 0.25],
  [1200, 0.2],
  [1300, 0.16],
  [1400, 0.12],
  [1500, 0.09],
  [1600, 0.07],
  [1700, 0.05],
  [1800, 0.035],
  [1900, 0.025],
  [2100, 0.015],
  [2400, 0.008],
];

// ---------------------------------------------------------------------------
// §3.2 — Error size bands per rating tier.
//   minCp / maxTypicalCp : typical cp-loss band an injected error falls in
//   hardCapCp            : absolute ceiling for an injected error (Infinity =
//                          uncapped; weak bots genuinely hang pieces)
//   exceedTypicalChance  : probability an error may land between
//                          maxTypicalCp and hardCapCp (0 = never)
//   minRefutationDepth   : 0 = no refutation check; ≥2 = candidates are
//                          verified at depth (see §3.3)
//   visibilityDepth      : "human glance" depth — the error must not look
//                          WORSE than the band's typical max here (else it is
//                          visibly hanging something → too obvious)
//   verificationDepth    : "engine truth" depth — the candidate's TRUE size
//                          is measured here and must land in the band (see
//                          §3.3)
// ---------------------------------------------------------------------------
export interface ErrorSizeBand {
  minCp: number;
  maxTypicalCp: number;
  hardCapCp: number;
  exceedTypicalChance: number;
  minRefutationDepth: number;
  visibilityDepth: number;
  verificationDepth: number;
}

const TIER_BELOW_1300: ErrorSizeBand = {
  minCp: 150,
  maxTypicalCp: 600,
  hardCapCp: Infinity,
  exceedTypicalChance: 0,
  minRefutationDepth: 0,
  visibilityDepth: 0,
  verificationDepth: 0,
};
const TIER_1400_1600: ErrorSizeBand = {
  minCp: 100,
  maxTypicalCp: 250,
  hardCapCp: 400,
  exceedTypicalChance: 0.15,
  minRefutationDepth: 2,
  visibilityDepth: 8,
  verificationDepth: 16,
};
const TIER_1700_1800: ErrorSizeBand = {
  minCp: 50,
  maxTypicalCp: 150,
  hardCapCp: 250,
  exceedTypicalChance: 0,
  minRefutationDepth: 3,
  visibilityDepth: 12,
  verificationDepth: 18,
};
const TIER_1900: ErrorSizeBand = {
  minCp: 30,
  maxTypicalCp: 100,
  hardCapCp: 150,
  exceedTypicalChance: 0,
  minRefutationDepth: 3,
  visibilityDepth: 12,
  verificationDepth: 18,
};
const TIER_2100_PLUS: ErrorSizeBand = {
  minCp: 30,
  maxTypicalCp: 80,
  hardCapCp: 120,
  exceedTypicalChance: 0,
  minRefutationDepth: 4,
  visibilityDepth: 16,
  verificationDepth: 22,
};

/**
 * Tier anchors on the elo axis. Interpolation choice (documented per spec):
 * each tier is anchored at EVERY boundary elo the spec assigns to it, so an
 * exact boundary elo yields that tier's band verbatim (1300→T1; 1400/1500/
 * 1600→T2 because T2 is anchored at both 1400 and 1600 and 1500 interpolates
 * between identical values; 1700/1800→T3; 1900→T4; 2100+→T5). Between two
 * different tiers (1300–1400, 1600–1700, 1800–1900, 1900–2100) every numeric
 * field is interpolated linearly on the elo axis. Depth fields are rounded to
 * integers. Because T1's hardCapCp is Infinity, the hard cap stays unbounded
 * throughout the 1300–1400 interpolation range (any blend with Infinity is
 * Infinity) — weak bots keep no ceiling until they fully reach T2.
 */
const BAND_ANCHORS: ReadonlyArray<readonly [number, ErrorSizeBand]> = [
  [1300, TIER_BELOW_1300],
  [1400, TIER_1400_1600],
  [1600, TIER_1400_1600],
  [1700, TIER_1700_1800],
  [1800, TIER_1700_1800],
  [1900, TIER_1900],
  [2100, TIER_2100_PLUS],
];

// ---------------------------------------------------------------------------
// Phase 3 calibration: live tuning tables. Every lookup below reads from this
// object; it defaults to the hand-tuned constants above and is swapped by
// initErrorModelCalibration() when a valid calibrated override file exists.
// ---------------------------------------------------------------------------
const config: {
  eloProbAnchors: ReadonlyArray<readonly [number, number]>;
  bandAnchors: ReadonlyArray<readonly [number, ErrorSizeBand]>;
} = {
  eloProbAnchors: ELO_PROB_ANCHORS,
  bandAnchors: BAND_ANCHORS,
};

// ---------------------------------------------------------------------------
// §3.4 — Context modifiers (multiplicative on the base probability).
// ---------------------------------------------------------------------------
/** Complexity: fewer/more legal moves than a "typical" 20 scale the rate. */
const COMPLEXITY_REFERENCE_MOVES = 20;
const COMPLEXITY_MIN = 0.5;
const COMPLEXITY_MAX = 2.0;
/** Time trouble: under 20s on the clock, error rate jumps 2.5×. */
const TIME_TROUBLE_THRESHOLD_MS = 20_000;
const TIME_TROUBLE_FACTOR = 2.5;
/** Tilt: after a big self-inflicted loss, error rate rises 1.5×. */
const TILT_FACTOR = 1.5;
/** Fatigue: no effect before move 60, linear ramp to 1.5× at move 80. */
const FATIGUE_RAMP_START_MOVE = 60;
const FATIGUE_RAMP_END_MOVE = 80;
const FATIGUE_MAX_FACTOR = 1.5;

// ---------------------------------------------------------------------------
// §3.4 — Never-inject guard: the game is already decided, or the position is
// too simple (few legal moves) for an organic-looking error.
// ---------------------------------------------------------------------------
const DECIDED_EVAL_CP = 500;
const MIN_LEGAL_MOVES_FOR_INJECTION = 8;

// ---------------------------------------------------------------------------
// Tilt tracking (§3.4): triggers when the bot's last PLAYED move lost ≥150cp,
// lasts 3 bot moves total.
// ---------------------------------------------------------------------------
const TILT_TRIGGER_LOSS_CP = 150;
const TILT_DURATION_MOVES = 3;

/** MultiPV width used to harvest error candidates (best line + 4 alts). */
const MULTIPV_CANDIDATE_COUNT = 5;

// ---------------------------------------------------------------------------
// §3.3 — Repaired refutation semantics (2026-08 consolidation, Workstream A).
//
// The pre-repair gate compared post-move evals against the tier's ABSOLUTE
// hardCapCp ("clearly lost" = eval ≤ −hardCapCp). Calibrated tiers set
// hardCapCp = 2000 (mate-clamped p95) while the never-inject guard caps
// pre-error evals at ±500 and calibrated bands size errors at 100–320cp, so
// no band-sized candidate could ever evaluate at ≤ −2000: measured injection
// rate was 0.000 at 1900/2100/2400 (truth_pass_report.md, Finding B).
//
// The gate's actual intent is to verify that a candidate loses its INTENDED
// amount at the verification depth. The repaired gate therefore measures the
// candidate's TRUE size at the verification depth, SAME-ENGINE on both sides
// (pre-move anchors + post-move evals all come from the analysis engine):
// the verification-depth loss must land inside the tier's size band
// (above-typical only via exceedTypicalChance, hardCapCp ceiling), and the
// glance-depth loss must not exceed the band's typical max (visibly hanging
// something is not an organic error). The play engine's MultiPV numbers are
// only a cheap pre-filter — it understates losses, so the pre-filter floor
// is half the band minimum. hardCapCp keeps its §3.2 role as the absolute
// ceiling for admitted errors.
// ---------------------------------------------------------------------------
/** Pre-filter floor: MultiPV losses below this fraction of band.minCp are
 * not worth verification searches (the play engine understates losses, so
 * the floor is generous; the verification depth makes the size decision). */
const PREFILTER_MIN_FRACTION = 0.5;
/**
 * Lab mode error-size band: the lab's errorSizeCp is the cap; the accepted
 * typical band scales below it. Kept simple per spec: accept any cpLoss in
 * [20% × errorSizeCp, 100% × errorSizeCp].
 */
const LAB_BAND_MIN_FRACTION = 0.2;

// ---------------------------------------------------------------------------
// Pure tables + modifiers
// ---------------------------------------------------------------------------

function lerp(a: number, b: number, t: number): number {
  return a + (b - a) * t;
}

/** §3.1 — base error probability for an elo, linear between anchors, clamped. */
export function baseErrorProbability(elo: number): number {
  const anchors = config.eloProbAnchors;
  const first = anchors[0];
  const last = anchors[anchors.length - 1];
  if (elo <= first[0]) return first[1];
  if (elo >= last[0]) return last[1];
  for (let i = 0; i < anchors.length - 1; i++) {
    const [e0, p0] = anchors[i];
    const [e1, p1] = anchors[i + 1];
    if (elo >= e0 && elo <= e1) {
      return lerp(p0, p1, (elo - e0) / (e1 - e0));
    }
  }
  return last[1]; // unreachable, anchors cover the range
}

/** §3.2 — error size band for an elo (see BAND_ANCHORS for the tier model). */
export function errorSizeBand(elo: number): ErrorSizeBand {
  const anchors = config.bandAnchors;
  const first = anchors[0];
  const last = anchors[anchors.length - 1];
  if (elo <= first[0]) return { ...first[1] };
  if (elo >= last[0]) return { ...last[1] };
  for (let i = 0; i < anchors.length - 1; i++) {
    const [e0, b0] = anchors[i];
    const [e1, b1] = anchors[i + 1];
    if (elo >= e0 && elo <= e1) {
      const t = (elo - e0) / (e1 - e0);
      // Exact anchor hits return that tier verbatim (NaN-safe for Infinity).
      if (t === 0) return { ...b0 };
      if (t === 1) return { ...b1 };
      return {
        minCp: lerp(b0.minCp, b1.minCp, t),
        maxTypicalCp: lerp(b0.maxTypicalCp, b1.maxTypicalCp, t),
        // Any blend with an unbounded tier stays unbounded (see BAND_ANCHORS).
        hardCapCp:
          b0.hardCapCp === Infinity || b1.hardCapCp === Infinity
            ? Infinity
            : lerp(b0.hardCapCp, b1.hardCapCp, t),
        exceedTypicalChance: lerp(b0.exceedTypicalChance, b1.exceedTypicalChance, t),
        minRefutationDepth: Math.round(lerp(b0.minRefutationDepth, b1.minRefutationDepth, t)),
        visibilityDepth: Math.round(lerp(b0.visibilityDepth, b1.visibilityDepth, t)),
        verificationDepth: Math.round(lerp(b0.verificationDepth, b1.verificationDepth, t)),
      };
    }
  }
  return { ...last[1] }; // unreachable, anchors cover the range
}

function clamp(v: number, lo: number, hi: number): number {
  return Math.min(hi, Math.max(lo, v));
}

/** §3.4 — more legal moves than typical ⇒ more chances to go wrong. */
export function complexityMultiplier(legalMoveCount: number): number {
  return clamp(legalMoveCount / COMPLEXITY_REFERENCE_MOVES, COMPLEXITY_MIN, COMPLEXITY_MAX);
}

/** §3.4 — low clock (under 20s) ⇒ time trouble. Null clock = no effect. */
export function timeTroubleMultiplier(clockMs: number | null): number {
  return clockMs !== null && clockMs < TIME_TROUBLE_THRESHOLD_MS ? TIME_TROUBLE_FACTOR : 1;
}

/** §3.4 — tilted bots blunder more. */
export function tiltMultiplier(tiltActive: boolean): number {
  return tiltActive ? TILT_FACTOR : 1;
}

/** §3.4 — long games tire humans: 1× before move 60, ramp to 1.5× at 80. */
export function fatigueMultiplier(fullMoveNumber: number): number {
  if (fullMoveNumber < FATIGUE_RAMP_START_MOVE) return 1;
  if (fullMoveNumber >= FATIGUE_RAMP_END_MOVE) return FATIGUE_MAX_FACTOR;
  const t = (fullMoveNumber - FATIGUE_RAMP_START_MOVE) / (FATIGUE_RAMP_END_MOVE - FATIGUE_RAMP_START_MOVE);
  return lerp(1, FATIGUE_MAX_FACTOR, t);
}

export interface ErrorModelContext {
  legalMoveCount: number;
  botClockMs: number | null;
  tiltActive: boolean;
  fullMoveNumber: number;
  /** White-relative eval of the current position, in centipawns. */
  currentEvalCp: number;
}

export interface LabOverrides {
  errorFrequencyPct: number;
  errorSizeCp: number;
  onlyHardToSee: boolean;
}

/**
 * §3.4 — never-inject guard: either side already winning by more than
 * +500cp (the game is decided; further errors look scripted), or a
 * near-trivial position with fewer than 8 legal moves.
 */
export function neverInject(context: ErrorModelContext): boolean {
  return (
    Math.abs(context.currentEvalCp) > DECIDED_EVAL_CP ||
    context.legalMoveCount < MIN_LEGAL_MOVES_FOR_INJECTION
  );
}

/**
 * Full injection probability for a move: (lab ? lab.errorFrequencyPct/100 :
 * baseErrorProbability(elo)) × complexity × timeTrouble × fatigue × tilt,
 * clamped to [0, 1]. Returns 0 when the never-inject guard applies. Exported
 * pure so tests (and the future Lab UI) can inspect the rate directly.
 */
export function computeInjectionProbability(
  elo: number,
  context: ErrorModelContext,
  lab?: LabOverrides,
): number {
  if (neverInject(context)) return 0;
  const base = lab ? lab.errorFrequencyPct / 100 : baseErrorProbability(elo);
  const p =
    base *
    complexityMultiplier(context.legalMoveCount) *
    timeTroubleMultiplier(context.botClockMs) *
    fatigueMultiplier(context.fullMoveNumber) *
    tiltMultiplier(context.tiltActive);
  return clamp(p, 0, 1);
}

// ---------------------------------------------------------------------------
// Tilt state (§3.4)
// ---------------------------------------------------------------------------

export interface TiltState {
  tiltActive: boolean;
  movesRemaining: number;
}

/**
 * Update the tilt counter once per bot move.
 *
 * Counter semantics: a trigger (the bot's last PLAYED move lost
 * ≥ TILT_TRIGGER_LOSS_CP) (re)starts the counter at TILT_DURATION_MOVES, and
 * the returned state is active for exactly that many subsequent bot moves:
 * the caller feeds `movesRemaining` back in on each later bot move and it is
 * decremented by one per call, staying active while it is still > 0. A fresh
 * trigger while already tilted resets the counter to the full duration.
 */
export function updateTilt(lastBotMoveEvalLossCp: number, movesRemaining: number): TiltState {
  if (lastBotMoveEvalLossCp >= TILT_TRIGGER_LOSS_CP) {
    return { tiltActive: true, movesRemaining: TILT_DURATION_MOVES };
  }
  const next = Math.max(0, movesRemaining - 1);
  return { tiltActive: next > 0, movesRemaining: next };
}

// ---------------------------------------------------------------------------
// §3.3 — Orchestrator: the plausibility rule
// ---------------------------------------------------------------------------

export interface MaybeInjectErrorArgs {
  fen: string;
  botElo: number;
  botColor: "w" | "b";
  context: ErrorModelContext;
  /**
   * Lab mode: replaces the §3.1–3.2 tables (frequency + size band).
   * Plausibility (§3.3) and the never-inject guard (§3.4) still apply.
   * The tilt modifier is the caller's responsibility — pass
   * `context.tiltActive` appropriately for the lab's tilt toggle.
   */
  lab?: LabOverrides;
  /** Random source, default Math.random — inject a stub in tests. */
  rng?: () => number;
  /** MultiPV search over the current position (White-relative scores). */
  getMultiPv: (fen: string, numPv: number) => Promise<MultiPvResult>;
  /** White-relative eval of a position at the given depth. */
  analyzeCp: (fen: string, depth: number) => Promise<number>;
}

export type InjectErrorResult =
  | { move: string; kind: "error"; cpLoss: number }
  | { kind: "best" };

interface Candidate {
  uci: string;
  cpLoss: number;
}

/** Parse a UCI move ("e2e4", "e7e8q") into chess.js move input. */
function applyUci(chess: Chess, uci: string): void {
  const from = uci.slice(0, 2);
  const to = uci.slice(2, 4);
  const promotion = uci.length > 4 ? uci.slice(4, 5) : undefined;
  chess.move({ from, to, promotion });
}

/**
 * Decide whether the bot should play an organic error this move, and if so,
 * which one. Never forces an error: any failure along the way (guard, roll,
 * no plausible candidate) yields `{ kind: "best" }` and the caller plays the
 * engine's best move as usual.
 */
export async function maybeInjectError(args: MaybeInjectErrorArgs): Promise<InjectErrorResult> {
  const { fen, botElo, botColor, context, lab } = args;
  const rng = args.rng ?? Math.random;
  const toBotRel = (whiteRelCp: number): number => (botColor === "w" ? whiteRelCp : -whiteRelCp);

  // (a) Never-inject guard: decided game or near-trivial position.
  if (neverInject(context)) {
    reportDebug({
      category: "error-model",
      summary: "Never-inject guard fired",
      detail: {
        reason:
          Math.abs(context.currentEvalCp) > DECIDED_EVAL_CP ? "game-decided" : "too-few-legal-moves",
        evalCp: context.currentEvalCp,
        legalMoves: context.legalMoveCount,
      },
    });
    return { kind: "best" };
  }

  // (b) Probability roll.
  const probability = computeInjectionProbability(botElo, context, lab);
  const roll = rng();
  reportDebug({
    category: "error-model",
    summary: roll < probability ? "Error roll: inject" : "Error roll: pass",
    detail: {
      p: Number(probability.toFixed(4)),
      roll: Number(roll.toFixed(4)),
      base: lab ? lab.errorFrequencyPct / 100 : baseErrorProbability(botElo),
      complexity: complexityMultiplier(context.legalMoveCount),
      timeTrouble: timeTroubleMultiplier(context.botClockMs),
      fatigue: fatigueMultiplier(context.fullMoveNumber),
      tilt: tiltMultiplier(context.tiltActive),
    },
  });
  if (roll >= probability) return { kind: "best" };

  // (c) Harvest candidates from a MultiPV search.
  const { lines } = await args.getMultiPv(fen, MULTIPV_CANDIDATE_COUNT);
  const best = lines.find((l) => l.multipv === 1) ?? lines[0];
  // Mate handling (documented choice): scores must be exact centipawns for
  // cpLoss arithmetic to mean anything. If the best line is mate-scored (or
  // missing a cp score) the position is forcing — skip injection entirely.
  // Non-best lines without a cp score are simply skipped as candidates.
  if (!best || best.scoreCp === null || best.mate !== null) return { kind: "best" };
  const bestBotRel = toBotRel(best.scoreCp);

  // Size band: lab mode replaces the tier tables — errorSizeCp is the cap
  // and the accepted band is [20%, 100%] of it (see LAB_BAND_MIN_FRACTION).
  const tier = errorSizeBand(botElo);
  const band = lab
    ? { minCp: LAB_BAND_MIN_FRACTION * lab.errorSizeCp, maxTypicalCp: lab.errorSizeCp, hardCapCp: lab.errorSizeCp }
    : tier;

  // Whether the refutation check (d) runs. When it does, it makes the REAL
  // size decision at the verification depth (same engine both sides), so the
  // MultiPV numbers below are only a cheap pre-filter. When it does not, the
  // MultiPV measurement IS the size decision and the full band applies.
  const refutation = lab
    ? lab.onlyHardToSee && tier.minRefutationDepth >= 2
      ? tier
      : null
    : tier.minRefutationDepth >= 2
      ? tier
      : null;

  const candidates: Candidate[] = [];
  for (const line of lines) {
    if (line.multipv <= 1) continue;
    if (line.scoreCp === null || line.mate !== null) continue;
    const cpLoss = bestBotRel - toBotRel(line.scoreCp);
    if (refutation) {
      // Cheap pre-filter (§3.3): the play engine UNDERSTATES losses (its
      // shallow search does not see refutations), so any line within the
      // hard cap and above half the band minimum stays a candidate; the
      // verification depth decides the true size.
      if (cpLoss < PREFILTER_MIN_FRACTION * band.minCp) continue;
      if (cpLoss > band.hardCapCp) continue;
      candidates.push({ uci: line.uci, cpLoss });
    } else {
      if (cpLoss < band.minCp) continue;
      if (cpLoss <= band.maxTypicalCp) {
        candidates.push({ uci: line.uci, cpLoss });
      } else if (!lab && cpLoss <= tier.hardCapCp && tier.exceedTypicalChance > 0) {
        // Above-typical errors are rare: admit them only with the tier's
        // exceedTypicalChance (§3.2). Lab mode has no above-typical region —
        // its cap IS the typical max.
        if (rng() < tier.exceedTypicalChance) candidates.push({ uci: line.uci, cpLoss });
      }
    }
  }
  if (candidates.length === 0) {
    reportDebug({
      category: "error-model",
      summary: "No qualifying candidate — best move",
      detail: {
        bandMinCp: band.minCp,
        bandMaxTypicalCp: band.maxTypicalCp,
        hardCapCp: band.hardCapCp === Infinity ? "Infinity" : band.hardCapCp,
        linesSearched: lines.length,
      },
    });
    return { kind: "best" };
  }

  // (d) Refutation / plausibility check (§3.3). Applies when the tier
  // requires it (minRefutationDepth ≥ 2), or in lab mode when onlyHardToSee
  // is on — lab then borrows the bot-elo tier's depths. The idea: an organic
  // error is one a human would not see at a glance but an engine confirms
  // with depth. Every measurement here is SAME-ENGINE (the analysis engine):
  // pre-move anchors at both probe depths are taken once per batch, and the
  // candidate's TRUE size is the verification-depth loss — the MultiPV
  // numbers from the (strength-limited) play engine were only the pre-filter.
  // A candidate must:
  //   - lose at least band.minCp at verificationDepth (else not a real
  //     error → reject), and at most band.maxTypicalCp (above-typical only
  //     via the tier's exceedTypicalChance, hardCapCp ceiling → else the
  //     error is worse than intended → reject), AND
  //   - not already look WORSE than a typical organic error at
  //     visibilityDepth (glance loss > band.maxTypicalCp → visibly hanging
  //     something → too obvious → reject).
  // The injected error's reported cpLoss is the verification-depth loss,
  // matching the depth-corrected human measurement the bands come from.

  let pool = candidates;
  let refutationVisRejects = 0;
  let refutationVerRejects = 0;
  if (refutation) {
    // Shuffle so the depth-probing order (and final pick) is unbiased.
    pool = [...candidates];
    for (let i = pool.length - 1; i > 0; i--) {
      const j = Math.floor(rng() * (i + 1));
      [pool[i], pool[j]] = [pool[j], pool[i]];
    }
    // Same-engine anchors: pre-move eval at both probe depths, once per batch.
    const anchorVis = toBotRel(await args.analyzeCp(fen, refutation.visibilityDepth));
    const anchorVer = toBotRel(await args.analyzeCp(fen, refutation.verificationDepth));
    const qualifying: Candidate[] = [];
    for (const cand of pool) {
      const chess = new Chess(fen);
      applyUci(chess, cand.uci);
      const postFen = chess.fen();
      const postVer = toBotRel(await args.analyzeCp(postFen, refutation.verificationDepth));
      const verifiedLoss = anchorVer - postVer;
      if (verifiedLoss < band.minCp) {
        refutationVerRejects++; // "error" evaporates at depth → not a real error
        continue;
      }
      if (verifiedLoss > band.maxTypicalCp) {
        // Above-typical (§3.2): rare admission under the hard cap; lab mode
        // has no above-typical region — its cap IS the typical max.
        const admit =
          !lab &&
          verifiedLoss <= tier.hardCapCp &&
          tier.exceedTypicalChance > 0 &&
          rng() < tier.exceedTypicalChance;
        if (!admit) {
          refutationVerRejects++; // worse than the band intended → mis-sized
          continue;
        }
      }
      const postVis = toBotRel(await args.analyzeCp(postFen, refutation.visibilityDepth));
      if (anchorVis - postVis > band.maxTypicalCp) {
        refutationVisRejects++; // visibly worse than a typical organic error → too obvious
        continue;
      }
      qualifying.push({ uci: cand.uci, cpLoss: verifiedLoss });
    }
    pool = qualifying;
  }
  if (pool.length === 0) {
    reportDebug({
      category: "error-model",
      summary: "No candidate survived refutation check — best move",
      detail: {
        candidatesBeforeCheck: candidates.length,
        visibilityRejects: refutationVisRejects,
        verificationRejects: refutationVerRejects,
        visibilityDepth: refutation?.visibilityDepth ?? null,
        verificationDepth: refutation?.verificationDepth ?? null,
      },
    });
    return { kind: "best" };
  }

  // (e) Uniform random pick among qualifying candidates. (Single-candidate
  // fast path avoids consuming an rng value, keeping tests deterministic.)
  const picked = pool.length === 1 ? pool[0] : pool[Math.floor(rng() * pool.length)];
  reportDebug({
    category: "error-model",
    summary: `Error chosen: ${picked.uci}`,
    detail: {
      uci: picked.uci,
      cpLoss: Math.round(picked.cpLoss),
      poolSize: pool.length,
      minRefutationDepth: refutation?.minRefutationDepth ?? 0,
      visibilityRejects: refutationVisRejects,
      verificationRejects: refutationVerRejects,
      visibilityDepth: refutation?.visibilityDepth ?? null,
      verificationDepth: refutation?.verificationDepth ?? null,
    },
  });
  return { move: picked.uci, kind: "error", cpLoss: picked.cpLoss };
}

// ---------------------------------------------------------------------------
// Phase 3 — calibrated override loading (feature-flag by file presence)
// ---------------------------------------------------------------------------

/** App-data file produced by the offline Python calibration job. */
const CALIBRATION_FILE = "error_model_calibrated.json";
/** v3 (2026-06 measured) override — preferred when present (§5: measured
 * constants are adopted automatically; delete this file to revert to the
 * 2017-calibrated file, delete that for hand-tuned). */
const CALIBRATION_FILE_V3 = "error_model_calibrated_v3.json";
/** v4 (truth pass: natural-rate top-up) — preferred when present. */
const CALIBRATION_FILE_V4 = "error_model_calibrated_v4.json";
/** v5 (consolidation: delivery-corrected top-up) — preferred when present. */
const CALIBRATION_FILE_V5 = "error_model_calibrated_v5.json";

/**
 * JSON shape of the calibrated override (mirrors the hand-tuned tables).
 * `hardCapCp` may be null in JSON, meaning uncapped (Infinity).
 */
interface CalibratedFile {
  version: 1;
  source: "calibrated";
  dataset?: string;
  generatedAt?: string;
  eloProbAnchors: [number, number][];
  tiers: {
    below1300: unknown;
    u1600: unknown;
    u1900: unknown;
    u2100: unknown;
    elite: unknown;
  };
}

function parseBand(raw: unknown): ErrorSizeBand | null {
  if (typeof raw !== "object" || raw === null) return null;
  const b = raw as Record<string, unknown>;
  const nums = [
    "minCp",
    "maxTypicalCp",
    "exceedTypicalChance",
    "minRefutationDepth",
    "visibilityDepth",
    "verificationDepth",
  ] as const;
  for (const k of nums) {
    if (typeof b[k] !== "number" || !Number.isFinite(b[k] as number)) return null;
  }
  // null = uncapped; a finite number is used as-is.
  if (b.hardCapCp !== null && (typeof b.hardCapCp !== "number" || !Number.isFinite(b.hardCapCp as number))) {
    return null;
  }
  return {
    minCp: b.minCp as number,
    maxTypicalCp: b.maxTypicalCp as number,
    hardCapCp: b.hardCapCp === null ? Infinity : (b.hardCapCp as number),
    exceedTypicalChance: b.exceedTypicalChance as number,
    minRefutationDepth: b.minRefutationDepth as number,
    visibilityDepth: b.visibilityDepth as number,
    verificationDepth: b.verificationDepth as number,
  };
}

/** Validate the override file; null = invalid (caller keeps hand-tuned). */
function parseCalibratedFile(raw: unknown): {
  eloProbAnchors: ReadonlyArray<readonly [number, number]>;
  bandAnchors: ReadonlyArray<readonly [number, ErrorSizeBand]>;
  dataset: string | null;
} | null {
  if (typeof raw !== "object" || raw === null) return null;
  const f = raw as Partial<CalibratedFile>;
  if (f.version !== 1 || f.source !== "calibrated") return null;
  // Probability anchors: ≥2 [elo, prob] pairs, ascending elo, prob in [0, 1].
  if (!Array.isArray(f.eloProbAnchors) || f.eloProbAnchors.length < 2) return null;
  const anchors: [number, number][] = [];
  for (const pair of f.eloProbAnchors) {
    if (!Array.isArray(pair) || pair.length !== 2) return null;
    const [elo, prob] = pair;
    if (typeof elo !== "number" || typeof prob !== "number") return null;
    if (!Number.isFinite(elo) || !Number.isFinite(prob) || prob < 0 || prob > 1) return null;
    if (anchors.length > 0 && elo <= anchors[anchors.length - 1][0]) return null;
    anchors.push([elo, prob]);
  }
  // Tiers: all five present, each a valid ErrorSizeBand.
  if (typeof f.tiers !== "object" || f.tiers === null) return null;
  const below1300 = parseBand(f.tiers.below1300);
  const u1600 = parseBand(f.tiers.u1600);
  const u1900 = parseBand(f.tiers.u1900);
  const u2100 = parseBand(f.tiers.u2100);
  const elite = parseBand(f.tiers.elite);
  if (!below1300 || !u1600 || !u1900 || !u2100 || !elite) return null;
  return {
    eloProbAnchors: anchors,
    // Same anchor layout as the hand-tuned BAND_ANCHORS: each tier pinned at
    // every boundary elo the tier model assigns to it.
    bandAnchors: [
      [1300, below1300],
      [1400, u1600],
      [1600, u1600],
      [1700, u1900],
      [1800, u1900],
      [1900, u2100],
      [2100, elite],
    ],
    dataset: typeof f.dataset === "string" ? f.dataset : null,
  };
}

/**
 * Called once at app startup (App.tsx). Loads the calibrated override from
 * the app data dir; absent or invalid → hand-tuned tables stay active,
 * silently. Which source is active is reported to the debug log.
 */
export async function initErrorModelCalibration(): Promise<void> {
  // v5 (delivery-corrected) > v4 (top-up) > v3 (2026-06 measured) > 2017
  // file > hand-tuned.
  const rawV5 = await readJson<unknown>(CALIBRATION_FILE_V5);
  const rawV4 = rawV5 ?? (await readJson<unknown>(CALIBRATION_FILE_V4));
  const rawV3 = rawV4 ?? (await readJson<unknown>(CALIBRATION_FILE_V3));
  const raw = rawV3 ?? (await readJson<unknown>(CALIBRATION_FILE));
  const activeFile =
    rawV5 !== null ? CALIBRATION_FILE_V5 : rawV4 !== null ? CALIBRATION_FILE_V4 : rawV3 !== null ? CALIBRATION_FILE_V3 : CALIBRATION_FILE;
  if (raw === null) {
    reportDebug({
      category: "error-model",
      summary: "Error model: hand-tuned tables (no calibration file)",
      detail: { source: "hand-tuned" },
    });
    return;
  }
  const parsed = parseCalibratedFile(raw);
  if (!parsed) {
    reportDebug({
      category: "error-model",
      summary: "Error model: calibration file invalid — hand-tuned tables",
      detail: { source: "hand-tuned", file: activeFile },
    });
    return;
  }
  config.eloProbAnchors = parsed.eloProbAnchors;
  config.bandAnchors = parsed.bandAnchors;
  reportDebug({
    category: "error-model",
    summary: `Error model: calibrated tables active (${parsed.dataset ?? "unknown dataset"})`,
    detail: { source: "calibrated", file: activeFile },
  });
}
