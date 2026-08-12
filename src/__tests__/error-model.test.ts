import { Chess } from "chess.js";
import { describe, expect, it, vi } from "vitest";
import type { MultiPvResult, PvLine } from "../lib/engine";

vi.mock("../lib/debug", () => ({ reportDebug: vi.fn() }));
import {
  baseErrorProbability,
  computeInjectionProbability,
  errorSizeBand,
  maybeInjectError,
  updateTilt,
  type ErrorModelContext,
  type LabOverrides,
} from "../lib/errorModel";

/** Startpos; the UCI pool below is legal from it (verified via chess.js). */
const START_FEN = new Chess().fen();
const UCI_POOL = ["e2e4", "d2d4", "g1f3", "c2c4", "e2e3"];

function ctx(overrides: Partial<ErrorModelContext> = {}): ErrorModelContext {
  return {
    legalMoveCount: 20,
    botClockMs: null,
    tiltActive: false,
    fullMoveNumber: 10,
    currentEvalCp: 0,
    ...overrides,
  };
}

/**
 * Build a MultiPv result: best line at `bestCp` (White-relative), then one
 * line per entry in `cpLosses` with score bestCp − loss (so each loss is the
 * cpLoss vs. the best line for a WHITE bot; flip signs for a Black bot).
 */
function multiPv(bestCp: number, cpLosses: number[], sign = 1): MultiPvResult {
  const lines: PvLine[] = [{ multipv: 1, uci: UCI_POOL[0], scoreCp: bestCp, mate: null, depth: 20 }];
  cpLosses.forEach((loss, i) => {
    lines.push({
      multipv: i + 2,
      uci: UCI_POOL[(i + 1) % UCI_POOL.length],
      scoreCp: bestCp - sign * loss,
      mate: null,
      depth: 20,
    });
  });
  return { lines };
}

const zeroRng = () => 0;

/** analyzeCp mock for tiers with NO refutation check (its value is unused). */
function passingAnalyze(bustedCp: number, fineCp = -50, fineUpToDepth = 12) {
  return async (_fen: string, depth: number) => (depth <= fineUpToDepth ? fineCp : bustedCp);
}

/**
 * analyzeCp mock for the anchor-based refutation (§3.3): the PRE-move fen
 * (START_FEN — the anchors) evaluates to `anchorCp` at every depth; any
 * POST-move fen evaluates to `postVisCp` at depths ≤ `fineUpToDepth` and
 * `postVerCp` deeper. The verification loss is anchorVer − postVer; the
 * glance loss is anchorVis − postVis.
 */
function anchoredAnalyze(postVerCp: number, postVisCp = -10, fineUpToDepth = 12, anchorCp = 0) {
  return async (fen: string, depth: number) =>
    fen === START_FEN ? anchorCp : depth <= fineUpToDepth ? postVisCp : postVerCp;
}

describe("§3.1 base error probability", () => {
  it("interpolates linearly between anchors", () => {
    expect(baseErrorProbability(1150)).toBeCloseTo((0.25 + 0.2) / 2, 5);
    expect(baseErrorProbability(2250)).toBeCloseTo((0.015 + 0.008) / 2, 5);
  });
  it("hits anchors exactly and clamps outside the range", () => {
    expect(baseErrorProbability(1100)).toBe(0.25);
    expect(baseErrorProbability(1900)).toBe(0.025);
    expect(baseErrorProbability(2400)).toBe(0.008);
    expect(baseErrorProbability(800)).toBe(0.25);
    expect(baseErrorProbability(3000)).toBe(0.008);
  });
});

describe("§3.2 error size bands", () => {
  it("assigns boundary elos to the spec's tiers", () => {
    expect(errorSizeBand(1300).maxTypicalCp).toBe(600);
    for (const elo of [1400, 1500, 1600]) {
      expect(errorSizeBand(elo)).toMatchObject({ minCp: 100, maxTypicalCp: 250, hardCapCp: 400 });
    }
    for (const elo of [1700, 1800]) {
      expect(errorSizeBand(elo)).toMatchObject({ minCp: 50, maxTypicalCp: 150, hardCapCp: 250 });
    }
    expect(errorSizeBand(1900)).toMatchObject({ minCp: 30, maxTypicalCp: 100, hardCapCp: 150 });
    expect(errorSizeBand(2100)).toMatchObject({ minCp: 30, maxTypicalCp: 80, hardCapCp: 120 });
    expect(errorSizeBand(2800)).toMatchObject({ minCp: 30, maxTypicalCp: 80, hardCapCp: 120 });
  });
});

describe("§3.4 never-inject guard", () => {
  it("never injects when either side is winning by >500cp, even with rng forced to 0", async () => {
    for (const currentEvalCp of [600, -600]) {
      const getMultiPv = vi.fn();
      const result = await maybeInjectError({
        fen: START_FEN,
        botElo: 1100,
        botColor: "w",
        context: ctx({ currentEvalCp }),
        rng: zeroRng,
        getMultiPv,
        analyzeCp: passingAnalyze(-500),
      });
      expect(result).toEqual({ kind: "best" });
      expect(getMultiPv).not.toHaveBeenCalled();
    }
  });
  it("never injects with fewer than 8 legal moves, even with rng forced to 0", async () => {
    const getMultiPv = vi.fn();
    const result = await maybeInjectError({
      fen: START_FEN,
      botElo: 1100,
      botColor: "w",
      context: ctx({ legalMoveCount: 7 }),
      rng: zeroRng,
      getMultiPv,
      analyzeCp: passingAnalyze(-500),
    });
    expect(result).toEqual({ kind: "best" });
    expect(getMultiPv).not.toHaveBeenCalled();
  });
});

describe("§3.2/3.3 error sizes respect rating bands", () => {
  it("1300: accepts a 300cp loss (band 150–600), ignores 50 and 700", async () => {
    const result = await maybeInjectError({
      fen: START_FEN,
      botElo: 1300,
      botColor: "w",
      context: ctx(),
      rng: zeroRng,
      getMultiPv: async () => multiPv(0, [50, 300, 700]),
      analyzeCp: passingAnalyze(-500),
    });
    expect(result).toMatchObject({ kind: "error", move: UCI_POOL[2] });
  });
  it("1500: accepts a 180cp loss (band 100–250) when refutation passes", async () => {
    const result = await maybeInjectError({
      fen: START_FEN,
      botElo: 1500,
      botColor: "w",
      context: ctx(),
      rng: zeroRng,
      getMultiPv: async () => multiPv(0, [180]),
      // Verification-depth loss 180 ∈ [100, 250]; glance loss 10 ≤ 250.
      analyzeCp: anchoredAnalyze(-180, -10, 8),
    });
    expect(result).toMatchObject({ kind: "error", move: UCI_POOL[1], cpLoss: 180 });
  });
  it("1900: only the in-band candidates reach verification (cap 150)", async () => {
    const result = await maybeInjectError({
      fen: START_FEN,
      botElo: 1900,
      botColor: "w",
      context: ctx(),
      rng: zeroRng,
      // Pre-filter (refutation on): 20 ≥ 0.5×30 and 60 ≥ 0.5×30 pass;
      // 200 > hardCap 150 is dropped before any engine probe.
      getMultiPv: async () => multiPv(0, [20, 60, 200]),
      // Verification-depth loss 75 ∈ [30, 100] for both survivors; the
      // zeroRng shuffle + pick selects the 60cp MultiPV line.
      analyzeCp: anchoredAnalyze(-75),
    });
    expect(result).toMatchObject({ kind: "error", move: UCI_POOL[2], cpLoss: 75 });
  });
  it("2100: accepts the 50cp line (band 30–80, cap 120)", async () => {
    const result = await maybeInjectError({
      fen: START_FEN,
      botElo: 2100,
      botColor: "w",
      context: ctx(),
      rng: zeroRng,
      getMultiPv: async () => multiPv(0, [25, 50, 100]),
      // tier 2100: visibility 16 / verification 22; verification loss 70
      // ∈ [30, 80], glance loss 10 ≤ 80.
      analyzeCp: anchoredAnalyze(-70, -10, 16),
    });
    expect(result).toMatchObject({ kind: "error", move: UCI_POOL[2], cpLoss: 70 });
  });
  it("returns best when nothing qualifies — never forces an error", async () => {
    const result = await maybeInjectError({
      fen: START_FEN,
      botElo: 1300,
      botColor: "w",
      context: ctx(),
      rng: zeroRng,
      getMultiPv: async () => multiPv(0, [10, 20, 30]),
      analyzeCp: passingAnalyze(-500),
    });
    expect(result).toEqual({ kind: "best" });
  });
});

describe("§3.3 refutation-depth rule at 1900 (visibility 12 / verification 18, band 30–100)", () => {
  const base = {
    fen: START_FEN,
    botElo: 1900,
    botColor: "w" as const,
    context: ctx(),
    rng: zeroRng,
    // 60cp MultiPV candidate (≥ 0.5×30 pre-filter floor).
    getMultiPv: async () => multiPv(0, [60]),
  };
  it("rejects a move that already looks worse than typical at visibility depth 12", async () => {
    const result = await maybeInjectError({
      ...base,
      // Verification loss 75 ∈ band, but the glance loss is 400 > 100 →
      // visibly hanging something, not an organic error.
      analyzeCp: anchoredAnalyze(-75, -400),
    });
    expect(result).toEqual({ kind: "best" });
  });
  it("rejects a move whose error evaporates at verification depth 18", async () => {
    const result = await maybeInjectError({
      ...base,
      // Verification loss 0 − 40 = −40 < 30 → not a real error at depth.
      analyzeCp: anchoredAnalyze(40),
    });
    expect(result).toEqual({ kind: "best" });
  });
  it("rejects a move the verification depth shows far worse than the band", async () => {
    const result = await maybeInjectError({
      ...base,
      // Verification loss 400 > maxTypical 100 (exceedTypicalChance 0) →
      // mis-sized, reject.
      analyzeCp: anchoredAnalyze(-400),
    });
    expect(result).toEqual({ kind: "best" });
  });
  it("accepts a properly hidden blunder (small at 12, band-sized at 18)", async () => {
    const result = await maybeInjectError({
      ...base,
      analyzeCp: anchoredAnalyze(-75), // verification loss 75 ∈ [30, 100]
    });
    expect(result).toMatchObject({ kind: "error", move: UCI_POOL[1], cpLoss: 75 });
  });
  it("converts scores bot-relative for a Black bot (White-relative inputs)", async () => {
    const result = await maybeInjectError({
      ...base,
      botColor: "b",
      // White-relative: candidate scores +60 (good for White = 60cp loss for the Black bot).
      getMultiPv: async () => multiPv(0, [60], -1),
      // White-relative evals: anchor 0; post-move +75 deep (bot-relative
      // verification loss 75 ∈ band), +10 at a glance (visLoss 10 ≤ 100).
      analyzeCp: anchoredAnalyze(75, 10),
    });
    expect(result).toMatchObject({ kind: "error", move: UCI_POOL[1], cpLoss: 75 });
  });
});

describe("§3.4 modifiers multiply (computeInjectionProbability)", () => {
  it("base rate at 1500 with a neutral context", () => {
    expect(computeInjectionProbability(1500, ctx())).toBeCloseTo(0.09, 5);
  });
  it("time trouble (<20s) multiplies by 2.5, exactly 20s does not", () => {
    expect(computeInjectionProbability(1500, ctx({ botClockMs: 15_000 }))).toBeCloseTo(0.225, 5);
    expect(computeInjectionProbability(1500, ctx({ botClockMs: 20_000 }))).toBeCloseTo(0.09, 5);
    expect(computeInjectionProbability(1500, ctx({ botClockMs: null }))).toBeCloseTo(0.09, 5);
  });
  it("tilt multiplies by 1.5", () => {
    expect(computeInjectionProbability(1500, ctx({ tiltActive: true }))).toBeCloseTo(0.135, 5);
  });
  it("complexity scales with legal moves, clamped to [0.5, 2.0]", () => {
    expect(computeInjectionProbability(1500, ctx({ legalMoveCount: 40 }))).toBeCloseTo(0.18, 5);
    expect(computeInjectionProbability(1500, ctx({ legalMoveCount: 10 }))).toBeCloseTo(0.045, 5);
    expect(computeInjectionProbability(1500, ctx({ legalMoveCount: 60 }))).toBeCloseTo(0.18, 5); // clamped at 2.0
  });
  it("fatigue ramps from move 60 to 80", () => {
    expect(computeInjectionProbability(1500, ctx({ fullMoveNumber: 59 }))).toBeCloseTo(0.09, 5);
    expect(computeInjectionProbability(1500, ctx({ fullMoveNumber: 70 }))).toBeCloseTo(0.1125, 5);
    expect(computeInjectionProbability(1500, ctx({ fullMoveNumber: 80 }))).toBeCloseTo(0.135, 5);
    expect(computeInjectionProbability(1500, ctx({ fullMoveNumber: 120 }))).toBeCloseTo(0.135, 5);
  });
  it("modifiers stack multiplicatively and the guard zeroes the rate", () => {
    const hot = ctx({ botClockMs: 5_000, tiltActive: true, fullMoveNumber: 80 });
    expect(computeInjectionProbability(1500, hot)).toBeCloseTo(0.09 * 2.5 * 1.5 * 1.5, 5);
    expect(computeInjectionProbability(1500, ctx({ currentEvalCp: 600 }))).toBe(0);
  });
});

describe("Lab overrides", () => {
  const lab: LabOverrides = { errorFrequencyPct: 25, errorSizeCp: 600, onlyHardToSee: false };
  it("replace the tables: 25% rate and a 300cp error far beyond the 2400 curve", async () => {
    expect(computeInjectionProbability(2400, ctx(), lab)).toBeCloseTo(0.25, 5);
    expect(baseErrorProbability(2400)).toBe(0.008);
    const analyzeCp = vi.fn(passingAnalyze(-800));
    const result = await maybeInjectError({
      fen: START_FEN,
      botElo: 2400,
      botColor: "w",
      context: ctx(),
      lab,
      rng: zeroRng,
      // 300cp loss: inside the lab band [120, 600], far above the 2400 tier band (30–80).
      getMultiPv: async () => multiPv(0, [300]),
      analyzeCp,
    });
    expect(result).toMatchObject({ kind: "error", move: UCI_POOL[1] });
    // onlyHardToSee off → no refutation probing at all.
    expect(analyzeCp).not.toHaveBeenCalled();
  });
  it("never-inject guard still applies in lab mode", async () => {
    const result = await maybeInjectError({
      fen: START_FEN,
      botElo: 2400,
      botColor: "w",
      context: ctx({ currentEvalCp: -600 }),
      lab,
      rng: zeroRng,
      getMultiPv: async () => multiPv(0, [300]),
      analyzeCp: passingAnalyze(-800),
    });
    expect(result).toEqual({ kind: "best" });
  });
  it("onlyHardToSee borrows the bot-elo tier depths and rejects obvious blunders", async () => {
    const result = await maybeInjectError({
      fen: START_FEN,
      botElo: 1900, // tier depths 12/18, lab cap 600
      botColor: "w",
      context: ctx(),
      lab: { ...lab, onlyHardToSee: true },
      rng: zeroRng,
      getMultiPv: async () => multiPv(0, [300]),
      // Verification loss 300 ∈ lab band [120, 600], but the glance loss is
      // 700 > 600 → visibly busted at visibility depth 12 → too obvious.
      analyzeCp: anchoredAnalyze(-300, -700),
    });
    expect(result).toEqual({ kind: "best" });
  });
});

describe("tilt tracking", () => {
  it("triggers on a ≥150cp loss, lasts 3 moves, and re-triggers reset it", () => {
    let state = updateTilt(149, 0);
    expect(state).toEqual({ tiltActive: false, movesRemaining: 0 });
    state = updateTilt(150, state.movesRemaining);
    expect(state).toEqual({ tiltActive: true, movesRemaining: 3 });
    state = updateTilt(0, state.movesRemaining);
    expect(state).toEqual({ tiltActive: true, movesRemaining: 2 });
    state = updateTilt(0, state.movesRemaining);
    expect(state).toEqual({ tiltActive: true, movesRemaining: 1 });
    state = updateTilt(0, state.movesRemaining);
    expect(state).toEqual({ tiltActive: false, movesRemaining: 0 });
    state = updateTilt(400, 2); // fresh trigger while tilted resets the counter
    expect(state).toEqual({ tiltActive: true, movesRemaining: 3 });
  });
});
