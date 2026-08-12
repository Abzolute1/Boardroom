import { Chess } from "chess.js";
import { describe, expect, it, vi } from "vitest";

/**
 * Phase 4 pure-model tests: the instant-move model, the resignation model,
 * premove candidate selection and the v2 pace-factor tables. Loaders/fetch
 * are bypassed — models are handed to the predictors directly (the real
 * artifacts from public/models are included to validate the contract).
 */

const { invokeMock } = vi.hoisted(() => ({ invokeMock: vi.fn() }));
vi.mock("@tauri-apps/api/core", () => ({ invoke: invokeMock }));

import {
  PACE_SHIFT_V2,
  PACE_SIGMA_V2,
  PACE_SHIFT,
  PACE_SIGMA,
  samplePaceFactor,
} from "../lib/timeModel";
import {
  pickPremoveCandidate,
  predictInstantP,
  recaptureAvailable,
  type PremoveModelFile,
} from "../lib/premoveModel";
import {
  predictResignP,
  resignFlavorFor,
  RESIGN_FLAVOR_DEFAULT,
  type ResignModelFile,
} from "../lib/resignModel";
import type { PvLine } from "../lib/engine";

// The real trained artifacts (contract validation).
import premoveJson from "../../public/models/premove_model.json";
import resignJson from "../../public/models/resign_model.json";

const PREMOVE = premoveJson as unknown as PremoveModelFile;
const RESIGN = resignJson as unknown as ResignModelFile;

/* ── instant-move model ──────────────────────────────────────────────── */

describe("predictInstantP", () => {
  const base = {
    botElo: 1500,
    clockRemainingS: 240,
    incrementS: 0,
    moveNumber: 12,
    legalMoves: 30,
    inCheck: false,
    recaptureAvailable: false,
  };

  it("returns 0 when the model is absent (silent degrade)", () => {
    expect(predictInstantP(null, base)).toBe(0);
  });

  it("produces a probability in (0, 1) with the real artifact", () => {
    const p = predictInstantP(PREMOVE, base);
    expect(p).toBeGreaterThan(0);
    expect(p).toBeLessThan(1);
  });

  it("reacts to the bracket one-hot and recapture feature", () => {
    const low = predictInstantP(PREMOVE, { ...base, botElo: 800 });
    const high = predictInstantP(PREMOVE, { ...base, botElo: 2400 });
    expect(low).not.toBe(high);
    const recap = predictInstantP(PREMOVE, { ...base, recaptureAvailable: true });
    expect(recap).not.toBe(predictInstantP(PREMOVE, base));
  });

  it("is NaN-safe: non-finite inputs never produce NaN", () => {
    const p = predictInstantP(PREMOVE, { ...base, clockRemainingS: NaN, legalMoves: Infinity });
    expect(Number.isFinite(p)).toBe(true);
    expect(p).toBeGreaterThanOrEqual(0);
    expect(p).toBeLessThanOrEqual(1);
  });

  it("a dominant bias drives P near 1 (instant-roll gating is observable)", () => {
    const always: PremoveModelFile = {
      kind: "logistic-regression",
      mean: [0, 0, 0, 0, 0, 0],
      std: [1, 1, 1, 1, 1, 1],
      weights: new Array(14).fill(0),
      bias: 10,
      bracket_bias: new Array(8).fill(0),
    };
    expect(predictInstantP(always, base)).toBeGreaterThan(0.999);
  });
});

/* ── recapture detection ─────────────────────────────────────────────── */

describe("recaptureAvailable", () => {
  it("detects the recapture on a real capture sequence", () => {
    const c = new Chess();
    c.move("e4");
    c.move("d5");
    expect(recaptureAvailable(c)).toBe(false); // d5 was no capture
    c.move("exd5"); // White captures on d5
    expect(recaptureAvailable(c)).toBe(true); // …Qxd5 is available
    c.move("Qxd5"); // Black recaptures
    expect(recaptureAvailable(c)).toBe(false); // nothing White can capture on d5
  });

  it("is false without history (FEN-loaded position)", () => {
    expect(recaptureAvailable(new Chess("r1bqkbnr/pppp1ppp/2n5/4p3/2B1P3/5N2/PPPP1PPP/RNBQK2R b KQkq - 3 3"))).toBe(false);
  });
});

/* ── resignation model ───────────────────────────────────────────────── */

describe("predictResignP", () => {
  const base = { deficitCp: 600, moveNumber: 25, clockRemainingS: 120, botElo: 1500 };

  it("returns 0 when the model is absent (play on)", () => {
    expect(predictResignP(null, base)).toBe(0);
  });

  it("hard floor: deficit below floor_deficit_cp → 0", () => {
    expect(predictResignP(RESIGN, { ...base, deficitCp: RESIGN.floor_deficit_cp - 1 })).toBe(0);
    expect(predictResignP(RESIGN, { ...base, deficitCp: 0 })).toBe(0);
  });

  it("produces a probability in (0, 1) past the floor with the real artifact", () => {
    const p = predictResignP(RESIGN, base);
    expect(p).toBeGreaterThan(0);
    expect(p).toBeLessThan(1);
  });

  it("grows with the deficit (weights[0] > 0)", () => {
    const p600 = predictResignP(RESIGN, { ...base, deficitCp: 600 });
    const p900 = predictResignP(RESIGN, { ...base, deficitCp: 900 });
    expect(p900).toBeGreaterThan(p600);
  });

  it("imputes the clock when missing (null ≡ clock_impute_s)", () => {
    const imputed = predictResignP(RESIGN, { ...base, clockRemainingS: null });
    const explicit = predictResignP(RESIGN, { ...base, clockRemainingS: RESIGN.clock_impute_s });
    expect(imputed).toBe(explicit);
  });

  it("is NaN-safe", () => {
    expect(predictResignP(RESIGN, { ...base, deficitCp: NaN })).toBe(0);
    const p = predictResignP(RESIGN, { ...base, clockRemainingS: NaN });
    expect(Number.isFinite(p)).toBe(true);
  });

  it("a dominant bias drives P near 1", () => {
    const always: ResignModelFile = {
      weights: new Array(11).fill(0),
      bias: 10,
      bracket_bias: new Array(8).fill(0),
      clock_impute_s: 120,
      consider_threshold_cp: 300,
      floor_deficit_cp: 200,
    };
    expect(predictResignP(always, base)).toBeGreaterThan(0.999);
  });
});

describe("resign flavor lines", () => {
  it("every roster character has its own line; The Machine has none", () => {
    expect(resignFlavorFor("steady-sofia")).toBe("You earned that one.");
    expect(resignFlavorFor("rookie-ruby")).toBe("Wait, what happened?");
    expect(resignFlavorFor("grandmaster-goran")).toBe("One mistake was enough. Precise work.");
    expect(resignFlavorFor("the-machine")).toBe(RESIGN_FLAVOR_DEFAULT); // never used — never resigns
  });

  it("Lab/custom bots get the neutral default", () => {
    expect(resignFlavorFor("lab-test")).toBe("The bot resigns.");
    expect(resignFlavorFor("custom:abc")).toBe("The bot resigns.");
  });
});

/* ── premove candidate selection ─────────────────────────────────────── */

describe("pickPremoveCandidate", () => {
  const lines: PvLine[] = [
    { multipv: 1, uci: "b8c6", scoreCp: 20, mate: null, depth: 8 },
    { multipv: 2, uci: "g8f6", scoreCp: -10, mate: null, depth: 8 },
    { multipv: 3, uci: "f8e7", scoreCp: -40, mate: null, depth: 8 },
  ];

  it("returns null with no scored lines", () => {
    expect(pickPremoveCandidate([], "b")).toBeNull();
    expect(pickPremoveCandidate([{ multipv: 1, uci: "a1a2", scoreCp: null, mate: null, depth: 8 }], "b")).toBeNull();
  });

  it("picks from the top-3 only, cost 0 for the best line", () => {
    // White to move: the most POSITIVE White-relative score is best.
    const best = pickPremoveCandidate(lines, "w", () => 0);
    expect(best?.b1Uci).toBe("b8c6");
    expect(best?.costCp).toBe(0);
    const third = pickPremoveCandidate(lines, "w", () => 0.99);
    expect(third?.b1Uci).toBe("f8e7");
    expect(third?.costCp).toBe(60);
  });

  it("scores are White-relative: cost is computed bot-relative for Black", () => {
    // Black to move: the most NEGATIVE White-relative score is Black's best.
    const blackLines: PvLine[] = [
      { multipv: 1, uci: "a", scoreCp: -20, mate: null, depth: 8 } as unknown as PvLine,
      { multipv: 2, uci: "b", scoreCp: 30, mate: null, depth: 8 } as unknown as PvLine,
    ];
    const pick = pickPremoveCandidate(blackLines, "b", () => 0.99);
    expect(pick?.b1Uci).toBe("b");
    expect(pick?.costCp).toBe(50); // (-20 for Black = +20) vs (+30 for Black = -30)
  });

  it("maps mate scores without crashing", () => {
    const mateLines: PvLine[] = [
      { multipv: 1, uci: "x", scoreCp: null, mate: 3, depth: 8 } as unknown as PvLine,
      { multipv: 2, uci: "y", scoreCp: 100, mate: null, depth: 8 } as unknown as PvLine,
    ];
    const pick = pickPremoveCandidate(mateLines, "w", () => 0.99);
    expect(pick?.b1Uci).toBe("y");
    expect(pick?.costCp).toBeGreaterThan(0);
  });
});

/* ── v2 pace tables ──────────────────────────────────────────────────── */

describe("samplePaceFactor v2 tables", () => {
  it("v2 tables have one entry per bracket and sane values", () => {
    expect(PACE_SIGMA_V2).toHaveLength(8);
    expect(PACE_SHIFT_V2).toHaveLength(8);
    expect(PACE_SIGMA_V2.every((s) => s >= 0)).toBe(true);
    expect(PACE_SHIFT_V2.every((s) => s > 0 && s <= 1)).toBe(true);
  });

  it("selects the table set by version", () => {
    // Bracket 7 differs strongly between the generations.
    const rng = () => 0.5;
    const z = Math.sqrt(-2 * Math.log(0.5)) * Math.cos(Math.PI); // both stubs 0.5
    const v1 = samplePaceFactor(7, rng, "v1");
    const v2 = samplePaceFactor(7, rng, "v2");
    expect(v1).toBeCloseTo(PACE_SHIFT[7] * Math.exp(PACE_SIGMA[7] * z), 10);
    expect(v2).toBeCloseTo(PACE_SHIFT_V2[7] * Math.exp(PACE_SIGMA_V2[7] * z), 10);
    expect(v1).not.toBeCloseTo(v2, 3);
  });

  it("bracket 0 reuses index 1 in the v2 tables", () => {
    const rng = () => 0.5;
    expect(samplePaceFactor(0, rng, "v2")).toBe(samplePaceFactor(1, rng, "v2"));
    expect(PACE_SIGMA_V2[0]).toBe(PACE_SIGMA_V2[1]);
    expect(PACE_SHIFT_V2[0]).toBe(PACE_SHIFT_V2[1]);
  });

  it("defaults to the v1 tables (backwards compatible)", () => {
    const rng = () => 0.5;
    expect(samplePaceFactor(4, rng)).toBe(samplePaceFactor(4, rng, "v1"));
  });
});
