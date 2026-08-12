import { Chess } from "chess.js";
import { beforeEach, describe, expect, it, vi } from "vitest";

/**
 * Phase 3 time-model unit tests: the pure decision logic (flag exceptions,
 * bracket mapping) and the sampling fallback seam. The Tauri invoke bridge
 * is mocked; chess.js runs for real (mate-in-1 probe).
 */

const { invokeMock } = vi.hoisted(() => ({ invokeMock: vi.fn() }));
vi.mock("@tauri-apps/api/core", () => ({ invoke: invokeMock }));

import {
  decideThinkTime,
  eloBracket,
  extractPositionFeatures,
  hasMateInOne,
  PACE_SIGMA,
  PACE_SHIFT,
  samplePaceFactor,
  sampleThinkSecondsOrNull,
  type TimeSampleContext,
} from "../lib/timeModel";

/* ── (a) opening clamp exception ─────────────────────────────────────── */

describe("opening flag guard (moveNumber ≤ 8)", () => {
  it("clamps an over-long sample to remaining − 0.5s in the opening", () => {
    const d = decideThinkTime({ sampleS: 30, clockRemainingMs: 5000, moveNumber: 8, mateInOne: false });
    expect(d.willFlag).toBe(false);
    expect(d.clampedReason).toBe("opening");
    expect(d.appliedMs).toBe(4500);
    expect(d.sampleMs).toBe(30_000);
  });

  it("floors the clamp at 0.1s when the clock is nearly empty", () => {
    const d = decideThinkTime({ sampleS: 10, clockRemainingMs: 300, moveNumber: 3, mateInOne: false });
    expect(d.willFlag).toBe(false);
    expect(d.clampedReason).toBe("opening");
    expect(d.appliedMs).toBe(100);
  });

  it("lets the bot flag past the opening (rating-scaled, intentional)", () => {
    const d = decideThinkTime({ sampleS: 30, clockRemainingMs: 5000, moveNumber: 9, mateInOne: false });
    expect(d.willFlag).toBe(true);
    expect(d.clampedReason).toBeNull();
    // The full sampled duration is waited out so the clock expires mid-think.
    expect(d.appliedMs).toBe(30_000);
  });

  it("applies the sample unchanged when it fits the clock", () => {
    const d = decideThinkTime({ sampleS: 2.5, clockRemainingMs: 5000, moveNumber: 20, mateInOne: false });
    expect(d).toMatchObject({ sampleMs: 2500, appliedMs: 2500, willFlag: false, clampedReason: null });
  });
});

/* ── (b) mate-in-1 clamp exception ───────────────────────────────────── */

describe("mate-in-1 flag guard", () => {
  // Back-rank mate: White plays Ra8#.
  const MATE_IN_1_FEN = "6k1/5ppp/8/8/8/8/8/R5K1 w - - 0 1";
  const START_FEN = new Chess().fen();

  it("detects a real back-rank mate-in-1", () => {
    expect(hasMateInOne(new Chess(MATE_IN_1_FEN))).toBe(true);
    expect(hasMateInOne(new Chess(START_FEN))).toBe(false);
  });

  it("clamps an over-long sample when the bot has mate-in-1", () => {
    const d = decideThinkTime({ sampleS: 30, clockRemainingMs: 5000, moveNumber: 25, mateInOne: true });
    expect(d.willFlag).toBe(false);
    expect(d.clampedReason).toBe("mate-in-1");
    expect(d.appliedMs).toBe(4500);
  });

  it("opening guard takes precedence over the mate-in-1 reason", () => {
    const d = decideThinkTime({ sampleS: 30, clockRemainingMs: 5000, moveNumber: 4, mateInOne: true });
    expect(d.clampedReason).toBe("opening");
  });
});

/* ── (c) bracket mapping ─────────────────────────────────────────────── */

describe("eloBracket", () => {
  it("maps boundary elos to the contract brackets", () => {
    expect(eloBracket(999)).toBe(0); // clamp low
    expect(eloBracket(1000)).toBe(1);
    expect(eloBracket(2200)).toBe(7);
  });

  it("covers the 200-wide bands and both clamps", () => {
    expect(eloBracket(0)).toBe(0);
    expect(eloBracket(1199)).toBe(1);
    expect(eloBracket(1200)).toBe(2);
    expect(eloBracket(1400)).toBe(3);
    expect(eloBracket(1600)).toBe(4);
    expect(eloBracket(1800)).toBe(5);
    expect(eloBracket(2000)).toBe(6);
    expect(eloBracket(2199)).toBe(6);
    expect(eloBracket(3190)).toBe(7);
  });
});

/* ── (d) sampling fallback ───────────────────────────────────────────── */

describe("sampleThinkSecondsOrNull", () => {
  const ctx: TimeSampleContext = {
    bracket: 2,
    initialClockS: 300,
    clockRemainingS: 240,
    incrementS: 3,
    moveNumber: 12,
    legalMoves: 30,
    pieces: 28,
    inCheck: false,
    captures: 4,
  };

  // NB: mockReset/mockClear on the hoisted mock trips vitest's rejection
  // tracking after a resolved call (false unhandled-rejection failure) —
  // reset by assigning a default rejecting implementation instead.
  beforeEach(() => {
    invokeMock.mockImplementation(() => Promise.reject(new Error("unmocked invoke")));
  });

  it("returns the raw sample when the backend resolves", async () => {
    invokeMock.mockResolvedValue(2.5);
    await expect(sampleThinkSecondsOrNull(ctx)).resolves.toBe(2.5);
    expect(invokeMock).toHaveBeenCalledWith("time_model_sample", { ctx });
  });

  it("returns null when time_model_sample rejects (→ scripted delay fallback)", async () => {
    invokeMock.mockRejectedValue(new Error("time model not installed"));
    await expect(sampleThinkSecondsOrNull(ctx)).resolves.toBeNull();
  });
});

/* ── position features ───────────────────────────────────────────────── */

describe("extractPositionFeatures", () => {
  it("reads the start position correctly", () => {
    expect(extractPositionFeatures(new Chess())).toEqual({
      legalMoves: 20,
      pieces: 32,
      inCheck: false,
      captures: 0,
    });
  });

  it("counts captures and check", () => {
    // After 1.e4 d5 White can capture exd5.
    const c = new Chess();
    c.move("e4");
    c.move("d5");
    const f = extractPositionFeatures(c);
    expect(f.captures).toBe(1);
    expect(f.pieces).toBe(32);
    expect(f.inCheck).toBe(false);
  });
});

/* ── per-game pace factor ────────────────────────────────────────────── */

describe("samplePaceFactor", () => {
  it("pace tables have one entry per bracket and sane values", () => {
    expect(PACE_SIGMA).toHaveLength(8);
    expect(PACE_SHIFT).toHaveLength(8);
    expect(PACE_SIGMA.every((s) => s >= 0)).toBe(true);
    expect(PACE_SHIFT.every((s) => s > 0 && s <= 1)).toBe(true);
  });

  it("is deterministic with a stubbed rng and positive", () => {
    const g1 = samplePaceFactor(1, () => 0.5);
    const g2 = samplePaceFactor(1, () => 0.5);
    expect(g1).toBe(g2);
    expect(g1).toBeGreaterThan(0);
  });

  it("has log-mean ≈ ln(shift) over many draws (median factor ≈ shift)", () => {
    let seed = 42;
    const rng = () => {
      // deterministic LCG, full period on 2^32
      seed = (seed * 1664525 + 1013904223) >>> 0;
      return seed / 2 ** 32;
    };
    const n = 5000;
    let sumLn = 0;
    for (let i = 0; i < n; i++) sumLn += Math.log(samplePaceFactor(1, rng));
    expect(Math.abs(sumLn / n - Math.log(PACE_SHIFT[1]))).toBeLessThan(0.05);
  });
});
