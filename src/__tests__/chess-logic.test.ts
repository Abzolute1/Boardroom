import { Chess } from "chess.js";
import { describe, expect, it } from "vitest";
import { ELO_MAX, ELO_MIN, botReplyDelayMs, eloLabel, limitsForElo } from "../constants";
import { capturedSummary, evalFraction, evalLabel, formatClock } from "../lib/chess-utils";

describe("bot strength tiers (§4)", () => {
  it("caps movetime at 500ms up to 2000 Elo", () => {
    expect(limitsForElo(ELO_MIN)).toEqual({ movetimeMs: 500 });
    expect(limitsForElo(2000)).toEqual({ movetimeMs: 500 });
  });
  it("caps movetime at 1000ms for 2001–2600", () => {
    expect(limitsForElo(2001)).toEqual({ movetimeMs: 1000 });
    expect(limitsForElo(2600)).toEqual({ movetimeMs: 1000 });
  });
  it("uses depth 20 above 2600", () => {
    expect(limitsForElo(2601)).toEqual({ depth: 20 });
    expect(limitsForElo(ELO_MAX)).toEqual({ depth: 20 });
  });
  it("labels anchors correctly", () => {
    expect(eloLabel(1320)).toBe("Beginner");
    expect(eloLabel(1500)).toBe("Casual");
    expect(eloLabel(2400)).toBe("Master");
    expect(eloLabel(3190)).toBe("Maximum");
  });
  it("never replies faster than 300ms", () => {
    for (let i = 0; i < 200; i++) {
      expect(botReplyDelayMs(1500)).toBeGreaterThanOrEqual(300);
      expect(botReplyDelayMs(2700)).toBeGreaterThanOrEqual(300);
      expect(botReplyDelayMs(1500)).toBeLessThanOrEqual(900);
      expect(botReplyDelayMs(2700)).toBeLessThanOrEqual(2000);
    }
  });
});

describe("material + captured trays (§6)", () => {
  it("is empty at the start", () => {
    const s = capturedSummary(new Chess());
    expect(s.byWhite).toEqual([]);
    expect(s.byBlack).toEqual([]);
    expect(s.diff).toBe(0);
  });
  it("counts a captured queen for White", () => {
    const c = new Chess();
    // Scholar's mate setup where White wins the black queen is complex;
    // use a direct FEN: black queen missing.
    c.load("rnb1kbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1");
    const s = capturedSummary(c);
    expect(s.byWhite).toEqual(["q"]);
    expect(s.diff).toBe(9);
  });
});

describe("eval bar math (§6)", () => {
  it("maps 0 cp to 50%", () => {
    expect(evalFraction(0, null)).toBeCloseTo(0.5);
  });
  it("maps positive scores above 50% (White-relative)", () => {
    expect(evalFraction(400, null)).toBeCloseTo(1 / 1.1, 2);
    expect(evalFraction(-400, null)).toBeLessThan(0.5);
  });
  it("mate for White fills the bar, mate against empties it", () => {
    expect(evalFraction(null, 3)).toBe(1);
    expect(evalFraction(null, -3)).toBe(0);
  });
  it("renders labels", () => {
    expect(evalLabel(130, null)).toBe("+1.3");
    expect(evalLabel(-130, null)).toBe("-1.3");
    expect(evalLabel(null, 4)).toBe("M4");
    expect(evalLabel(null, -4)).toBe("−M4");
  });
});

describe("clock formatting", () => {
  it("minutes:seconds above a minute", () => {
    expect(formatClock(300_000)).toBe("5:00");
    expect(formatClock(61_000)).toBe("1:01");
  });
  it("tenths below a minute", () => {
    expect(formatClock(9_900)).toBe("9.9");
    expect(formatClock(100)).toBe("0.1");
  });
  it("clamps negatives", () => {
    expect(formatClock(-50)).toBe("0.0");
  });
});
