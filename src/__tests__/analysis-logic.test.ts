import { describe, expect, it } from "vitest";
import {
  calculatePlayerAccuracy,
  cpToWinPercentage,
  evaluateMove,
  mateToCp,
} from "../lib/analysisLogic";

describe("analysisLogic", () => {
  it("maps equal cp to ~50 win%", () => {
    expect(cpToWinPercentage(0)).toBeCloseTo(50, 0);
  });

  it("classifies large win% loss as blunder", () => {
    const r = evaluateMove({
      side: "white",
      moveUci: "e2e4",
      bestMoveUci: "d2d4",
      scoreBeforeWhite: 200,
      scoreAfterWhite: -400,
    });
    expect(r.classification).toBe("Blunder");
    expect(r.winPercentageLoss).toBeGreaterThan(30);
  });

  it("marks exact best move", () => {
    const r = evaluateMove({
      side: "white",
      moveUci: "e2e4",
      bestMoveUci: "e2e4",
      scoreBeforeWhite: 20,
      scoreAfterWhite: 18,
    });
    expect(["Best", "Excellent", "Good"]).toContain(r.classification);
  });

  it("computes accuracy in 0..100", () => {
    const moves = [
      { evaluation: { winPercentageLoss: 0, winAfter: 55 } },
      { evaluation: { winPercentageLoss: 5, winAfter: 50 } },
      { evaluation: { winPercentageLoss: 15, winAfter: 40 } },
    ];
    const acc = calculatePlayerAccuracy(moves);
    expect(acc).toBeGreaterThan(0);
    expect(acc).toBeLessThanOrEqual(100);
  });

  it("converts mate scores", () => {
    expect(mateToCp(3, null)).toBeGreaterThan(10000);
    expect(mateToCp(-2, null)).toBeLessThan(-10000);
  });
});
