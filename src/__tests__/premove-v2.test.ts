import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

/**
 * Hotfix Workstream A — premove model v2 loader contract (extended for v3):
 *  - v3 file preferred when present, then v2, then v1; null when all fail;
 *  - v2/v3 layout (clock-relative numerics + calibration shift) applied correctly;
 *  - recapture rows get the recapture shift table (carve-out), normal rows the normal one.
 */

const V2 = {
  kind: "logistic-regression",
  version: 2,
  variant: "C_clock_context_no_move_number",
  // 6 numerics (variant C): [clock, inc, legal, check, recap, initClock]
  mean: [4, 1, 30, 0.05, 0.1, 5],
  std: [2, 1, 10, 0.2, 0.3, 1.5],
  weights: [0, 0, 0, 0, 0, 0, 0, 0, -1, 0, 0, 0, 2, 0],
  bias: 0,
  bracket_bias: [0, 0, 0, 0, 0, 0, 0, 0],
  calibration: {
    bands: [">60s", "30-60s", "10-30s", "<10s"],
    move_buckets: ["1-10", "10-20", "20-30", "30+"],
    shift_normal: { "1800-2000": [[-3, -3, -3, -3], [0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]] },
    shift_recapture: { "1800-2000": [0.5, 0, 0, 0] },
  },
};

const V1 = {
  kind: "logistic-regression",
  mean: [4, 1, 3, 30, 0.05, 0.1],
  std: [2, 1, 1, 10, 0.2, 0.3],
  weights: [0, 0, 0, 0, 0, 0, 0, 0, -1, 0, 0, 0, 0, 1],
  bias: 0,
  bracket_bias: [0, 0, 0, 0, 0, 0, 0, 0],
};

function mockFetch(handler: (url: string) => Promise<{ ok: boolean; json: () => Promise<unknown> }>) {
  vi.stubGlobal("fetch", vi.fn(handler));
}

describe("premove model v2 loader", () => {
  beforeEach(() => {
    vi.resetModules();
    mockFetch(async (url) => {
      if (String(url).includes("premove_model_v3")) return { ok: false, json: async () => null };
      if (String(url).includes("premove_model_v2")) return { ok: true, json: async () => V2 };
      if (String(url).includes("premove_model")) return { ok: true, json: async () => V1 };
      return { ok: false, json: async () => null };
    });
  });
  afterEach(() => {
    vi.unstubAllGlobals();
  });

  it("prefers v3 when present (v2 layout + calibration applied)", async () => {
    const V3 = { ...V2, version: 3, variant: "v2_blueprint_v3data_calibrated" };
    mockFetch(async (url) => {
      if (String(url).includes("premove_model_v3")) return { ok: true, json: async () => V3 };
      if (String(url).includes("premove_model")) return { ok: true, json: async () => V1 };
      return { ok: false, json: async () => null };
    });
    const { loadPremoveModel, predictInstantP } = await import("../lib/premoveModel");
    const model = await loadPremoveModel();
    expect(model?.version).toBe(3);
    const base = {
      botElo: 1900, clockRemainingS: 300, incrementS: 0, moveNumber: 20,
      legalMoves: 30, inCheck: false, recaptureAvailable: false, initialClockS: 600,
    };
    // version >= 2 shares the v2 layout: calibration shifts apply identically
    const pNormal = predictInstantP(model, base);
    const pRecap = predictInstantP(model, { ...base, recaptureAvailable: true });
    expect(pRecap).toBeGreaterThan(pNormal);
    expect(pNormal).toBeLessThan(0.05);
  });

  it("prefers v2 and applies band + recapture calibration shifts", async () => {
    const { loadPremoveModel, predictInstantP } = await import("../lib/premoveModel");
    const model = await loadPremoveModel();
    expect(model?.version).toBe(2);
    const base = {
      botElo: 1900, clockRemainingS: 300, incrementS: 0, moveNumber: 20,
      legalMoves: 30, inCheck: false, recaptureAvailable: false, initialClockS: 600,
    };
    const pNormal = predictInstantP(model, base);
    const pRecap = predictInstantP(model, { ...base, recaptureAvailable: true });
    // recapture row: same features except class → higher shift (0.5 vs -3)
    expect(pRecap).toBeGreaterThan(pNormal);
    // normal >60s row carries the -3 shift: heavily damped vs the unshifted logit
    expect(pNormal).toBeLessThan(0.05);
  });

  it("falls back to v1 when v3 and v2 are missing", async () => {
    mockFetch(async (url) => {
      if (String(url).includes("premove_model_v3")) return { ok: false, json: async () => null };
      if (String(url).includes("premove_model_v2")) return { ok: false, json: async () => null };
      if (String(url).includes("premove_model")) return { ok: true, json: async () => V1 };
      return { ok: false, json: async () => null };
    });
    const { loadPremoveModel, predictInstantP } = await import("../lib/premoveModel");
    const model = await loadPremoveModel();
    expect(model?.version).not.toBe(2);
    const p = predictInstantP(model, {
      botElo: 1900, clockRemainingS: 300, incrementS: 0, moveNumber: 20,
      legalMoves: 30, inCheck: false, recaptureAvailable: true,
    });
    expect(p).toBeGreaterThan(0);
    expect(p).toBeLessThan(1);
  });

  it("degrades to P=0 when both files are missing", async () => {
    mockFetch(async () => ({ ok: false, json: async () => null }));
    const { loadPremoveModel, predictInstantP } = await import("../lib/premoveModel");
    const model = await loadPremoveModel();
    expect(model).toBeNull();
    expect(
      predictInstantP(model, {
        botElo: 1900, clockRemainingS: 5, incrementS: 0, moveNumber: 40,
        legalMoves: 30, inCheck: false, recaptureAvailable: true,
      }),
    ).toBe(0);
  });

  it("real v2 artifact: predictions are sane and clock-ordered", async () => {
    const real = (await import("../../public/models/premove_model_v2.json")).default;
    const { predictInstantP } = await import("../lib/premoveModel");
    const base = {
      botElo: 1900, incrementS: 0, moveNumber: 25,
      legalMoves: 32, inCheck: false, recaptureAvailable: false, initialClockS: 600,
    };
    // hotfix scenario: mid-game at ~90% of a 10+0 budget — must be rare
    const pHigh = predictInstantP(real as never, { ...base, clockRemainingS: 540 });
    const pLow = predictInstantP(real as never, { ...base, clockRemainingS: 5 });
    const pRecap = predictInstantP(real as never, {
      ...base, clockRemainingS: 540, recaptureAvailable: true,
    });
    // hotfix expectations: rare at high clock, higher in scramble, recapture premoves preserved
    expect(pHigh).toBeLessThan(0.15);
    expect(pLow).toBeGreaterThan(pHigh);
    expect(pRecap).toBeGreaterThan(pHigh);
  });
});
