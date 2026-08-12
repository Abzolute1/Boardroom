import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import type { GameSetup } from "../types";

/**
 * Phase 4 instant-move tests: the instant model short-circuits botTiming
 * BEFORE the time model is sampled. Separate file because the model loaders
 * cache per module instance (per test file) — here fetch serves a high-P
 * premove model fixture; phase4-runtime.test.ts runs with it absent.
 */

const { invokeMock, writeFileMock } = vi.hoisted(() => ({
  invokeMock: vi.fn(),
  writeFileMock: vi.fn(),
}));

vi.mock("@tauri-apps/api/core", () => ({ invoke: invokeMock }));
vi.mock("@tauri-apps/plugin-fs", () => ({
  BaseDirectory: { AppData: 0 },
  exists: async () => false,
  mkdir: async () => {},
  readTextFile: async () => "",
  writeTextFile: writeFileMock,
}));

const mockProposer = {
  setStrength: vi.fn(async () => {}),
  newGame: vi.fn(async () => {}),
  stop: vi.fn(async () => {}),
  proposeMove: vi.fn(async () => ({ engineId: "play-1", uci: "e7e5" })),
  dispose: vi.fn(async () => {}),
};

vi.mock("../lib/engine", () => ({
  UciMoveProposer: { create: async () => mockProposer },
  engineSpawn: async () => "analysis-1",
  engineGo: async () => ({ engineId: "analysis-1", uci: "e2e4" }),
  engineStop: async () => {},
  engineSetOption: async () => {},
  engineGoMultiPv: async () => ({ lines: [] }),
  onEngineInfo: async () => () => {},
}));

vi.mock("../lib/proposers", () => ({
  proposeStockfishMove: vi.fn(async () => "e7e5"),
  proposeMaiaMove: vi.fn(async () => "e7e5"),
}));

vi.mock("../lib/stats", () => ({
  loadStats: vi.fn(async () => ({})),
  recordResult: vi.fn(async () => ({ wins: 0, draws: 0, losses: 0, lastPlayed: null, unbeatenStreak: 0 })),
  formatRecord: vi.fn(() => ""),
  readHistory: vi.fn(async () => []),
}));

vi.mock("../lib/persistence", () => ({
  writeJson: vi.fn(async () => {}),
  appendJsonArray: vi.fn(async () => {}),
  deleteFile: vi.fn(async () => {}),
  readJson: async () => null,
  debounce: (fn: unknown) => fn,
}));

vi.mock("../lib/sounds", () => ({
  playSound: () => {},
  configureSounds: () => {},
  initSounds: () => {},
}));

vi.mock("../lib/debug", () => ({
  reportDebug: vi.fn(),
  useDebugStore: { getState: () => ({ enabled: false }) },
}));

/** P(instant) ≈ sigmoid(10) ≈ 0.99995 for every position. */
const INSTANT_ALWAYS = {
  kind: "logistic-regression",
  mean: [0, 0, 0, 0, 0, 0],
  std: [1, 1, 1, 1, 1, 1],
  weights: new Array(14).fill(0),
  bias: 10,
  bracket_bias: new Array(8).fill(0),
};

vi.stubGlobal(
  "fetch",
  vi.fn(async (url: unknown) => {
    if (String(url).includes("premove_model")) return { ok: true, json: async () => INSTANT_ALWAYS };
    return { ok: false, status: 404, json: async () => ({}) };
  }),
);

const { useGameStore } = await import("../store/gameStore");

const setup: GameSetup = {
  botId: "steady-sofia",
  timeControl: { id: "blitz", label: "Blitz 5+0", baseMs: 300_000, incMs: 0 },
  colorChoice: "white",
};

async function waitFor(cond: () => boolean, ms = 8000): Promise<void> {
  const start = Date.now();
  while (!cond()) {
    if (Date.now() - start > ms) throw new Error("waitFor timed out");
    await new Promise((r) => setTimeout(r, 50));
  }
}

beforeEach(async () => {
  useGameStore.getState().exitToSetup();
  vi.clearAllMocks();
  invokeMock.mockImplementation((cmd: string) => {
    if (cmd === "time_model_status") {
      return Promise.resolve({
        present: true,
        sizeBytes: 1000,
        v1Present: true,
        v2Present: false,
        activeVersion: "v1",
        device: "auto",
        activeDevice: "cpu",
        fallbackReason: null,
      });
    }
    if (cmd === "time_model_sample") return Promise.resolve(2.0); // 2s — never reached on instant
    return Promise.reject(new Error(`unmocked invoke ${cmd}`));
  });
});

afterEach(() => {
  vi.restoreAllMocks();
});

describe("instant moves", () => {
  it("a roll under P bypasses the time model entirely (100–300ms reply)", async () => {
    vi.spyOn(Math, "random").mockReturnValue(0.5); // roll 0.5 < P; delay = 200ms
    await useGameStore.getState().startGame(setup);
    const t0 = Date.now();
    expect(useGameStore.getState().attemptMove("e2", "e4")).toBe(true);
    await waitFor(() => useGameStore.getState().moves.length === 2);
    const elapsed = Date.now() - t0;
    expect(elapsed).toBeGreaterThanOrEqual(150);
    expect(elapsed).toBeLessThan(1000); // the 2s sample was never waited out
    // The time model was never consulted for this move.
    expect(invokeMock.mock.calls.filter((c) => c[0] === "time_model_sample")).toHaveLength(0);
    // …and the instant reply was logged with the "instant" marker.
    const writes = writeFileMock.mock.calls.map((c) => String(c[1]));
    expect(writes.some((w) => w.includes('"kind":"instant"'))).toBe(true);
  });

  it("a roll above P falls through to the time-model sample", async () => {
    vi.spyOn(Math, "random").mockReturnValue(0.99999); // > P ≈ 0.99995
    await useGameStore.getState().startGame(setup);
    expect(useGameStore.getState().attemptMove("e2", "e4")).toBe(true);
    await waitFor(() => useGameStore.getState().moves.length === 2, 10_000);
    expect(invokeMock.mock.calls.filter((c) => c[0] === "time_model_sample")).toHaveLength(1);
    const writes = writeFileMock.mock.calls.map((c) => String(c[1]));
    expect(writes.some((w) => w.includes('"kind":"instant"'))).toBe(false);
  });
});
