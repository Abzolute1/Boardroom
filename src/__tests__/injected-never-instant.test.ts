import { Chess } from "chess.js";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import type { BotProfile, GameSetup } from "../types";

/**
 * Workstream A (2026-08 consolidation) — injected-errors-never-instant rule,
 * verified LIVE through the real gameStore now that the refutation gate is
 * repaired and injection can actually fire.
 *
 * Rule (truth pass §3 / gameStore.botTurn): a move flagged as an INJECTED
 * error may never be delivered via the instant path — if the concurrent
 * timing roll picked "instant", the move is re-timed through the normal
 * sampler with the instant roll suppressed (forbidInstant), and the think
 * log (schema v2) records deliveryPath "think". Natural engine moves
 * (injected: false) may use any path, including instant.
 *
 * Setup: the instant model is mocked to ALWAYS pick the instant path
 * (predictInstantP → 1), so any failure of the rule is observable as
 * deliveryPath "instant" on an injected row.
 */

const { invokeMock, proposeStockfishMock, proposeMaiaMock, logThinkTimeMock } = vi.hoisted(() => ({
  invokeMock: vi.fn(),
  proposeStockfishMock: vi.fn(),
  proposeMaiaMock: vi.fn(),
  logThinkTimeMock: vi.fn(),
}));

vi.mock("@tauri-apps/api/core", () => ({ invoke: invokeMock }));
vi.mock("@tauri-apps/plugin-fs", () => ({
  BaseDirectory: { AppData: 0 },
  exists: async () => false,
  mkdir: async () => {},
  readTextFile: async () => "",
  writeTextFile: vi.fn(async () => {}),
}));

const firstLegalUci = (fen: string): string => {
  const c = new Chess(fen);
  const mv = c.moves({ verbose: true })[0];
  return mv.from + mv.to + (mv.promotion ?? "");
};

const mockProposer = {
  setStrength: vi.fn(async () => {}),
  newGame: vi.fn(async () => {}),
  stop: vi.fn(async () => {}),
  proposeMove: vi.fn(async (fen: string) => ({ engineId: "play-1", uci: firstLegalUci(fen) })),
  dispose: vi.fn(async () => {}),
};

vi.mock("../lib/engine", () => ({
  UciMoveProposer: { create: async () => mockProposer },
  engineSpawn: async () => "analysis-1",
  engineGo: async () => ({ engineId: "analysis-1", uci: "e2e4" }),
  engineStop: async () => {},
  engineSetOption: async () => {},
  engineGoMultiPv: vi.fn(async () => ({ lines: [] })),
  onEngineInfo: async () => () => {},
}));

vi.mock("../lib/proposers", () => ({
  proposeStockfishMove: proposeStockfishMock,
  proposeMaiaMove: proposeMaiaMock,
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

// Instant model always fires: any injected error arriving on the instant
// path is a rule violation this test will see.
vi.mock("../lib/premoveModel", () => ({
  loadPremoveModel: vi.fn(async () => ({})),
  predictInstantP: vi.fn(() => 1),
  pickPremoveCandidate: vi.fn(() => null),
  recaptureAvailable: vi.fn(() => false),
}));

// Real timeModel except the log sink, which we observe.
vi.mock("../lib/timeModel", async (importOriginal) => {
  const actual = await importOriginal<typeof import("../lib/timeModel")>();
  return { ...actual, logThinkTime: logThinkTimeMock };
});

const { useGameStore } = await import("../store/gameStore");
const { useSettingsStore } = await import("../store/settingsStore");

const BLITZ = { id: "blitz", label: "Blitz 5+0", baseMs: 300_000, incMs: 0 };

/** Mira-shaped Stockfish bot with the error model wired on. */
const MIRA: BotProfile = {
  id: "master-mira",
  name: "Master Mira",
  engine: "stockfish",
  elo: 2100,
  limits: {},
  errorModel: true,
  delayMinMs: 500,
  delayMaxMs: 2000,
};

const setup = (): GameSetup => ({ botId: MIRA.id, timeControl: BLITZ, colorChoice: "white" });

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
        present: true, sizeBytes: 1000, v1Present: true, v2Present: false,
        activeVersion: "v1", device: "auto", activeDevice: "cpu", fallbackReason: null,
      });
    }
    if (cmd === "time_model_sample") return Promise.resolve(0.3);
    return Promise.reject(new Error(`unmocked invoke ${cmd}`));
  });
  proposeMaiaMock.mockImplementation(async (_bot: unknown, fen: string) => firstLegalUci(fen));
  useSettingsStore.getState().updateBehavior({ evalBar: false });
  vi.spyOn(Math, "random").mockReturnValue(0); // instant delay 100ms; premove rolls low
});

afterEach(() => {
  vi.restoreAllMocks();
});

describe("injected-errors-never-instant (live rule, repaired gate era)", () => {
  it("an injected error whose timing rolled 'instant' is re-timed and logged as 'think'", async () => {
    proposeStockfishMock.mockImplementation(async (args: { fen: string }) => ({
      uci: firstLegalUci(args.fen),
      injected: true,
      errorCpLoss: 150,
    }));
    await useGameStore.getState().startGame(setup());
    expect(useGameStore.getState().attemptMove("e2", "e4")).toBe(true);
    await waitFor(() => useGameStore.getState().moves.length === 2);

    expect(logThinkTimeMock).toHaveBeenCalledTimes(1);
    const entry = logThinkTimeMock.mock.calls[0][0];
    // Schema v2: the row carries the injection provenance AND the delivery.
    expect(entry.injected).toBe(true);
    expect(entry.errorCpLoss).toBe(150);
    expect(entry.deliveryPath).toBe("think"); // never "instant"
    // The re-time went through the normal sampler (300ms mock), not the
    // 100ms instant delay the first roll had picked.
    expect(entry.sampleMs).toBe(300);
  });

  it("a natural (non-injected) engine move may still use the instant path", async () => {
    proposeStockfishMock.mockImplementation(async (args: { fen: string }) => ({
      uci: firstLegalUci(args.fen),
      injected: false,
    }));
    await useGameStore.getState().startGame(setup());
    expect(useGameStore.getState().attemptMove("e2", "e4")).toBe(true);
    await waitFor(() => useGameStore.getState().moves.length === 2);

    expect(logThinkTimeMock).toHaveBeenCalledTimes(1);
    const entry = logThinkTimeMock.mock.calls[0][0];
    expect(entry.injected).toBe(false);
    expect(entry.deliveryPath).toBe("instant"); // natural moves: any path allowed
  });
});

describe("repertoire-moves-never-instant (Workstream C guardrail)", () => {
  const VIKTOR = {
    id: "veteran-viktor", name: "Veteran Viktor", engine: "maia" as const,
    elo: 1900, limits: {}, delayMinMs: 300, delayMaxMs: 800,
  };
  const maiaSetup = (): GameSetup => ({ botId: VIKTOR.id, timeControl: BLITZ, colorChoice: "white" });

  it("a repertoire move is re-timed off the instant path", async () => {
    proposeMaiaMock.mockImplementation(async (_bot: unknown, fen: string) => ({
      uci: firstLegalUci(fen),
      fromRepertoire: true,
    }));
    await useGameStore.getState().startGame(maiaSetup());
    expect(useGameStore.getState().attemptMove("e2", "e4")).toBe(true);
    await waitFor(() => useGameStore.getState().moves.length === 2);

    expect(logThinkTimeMock).toHaveBeenCalledTimes(1);
    const entry = logThinkTimeMock.mock.calls[0][0];
    expect(entry.deliveryPath).toBe("think"); // rehearsed line, but never instant
    expect(entry.sampleMs).toBe(300); // normal sampler, not the 100ms instant delay
  });

  it("a non-repertoire Maia move may still use the instant path", async () => {
    proposeMaiaMock.mockImplementation(async (_bot: unknown, fen: string) => ({
      uci: firstLegalUci(fen),
      fromRepertoire: false,
    }));
    await useGameStore.getState().startGame(maiaSetup());
    expect(useGameStore.getState().attemptMove("e2", "e4")).toBe(true);
    await waitFor(() => useGameStore.getState().moves.length === 2);

    expect(logThinkTimeMock).toHaveBeenCalledTimes(1);
    expect(logThinkTimeMock.mock.calls[0][0].deliveryPath).toBe("instant");
  });
});
