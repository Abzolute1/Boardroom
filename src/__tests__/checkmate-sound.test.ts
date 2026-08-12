import { Chess } from "chess.js";
import { beforeEach, describe, expect, it, vi } from "vitest";
import { NO_CLOCK } from "../constants";
import type { BotProfile, MoveRecord, SavedGame } from "../types";

/**
 * Workstream E (2026-08 consolidation) — the checkmate sound plays on
 * checkmate for BOTH outcomes (user wins AND user loses) and respects the
 * gameEnd sound toggle. Store-level, chess.js real, engines/sounds mocked.
 *
 * The mating pattern is Scholar's mate: the terminal position is reached by
 * real moves, so endGame's reason is a genuine "checkmate" from chess.js.
 */

const { playSoundMock, mockProposer } = vi.hoisted(() => ({
  playSoundMock: vi.fn(),
  mockProposer: {
    setStrength: vi.fn(async () => {}),
    newGame: vi.fn(async () => {}),
    stop: vi.fn(async () => {}),
    proposeMove: vi.fn(),
    dispose: vi.fn(async () => {}),
  },
}));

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
  proposeStockfishMove: vi.fn(
    async (args: { playProposer: { proposeMove: (fen: string) => Promise<{ uci: string }> }; fen: string }) =>
      (await args.playProposer.proposeMove(args.fen)).uci,
  ),
  proposeMaiaMove: vi.fn(async () => {
    throw new Error("no Maia in these tests");
  }),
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
  playSound: playSoundMock,
  configureSounds: () => {},
  initSounds: () => {},
}));

vi.mock("../lib/debug", () => ({
  reportDebug: vi.fn(),
  useDebugStore: { getState: () => ({ enabled: false }) },
}));

const { useGameStore } = await import("../store/gameStore");
const { useSettingsStore } = await import("../store/settingsStore");

const BOT: BotProfile = {
  id: "test-sf",
  name: "Test SF",
  engine: "stockfish",
  elo: 2100,
  limits: {},
  delayMinMs: 300,
  delayMaxMs: 400,
};

const firstLegalUci = (fen: string): string => {
  const c = new Chess(fen);
  const mv = c.moves({ verbose: true })[0];
  return mv.from + mv.to + (mv.promotion ?? "");
};

/** The position after 1.e4 e5 2.Bc4 Nc6 3.Qh5 — Qxf7# is available. */
const PRE_MATE_SANS = ["e4", "e5", "Bc4", "Nc6", "Qh5"];
/** Queen on h5 + bishop on c4: Qxf7# is available from this structure. */
const MATE_FEN_MARKER = "4p2Q/2B1P3";

function savedGame(userColor: "w" | "b", sans: string[]): SavedGame {
  const c = new Chess();
  const moves: MoveRecord[] = [];
  for (const san of sans) {
    const mv = c.move(san);
    moves.push({
      san: mv.san,
      uci: mv.from + mv.to + (mv.promotion ?? ""),
      fen: c.fen(),
      color: mv.color,
      source: "engine",
    });
  }
  return {
    version: 1,
    bot: BOT,
    userColor,
    setup: { botId: BOT.id, timeControl: NO_CLOCK, colorChoice: userColor === "w" ? "white" : "black" },
    moves,
    clocks: { w: 0, b: 0, incMs: 0, enabled: false },
    savedAt: new Date().toISOString(),
  };
}

async function waitFor(cond: () => boolean, ms = 5000): Promise<void> {
  const start = Date.now();
  while (!cond()) {
    if (Date.now() - start > ms) throw new Error("waitFor timed out");
    await new Promise((r) => setTimeout(r, 50));
  }
}

beforeEach(async () => {
  useGameStore.getState().exitToSetup();
  vi.clearAllMocks();
  useSettingsStore.getState().updateSoundToggles({ gameEnd: true });
  mockProposer.proposeMove.mockImplementation(async (fen: string) => ({
    engineId: "play-1",
    uci: fen.includes(MATE_FEN_MARKER) ? "h5f7" : firstLegalUci(fen),
  }));
});

describe("checkmate sound (Workstream E)", () => {
  it("plays when the USER delivers mate", async () => {
    await useGameStore.getState().resumeGame(savedGame("w", [...PRE_MATE_SANS, "Nf6"]));
    expect(useGameStore.getState().attemptMove("h5", "f7")).toBe(true); // Qxf7#
    await waitFor(() => useGameStore.getState().phase === "over");
    expect(useGameStore.getState().result?.reason).toBe("checkmate");
    expect(useGameStore.getState().result?.outcome).toBe("w");
    expect(playSoundMock).toHaveBeenCalledWith("checkmate");
  });

  it("plays when the BOT delivers mate (user loses)", async () => {
    await useGameStore.getState().resumeGame(savedGame("b", PRE_MATE_SANS));
    expect(useGameStore.getState().attemptMove("g8", "f6")).toBe(true); // Nf6?? allows Qxf7#
    await waitFor(() => useGameStore.getState().phase === "over");
    expect(useGameStore.getState().result?.reason).toBe("checkmate");
    expect(useGameStore.getState().result?.outcome).toBe("w");
    expect(playSoundMock).toHaveBeenCalledWith("checkmate");
  });

  it("respects the gameEnd sound toggle", async () => {
    useSettingsStore.getState().updateSoundToggles({ gameEnd: false });
    await useGameStore.getState().resumeGame(savedGame("w", [...PRE_MATE_SANS, "Nf6"]));
    expect(useGameStore.getState().attemptMove("h5", "f7")).toBe(true);
    await waitFor(() => useGameStore.getState().phase === "over");
    expect(useGameStore.getState().result?.reason).toBe("checkmate");
    // The move's own check sound may still fire (toggles.check) — the
    // gameEnd toggle gates only the terminal sound.
    expect(playSoundMock).not.toHaveBeenCalledWith("checkmate");
  });
});
