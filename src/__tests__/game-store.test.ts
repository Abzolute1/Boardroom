import { Chess } from "chess.js";
import { beforeEach, describe, expect, it, vi } from "vitest";
import { NO_CLOCK } from "../constants";
import type { GameSetup } from "../types";

/**
 * Store-level integration tests with the Tauri engine bridge, persistence
 * and sounds mocked out. chess.js runs for real — it is the single source
 * of truth for legality.
 */

const mockProposer = {
  setStrength: vi.fn(async () => {}),
  newGame: vi.fn(async () => {}),
  stop: vi.fn(async () => {}),
  proposeMove: vi.fn(async (fen: string) => {
    // Fake engine: first legal move in alphabetical order.
    const c = new Chess(fen);
    const mv = c.moves({ verbose: true })[0];
    return { engineId: "play-1", uci: mv.from + mv.to + (mv.promotion ?? "") };
  }),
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

// Phase 2 move orchestration: delegate Stockfish to the proposer best-move
// path so the existing move-flow tests keep exercising the real logic
// (chess.js validation, delays, premoves).
vi.mock("../lib/proposers", () => ({
  proposeStockfishMove: vi.fn(
    async (args: {
      playProposer: { proposeMove: (fen: string, limits: unknown) => Promise<{ uci: string }> };
      fen: string;
      bot: { limits: unknown };
    }) => (await args.playProposer.proposeMove(args.fen, args.bot.limits)).uci,
  ),
  proposeMaiaMove: vi.fn(async () => {
    throw new Error("proposeMaiaMove should not be called in these tests");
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
  playSound: () => {},
  configureSounds: () => {},
  initSounds: () => {},
}));

vi.mock("../lib/debug", () => ({
  reportDebug: vi.fn(),
}));

const { useGameStore } = await import("../store/gameStore");

// Legacy Phase 1 shape (no botId): exercises the Pure Stockfish migration
// path in resolveBotProfile.
const setup = { elo: 1500, timeControl: NO_CLOCK, colorChoice: "white" } as GameSetup;

async function waitFor(cond: () => boolean, ms = 5000): Promise<void> {
  const start = Date.now();
  while (!cond()) {
    if (Date.now() - start > ms) throw new Error("waitFor timed out");
    await new Promise((r) => setTimeout(r, 50));
  }
}

describe("game store (integration, mocked engine)", () => {
  beforeEach(async () => {
    useGameStore.getState().exitToSetup();
    vi.clearAllMocks();
  });

  it("starts a game and applies engine strength limits (§4)", async () => {
    await useGameStore.getState().startGame(setup);
    const s = useGameStore.getState();
    expect(s.phase).toBe("playing");
    expect(s.bot?.elo).toBe(1500);
    expect(mockProposer.setStrength).toHaveBeenCalledWith(1500);
    expect(s.moves).toEqual([]);
  });

  it("rejects illegal user moves at the store boundary", async () => {
    await useGameStore.getState().startGame(setup);
    expect(useGameStore.getState().attemptMove("e2", "e5")).toBe(false);
    expect(useGameStore.getState().attemptMove("e7", "e5")).toBe(false);
    expect(useGameStore.getState().moves).toEqual([]);
  });

  it("plays a full user move + bot reply, with human-feel delay", async () => {
    await useGameStore.getState().startGame(setup);
    const t0 = Date.now();
    expect(useGameStore.getState().attemptMove("e2", "e4")).toBe(true);
    await waitFor(() => useGameStore.getState().moves.length === 2);
    // §4: bot never replies faster than 300ms.
    expect(Date.now() - t0).toBeGreaterThanOrEqual(300);
    const moves = useGameStore.getState().moves;
    expect(moves[0].san).toBe("e4");
    expect(moves[0].source).toBe("click");
    expect(moves[1].color).toBe("b");
    expect(moves[1].source).toBe("engine");
  });

  it("takeback removes a full move pair (§4)", async () => {
    await useGameStore.getState().startGame(setup);
    useGameStore.getState().attemptMove("e2", "e4");
    await waitFor(() => useGameStore.getState().moves.length === 2);
    useGameStore.getState().takeback();
    expect(useGameStore.getState().moves).toEqual([]);
    expect(useGameStore.getState().phase).toBe("playing");
  });

  it("executes a queued premove after the bot reply (§5)", async () => {
    await useGameStore.getState().startGame(setup);
    useGameStore.getState().attemptMove("e2", "e4");
    // Queue a premove while the bot thinks.
    useGameStore.getState().setPremove({ from: "d2", to: "d4" });
    // After bot reply lands: premove executes (move 3), then bot replies (4).
    await waitFor(() => useGameStore.getState().moves.length === 4);
    expect(useGameStore.getState().moves[2].san).toBe("d4");
    expect(useGameStore.getState().moves[2].source).toBe("premove");
    expect(useGameStore.getState().premove).toBeNull();
  });

  it("declines a draw in a live position and guards against spam (§4)", async () => {
    await useGameStore.getState().startGame(setup);
    useGameStore.getState().offerDraw();
    const s = useGameStore.getState();
    expect(s.phase).toBe("playing");
    expect(s.toast?.message).toBe("Bot declines the draw");
    expect(s.drawDeclinedAtPly).toBe(0);
  });

  it("resignation ends the game and records history", async () => {
    const { appendJsonArray, deleteFile } = await import("../lib/persistence");
    await useGameStore.getState().startGame(setup);
    useGameStore.getState().resign();
    const s = useGameStore.getState();
    expect(s.phase).toBe("over");
    expect(s.result?.outcome).toBe("b");
    expect(s.result?.reason).toBe("resignation");
    expect(appendJsonArray).toHaveBeenCalledWith("history.json", expect.objectContaining({ result: "0-1" }));
    expect(deleteFile).toHaveBeenCalledWith("current_game.json");
  });
});
