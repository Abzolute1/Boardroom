import { Chess } from "chess.js";
import { beforeEach, describe, expect, it, vi } from "vitest";
import { LEGACY_BOT_ID, NO_CLOCK, PURE_STOCKFISH_ID, limitsForElo } from "../constants";
import type { CustomBot, GameSetup, HistoryEntry, LabRecipe } from "../types";

/**
 * Phase 2 store tests: stats, bot resolution, Maia bot turns, and history
 * botId. Persistence is an in-memory map; the engine bridge, sounds and the
 * Maia backend are mocked. chess.js, characters, customBots, proposers,
 * errorModel and stats run for real.
 */

/* ── In-memory persistence ─────────────────────────────────────────── */

const files = new Map<string, unknown>();

vi.mock("../lib/persistence", () => ({
  readJson: vi.fn(async (name: string) => (files.has(name) ? files.get(name) : null)),
  writeJson: vi.fn(async (name: string, value: unknown) => {
    files.set(name, value);
  }),
  appendJsonArray: vi.fn(async (name: string, entry: unknown) => {
    const arr = ((files.get(name) as unknown[] | undefined) ?? []).slice();
    arr.push(entry);
    files.set(name, arr);
  }),
  deleteFile: vi.fn(async (name: string) => {
    files.delete(name);
  }),
  debounce: (fn: unknown) => fn,
}));

/* ── Engine + Maia + sounds mocks ──────────────────────────────────── */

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
  UciMoveProposer: { create: vi.fn(async () => mockProposer) },
  engineSpawn: vi.fn(async () => "analysis-1"),
  engineGo: vi.fn(async () => ({ engineId: "analysis-1", uci: "e2e4" })),
  engineStop: vi.fn(async () => {}),
  engineSetOption: vi.fn(async () => {}),
  engineGoMultiPv: vi.fn(async () => ({ lines: [] })),
  onEngineInfo: vi.fn(async () => () => {}),
}));

vi.mock("../lib/maia", () => ({
  maiaMove: vi.fn(async (fen: string) => firstLegalUci(fen)),
  maiaOpponentElo: (elo: number) => elo,
}));

vi.mock("../lib/debug", () => ({
  reportDebug: vi.fn(),
}));

// Book misses here so these tests keep exercising the raw Maia path; the
// book gate itself is covered in proposers.test.ts / opening-book.test.ts.
vi.mock("../lib/openingBook", () => ({
  BOOK_MAX_PLY: 12,
  lookupBookMove: vi.fn(async () => null),
}));

vi.mock("../lib/sounds", () => ({
  playSound: () => {},
  configureSounds: () => {},
  initSounds: () => {},
}));

const { useGameStore, resolveBotProfile } = await import("../store/gameStore");
const { recordResult, formatRecord, readHistory } = await import("../lib/stats");
const { maiaMove } = await import("../lib/maia");
const { UciMoveProposer } = await import("../lib/engine");

async function waitFor(cond: () => boolean, ms = 5000): Promise<void> {
  const start = Date.now();
  while (!cond()) {
    if (Date.now() - start > ms) throw new Error("waitFor timed out");
    await new Promise((r) => setTimeout(r, 50));
  }
}

const baseSetup = { timeControl: NO_CLOCK, colorChoice: "white" } as const;

/* ── (a) stats ─────────────────────────────────────────────────────── */

describe("stats (§7)", () => {
  beforeEach(() => files.clear());

  it("records W/D/L, lastPlayed, and the unbeaten streak (loss resets)", async () => {
    await recordResult("bot-1", "win");
    await recordResult("bot-1", "win");
    let s = await recordResult("bot-1", "draw");
    expect(s.wins).toBe(2);
    expect(s.draws).toBe(1);
    expect(s.losses).toBe(0);
    expect(s.unbeatenStreak).toBe(3); // W + W + D keeps the streak alive
    expect(s.lastPlayed).not.toBeNull();

    s = await recordResult("bot-1", "loss");
    expect(s.losses).toBe(1);
    expect(s.unbeatenStreak).toBe(0); // loss resets

    // Persisted through the stats.json read-modify-write cycle.
    const stored = files.get("stats.json") as Record<string, unknown>;
    expect(stored["bot-1"]).toEqual(s);
  });

  it("tracks bots independently", async () => {
    await recordResult("bot-1", "loss");
    const other = await recordResult("bot-2", "win");
    expect(other.wins).toBe(1);
    expect(other.unbeatenStreak).toBe(1);
  });

  it("formats records as W–D–L with en dashes, empty when no games", () => {
    expect(formatRecord(undefined)).toBe("");
    expect(formatRecord({ wins: 0, draws: 0, losses: 0, lastPlayed: null, unbeatenStreak: 0 })).toBe("");
    expect(formatRecord({ wins: 3, draws: 1, losses: 2, lastPlayed: null, unbeatenStreak: 4 })).toBe("3–1–2");
  });

  it("migrates legacy history entries without botId on read", async () => {
    const legacy = [{ date: "2025-01-01", botElo: 1500, botName: "Casual", result: "1-0" }];
    files.set("history.json", legacy);
    const history = await readHistory();
    expect(history[0].botId).toBe(LEGACY_BOT_ID);
  });
});

/* ── (b) resolveBotProfile ─────────────────────────────────────────── */

describe("resolveBotProfile (§4.1, §5, §6)", () => {
  beforeEach(() => files.clear());

  it("resolves a roster Maia character with its recipe fields", async () => {
    const bot = await resolveBotProfile({ ...baseSetup, botId: "club-player-carl" });
    expect(bot.id).toBe("club-player-carl");
    expect(bot.name).toBe("Club Player Carl");
    expect(bot.engine).toBe("maia");
    expect(bot.elo).toBe(1400);
    expect(bot.temperature).toBe(1.0);
    expect(bot.limits).toEqual({});
    expect(bot.errorModel).toBeUndefined();
    expect(bot.delayMinMs).toBe(400);
    expect(bot.delayMaxMs).toBe(1200);
  });

  it("resolves Pure Stockfish with NO Phase 2 fields (Phase-1-identical)", async () => {
    const bot = await resolveBotProfile({ ...baseSetup, botId: PURE_STOCKFISH_ID, pureStockfishElo: 2000 });
    // toEqual ignores undefined-valued keys, so this pins the exact shape.
    expect(bot).toEqual({
      id: PURE_STOCKFISH_ID,
      name: "Strong Club", // eloLabel(2000) → 1900 anchor
      engine: "stockfish",
      elo: 2000,
      limits: limitsForElo(2000),
    });
  });

  it("resolves legacy botId-less setups via the deprecated elo field", async () => {
    const bot = await resolveBotProfile({ ...baseSetup, elo: 1600 } as GameSetup);
    expect(bot.id).toBe(PURE_STOCKFISH_ID);
    expect(bot.elo).toBe(1600);
    expect(bot.limits).toEqual(limitsForElo(1600));
  });

  it("resolves a saved custom bot via custom:<id>", async () => {
    const recipe: LabRecipe = {
      engine: "stockfish",
      strength: 1800,
      errorFrequencyPct: 10,
      errorSizeCp: 200,
      onlyHardToSee: true,
      contempt: 25,
      variety: 0.5,
      speedsUpWhenWinning: true,
      tilts: true,
      openingVariety: true,
    };
    const saved: CustomBot = { id: "abc", name: "Lab Larry", recipe, createdAt: new Date().toISOString() };
    files.set("custom_bots.json", [saved]);
    const bot = await resolveBotProfile({ ...baseSetup, botId: "custom:abc" });
    expect(bot.id).toBe("abc");
    expect(bot.name).toBe("Lab Larry");
    expect(bot.custom).toBe(true);
    expect(bot.engine).toBe("stockfish");
    expect(bot.elo).toBe(1800);
    expect(bot.contempt).toBe(25);
    expect(bot.errorModel).toBe(true);
    expect(bot.lab).toEqual(recipe);
    expect(bot.avatar).toBe("La");
    expect(bot.delayMinMs).toBeUndefined(); // Lab bots use the Phase 1 delay fallback
  });

  it("throws on unknown bot ids", async () => {
    await expect(resolveBotProfile({ ...baseSetup, botId: "nobody" })).rejects.toThrow();
    await expect(resolveBotProfile({ ...baseSetup, botId: "custom:missing" })).rejects.toThrow();
  });
});

/* ── (c) Maia bot turn ─────────────────────────────────────────────── */

describe("Maia bot games (§2, §6)", () => {
  beforeEach(async () => {
    files.clear();
    useGameStore.getState().exitToSetup();
    vi.clearAllMocks();
  });

  it("drives a bot turn through maiaMove, validated by chess.js, with no play engine", async () => {
    await useGameStore.getState().startGame({ ...baseSetup, botId: "club-player-carl" });
    const s = useGameStore.getState();
    expect(s.bot?.engine).toBe("maia");
    // §6: Maia bots never spawn a play engine.
    expect(UciMoveProposer.create).not.toHaveBeenCalled();

    expect(useGameStore.getState().attemptMove("e2", "e4")).toBe(true);
    await waitFor(() => useGameStore.getState().moves.length === 2);

    // maiaMove called with the character's rating, opponent = own rating
    // (§2.3), and its temperature (no lab → no opening-variety doubling).
    expect(maiaMove).toHaveBeenCalledTimes(1);
    const [fen, playerElo, opponentElo, temperature] = (maiaMove as ReturnType<typeof vi.fn>).mock.calls[0];
    expect(typeof fen).toBe("string");
    expect(playerElo).toBe(1400);
    expect(opponentElo).toBe(1400);
    expect(temperature).toBe(1.0);

    // The returned UCI was validated and applied through chess.js.
    const moves = useGameStore.getState().moves;
    expect(moves[1].color).toBe("b");
    expect(moves[1].source).toBe("engine");
    expect(() => new Chess(moves[1].fen)).not.toThrow();
  });

  it("declares an engine error when Maia returns an illegal move", async () => {
    (maiaMove as ReturnType<typeof vi.fn>).mockResolvedValueOnce("e2e5"); // illegal for Black
    await useGameStore.getState().startGame({ ...baseSetup, botId: "club-player-carl" });
    expect(useGameStore.getState().attemptMove("e2", "e4")).toBe(true);
    await waitFor(() => useGameStore.getState().phase === "over");
    const s = useGameStore.getState();
    expect(s.result?.outcome).toBe("w"); // user wins
    expect(s.result?.reasonLabel).toBe("Engine error — you win");
  });
});

/* ── (d) history + stats on game end ───────────────────────────────── */

describe("game end bookkeeping (§7)", () => {
  beforeEach(async () => {
    files.clear();
    useGameStore.getState().exitToSetup();
    vi.clearAllMocks();
  });

  it("history entries carry botId and stats record the user's result", async () => {
    await useGameStore
      .getState()
      .startGame({ ...baseSetup, botId: PURE_STOCKFISH_ID, pureStockfishElo: 1500 });
    useGameStore.getState().resign();
    expect(useGameStore.getState().phase).toBe("over");

    const history = files.get("history.json") as HistoryEntry[];
    expect(history).toHaveLength(1);
    expect(history[0].botId).toBe(PURE_STOCKFISH_ID);
    expect(history[0].result).toBe("0-1"); // user (White) resigned

    // recordResult is fire-and-forget; wait for the write to land.
    await waitFor(() => files.has("stats.json"));
    const stats = files.get("stats.json") as Record<string, { losses: number }>;
    expect(stats[PURE_STOCKFISH_ID].losses).toBe(1); // user lost
  });
});
