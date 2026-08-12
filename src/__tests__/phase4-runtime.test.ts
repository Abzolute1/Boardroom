import { Chess, type Square } from "chess.js";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import type { BotProfile, GameSetup, MoveRecord, SavedGame } from "../types";

/**
 * Phase 4 runtime integration tests: time model v2 (eval-wait), true bot
 * premoves, and bot resignation — through the real gameStore with the Tauri
 * bridge, engines, proposers, persistence, sounds and debug mocked out.
 * chess.js runs for real.
 *
 * fetch is stubbed so the premove (instant) model is ABSENT in this file —
 * instant moves never fire here (they have their own test file); the resign
 * model resolves to a high-P fixture so resignation rolls are observable.
 * (The model loaders cache per module instance, i.e. per test file.)
 */

const { invokeMock, engineGoMultiPvMock, proposeMaiaMock, proposeStockfishMock, infoHandlerBox, writeFileMock } =
  vi.hoisted(() => ({
    invokeMock: vi.fn(),
    engineGoMultiPvMock: vi.fn(),
    proposeMaiaMock: vi.fn(),
    proposeStockfishMock: vi.fn(),
    infoHandlerBox: { handler: null as null | ((ev: unknown) => void) },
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

const firstLegalUci = (fen: string): string => {
  const c = new Chess(fen);
  const mv = c.moves({ verbose: true })[0];
  return mv.from + mv.to + (mv.promotion ?? "");
};

const mockProposer = {
  setStrength: vi.fn(async () => {}),
  newGame: vi.fn(async () => {}),
  stop: vi.fn(async () => {}),
  proposeMove: vi.fn(async (fen: string, _limits?: unknown) => ({ engineId: "play-1", uci: firstLegalUci(fen) })),
  dispose: vi.fn(async () => {}),
};

vi.mock("../lib/engine", () => ({
  UciMoveProposer: { create: async () => mockProposer },
  engineSpawn: async () => "analysis-1",
  engineGo: async () => ({ engineId: "analysis-1", uci: "e2e4" }),
  engineStop: async () => {},
  engineSetOption: async () => {},
  engineGoMultiPv: engineGoMultiPvMock,
  onEngineInfo: async (h: (ev: unknown) => void) => {
    infoHandlerBox.handler = h;
    return () => {};
  },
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

/** Resign fixture: P ≈ sigmoid(10) ≈ 0.99995 whenever the gates open. */
const RESIGN_ALWAYS = {
  weights: new Array(11).fill(0),
  bias: 10,
  bracket_bias: new Array(8).fill(0),
  clock_impute_s: 120,
  consider_threshold_cp: 300,
  floor_deficit_cp: 200,
};

vi.stubGlobal(
  "fetch",
  vi.fn(async (url: unknown) => {
    if (String(url).includes("resign_model")) return { ok: true, json: async () => RESIGN_ALWAYS };
    return { ok: false, status: 404, json: async () => ({}) }; // premove model absent here
  }),
);

const { useGameStore, positions, liveFen } = await import("../store/gameStore");
const { useSettingsStore } = await import("../store/settingsStore");
const { reportDebug } = await import("../lib/debug");
const { PACE_SIGMA, PACE_SHIFT, PACE_SIGMA_V2, PACE_SHIFT_V2, eloBracket } = await import("../lib/timeModel");

const START_FEN = new Chess().fen();
const BLITZ = { id: "blitz", label: "Blitz 5+0", baseMs: 300_000, incMs: 0 };

/** Mutable time-model status; tests flip activeVersion before startGame. */
const status = {
  present: true,
  sizeBytes: 1000,
  v1Present: true,
  v2Present: true,
  activeVersion: "v1" as "v1" | "v2",
  device: "auto",
  activeDevice: "cpu",
  fallbackReason: null,
};

const maiaSetup = (botId: string): GameSetup => ({ botId, timeControl: BLITZ, colorChoice: "white" });

async function waitFor(cond: () => boolean, ms = 8000): Promise<void> {
  const start = Date.now();
  while (!cond()) {
    if (Date.now() - start > ms) throw new Error("waitFor timed out");
    await new Promise((r) => setTimeout(r, 50));
  }
}

/** Feed an analysis-engine eval for the FEN the analysis engine watches. */
function feedEval(scoreCp: number): void {
  infoHandlerBox.handler?.({ engineId: "analysis-1", depth: 14, scoreCp, mateIn: null, pv: [] });
}

/** Invoke calls to time_model_sample, typed loosely for ctx assertions. */
function sampleCalls(): [string, { ctx: Record<string, number | boolean | undefined> }][] {
  return invokeMock.mock.calls.filter((c) => c[0] === "time_model_sample") as [
    string,
    { ctx: Record<string, number | boolean | undefined> },
  ][];
}

/** Deterministic mid-game save: `plies` first-legal-move plies, user White. */
function savedMidGame(bot: BotProfile, plies = 30): SavedGame {
  const c = new Chess();
  const moves: MoveRecord[] = [];
  for (let i = 0; i < plies && !c.isGameOver(); i++) {
    const mv = c.moves({ verbose: true })[0];
    c.move(mv);
    moves.push({
      san: mv.san,
      uci: mv.from + mv.to + (mv.promotion ?? ""),
      fen: c.fen(),
      color: mv.color,
      source: "engine",
    });
  }
  if (moves.length !== plies) throw new Error(`mid-game construction hit game over at ply ${moves.length}`);
  return {
    version: 1,
    bot,
    userColor: "w",
    setup: { botId: bot.id, timeControl: BLITZ, colorChoice: "white" },
    moves,
    clocks: { w: 300_000, b: 300_000, incMs: 0, enabled: true },
    savedAt: new Date().toISOString(),
  };
}

const SOFIA: BotProfile = {
  id: "steady-sofia",
  name: "Steady Sofia",
  engine: "maia",
  elo: 1500,
  limits: {},
  delayMinMs: 400,
  delayMaxMs: 1000,
};

const LAB_BOT: BotProfile = {
  ...SOFIA,
  id: "lab-test",
  name: "Test Bot",
  lab: {
    engine: "maia",
    strength: 1500,
    errorFrequencyPct: 0,
    errorSizeCp: 100,
    onlyHardToSee: false,
    contempt: 0,
    variety: 0,
    speedsUpWhenWinning: false,
    tilts: false,
    openingVariety: false,
  },
};

const MACHINE: BotProfile = {
  id: "the-machine",
  name: "The Machine",
  engine: "stockfish",
  elo: 3190,
  limits: { depth: 20 },
  delayMinMs: 1000,
  delayMaxMs: 3000,
};

const PURE: BotProfile = { id: "pure-stockfish", name: "Stockfish 1500", engine: "stockfish", elo: 1500, limits: {} };

/** Resume a 30-ply mid-game and play one user move; returns nothing. */
async function resumeAndMove(bot: BotProfile, plies = 30): Promise<void> {
  await useGameStore.getState().resumeGame(savedMidGame(bot, plies));
  expect(useGameStore.getState().phase).toBe("playing");
  const c = new Chess(liveFen());
  const um = c.moves({ verbose: true })[0];
  expect(useGameStore.getState().attemptMove(um.from, um.to, um.promotion)).toBe(true);
}

beforeEach(async () => {
  useGameStore.getState().exitToSetup();
  vi.clearAllMocks();
  status.activeVersion = "v1";
  invokeMock.mockImplementation((cmd: string) => {
    if (cmd === "time_model_status") return Promise.resolve({ ...status });
    if (cmd === "time_model_sample") return Promise.resolve(0.3);
    return Promise.reject(new Error(`unmocked invoke ${cmd}`));
  });
  proposeMaiaMock.mockImplementation(async (_bot: unknown, fen: string) => firstLegalUci(fen));
  proposeStockfishMock.mockImplementation(
    async (args: { playProposer: typeof mockProposer; fen: string; bot: { limits: unknown } }) =>
      (await args.playProposer.proposeMove(args.fen, args.bot.limits)).uci,
  );
  engineGoMultiPvMock.mockImplementation(async (_id: string, fen: string, _limits: unknown, numPv: number) => {
    const c = new Chess(fen);
    // Scores are White-relative; MultiPV is ordered best-first FOR THE SIDE
    // TO MOVE, so the score sign flips with the turn.
    const sign = fen.trim().split(/\s+/)[1] === "b" ? -1 : 1;
    const lines = c
      .moves({ verbose: true })
      .slice(0, numPv)
      .map((m, i) => ({
        multipv: i + 1,
        uci: m.from + m.to + (m.promotion ?? ""),
        scoreCp: sign * (20 - i * 30),
        mate: null,
        depth: 8,
      }));
    return { lines };
  });
  useSettingsStore.getState().updateBehavior({ evalBar: true });
});

afterEach(() => {
  vi.restoreAllMocks();
});

/* ── time model v2: eval fields in the sample ctx ────────────────────── */

describe("time model v2 (eval-wait)", () => {
  it("sends both eval fields when fresh evals are available", async () => {
    status.activeVersion = "v2";
    await useGameStore.getState().startGame(maiaSetup("steady-sofia"));
    // The start position's eval is cached from the user's own think time.
    feedEval(30);
    expect(useGameStore.getState().attemptMove("e2", "e4")).toBe(true);
    // A FRESH eval for the post-move FEN lands while the bot waits.
    feedEval(60);
    await waitFor(() => useGameStore.getState().moves.length === 2);
    expect(invokeMock).toHaveBeenCalledWith(
      "time_model_sample",
      { ctx: expect.objectContaining({ evalCpNormalized: 60, evalSwingCp: 30 }) },
    );
    expect(reportDebug).toHaveBeenCalledWith(
      expect.objectContaining({ detail: expect.objectContaining({ model: "time model v2" }) }),
    );
  });

  it("omits the eval fields when fresh evals never arrive (v1 fallback)", async () => {
    status.activeVersion = "v2";
    await useGameStore.getState().startGame(maiaSetup("steady-sofia"));
    expect(useGameStore.getState().attemptMove("e2", "e4")).toBe(true);
    // No evals fed → the 1500ms eval wait times out → v1 ctx.
    await waitFor(() => useGameStore.getState().moves.length === 2);
    const ctx = sampleCalls().at(-1)![1].ctx;
    expect(ctx.evalCpNormalized).toBeUndefined();
    expect(ctx.evalSwingCp).toBeUndefined();
    expect(reportDebug).toHaveBeenCalledWith(
      expect.objectContaining({
        detail: expect.objectContaining({ model: "time model v1 (eval unavailable)" }),
      }),
    );
  });

  it("rejects a stale eval cached at the same FEN before the move", async () => {
    status.activeVersion = "v2";
    await useGameStore.getState().startGame(maiaSetup("steady-sofia"));
    // Pre-seed BOTH FENs before the user's move — a cached older entry at the
    // post-move FEN is not acceptable, only a post-move write is.
    const postE4 = new Chess();
    postE4.move("e4");
    useGameStore.setState({
      evals: {
        [START_FEN]: { scoreCp: 30, mateIn: null, depth: 14 },
        [postE4.fen()]: { scoreCp: 60, mateIn: null, depth: 14 },
      },
    });
    expect(useGameStore.getState().attemptMove("e2", "e4")).toBe(true);
    await waitFor(() => useGameStore.getState().moves.length === 2);
    const ctx = sampleCalls().at(-1)![1].ctx;
    expect(ctx.evalCpNormalized).toBeUndefined();
    expect(ctx.evalSwingCp).toBeUndefined();
  });

  it("never waits for evals when the v1 artifact is active", async () => {
    status.activeVersion = "v1";
    await useGameStore.getState().startGame(maiaSetup("steady-sofia"));
    const t0 = Date.now();
    expect(useGameStore.getState().attemptMove("e2", "e4")).toBe(true);
    await waitFor(() => useGameStore.getState().moves.length === 2);
    // 300ms sample, no 1500ms eval wait.
    expect(Date.now() - t0).toBeLessThan(1200);
    const ctx = sampleCalls().at(-1)![1].ctx;
    expect(ctx.evalCpNormalized).toBeUndefined();
  });

  it("draws the pace factor from the v2 tables when v2 is active", async () => {
    status.activeVersion = "v2";
    useSettingsStore.getState().updateBehavior({ evalBar: false }); // skip the eval wait
    vi.spyOn(Math, "random").mockReturnValue(0.5);
    await useGameStore.getState().startGame(maiaSetup("steady-sofia")); // elo 1500 → bracket 3
    expect(useGameStore.getState().attemptMove("e2", "e4")).toBe(true);
    await waitFor(() => useGameStore.getState().moves.length === 2);
    const z = Math.sqrt(-2 * Math.log(0.5)) * Math.cos(Math.PI);
    const b = eloBracket(1500);
    const expected = PACE_SHIFT_V2[b] * Math.exp(PACE_SIGMA_V2[b] * z);
    expect(sampleCalls().at(-1)![1].ctx.paceFactor).toBeCloseTo(expected, 6);
  });

  it("draws the pace factor from the v1 tables when v1 is active", async () => {
    status.activeVersion = "v1";
    vi.spyOn(Math, "random").mockReturnValue(0.5);
    await useGameStore.getState().startGame(maiaSetup("steady-sofia"));
    expect(useGameStore.getState().attemptMove("e2", "e4")).toBe(true);
    await waitFor(() => useGameStore.getState().moves.length === 2);
    const z = Math.sqrt(-2 * Math.log(0.5)) * Math.cos(Math.PI);
    const b = eloBracket(1500);
    const expected = PACE_SHIFT[b] * Math.exp(PACE_SIGMA[b] * z);
    expect(sampleCalls().at(-1)![1].ctx.paceFactor).toBeCloseTo(expected, 6);
  });
});

/* ── true bot premoves (computed during the user's turn) ─────────────── */

describe("bot premoves", () => {
  /** Start, drop the bot's clock into the premove window, make one move pair. */
  async function armPremove(): Promise<{ u1: { from: Square; to: Square; promotion?: string }; b1Uci: string }> {
    await useGameStore.getState().startGame(maiaSetup("steady-sofia"));
    useGameStore.setState({ clocks: { w: 300_000, b: 8_000, incMs: 0, enabled: true } });
    expect(useGameStore.getState().attemptMove("e2", "e4")).toBe(true);
    await waitFor(() => useGameStore.getState().moves.length === 2);
    // The premove search runs after the bot's move; "armed" is reported only
    // after the candidate has been cached (avoids racing the second search).
    await waitFor(() =>
      vi.mocked(reportDebug).mock.calls.some((c) => String(c[0]?.summary).includes("premove armed")),
    );
    const c = new Chess(liveFen());
    const u1 = c.moves({ verbose: true })[0];
    c.move(u1);
    const b1 = new Chess(c.fen()).moves({ verbose: true })[0];
    return {
      u1: { from: u1.from, to: u1.to, promotion: u1.promotion },
      b1Uci: b1.from + b1.to + (b1.promotion ?? ""),
    };
  }

  it("accept path: matching u1 + legal cheap b1 → played in 100–300ms, no proposal/sample", async () => {
    vi.spyOn(Math, "random").mockReturnValue(0); // pick reply line 1, delay 100ms
    const { u1, b1Uci } = await armPremove();
    const proposalsBefore = proposeMaiaMock.mock.calls.length;
    const samplesBefore = sampleCalls().length;
    const t0 = Date.now();
    expect(useGameStore.getState().attemptMove(u1.from, u1.to, u1.promotion)).toBe(true);
    await waitFor(() => useGameStore.getState().moves.length === 4);
    const elapsed = Date.now() - t0;
    const moves = useGameStore.getState().moves;
    expect(moves[3].uci).toBe(b1Uci);
    expect(elapsed).toBeGreaterThanOrEqual(50); // ~100ms premove delay
    expect(elapsed).toBeLessThan(600);
    expect(proposeMaiaMock.mock.calls.length).toBe(proposalsBefore); // no engine proposal
    expect(sampleCalls().length).toBe(samplesBefore); // no time-model sample
  });

  it("reject path: user deviates from u1 → normal bot turn", async () => {
    vi.spyOn(Math, "random").mockReturnValue(0);
    const { u1 } = await armPremove();
    const c = new Chess(liveFen());
    const other = c.moves({ verbose: true }).find((m) => m.from !== u1.from || m.to !== u1.to)!;
    const proposalsBefore = proposeMaiaMock.mock.calls.length;
    expect(useGameStore.getState().attemptMove(other.from, other.to, other.promotion)).toBe(true);
    await waitFor(() => useGameStore.getState().moves.length === 4);
    expect(proposeMaiaMock.mock.calls.length).toBe(proposalsBefore + 1); // normal proposal ran
    expect(sampleCalls().length).toBe(2); // both bot moves sampled
  });

  it("reject path: candidate costing more than 50cp is discarded", async () => {
    vi.spyOn(Math, "random").mockReturnValue(0.99); // picks reply line 3 (−40 vs best 20 → cost 60)
    const { u1 } = await armPremove();
    const proposalsBefore = proposeMaiaMock.mock.calls.length;
    expect(useGameStore.getState().attemptMove(u1.from, u1.to, u1.promotion)).toBe(true);
    await waitFor(() => useGameStore.getState().moves.length === 4);
    // The premove was discarded: the reply came from the normal proposal flow.
    expect(proposeMaiaMock.mock.calls.length).toBe(proposalsBefore + 1);
  });

  it("reject path: bot clock under 400ms at execution → no premove (flag safety)", async () => {
    vi.spyOn(Math, "random").mockReturnValue(0);
    const { u1 } = await armPremove();
    useGameStore.setState({ clocks: { w: 300_000, b: 390, incMs: 0, enabled: true } });
    const proposalsBefore = proposeMaiaMock.mock.calls.length;
    expect(useGameStore.getState().attemptMove(u1.from, u1.to, u1.promotion)).toBe(true);
    await waitFor(() => useGameStore.getState().moves.length === 4);
    expect(proposeMaiaMock.mock.calls.length).toBe(proposalsBefore + 1);
  });
});

/* ── bot resignation ─────────────────────────────────────────────────── */

/**
 * Resume a mid-game, play one user move, then seed the PREVIOUS ply's eval
 * (what awaitCurrentEvals looks up at positions(moves).at(-2)) and feed a
 * fresh eval for the live position with `evalCurCp` (White-relative).
 */
async function resumeMoveAndFeed(bot: BotProfile, prevCp: number, evalCurCp: number, plies = 30): Promise<void> {
  await useGameStore.getState().resumeGame(savedMidGame(bot, plies));
  const c = new Chess(liveFen());
  const um = c.moves({ verbose: true })[0];
  expect(useGameStore.getState().attemptMove(um.from, um.to, um.promotion)).toBe(true);
  const prevFen = positions(useGameStore.getState().moves).at(-2)!;
  useGameStore.setState({ evals: { [prevFen]: { scoreCp: prevCp, mateIn: null, depth: 14 } } });
  feedEval(evalCurCp);
}

describe("bot resignation", () => {
  it("end-to-end: deficit 600, roll < P → endGame resignation with the character line", async () => {
    vi.spyOn(Math, "random").mockReturnValue(0.5); // roll 0.5 < P ≈ 0.99995
    await resumeMoveAndFeed(SOFIA, 100, 600); // bot (Black) is 600cp worse
    await waitFor(() => useGameStore.getState().phase === "over");
    const r = useGameStore.getState().result;
    expect(r?.outcome).toBe("w");
    expect(r?.reason).toBe("resignation");
    expect(r?.reasonLabel).toBe("Bot resigned");
    expect(r?.flavor).toBe("You earned that one.");
    expect(proposeMaiaMock).not.toHaveBeenCalled(); // resigned before the proposal
  });

  it("Lab bots resign with the neutral line", async () => {
    vi.spyOn(Math, "random").mockReturnValue(0.5);
    await resumeMoveAndFeed(LAB_BOT, 100, 600);
    await waitFor(() => useGameStore.getState().phase === "over");
    expect(useGameStore.getState().result?.flavor).toBe("The bot resigns.");
  });

  it("roll ≥ P → plays on", async () => {
    vi.spyOn(Math, "random").mockReturnValue(0.99999); // above P ≈ 0.99995
    await resumeMoveAndFeed(SOFIA, 100, 600);
    await waitFor(() => useGameStore.getState().moves.length === 32);
    expect(useGameStore.getState().phase).toBe("playing");
    expect(proposeMaiaMock).toHaveBeenCalled();
  });

  it("hard gate: never before move 15", async () => {
    await resumeAndMove(SOFIA, 10); // move 6 — far too early
    feedEval(600);
    await waitFor(() => useGameStore.getState().moves.length === 12);
    expect(useGameStore.getState().phase).toBe("playing");
    expect(proposeMaiaMock).toHaveBeenCalled();
  });

  it("hard gate: deficit under the consideration threshold → plays on", async () => {
    await resumeMoveAndFeed(SOFIA, 100, 200); // deficit 200 < 300 (and at the model floor)
    await waitFor(() => useGameStore.getState().moves.length === 32);
    expect(useGameStore.getState().phase).toBe("playing");
    expect(proposeMaiaMock).toHaveBeenCalled();
  });

  it("hard rule: analysis unavailable → plays on", async () => {
    await resumeAndMove(SOFIA, 30);
    // No evals fed at all → the eval wait times out → no resignation.
    await waitFor(() => useGameStore.getState().moves.length === 32, 10_000);
    expect(useGameStore.getState().phase).toBe("playing");
    expect(proposeMaiaMock).toHaveBeenCalled();
  });

  it("The Machine never resigns", async () => {
    await resumeAndMove(MACHINE, 30);
    feedEval(600);
    await waitFor(() => useGameStore.getState().moves.length === 32);
    expect(useGameStore.getState().phase).toBe("playing");
    expect(proposeStockfishMock).toHaveBeenCalled();
  });

  it("Pure bots never resign", async () => {
    await resumeAndMove(PURE, 30);
    feedEval(600);
    await waitFor(() => useGameStore.getState().moves.length === 32);
    expect(useGameStore.getState().phase).toBe("playing");
    expect(proposeStockfishMock).toHaveBeenCalled();
  });
});
