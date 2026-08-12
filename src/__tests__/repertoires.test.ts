import { Chess } from "chess.js";
import { afterEach, describe, expect, it, vi } from "vitest";
import { PURE_MAIA_ID } from "../constants";
import type { BotProfile } from "../types";
import {
  repertoireMove,
  repertoireMoveForFen,
  repertoireNames,
  type Repertoire,
} from "../lib/repertoires";

/**
 * Phase 4 character repertoire tests: deterministic seeded assignment,
 * bracket mapping, in-tree move selection (SAN-history and FEN variants),
 * and the proposeMaiaMove wiring (repertoire preferred over the book).
 * fetch is stubbed with a tiny fixture; Maia, the opening book and the
 * debug sink are mocked for the proposer integration; chess.js runs real.
 */

vi.mock("@tauri-apps/api/core", () => ({ invoke: vi.fn() }));
vi.mock("../lib/debug", () => ({ reportDebug: vi.fn() }));
vi.mock("../lib/maia", () => ({
  maiaMove: vi.fn(async () => "e7e5"),
  maiaOpponentElo: (elo: number) => elo,
}));
vi.mock("../lib/openingBook", () => ({
  BOOK_MAX_PLY: 12,
  lookupBookMove: vi.fn(async () => null),
}));

/** elo 1500 → eloBracket 3 → "1400-1600". All White lines start 1.e4 so the
 * proposer integration is deterministic regardless of the seeded draw. */
const FIXTURE = {
  meta: { source: "test", first_plies: 8, top_n: 50, eco: "test", generated: "" },
  brackets: {
    "1400-1600": {
      white: [
        { name: "Italian Game", sans: "e4 e5 Nf3 Nc6 Bc4 Nf6 d3 d6", count: 100, freq: 0.1 },
        { name: "Scotch Game", sans: "e4 e5 Nf3 Nc6 d4 exd4 Nxd4 Nxd4", count: 50, freq: 0.05 },
        { name: "Ruy Lopez", sans: "e4 e5 Nf3 Nc6 Bb5 a6 Ba4 Nf6", count: 25, freq: 0.025 },
      ],
      black: [
        { name: "Caro-Kann Defense", sans: "e4 c6 d4 d5 Nc3 dxe4 Nxe4 Bf5", count: 80, freq: 0.08 },
        { name: "Sicilian Defense", sans: "e4 c5 Nf3 d6 d4 cxd4 Nxd4 Nf6", count: 40, freq: 0.04 },
      ],
    },
  },
};

const BRACKET_NAMES = {
  white: ["Italian Game", "Scotch Game", "Ruy Lopez"],
  black: ["Caro-Kann Defense", "Sicilian Defense"],
};

function fetchReturning(body: unknown, ok = true) {
  return vi.fn(async () => ({ ok, status: ok ? 200 : 404, json: async () => body }));
}

/** Fresh repertoires module instance per test (resets the loader + caches). */
async function freshRepertoires(fixture: unknown = FIXTURE) {
  vi.resetModules();
  const fetchMock = fetchReturning(fixture);
  vi.stubGlobal("fetch", fetchMock);
  const mod = await import("../lib/repertoires");
  return { ...mod, fetchMock };
}

/** Fresh proposers module with the REAL repertoires module on the fixture. */
async function freshProposers(fixture: unknown = FIXTURE) {
  vi.resetModules();
  const fetchMock = fetchReturning(fixture);
  vi.stubGlobal("fetch", fetchMock);
  const proposers = await import("../lib/proposers");
  const { maiaMove } = await import("../lib/maia");
  const { lookupBookMove } = await import("../lib/openingBook");
  const { reportDebug } = await import("../lib/debug");
  return {
    ...proposers,
    fetchMock,
    maiaMoveMock: maiaMove as unknown as ReturnType<typeof vi.fn>,
    lookupMock: lookupBookMove as unknown as ReturnType<typeof vi.fn>,
    debugMock: reportDebug as unknown as ReturnType<typeof vi.fn>,
  };
}

afterEach(() => {
  vi.unstubAllGlobals();
});

const START_FEN = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1";
/** Position after 1.e4, Black to move (1 ply played). */
const AFTER_E4 = "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1";
/** Position after 1.a3, Black to move — off every fixture line. */
const OFF_TREE = "rnbqkbnr/pppppppp/8/8/8/P7/1PPPPPPP/RNBQKBNR b KQkq - 0 1";

const HAND_REPERTOIRE: Repertoire = {
  white: [{ name: "Italian Game", moves: ["e4", "e5", "Nf3", "Nc6", "Bc4"], weight: 1 }],
  black: [
    { name: "Caro-Kann Defense", moves: ["e4", "c6", "d4", "d5"], weight: 80 },
    { name: "Sicilian Defense", moves: ["e4", "c5", "Nf3", "d6"], weight: 40 },
  ],
};

describe("getRepertoire — deterministic assignment", () => {
  it("same botId draws the identical repertoire, even across a fresh module state", async () => {
    const mod1 = await freshRepertoires();
    const a = await mod1.getRepertoire("determinism-bot", 1500);
    const b = await mod1.getRepertoire("determinism-bot", 1500);
    expect(a).not.toBeNull();
    expect(b).toEqual(a);
    // Simulated app restart: reset module state, stub the fetch again.
    const mod2 = await freshRepertoires();
    expect(await mod2.getRepertoire("determinism-bot", 1500)).toEqual(a);
  });

  it("different botIds draw different repertoires", async () => {
    const { getRepertoire } = await freshRepertoires();
    const draws = new Set<string>();
    for (let i = 0; i < 10; i++) {
      draws.add(JSON.stringify(await getRepertoire(`bot-${i}`, 1500)));
    }
    expect(draws.size).toBeGreaterThan(1);
  });

  it("assigns 4–8 openings per color from the bot's bracket (pool-limited by the fixture)", async () => {
    const { getRepertoire } = await freshRepertoires();
    const rep = (await getRepertoire("shape-bot", 1500))!;
    // Fixture has only 3 White + 2 Black entries — the 4–8 target clamps to the pool.
    expect(rep.white.length).toBe(3);
    expect(rep.black.length).toBe(2);
    for (const line of rep.white) {
      expect(BRACKET_NAMES.white).toContain(line.name);
      expect(line.moves.length).toBe(8);
      expect(line.weight).toBeGreaterThan(0);
    }
    for (const line of rep.black) {
      expect(BRACKET_NAMES.black).toContain(line.name);
      expect(line.moves.length).toBe(8);
    }
  });

  it("samples 4–8 lines when the bracket pool is deep enough", async () => {
    const deep = {
      meta: FIXTURE.meta,
      brackets: {
        "1400-1600": {
          white: Array.from({ length: 20 }, (_, i) => ({
            name: `Line ${i}`,
            sans: i % 2 === 0 ? "e4 e5 Nf3 Nc6 Bc4 Nf6 d3 d6" : "d4 d5 Nf3 Nf6 c4 e6 Nc3 Bb4",
            count: 100 - i,
            freq: 0.01,
          })),
          black: Array.from({ length: 20 }, (_, i) => ({
            name: `Defense ${i}`,
            sans: i % 2 === 0 ? "e4 c6 d4 d5 Nc3 dxe4 Nxe4 Bf5" : "e4 c5 Nf3 d6 d4 cxd4 Nxd4 Nf6",
            count: 100 - i,
            freq: 0.01,
          })),
        },
      },
    };
    const { getRepertoire } = await freshRepertoires(deep);
    for (const botId of ["deep-1", "deep-2", "deep-3"]) {
      const rep = (await getRepertoire(botId, 1500))!;
      expect(rep.white.length).toBeGreaterThanOrEqual(4);
      expect(rep.white.length).toBeLessThanOrEqual(8);
      expect(rep.black.length).toBeGreaterThanOrEqual(4);
      expect(rep.black.length).toBeLessThanOrEqual(8);
      // Pool is stable for the same bot id.
      expect(await getRepertoire(botId, 1500)).toEqual(rep);
    }
  });

  it("maps the elo to its bracket and returns null for an absent bracket", async () => {
    const { getRepertoire } = await freshRepertoires();
    expect(await getRepertoire("x", 1500)).not.toBeNull(); // 1400-1600 present
    expect(await getRepertoire("x", 800)).toBeNull(); // 600-1000 absent → feature off
  });

  it("returns null when the data file fails to load", async () => {
    vi.resetModules();
    vi.stubGlobal("fetch", fetchReturning({}, false));
    const { getRepertoire, getCachedRepertoire } = await import("../lib/repertoires");
    expect(await getRepertoire("x", 1500)).toBeNull();
    expect(getCachedRepertoire("x", 1500)).toBeNull();
  });

  it("getCachedRepertoire is null before the load finishes and sync after", async () => {
    const { getCachedRepertoire, ensureRepertoiresLoaded } = await freshRepertoires();
    expect(getCachedRepertoire("cached-bot", 1500)).toBeNull();
    await ensureRepertoiresLoaded();
    expect(getCachedRepertoire("cached-bot", 1500)).not.toBeNull();
  });
});

describe("gameSeedRng — per-game variety (Workstream C)", () => {
  it("varies the in-game pick per game seed while the pool stays fixed", async () => {
    const { getRepertoire, gameSeedRng, repertoireMoveForFen } = await freshRepertoires();
    const rep = (await getRepertoire("variety-bot", 1500))!;
    // Pool identical across "games".
    expect(await getRepertoire("variety-bot", 1500)).toEqual(rep);
    // After 1.e4, Black has Caro-Kann (80) vs Sicilian (40) — the seeded pick
    // must differ across game seeds and reproduce for the same seed.
    const picks = new Map<string, string>();
    for (const gameId of ["g1", "g2", "g3", "g4", "g5", "g6"]) {
      const hit = repertoireMoveForFen(rep, AFTER_E4, gameSeedRng("variety-bot", gameId));
      picks.set(gameId, hit!.uci);
      expect(hit!.uci).toBe(
        repertoireMoveForFen(rep, AFTER_E4, gameSeedRng("variety-bot", gameId))!.uci,
      );
    }
    expect(new Set(picks.values()).size).toBeGreaterThan(1); // per-game variety
    // Weighted roughly 2:1 over many seeds.
    let caro = 0;
    for (let i = 0; i < 200; i++) {
      const hit = repertoireMoveForFen(rep, AFTER_E4, gameSeedRng("variety-bot", `seed-${i}`));
      if (hit!.uci === "c7c6") caro++;
    }
    expect(caro).toBeGreaterThan(200 * 0.5);
    expect(caro).toBeLessThan(200 * 0.85);
  });
});

describe("repertoireMove — SAN-history variant", () => {
  it("returns the line's next SAN for an in-tree prefix, legal per chess.js", () => {
    const move = repertoireMove(HAND_REPERTOIRE, "w", []);
    expect(move).toBe("e4");
    expect(() => new Chess().move(move!)).not.toThrow();
    expect(repertoireMove(HAND_REPERTOIRE, "w", ["e4", "e5"])).toBe("Nf3");
  });

  it("picks among matching continuations weighted by line weight", () => {
    // Black to move after 1.e4: Caro-Kann (80) vs Sicilian (40).
    expect(repertoireMove(HAND_REPERTOIRE, "b", ["e4"], () => 0.1)).toBe("c6");
    expect(repertoireMove(HAND_REPERTOIRE, "b", ["e4"], () => 0.9)).toBe("c5");
  });

  it("returns null once the game has left the tree", () => {
    expect(repertoireMove(HAND_REPERTOIRE, "w", ["d4"])).toBeNull();
    expect(repertoireMove(HAND_REPERTOIRE, "b", ["e4", "e5"])).toBeNull();
  });

  it("returns null past the ply cap and at the end of every line", () => {
    expect(repertoireMove(HAND_REPERTOIRE, "w", new Array(20).fill("e4"))).toBeNull();
    const fullLine = HAND_REPERTOIRE.white[0].moves;
    expect(repertoireMove(HAND_REPERTOIRE, "w", fullLine)).toBeNull();
  });

  it("returns null when the picked continuation is illegal (corrupt line)", () => {
    const bad: Repertoire = {
      white: [{ name: "Bad Line", moves: ["e4", "e5", "Ke8"], weight: 1 }],
      black: [],
    };
    expect(repertoireMove(bad, "w", ["e4", "e5"])).toBeNull();
  });
});

describe("repertoireMoveForFen — position variant", () => {
  it("returns the next move as SAN + UCI from the start position", () => {
    const hit = repertoireMoveForFen(HAND_REPERTOIRE, START_FEN);
    expect(hit).toEqual({ san: "e4", uci: "e2e4", line: "Italian Game" });
  });

  it("matches mid-line positions and weights the continuations", () => {
    expect(repertoireMoveForFen(HAND_REPERTOIRE, AFTER_E4, () => 0.1)?.uci).toBe("c7c6");
    expect(repertoireMoveForFen(HAND_REPERTOIRE, AFTER_E4, () => 0.9)?.uci).toBe("c7c5");
  });

  it("returns null off-tree and past the ply cap", () => {
    expect(repertoireMoveForFen(HAND_REPERTOIRE, OFF_TREE)).toBeNull();
    // Fullmove 11, White to move → 20 plies played → outside moves 1–10.
    const late = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 11";
    expect(repertoireMoveForFen(HAND_REPERTOIRE, late)).toBeNull();
  });
});

describe("repertoireNames", () => {
  it("returns unique names per color", () => {
    const rep: Repertoire = {
      white: [
        { name: "London System", moves: ["d4"], weight: 1 },
        { name: "London System", moves: ["d4", "d5"], weight: 1 },
        { name: "Italian Game", moves: ["e4"], weight: 1 },
      ],
      black: [{ name: "Caro-Kann Defense", moves: ["e4", "c6"], weight: 1 }],
    };
    expect(repertoireNames(rep, "w")).toEqual(["London System", "Italian Game"]);
    expect(repertoireNames(rep, "b")).toEqual(["Caro-Kann Defense"]);
  });
});

/* ── proposers integration (real repertoires module, fixture fetch) ──── */

const maiaBot: BotProfile = {
  id: "test-bot",
  name: "Test Bot",
  engine: "maia",
  elo: 1500,
  limits: {},
  temperature: 1.0,
};

describe("proposeMaiaMove — repertoire gate", () => {
  it("plays the repertoire move in-tree, ahead of the book and Maia", async () => {
    const { proposeMaiaMove, maiaMoveMock, lookupMock, debugMock } = await freshProposers();
    // Every fixture White line starts 1.e4, so the seeded draw cannot matter.
    const move = await proposeMaiaMove(maiaBot, START_FEN, 1);
    expect(move.uci).toBe("e2e4");
    expect(move.fromRepertoire).toBe(true);
    expect(lookupMock).not.toHaveBeenCalled();
    expect(maiaMoveMock).not.toHaveBeenCalled();
    expect(debugMock).toHaveBeenCalledWith(
      expect.objectContaining({ category: "openings", summary: expect.stringContaining("e4") }),
    );
  });

  it("follows the line as Black after 1.e4", async () => {
    const { proposeMaiaMove, maiaMoveMock, lookupMock } = await freshProposers();
    const move = await proposeMaiaMove(maiaBot, AFTER_E4, 1);
    expect(["c7c6", "c7c5"]).toContain(move.uci);
    expect(move.fromRepertoire).toBe(true);
    expect(lookupMock).not.toHaveBeenCalled();
    expect(maiaMoveMock).not.toHaveBeenCalled();
  });

  it("falls through to the book when the game has left the tree", async () => {
    const { proposeMaiaMove, maiaMoveMock, lookupMock } = await freshProposers();
    lookupMock.mockResolvedValueOnce("g7g6");
    const move = await proposeMaiaMove(maiaBot, OFF_TREE, 1);
    expect(move.uci).toBe("g7g6");
    expect(move.fromRepertoire).toBe(false);
    expect(lookupMock).toHaveBeenCalledWith(OFF_TREE, 1500, 1);
    expect(maiaMoveMock).not.toHaveBeenCalled();
  });

  it("falls through to Maia when the data file is absent", async () => {
    vi.resetModules();
    vi.stubGlobal("fetch", fetchReturning({}, false));
    const { proposeMaiaMove } = await import("../lib/proposers");
    expect((await proposeMaiaMove(maiaBot, START_FEN, 1)).uci).toBe("e7e5");
  });

  it("never touches the repertoire for Pure Maia (§6)", async () => {
    const { proposeMaiaMove, fetchMock, maiaMoveMock } = await freshProposers();
    const pure: BotProfile = { ...maiaBot, id: PURE_MAIA_ID, name: "Pure Maia", temperature: 0 };
    expect((await proposeMaiaMove(pure, START_FEN, 1)).uci).toBe("e7e5");
    expect(fetchMock).not.toHaveBeenCalled();
    expect(maiaMoveMock).toHaveBeenCalled();
  });
});
