import { beforeEach, describe, expect, it, vi } from "vitest";
import { PURE_MAIA_ID } from "../constants";
import type { BotProfile } from "../types";

/**
 * proposers.ts — the Maia book gate. Maia, the opening book and the debug
 * sink are mocked; proposeMaiaMove runs for real.
 */

vi.mock("../lib/debug", () => ({ reportDebug: vi.fn() }));
vi.mock("../lib/engine", () => ({ engineGoMultiPv: vi.fn() }));
vi.mock("../lib/maia", () => ({
  maiaMove: vi.fn(async () => "e7e5"),
  maiaOpponentElo: (elo: number) => elo,
}));
vi.mock("../lib/openingBook", () => ({
  BOOK_MAX_PLY: 12,
  lookupBookMove: vi.fn(async () => null),
}));
vi.mock("../lib/repertoires", () => ({
  REPERTOIRE_MAX_PLY: 20,
  getRepertoire: vi.fn(async () => null),
  repertoireMoveForFen: vi.fn(() => null),
}));

const { proposeMaiaMove } = await import("../lib/proposers");
const { maiaMove } = await import("../lib/maia");
const { lookupBookMove } = await import("../lib/openingBook");
const { reportDebug } = await import("../lib/debug");
const { getRepertoire } = await import("../lib/repertoires");

const maiaMoveMock = maiaMove as unknown as ReturnType<typeof vi.fn>;
const lookupMock = lookupBookMove as unknown as ReturnType<typeof vi.fn>;
const debugMock = reportDebug as unknown as ReturnType<typeof vi.fn>;
const getRepertoireMock = getRepertoire as unknown as ReturnType<typeof vi.fn>;

const rosterBot: BotProfile = {
  id: "club-player-carl",
  name: "Club Player Carl",
  engine: "maia",
  elo: 1400,
  limits: {},
  temperature: 1.0,
};

const pureMaiaBot: BotProfile = {
  id: PURE_MAIA_ID,
  name: "Pure Maia",
  engine: "maia",
  elo: 1500,
  limits: {},
  temperature: 0,
};

/** Position after 1.e4: Black to move, fullmove 1 → 1 ply played. */
const AFTER_E4 = "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1";
/** Mid-game position: White to move on move 20 → 38 plies played. */
const MIDGAME = "r1bqkb1r/pppp1ppp/2n2n2/4p3/2B1P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 4 20";

beforeEach(() => {
  vi.clearAllMocks();
  // mockReset (not just clear) so queued mockResolvedValueOnce values from a
  // test where the book was never consulted cannot leak into the next test.
  lookupMock.mockReset();
  lookupMock.mockResolvedValue(null);
});

describe("proposeMaiaMove — opening book gate", () => {
  it("returns the book move for a roster bot in book range and never calls Maia", async () => {
    lookupMock.mockResolvedValueOnce("c7c5");
    const move = await proposeMaiaMove(rosterBot, AFTER_E4, 1);
    expect(move.uci).toBe("c7c5");
    expect(move.fromRepertoire).toBe(false);
    expect(lookupMock).toHaveBeenCalledWith(AFTER_E4, 1400, 1);
    expect(maiaMoveMock).not.toHaveBeenCalled();
    expect(debugMock).toHaveBeenCalledWith(
      expect.objectContaining({ category: "book", summary: expect.stringContaining("c7c5") }),
    );
  });

  it("derives the ply from the FEN turn field, not just the move number", async () => {
    // Same move number 1, White to move (startpos) → 0 plies played.
    const start = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1";
    await proposeMaiaMove(rosterBot, start, 1);
    expect(lookupMock).toHaveBeenCalledWith(start, 1400, 0);
  });

  it("falls through to Maia on a book miss", async () => {
    const move = await proposeMaiaMove(rosterBot, AFTER_E4, 1);
    expect(move.uci).toBe("e7e5");
    expect(maiaMoveMock).toHaveBeenCalledWith(AFTER_E4, 1400, 1400, 1.0);
  });

  it("skips the book entirely for Pure Maia (§6 zero-interference)", async () => {
    const move = await proposeMaiaMove(pureMaiaBot, AFTER_E4, 1);
    expect(move.uci).toBe("e7e5");
    expect(getRepertoireMock).not.toHaveBeenCalled();
    expect(lookupMock).not.toHaveBeenCalled();
    expect(maiaMoveMock).toHaveBeenCalledWith(AFTER_E4, 1500, 1500, 0);
  });

  it("skips the book past BOOK_MAX_PLY", async () => {
    const move = await proposeMaiaMove(rosterBot, MIDGAME, 20);
    expect(move.uci).toBe("e7e5");
    expect(lookupMock).not.toHaveBeenCalled();
    expect(maiaMoveMock).toHaveBeenCalled();
  });

  it("lets Lab Maia bots use the book too", async () => {
    const labBot: BotProfile = {
      ...rosterBot,
      id: "custom-1",
      custom: true,
      lab: {
        engine: "maia",
        strength: 1400,
        errorFrequencyPct: 0,
        errorSizeCp: 0,
        onlyHardToSee: false,
        contempt: 0,
        variety: 0,
        speedsUpWhenWinning: false,
        tilts: false,
        openingVariety: false,
      },
    };
    lookupMock.mockResolvedValueOnce("e7e6");
    expect((await proposeMaiaMove(labBot, AFTER_E4, 1)).uci).toBe("e7e6");
    expect(maiaMoveMock).not.toHaveBeenCalled();
  });
});
