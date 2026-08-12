import { afterEach, describe, expect, it, vi } from "vitest";

/**
 * Opening book tests: band selection, adjacency/"all" fallback, legality
 * validation, weighted sampling, and debug reporting. fetch and the debug
 * sink are mocked; chess.js runs for real (legality checks).
 */

vi.mock("../lib/debug", () => ({ reportDebug: vi.fn() }));

const START_KEY = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq -";
const START_FEN = `${START_KEY} 0 1`;

function fetchReturning(book: unknown) {
  return vi.fn(async () => ({
    ok: true,
    json: async () => ({ meta: { source: "test", games: 1, generated: "" }, book }),
  }));
}

/** Fresh module instance per test so the cached book promise resets. */
async function freshBook(book: unknown) {
  vi.resetModules();
  vi.stubGlobal("fetch", fetchReturning(book));
  const mod = await import("../lib/openingBook");
  const { reportDebug } = await import("../lib/debug");
  return { ...mod, reportDebug: reportDebug as ReturnType<typeof vi.fn> };
}

afterEach(() => {
  vi.unstubAllGlobals();
});

describe("lookupBookMove — band selection", () => {
  it("uses the exact band and reports the hit", async () => {
    const { lookupBookMove, reportDebug } = await freshBook({
      [START_KEY]: { "1400": { e2e4: 10 } },
    });
    const move = await lookupBookMove(START_FEN, 1400, 0, () => 0.5);
    expect(move).toBe("e2e4");
    expect(reportDebug).toHaveBeenCalledWith(
      expect.objectContaining({
        category: "book",
        summary: "Book move e2e4",
        detail: expect.objectContaining({ band: "1400", candidates: 1 }),
      }),
    );
  });

  it("rounds elo to the nearest 100 and clamps to 1000..2000", async () => {
    const { lookupBookMove } = await freshBook({
      [START_KEY]: { "1400": { e2e4: 10 }, "2000": { d2d4: 10 } },
    });
    expect(await lookupBookMove(START_FEN, 1370, 0, () => 0.5)).toBe("e2e4");
    expect(await lookupBookMove(START_FEN, 3190, 0, () => 0.5)).toBe("d2d4");
  });

  it("falls back to an adjacent band when the exact band is missing", async () => {
    const { lookupBookMove, reportDebug } = await freshBook({
      [START_KEY]: { "1500": { e2e4: 10 } },
    });
    expect(await lookupBookMove(START_FEN, 1400, 0, () => 0.5)).toBe("e2e4");
    expect(reportDebug).toHaveBeenCalledWith(
      expect.objectContaining({ detail: expect.objectContaining({ band: "1500" }) }),
    );
  });

  it('falls back to the "all" band last', async () => {
    const { lookupBookMove, reportDebug } = await freshBook({
      [START_KEY]: { all: { d2d4: 3 } },
    });
    expect(await lookupBookMove(START_FEN, 1800, 0, () => 0.5)).toBe("d2d4");
    expect(reportDebug).toHaveBeenCalledWith(
      expect.objectContaining({ detail: expect.objectContaining({ band: "all" }) }),
    );
  });
});

describe("lookupBookMove — weighted sampling", () => {
  it("samples proportional to counts", async () => {
    const book = { [START_KEY]: { "1400": { e2e4: 90, d2d4: 10 } } };
    const { lookupBookMove } = await freshBook(book);
    // r = rng()*100: low rolls land in e2e4's 0–90 window, high in d2d4's.
    expect(await lookupBookMove(START_FEN, 1400, 0, () => 0.05)).toBe("e2e4");
    expect(await lookupBookMove(START_FEN, 1400, 0, () => 0.95)).toBe("d2d4");
  });

  it("reports the sampled weight", async () => {
    const { lookupBookMove, reportDebug } = await freshBook({
      [START_KEY]: { "1400": { e2e4: 75, d2d4: 25 } },
    });
    await lookupBookMove(START_FEN, 1400, 0, () => 0.1);
    expect(reportDebug).toHaveBeenCalledWith(
      expect.objectContaining({ detail: expect.objectContaining({ weight: 0.75 }) }),
    );
  });
});

describe("lookupBookMove — safety + misses", () => {
  it("never emits an illegal book move", async () => {
    const { lookupBookMove, reportDebug } = await freshBook({
      [START_KEY]: { "1400": { e7e5: 10 } }, // illegal for White in startpos
    });
    expect(await lookupBookMove(START_FEN, 1400, 0, () => 0.5)).toBeNull();
    expect(reportDebug).toHaveBeenCalledWith(
      expect.objectContaining({ summary: "Book entry illegal — treated as miss" }),
    );
  });

  it("returns null and logs a miss for an unknown position", async () => {
    const { lookupBookMove, reportDebug } = await freshBook({});
    expect(await lookupBookMove(START_FEN, 1400, 3, () => 0.5)).toBeNull();
    expect(reportDebug).toHaveBeenCalledWith(
      expect.objectContaining({
        category: "book",
        summary: "Book miss",
        detail: expect.objectContaining({ ply: 3 }),
      }),
    );
  });

  it("normalizes the FEN key (clock fields ignored)", async () => {
    const { lookupBookMove } = await freshBook({
      [START_KEY]: { "1400": { e2e4: 10 } },
    });
    const shiftedClocks = `${START_KEY} 7 42`;
    expect(await lookupBookMove(shiftedClocks, 1400, 0, () => 0.5)).toBe("e2e4");
  });

  it("degrades to a miss when the book asset fails to load", async () => {
    vi.resetModules();
    vi.stubGlobal(
      "fetch",
      vi.fn(async () => ({ ok: false, status: 404, json: async () => ({}) })),
    );
    const { lookupBookMove } = await import("../lib/openingBook");
    expect(await lookupBookMove(START_FEN, 1400, 0, () => 0.5)).toBeNull();
  });
});
