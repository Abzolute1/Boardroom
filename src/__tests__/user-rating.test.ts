import { beforeEach, describe, expect, it, vi } from "vitest";

/**
 * Phase 4 user-rating tests: Glicko-1 estimate over bot games, anchor
 * eligibility, the Maia seam, history cap, and persistence round-trip.
 * Persistence is an in-memory map; the real userRating, characters, and
 * maiaOpponentElo run for real (the Tauri APIs maia.ts imports are mocked).
 */

/* ── In-memory persistence ─────────────────────────────────────────── */

const files = new Map<string, unknown>();

vi.mock("../lib/persistence", () => ({
  readJson: vi.fn(async (name: string) => (files.has(name) ? files.get(name) : null)),
  writeJson: vi.fn(async (name: string, value: unknown) => {
    files.set(name, value);
  }),
}));

/* ── Tauri imports pulled in by lib/maia.ts ────────────────────────── */

vi.mock("@tauri-apps/api/core", () => ({ invoke: vi.fn() }));
vi.mock("@tauri-apps/api/event", () => ({ listen: vi.fn(async () => () => {}) }));

import { maiaOpponentElo } from "../lib/maia";
import {
  __resetUserRatingForTests,
  getUserEstimate,
  getUserRatingState,
  initUserRating,
  recordUserGame,
} from "../lib/userRating";

const ROOKIE = { id: "rookie-ruby", elo: 1100 };
const VIKTOR = { id: "veteran-viktor", elo: 1900 };

async function playGames(
  n: number,
  bot: { id: string; elo: number; lab?: unknown },
  outcome: "win" | "draw" | "loss",
): Promise<void> {
  for (let i = 0; i < n; i++) await recordUserGame(bot, outcome);
}

beforeEach(() => {
  files.clear();
  __resetUserRatingForTests();
});

describe("seed behavior", () => {
  it("starts at 1200 ±350 with no games before load", () => {
    expect(getUserEstimate()).toBe(1200);
    const s = getUserRatingState();
    expect(s.rd).toBe(350);
    expect(s.gamesCount).toBe(0);
    expect(s.history).toEqual([]);
  });

  it("initUserRating with no file keeps the seed", async () => {
    await initUserRating();
    expect(getUserEstimate()).toBe(1200);
    expect(getUserRatingState().rd).toBe(350);
  });
});

describe("anchor eligibility", () => {
  it("ignores games vs custom:-prefixed Lab bots", async () => {
    await playGames(10, { id: "custom:abc-123", elo: 1500 }, "win");
    const s = getUserRatingState();
    expect(s.gamesCount).toBe(0);
    expect(s.estimate).toBe(1200);
    expect(files.has("user_rating.json")).toBe(false);
  });

  it("ignores games vs profiles carrying a lab recipe", async () => {
    const lab = { engine: "stockfish", strength: 1500 } as unknown;
    await playGames(10, { id: "lab-test", elo: 1500, lab }, "win");
    expect(getUserRatingState().gamesCount).toBe(0);
    expect(getUserEstimate()).toBe(1200);
  });

  it("counts roster, Pure, and legacy bots", async () => {
    await recordUserGame(ROOKIE, "win");
    await recordUserGame({ id: "pure-maia", elo: 1500 }, "draw");
    await recordUserGame({ id: "pure-stockfish", elo: 1500 }, "loss");
    await recordUserGame({ id: "stockfish-custom", elo: 1500 }, "win");
    expect(getUserRatingState().gamesCount).toBe(4);
  });
});

describe("directionality", () => {
  it("a string of wins vs 1100s pushes the estimate up", async () => {
    await playGames(30, ROOKIE, "win");
    expect(getUserEstimate()).toBeGreaterThan(1400);
  });

  it("a string of losses vs 1900s pushes the estimate down", async () => {
    await playGames(30, VIKTOR, "loss");
    expect(getUserEstimate()).toBeLessThan(1200);
  });

  it("alternating wins-vs-1100 and losses-vs-1900 lands in between", async () => {
    for (let i = 0; i < 15; i++) {
      await recordUserGame(ROOKIE, "win");
      await recordUserGame(VIKTOR, "loss");
    }
    const est = getUserEstimate();
    expect(est).toBeGreaterThan(1100);
    expect(est).toBeLessThan(1900);
  });

  it("draws vs an equal-rated bot barely move the estimate", async () => {
    await playGames(10, { id: "steady-sofia", elo: 1500 }, "draw");
    // Seed is 1200 vs a 1500 bot: draws nudge the estimate up, never down.
    expect(getUserEstimate()).toBeGreaterThan(1200);
    expect(getUserEstimate()).toBeLessThan(1500);
  });
});

describe("rating deviation", () => {
  it("rd shrinks as games accumulate", async () => {
    await playGames(5, { id: "steady-sofia", elo: 1500 }, "draw");
    const rd5 = getUserRatingState().rd;
    expect(rd5).toBeLessThan(350);
    await playGames(25, { id: "steady-sofia", elo: 1500 }, "draw");
    const rd30 = getUserRatingState().rd;
    expect(rd30).toBeLessThan(rd5);
    expect(rd30).toBeGreaterThanOrEqual(30);
  });
});

describe("Maia seam", () => {
  it("maiaOpponentElo returns the rounded estimate", () => {
    __resetUserRatingForTests({ estimate: 1600.4, rd: 60, gamesCount: 20 });
    expect(maiaOpponentElo(1400)).toBe(1600);
  });

  it("clamps to Maia's conditioning range at both edges", () => {
    __resetUserRatingForTests({ estimate: 900, gamesCount: 50 });
    expect(maiaOpponentElo(1500)).toBe(1100);
    __resetUserRatingForTests({ estimate: 2500, gamesCount: 50 });
    expect(maiaOpponentElo(1500)).toBe(1900);
  });

  it("returns the 1200 seed before any games", () => {
    expect(maiaOpponentElo(3190)).toBe(1200);
  });
});

describe("history", () => {
  it("caps at 200 entries, keeping the most recent", async () => {
    for (let i = 0; i < 205; i++) {
      await recordUserGame(i % 2 === 0 ? ROOKIE : VIKTOR, i % 2 === 0 ? "win" : "loss");
    }
    const s = getUserRatingState();
    expect(s.gamesCount).toBe(205);
    expect(s.history).toHaveLength(200);
    // The oldest kept entry is game #6 (index 5): a loss vs Viktor.
    expect(s.history[0].botId).toBe(VIKTOR.id);
    expect(s.history[s.history.length - 1].botId).toBe(ROOKIE.id);
  });
});

describe("persistence", () => {
  it("round-trips through user_rating.json", async () => {
    await recordUserGame(ROOKIE, "win");
    await recordUserGame({ id: "club-player-carl", elo: 1400 }, "draw");
    await recordUserGame(VIKTOR, "loss");
    const before = getUserRatingState();

    // Simulate an app restart: fresh cache, state only on disk.
    __resetUserRatingForTests();
    expect(getUserEstimate()).toBe(1200);
    await initUserRating();

    const after = getUserRatingState();
    expect(after.gamesCount).toBe(3);
    expect(after.estimate).toBeCloseTo(before.estimate, 10);
    expect(after.rd).toBeCloseTo(before.rd, 10);
    expect(after.history).toHaveLength(3);
  });

  it("falls back to the seed when the file is corrupt (readJson → null)", async () => {
    await playGames(5, ROOKIE, "win");
    files.set("user_rating.json", null);
    files.delete("user_rating.json"); // readJson null path: treated as absent
    __resetUserRatingForTests();
    await initUserRating();
    expect(getUserEstimate()).toBe(1200);
  });
});

describe("acceptance probe (spec §9.6)", () => {
  it("12 wins vs 1100 + 12 losses vs 1900 → estimate in (1100, 1900)", async () => {
    await playGames(12, ROOKIE, "win");
    await playGames(12, VIKTOR, "loss");
    const est = getUserEstimate();
    expect(est).toBeGreaterThan(1100);
    expect(est).toBeLessThan(1900);
  });
});
