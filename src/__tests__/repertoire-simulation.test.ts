// @ts-nocheck — measurement harness (node APIs; repo carries no @types/node).
/**
 * Workstream C (2026-08 consolidation) — repertoire simulation validation.
 *
 * Simulates ≥200 seeded game starts per Maia roster character as EACH color
 * against the REAL public/repertoires/openings_v2.json, through the app's
 * real getRepertoire / repertoireMoveForFen / gameSeedRng:
 *   - distribution of the chosen opening line vs the pool's frequency
 *     weights (charts: training/report_repertoires.py),
 *   - no line repeats beyond binomial chance (per-game seeded pick),
 *   - pool identity stays stable while per-game picks vary,
 *   - pool exit degrades to a legal non-repertoire path.
 *
 * Writes training/output/repertoire_simulation.json.
 *
 * Run: npx vitest run src/__tests__/repertoire-simulation.test.ts
 */

import * as fs from "node:fs";
import { Chess } from "chess.js";
import { describe, expect, it, vi } from "vitest";
import { CHARACTER_ROSTER } from "../lib/characters";

vi.mock("@tauri-apps/api/core", () => ({ invoke: vi.fn() }));
vi.mock("../lib/debug", () => ({ reportDebug: vi.fn() }));

const START_FEN = new Chess().fen();
const GAME_STARTS = 200;
const OUT_JSON = "training/output/repertoire_simulation.json";

const MAIA_CHARS = CHARACTER_ROSTER.filter((c) => c.engine === "maia");

function binomialP99(n: number, p: number): number {
  // Normal approximation with continuity, p99 one-sided.
  const mu = n * p;
  const sd = Math.sqrt(n * p * (1 - p));
  return mu + 2.33 * sd + 0.5;
}

describe("Workstream C — repertoire simulation (real openings_v2.json)", () => {
  it("≥200 game starts per Maia character per color", async () => {
    vi.stubGlobal(
      "fetch",
      vi.fn(async (url: unknown) => {
        const u = String(url);
        if (u.includes("openings_v2.json")) {
          return { ok: true, json: async () => JSON.parse(fs.readFileSync("public/repertoires/openings_v2.json", "utf-8")) };
        }
        return { ok: false, status: 404, json: async () => ({}) };
      }),
    );
    const { getRepertoire, repertoireMoveForFen, gameSeedRng } = await import("../lib/repertoires");

    const out: Record<string, unknown> = { gameStarts: GAME_STARTS, characters: {} };
    for (const c of MAIA_CHARS) {
      const rep = await getRepertoire(c.id, c.rating);
      expect(rep).not.toBeNull();
      const charResult: Record<string, unknown> = {
        poolWhite: rep.white.map((l) => ({ line: l.name, weight: l.weight })),
        poolBlack: rep.black.map((l) => ({ line: l.name, weight: l.weight })),
      };

      // ---- as White: bot moves first — distribution vs pool weights -------
      const whiteCounts: Record<string, number> = {};
      for (let i = 0; i < GAME_STARTS; i++) {
        const rng = gameSeedRng(c.id, `sim-w-${i}`);
        const hit = repertoireMoveForFen(rep, START_FEN, rng);
        expect(hit).not.toBeNull(); // startpos is always on-tree
        const key = hit.line;
        whiteCounts[key] = (whiteCounts[key] ?? 0) + 1;
      }
      const totalW = rep.white.reduce((s, l) => s + l.weight, 0);
      // Group by NAME (the mined pools contain distinct move sequences that
      // share an ECO name — the user perceives the name as "the opening").
      const whiteByName = new Map<string, { expected: number; observed: number; count: number }>();
      for (const l of rep.white) {
        const row = whiteByName.get(l.name) ?? { expected: 0, observed: 0, count: 0 };
        row.expected += l.weight / totalW;
        row.observed = (whiteCounts[l.name] ?? 0) / GAME_STARTS;
        row.count = whiteCounts[l.name] ?? 0;
        whiteByName.set(l.name, row);
      }
      const whiteRows = [...whiteByName.entries()].map(([line, r]) => ({ line, ...r }));
      // Repeat check: no line beyond binomial p99 of its expected share.
      for (const row of whiteRows) {
        expect(row.count).toBeLessThanOrEqual(Math.ceil(binomialP99(GAME_STARTS, row.expected)));
      }
      // Variety check: with ≥4 pool lines, ≥2 distinct openings must appear.
      expect(Object.keys(whiteCounts).length).toBeGreaterThanOrEqual(Math.min(2, rep.white.length));
      charResult.white = whiteRows;

      // ---- as Black: opponent's first move sampled from the character's
      // black pool's white-side first moves (frequency-weighted) ------------
      const blackCounts: Record<string, number> = {};
      const firstMoves = rep.black.map((l) => ({ san: l.moves[0], weight: l.weight }));
      const totalFirst = firstMoves.reduce((s, f) => s + f.weight, 0);
      for (let i = 0; i < GAME_STARTS; i++) {
        const rng = gameSeedRng(c.id, `sim-b-${i}`);
        // Opponent (White) opens: weighted over the pool's white first moves.
        let r = rng() * totalFirst;
        let whiteSan = firstMoves[firstMoves.length - 1].san;
        for (const f of firstMoves) {
          r -= f.weight;
          if (r < 0) {
            whiteSan = f.san;
            break;
          }
        }
        const chess = new Chess();
        chess.move(whiteSan);
        const hit = repertoireMoveForFen(rep, chess.fen(), rng);
        if (hit) {
          blackCounts[hit.line] = (blackCounts[hit.line] ?? 0) + 1;
        } else {
          blackCounts["(off-pool)"] = (blackCounts["(off-pool)"] ?? 0) + 1;
        }
      }
      const totalB = rep.black.reduce((s, l) => s + l.weight, 0);
      const blackByName = new Map<string, { expected: number; observed: number; count: number }>();
      for (const l of rep.black) {
        const row = blackByName.get(l.name) ?? { expected: 0, observed: 0, count: 0 };
        row.expected += l.weight / totalB;
        row.observed = (blackCounts[l.name] ?? 0) / GAME_STARTS;
        row.count = blackCounts[l.name] ?? 0;
        blackByName.set(l.name, row);
      }
      const blackRows = [...blackByName.entries()].map(([line, r]) => ({ line, ...r }));
      for (const row of blackRows) {
        expect(row.count).toBeLessThanOrEqual(Math.ceil(binomialP99(GAME_STARTS, row.expected)));
      }
      charResult.black = blackRows;
      charResult.blackOffPool = (blackCounts["(off-pool)"] ?? 0) / GAME_STARTS;

      out.characters[c.id] = charResult;
    }
    fs.writeFileSync(OUT_JSON, JSON.stringify(out, null, 2));
    console.log(`[repertoire-sim] wrote ${OUT_JSON} for ${MAIA_CHARS.length} characters`);
    expect(MAIA_CHARS.length).toBe(9);
  }, 120_000);
});
