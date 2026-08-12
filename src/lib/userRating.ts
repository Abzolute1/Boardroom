import { LEGACY_BOT_ID, PURE_MAIA_ID, PURE_STOCKFISH_ID } from "../constants";
import { CHARACTER_ROSTER } from "./characters";
import { readJson, writeJson } from "./persistence";

/**
 * User-strength estimate (§Personalization): a Glicko-1-style rating built
 * ONLY from the user's results against trusted bot anchors, persisted in
 * user_rating.json. It feeds Maia's opponent-Elo input (see maiaOpponentElo)
 * and the Profile screen. It is NOT a real-world rating and is labeled as
 * such wherever it is shown.
 *
 * Anchor rule: only games vs the 12 roster characters, Pure Maia, Pure
 * Stockfish, and the legacy Phase 1 default bot update the estimate. Custom
 * Lab bots (ids prefixed `custom:` or profiles carrying a `lab` recipe) never
 * do — their knob-cranked nominal rating would poison the estimate.
 */

const FILE = "user_rating.json";

const SEED_ESTIMATE = 1200;
const SEED_RD = 350;
/** Bot ratings are trusted anchors, so their rd is fixed low. */
const OPPONENT_RD = 60;
const RD_MIN = 30;
const RD_MAX = 350;
const HISTORY_CAP = 200;

const Q = Math.log(10) / 400;

export interface UserRatingHistoryEntry {
  ts: string;
  botId: string;
  botElo: number;
  /** User's score: 1 win, 0.5 draw, 0 loss. */
  score: number;
  estimateAfter: number;
  rdAfter: number;
}

export interface UserRatingState {
  estimate: number;
  rd: number;
  gamesCount: number;
  history: UserRatingHistoryEntry[];
}

function seedState(): UserRatingState {
  return { estimate: SEED_ESTIMATE, rd: SEED_RD, gamesCount: 0, history: [] };
}

/** In-memory cache; sync reads (getUserEstimate) must never await. */
let cache: UserRatingState = seedState();

/** Eligible anchors: roster ids + the two Pure bots + the legacy default. */
const ANCHOR_IDS = new Set<string>([
  ...CHARACTER_ROSTER.map((c) => c.id),
  PURE_MAIA_ID,
  PURE_STOCKFISH_ID,
  LEGACY_BOT_ID,
]);

function isEligible(bot: { id: string; lab?: unknown }): boolean {
  if (bot.lab) return false;
  if (bot.id.startsWith("custom:")) return false;
  return ANCHOR_IDS.has(bot.id);
}

function g(rd: number): number {
  return 1 / Math.sqrt(1 + (3 * Q * Q * rd * rd) / (Math.PI * Math.PI));
}

/** One Glicko-1 rating period with a single game vs a fixed-rd opponent. */
function glickoUpdate(
  r: number,
  rd: number,
  rOpp: number,
  score: number,
): { r: number; rd: number } {
  const gOpp = g(OPPONENT_RD);
  const E = 1 / (1 + Math.pow(10, (-gOpp * (r - rOpp)) / 400));
  const d2 = 1 / (Q * Q * gOpp * gOpp * E * (1 - E));
  const denom = 1 / (rd * rd) + 1 / d2;
  const rNext = r + (Q / denom) * gOpp * (score - E);
  const rdNext = Math.min(RD_MAX, Math.max(RD_MIN, Math.sqrt(1 / denom)));
  return { r: rNext, rd: rdNext };
}

/** Load the persisted state into the module cache (call once at startup). */
export async function initUserRating(): Promise<void> {
  const saved = await readJson<UserRatingState>(FILE);
  cache = saved && typeof saved.estimate === "number" ? { ...seedState(), ...saved } : seedState();
}

/**
 * Record a finished game from the USER's perspective. No-op for ineligible
 * bots (Lab bots). Updates the cache and persists fire-and-forget style —
 * callers are expected to .catch() and move on.
 */
export async function recordUserGame(
  bot: { id: string; elo: number; lab?: unknown },
  userOutcome: "win" | "draw" | "loss",
): Promise<void> {
  if (!isEligible(bot)) return;
  const score = userOutcome === "win" ? 1 : userOutcome === "draw" ? 0.5 : 0;
  const next = glickoUpdate(cache.estimate, cache.rd, bot.elo, score);
  const entry: UserRatingHistoryEntry = {
    ts: new Date().toISOString(),
    botId: bot.id,
    botElo: bot.elo,
    score,
    estimateAfter: next.r,
    rdAfter: next.rd,
  };
  cache = {
    estimate: next.r,
    rd: next.rd,
    gamesCount: cache.gamesCount + 1,
    history: [...cache.history, entry].slice(-HISTORY_CAP),
  };
  await writeJson(FILE, cache);
}

/** Sync read from the cache; SEED_ESTIMATE before initUserRating() runs. */
export function getUserEstimate(): number {
  return cache.estimate;
}

/** Snapshot of the full state for the Profile screen. */
export function getUserRatingState(): UserRatingState {
  return { ...cache, history: [...cache.history] };
}

/** Test-only: reset the cache (optionally to a specific state). */
export function __resetUserRatingForTests(state?: Partial<UserRatingState>): void {
  cache = { ...seedState(), ...state };
}
