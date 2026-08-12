import { LEGACY_BOT_ID } from "../constants";
import { readJson, writeJson } from "./persistence";
import type { BotStats, HistoryEntry } from "../types";

/**
 * Per-bot stats vs the user (§7), persisted in stats.json.
 * Same corruption-handling rules as Phase 1: readJson backs up an
 * unparseable file as .broken.json and returns null → we start fresh.
 */

const STATS_FILE = "stats.json";
const HISTORY_FILE = "history.json";

function emptyStats(): BotStats {
  return { wins: 0, draws: 0, losses: 0, lastPlayed: null, unbeatenStreak: 0 };
}

/** All recorded stats keyed by bot id; missing/unreadable file → {}. */
export async function loadStats(): Promise<Record<string, BotStats>> {
  return (await readJson<Record<string, BotStats>>(STATS_FILE)) ?? {};
}

/**
 * Record a finished game. `outcome` is from the USER's perspective.
 * Read-modify-write of the whole stats.json map.
 */
export async function recordResult(botId: string, outcome: "win" | "draw" | "loss"): Promise<BotStats> {
  const all = await loadStats();
  const prev = all[botId] ?? emptyStats();
  const next: BotStats = {
    wins: prev.wins + (outcome === "win" ? 1 : 0),
    draws: prev.draws + (outcome === "draw" ? 1 : 0),
    losses: prev.losses + (outcome === "loss" ? 1 : 0),
    lastPlayed: new Date().toISOString(),
    // A loss resets the user's unbeaten streak; a win or draw extends it.
    unbeatenStreak: outcome === "loss" ? 0 : prev.unbeatenStreak + 1,
  };
  all[botId] = next;
  await writeJson(STATS_FILE, all);
  return next;
}

/** "3–1–2" (W–D–L, en dashes) for character cards; "" when no games yet. */
export function formatRecord(s?: BotStats): string {
  if (!s) return "";
  if (s.wins + s.draws + s.losses === 0) return "";
  return `${s.wins}–${s.draws}–${s.losses}`;
}

/**
 * history.json read-through migration (§7): Phase 1 entries predate bot
 * identity, so a missing botId is filled with LEGACY_BOT_ID on read.
 */
export async function readHistory(): Promise<HistoryEntry[]> {
  const raw = await readJson<HistoryEntry[]>(HISTORY_FILE);
  if (!raw) return [];
  return raw.map((e) => ({ ...e, botId: e.botId ?? LEGACY_BOT_ID }));
}
