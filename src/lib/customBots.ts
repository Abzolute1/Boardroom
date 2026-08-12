import { limitsForElo } from "../constants";
import { readJson, writeJson } from "./persistence";
import type { BotProfile, CustomBot, LabRecipe } from "../types";

/**
 * Custom Lab bots (§5): user-built recipes persisted in custom_bots.json,
 * capped at MAX_CUSTOM_BOTS. Same corruption rules as Phase 1 persistence.
 */

const FILE = "custom_bots.json";
export const MAX_CUSTOM_BOTS = 20;

/** All saved custom bots; missing/unreadable file → []. */
export async function loadCustomBots(): Promise<CustomBot[]> {
  return (await readJson<CustomBot[]>(FILE)) ?? [];
}

/** Save a new Lab bot. Throws when the cap (20) is reached. */
export async function saveCustomBot(name: string, recipe: LabRecipe): Promise<CustomBot> {
  const bots = await loadCustomBots();
  if (bots.length >= MAX_CUSTOM_BOTS) {
    throw new Error(`Custom bot cap reached (${MAX_CUSTOM_BOTS}) — delete a bot before saving a new one`);
  }
  const bot: CustomBot = {
    id: newBotId(name),
    name,
    recipe,
    createdAt: new Date().toISOString(),
  };
  bots.push(bot);
  await writeJson(FILE, bots);
  return bot;
}

/** Replace a saved bot's name + recipe (id and createdAt are preserved). */
export async function updateCustomBot(id: string, name: string, recipe: LabRecipe): Promise<CustomBot> {
  const bots = await loadCustomBots();
  const index = bots.findIndex((b) => b.id === id);
  if (index === -1) throw new Error(`Custom bot not found: ${id}`);
  const bot: CustomBot = { ...bots[index], name, recipe };
  bots[index] = bot;
  await writeJson(FILE, bots);
  return bot;
}

export async function deleteCustomBot(id: string): Promise<void> {
  const bots = await loadCustomBots();
  await writeJson(FILE, bots.filter((b) => b.id !== id));
}

function newBotId(name: string): string {
  if (typeof crypto !== "undefined" && typeof crypto.randomUUID === "function") {
    return crypto.randomUUID();
  }
  // Fallback: slug + random suffix (non-crypto environments).
  const slug = name.toLowerCase().replace(/[^a-z0-9]+/g, "-").replace(/^-+|-+$/g, "") || "bot";
  return `${slug}-${Math.random().toString(36).slice(2, 8)}`;
}

/** Two-letter monogram for the avatar tile: first two letters, capitalized. */
function monogram(name: string): string {
  const letters = name.replace(/[^a-zA-Z]/g, "");
  if (letters.length === 0) return "??";
  const first = letters[0].toUpperCase();
  const second = letters.length > 1 ? letters[1].toLowerCase() : letters[0].toLowerCase();
  return first + second;
}

/**
 * Map a Lab recipe to the BotProfile that drives the game screen (§5).
 * Deliberately NO delayMinMs/delayMaxMs: gameStore falls back to the
 * Phase 1 botReplyDelayMs(elo) range for Lab bots.
 */
export function labBotProfile(name: string, recipe: LabRecipe, id: string, custom: boolean): BotProfile {
  return {
    id,
    name,
    engine: recipe.engine,
    elo: recipe.strength,
    // Maia: the variety knob is the sampling temperature.
    temperature: recipe.engine === "maia" ? recipe.variety : undefined,
    // Stockfish: contempt + the organic error model (lab overrides the
    // rating-scaled tables; see errorModel.ts).
    contempt: recipe.engine === "stockfish" ? recipe.contempt : undefined,
    errorModel: recipe.engine === "stockfish",
    limits: recipe.engine === "stockfish" ? limitsForElo(recipe.strength) : {},
    lab: recipe,
    custom,
    speedsUpWhenWinning: recipe.speedsUpWhenWinning,
    avatar: monogram(name),
  };
}
