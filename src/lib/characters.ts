/**
 * Character roster adapter.
 *
 * Data lives in boardroom/char_config.ts (project root, next to package.json).
 * Edit that file to change names, ratings, temperature, delays, etc.
 * This module only maps config → runtime CharacterDef / BotProfile.
 */

import { CHARACTERS, type CharConfig } from "../../char_config";
import type { BotProfile } from "../types";
import { limitsForElo } from "../constants";

/**
 * Runtime character shape used by PlayScreen / gameStore.
 * Mirrors CharConfig fields the app already consumes.
 */
export interface CharacterDef {
  id: string;
  name: string;
  rating: number;
  engine: "maia" | "stockfish";
  /** Maia only: sampling temperature. */
  temperature?: number;
  /** Stockfish only: organic error model at the character's rating. */
  errorModel?: boolean;
  /** Stockfish only: Contempt UCI option. */
  contempt?: number;
  delayMinMs: number;
  delayMaxMs: number;
  personality: string;
  monogram: string;
  color: string;
  /** Portrait stem under src/assets/portraits/ (from char_config). */
  portraitKey: string;
  speedsUpWhenWinning: boolean;
  /** From char_config.CanResign — false skips the resign network. */
  CanResign: boolean;
}

function toCharacterDef(c: CharConfig): CharacterDef {
  return {
    id: c.id,
    name: c.name,
    rating: c.rating,
    engine: c.engine,
    temperature: c.engine === "maia" ? c.temperature : undefined,
    errorModel: c.engine === "stockfish" ? c.errorModel : undefined,
    contempt: c.engine === "stockfish" ? c.contempt : undefined,
    delayMinMs: c.delayMinMs,
    delayMaxMs: c.delayMaxMs,
    personality: c.personality,
    monogram: c.monogram,
    color: c.color,
    portraitKey: c.portraitKey,
    speedsUpWhenWinning: c.speedsUpWhenWinning,
    CanResign: c.CanResign,
  };
}

/** Full roster — same order as char_config.ts. */
export const CHARACTER_ROSTER: CharacterDef[] = CHARACTERS.map(toCharacterDef);

export function getCharacter(id: string): CharacterDef | undefined {
  return CHARACTER_ROSTER.find((c) => c.id === id);
}

/** Build the BotProfile that drives the game screen from a roster character. */
export function characterToBotProfile(def: CharacterDef): BotProfile {
  return {
    id: def.id,
    name: def.name,
    engine: def.engine,
    elo: def.rating,
    limits: def.engine === "stockfish" ? limitsForElo(def.rating) : {},
    avatar: def.monogram,
    color: def.color,
    personality: def.personality,
    temperature: def.temperature,
    contempt: def.contempt,
    errorModel: def.errorModel,
    delayMinMs: def.delayMinMs,
    delayMaxMs: def.delayMaxMs,
    speedsUpWhenWinning: def.speedsUpWhenWinning,
    canResign: def.CanResign,
  };
}

/** Re-export config type for callers that want the root schema. */
export type { CharConfig };
