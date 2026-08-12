/**
 * ═══════════════════════════════════════════════════════════════════════════
 * Boardroom — character roster config
 * ═══════════════════════════════════════════════════════════════════════════
 *
 * Edit this file to tune opponents. Path: boardroom/char_config.ts
 * (next to package.json). Hot-reloads via Vite when the app is running.
 *
 * Wired through: src/lib/characters.ts → PlayScreen, gameStore, Profile.
 *
 * ── Maia (1100–1900) ──────────────────────────────────────────────────────
 *   rating      → Maia 2 rating band (player_elo). Main skill knob.
 *   temperature → 0 = always top move (sterner); 1 = full human policy
 *                 (keeps natural blunders). All Maia chars default to 1.0.
 *   NO errorModel — blunders come from Maia's policy, not Stockfish injection.
 *   Openings: character repertoire + rating opening book (not Maia early plies).
 *
 * ── Stockfish (2100+) ─────────────────────────────────────────────────────
 *   rating      → UCI strength / error-model band + search limits.
 *   errorModel  → inject human-like mistakes (Mira/Goran: true; Machine: false).
 *   contempt    → UCI Contempt 0–100.
 *
 * ── Shared ────────────────────────────────────────────────────────────────
 *   delayMinMs / delayMaxMs → human-feel think delay before the move lands.
 *   speedsUpWhenWinning     → shorter delay when clearly winning.
 *   portraitKey             → file stem under src/assets/portraits/ (e.g. "ruby").
 *   CanResign               → false = never use the resign network for this
 *                             character (plays on to mate). Independent of
 *                             time/premove/error models.
 * ═══════════════════════════════════════════════════════════════════════════
 */

/** Engine that drives this character's moves. */
export type CharEngine = "maia" | "stockfish";

/**
 * One playable opponent on the Characters tab.
 * Keep fields flat and explicit so this file stays easy to scan.
 */
export interface CharConfig {
  // ── Identity ────────────────────────────────────────────────────────────
  /** Stable id (settings, stats, repertoires). Do not rename lightly. */
  id: string;
  /** Display name on the lobby / cards. */
  name: string;
  /** One-line flavor (shown to the user — honesty rule). */
  personality: string;
  /** Two-letter monogram if the portrait is missing. */
  monogram: string;
  /** Accent color for monogram tile / UI (hex). */
  color: string;
  /**
   * Portrait asset key → `src/assets/portraits/{portraitKey}.png`
   * (e.g. "ruby" → ruby.png). Must match an existing file.
   */
  portraitKey: string;

  // ── Strength ────────────────────────────────────────────────────────────
  /**
   * Nominal rating.
   * Maia: clamp conceptually to 1100–1900 (Maia 2 bands).
   * Stockfish: 1320–3190 style strength (see limitsForElo / error model).
   */
  rating: number;
  /** Which engine path proposers use. */
  engine: CharEngine;

  // ── Maia-only ───────────────────────────────────────────────────────────
  /**
   * Policy sampling temperature.
   *   0   → argmax (deterministic, “cleaner” for that band)
   *   1   → native human distribution (default for all Maia roster chars)
   *   >1  → noisier / more random
   * Ignored for Stockfish characters.
   */
  temperature: number;

  // ── Stockfish-only ──────────────────────────────────────────────────────
  /**
   * When true, organic error model may inject mistakes (errorModel.ts).
   * Maia characters should leave this false (unused on the Maia path).
   */
  errorModel: boolean;
  /** UCI Contempt 0–100. Stockfish only; ignored for Maia. */
  contempt: number;

  // ── Timing / feel ───────────────────────────────────────────────────────
  /** Min artificial reply delay (ms). */
  delayMinMs: number;
  /** Max artificial reply delay (ms). */
  delayMaxMs: number;
  /**
   * If true, delay is cut ~in half when the bot is clearly winning
   * (|eval| large in its favor). Default for all roster characters: true.
   */
  speedsUpWhenWinning: boolean;

  /**
   * If false, this character will never resign (resign model is skipped).
   * Other networks (Maia, time, premove, error model) are unchanged.
   * Set true only if you want the trained resign network for this bot.
   */
  CanResign: boolean;
}

// ═══════════════════════════════════════════════════════════════════════════
// ROSTER — edit values here
// ═══════════════════════════════════════════════════════════════════════════

export const CHARACTERS: CharConfig[] = [
  // ── Maia band 1100–1900 (one character per 100 Elo) ─────────────────────
  // temperature 1.0 keeps each band's natural mistake profile.
  // Lower toward 0 only if you want a sterner bot at the same rating.

  {
    id: "rookie-ruby",
    name: "Rookie Ruby",
    personality: "Just learned the rules. Hangs pieces with a smile.",
    monogram: "Ru",
    color: "#E11D48",
    portraitKey: "ruby",
    rating: 450,
    engine: "maia",
    temperature: 1.0,
    errorModel: false,
    contempt: 0,
    delayMinMs: 500,
    delayMaxMs: 1500,
    speedsUpWhenWinning: true,
    CanResign: false,
  },
  {
    id: "beginner-ben",
    name: "Beginner Ben",
    personality: "Knows the moves. Not always why.",
    monogram: "Be",
    color: "#F97316",
    portraitKey: "ben",
    rating: 650,
    engine: "maia",
    temperature: 0.9,
    errorModel: false,
    contempt: 0,
    delayMinMs: 500,
    delayMaxMs: 1500,
    speedsUpWhenWinning: true,
    CanResign: false,
  },
  {
    id: "casual-clara",
    name: "Casual Clara",
    personality: "Plays for fun. Sometimes it shows.",
    monogram: "Cl",
    color: "#EAB308",
    portraitKey: "clara",
    rating: 800,
    engine: "maia",
    temperature: 0.8,
    errorModel: false,
    contempt: 0,
    delayMinMs: 400,
    delayMaxMs: 1200,
    speedsUpWhenWinning: true,
    CanResign: false,
  },
  {
    id: "club-player-carl",
    name: "Club Player Carl",
    personality: "Solid opening. Questionable middlegame.",
    monogram: "Ca",
    color: "#84CC16",
    portraitKey: "carl",
    rating: 1100,
    engine: "maia",
    temperature: 0.6,
    errorModel: false,
    contempt: 0,
    delayMinMs: 400,
    delayMaxMs: 1200,
    speedsUpWhenWinning: true,
    CanResign: false,
  },
  {
    id: "steady-sofia",
    name: "Steady Sofia",
    personality: "Rarely gifts you anything. Earn it.",
    monogram: "So",
    color: "#22C55E",
    portraitKey: "sofia",
    rating: 1300,
    engine: "maia",
    temperature: 0.6,
    errorModel: false,
    contempt: 0,
    delayMinMs: 400,
    delayMaxMs: 1000,
    speedsUpWhenWinning: true,
    CanResign: false,
  },
  {
    id: "tactician-theo",
    name: "Tactician Theo",
    personality: "Sees the fork before you do.",
    monogram: "Th",
    color: "#14B8A6",
    portraitKey: "theo",
    rating: 1550,
    engine: "maia",
    temperature: 0.5,
    errorModel: false,
    contempt: 0,
    delayMinMs: 400,
    delayMaxMs: 1000,
    speedsUpWhenWinning: true,
    CanResign: false,
  },
  {
    id: "club-champion-chloe",
    name: "Club Champion Chloe",
    personality: "Wins your local club championship. Yearly.",
    monogram: "Ch",
    color: "#06B6D4",
    portraitKey: "chloe",
    rating: 1700,
    engine: "maia",
    temperature: 0.4,
    errorModel: false,
    contempt: 0,
    delayMinMs: 300,
    delayMaxMs: 1000,
    speedsUpWhenWinning: true,
    CanResign: false,
  },
  {
    id: "expert-elias",
    name: "Expert Elias",
    personality: "Plays the truth of the position.",
    monogram: "El",
    color: "#3B82F6",
    portraitKey: "elias",
    rating: 1800,
    engine: "maia",
    temperature: 0.3,
    errorModel: false,
    contempt: 0,
    delayMinMs: 300,
    delayMaxMs: 800,
    speedsUpWhenWinning: true,
    CanResign: false,
  },
  {
    id: "veteran-viktor",
    name: "Veteran Viktor",
    personality: "Thirty years of patterns. No mercy.",
    monogram: "Vi",
    color: "#6366F1",
    portraitKey: "viktor",
    rating: 1900,
    engine: "maia",
    temperature: 0, // argmax (deterministic, sterner for that band)
    errorModel: false,
    contempt: 0,
    delayMinMs: 300,
    delayMaxMs: 800,
    speedsUpWhenWinning: true,
    CanResign: false,
  },

  // ── Stockfish band ──────────────────────────────────────────────────────

  {
    id: "master-mira",
    name: "Master Mira",
    personality: "Calculates deeper than you. Knows it.",
    monogram: "Mi",
    color: "#8B5CF6",
    portraitKey: "mira",
    rating: 2100,
    engine: "stockfish",
    temperature: 0, // unused on Stockfish path
    errorModel: true,
    contempt: 20,
    delayMinMs: 500,
    delayMaxMs: 2000,
    speedsUpWhenWinning: true,
    CanResign: false,
  },
  {
    id: "grandmaster-goran",
    name: "Grandmaster Goran",
    personality: "Your mistakes are his checklist.",
    monogram: "Go",
    color: "#A855F7",
    portraitKey: "goran",
    rating: 2400,
    engine: "stockfish",
    temperature: 0,
    errorModel: true,
    contempt: 30,
    delayMinMs: 500,
    delayMaxMs: 2500,
    speedsUpWhenWinning: true,
    CanResign: false,
  },
  {
    id: "the-machine",
    name: "The Machine",
    personality: "No personality. Only truth.",
    monogram: "TM",
    color: "#64748B",
    portraitKey: "machine",
    rating: 3190,
    engine: "stockfish",
    temperature: 0,
    errorModel: false, // full strength — no injected blunders
    contempt: 0,
    delayMinMs: 1000,
    delayMaxMs: 3000,
    speedsUpWhenWinning: true,
    CanResign: false,
  },
];

/** Quick lookup by id (for tooling / debug). */
export function getCharConfig(id: string): CharConfig | undefined {
  return CHARACTERS.find((c) => c.id === id);
}
