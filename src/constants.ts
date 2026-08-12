import type { Settings, TimeControl } from "./types";

/* ── Bot strength (§4) ─────────────────────────────────────────────── */

export const ELO_MIN = 1320;
export const ELO_MAX = 3190;

export interface EloAnchor {
  elo: number;
  label: string;
}

export const ELO_ANCHORS: EloAnchor[] = [
  { elo: 1320, label: "Beginner" },
  { elo: 1500, label: "Casual" },
  { elo: 1700, label: "Club Player" },
  { elo: 1900, label: "Strong Club" },
  { elo: 2100, label: "Expert" },
  { elo: 2400, label: "Master" },
  { elo: 2700, label: "Grandmaster" },
  { elo: 3190, label: "Maximum" },
];

/** Thinking-time caps per strength tier (§4). */
export function limitsForElo(elo: number): { movetimeMs?: number; depth?: number } {
  if (elo <= 2000) return { movetimeMs: 500 };
  if (elo <= 2600) return { movetimeMs: 1000 };
  return { depth: 20 };
}

/** Human-feel reply delay (§4): never faster than 300ms. */
export function botReplyDelayMs(elo: number): number {
  if (elo <= 1900) return 300 + Math.random() * 600;
  return 400 + Math.random() * 1600;
}

/* ── Maia (§2) ───────────────────────────────────────────────────────── */

/** Maia 2 rating conditioning range used by the app (§4.1 / §6 Pure Maia). */
export const MAIA_ELO_MIN = 1100;
export const MAIA_ELO_MAX = 1900;

/** BotProfile ids reserved by the Pure tab (§6). */
export const PURE_MAIA_ID = "pure-maia";
export const PURE_STOCKFISH_ID = "pure-stockfish";

/** Legacy history entries without bot identity migrate to this id (§7). */
export const LEGACY_BOT_ID = "stockfish-custom";

export function eloLabel(elo: number): string {
  let best = ELO_ANCHORS[0];
  for (const a of ELO_ANCHORS) {
    if (elo >= a.elo) best = a;
  }
  return best.label;
}

/* ── Draw offers (§4) ──────────────────────────────────────────────── */

export const DRAW_ACCEPT_LOSING_CP = -150; // bot accepts when eval <= -1.5 for itself
export const DRAW_ACCEPT_DEAD_CP = 15; // |eval| <= 0.15 and move number >= 40
export const DRAW_ACCEPT_MIN_MOVE = 40;
export const DRAW_SPAM_GUARD_HALFMOVES = 4;

/* ── Premoves (§5) ─────────────────────────────────────────────────── */

export const PREMOVE_CLOCK_COST_MS = 100; // chess.com convention

/* ── Time controls (§7) ────────────────────────────────────────────── */

const m = (min: number) => min * 60_000;
const s = (sec: number) => sec * 1_000;

export const TIME_CONTROL_GROUPS: { label: string; presets: TimeControl[] }[] = [
  {
    label: "Bullet",
    presets: [
      { id: "1+0", label: "1 + 0", baseMs: m(1), incMs: 0 },
      { id: "2+1", label: "2 + 1", baseMs: m(2), incMs: s(1) },
    ],
  },
  {
    label: "Blitz",
    presets: [
      { id: "3+0", label: "3 + 0", baseMs: m(3), incMs: 0 },
      { id: "3+2", label: "3 + 2", baseMs: m(3), incMs: s(2) },
      { id: "5+0", label: "5 + 0", baseMs: m(5), incMs: 0 },
      { id: "5+3", label: "5 + 3", baseMs: m(5), incMs: s(3) },
    ],
  },
  {
    label: "Rapid",
    presets: [
      { id: "10+0", label: "10 + 0", baseMs: m(10), incMs: 0 },
      { id: "10+5", label: "10 + 5", baseMs: m(10), incMs: s(5) },
      { id: "15+10", label: "15 + 10", baseMs: m(15), incMs: s(10) },
    ],
  },
  {
    label: "Classical",
    presets: [{ id: "30+20", label: "30 + 20", baseMs: m(30), incMs: s(20) }],
  },
];

export const NO_CLOCK: TimeControl = { id: "none", label: "No clock", baseMs: null, incMs: 0 };
export const CUSTOM_CLOCK_ID = "custom";

export const LOW_TIME_WARNING_MS = 10_000;

/* ── Board themes (§8) ─────────────────────────────────────────────── */

export interface BoardTheme {
  id: string;
  name: string;
  light: string;
  dark: string;
  /** Optional gradients for the wood theme. */
  lightGradient?: [string, string];
  darkGradient?: [string, string];
}

export const BOARD_THEMES: BoardTheme[] = [
  { id: "classic-green", name: "Classic Green", light: "#EEEED2", dark: "#769656" },
  { id: "blue", name: "Blue", light: "#DEE3E6", dark: "#8CA2AD" },
  { id: "brown", name: "Brown", light: "#F0D9B5", dark: "#B58863" },
  { id: "gray", name: "Gray", light: "#E8E8E8", dark: "#9E9E9E" },
  { id: "purple", name: "Purple", light: "#EAE6F7", dark: "#8B6FC7" },
  {
    id: "dark-wood",
    name: "Dark Wood",
    light: "#C8A26B",
    dark: "#7A5230",
    lightGradient: ["#C8A26B", "#B08A50"],
    darkGradient: ["#7A5230", "#5F3D22"],
  },
];

export const PIECE_SETS = ["cburnett", "merida", "alpha", "chessnut", "staunty", "cardinal"] as const;

/* ── Analysis (§6) ─────────────────────────────────────────────────── */

export const ANALYSIS_DEPTH = 14;

/* ── Defaults ──────────────────────────────────────────────────────── */

export const DEFAULT_SETTINGS: Settings = {
  boardTheme: "classic-green",
  pieceSet: "cburnett",
  sounds: {
    volume: 0.8,
    muted: false,
    toggles: {
      move: true,
      capture: true,
      check: true,
      castle: true,
      gameEnd: true,
      lowTime: true,
    },
  },
  behavior: {
    legalDots: true,
    lastMoveHighlight: true,
    checkHighlight: true,
    coordinates: true,
    boardAnimation: true,
    evalBar: true,
    autoQueen: false,
    debugMode: false,
  },
  maiaDevice: "auto",
  lastSetup: {
    elo: 1500,
    timeControlId: "5+3",
    customMinutes: 10,
    customIncrement: 0,
    colorChoice: "random",
    tab: "characters",
    characterBotId: "club-player-carl",
    customBotId: null,
    pure: {
      engine: "stockfish",
      maiaElo: 1500,
      maiaTemperature: 0,
      stockfishElo: 1500,
    },
  },
};

export const APP_VERSION = "0.1.0";
