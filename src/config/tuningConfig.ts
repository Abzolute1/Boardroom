/* ────────────────────────────────────────────────────────────────────────
 * Boardroom — tuning drawer whitelist
 *
 * Which knobs the dev tuning drawer exposes, with slider ranges. Each
 * knob points INTO one of the config objects — the drawer mutates the
 * config in place and broadcasts on the tuning bus (lib/tuning.ts), so
 * the config files remain the single source of truth.
 *
 *   nullable:     get() may return null = "adapter default"; the drawer
 *                 shows a Default chip and moving the slider opts in.
 *   experimental: changing this breaks the research calibration — the
 *                 drawer badges it "uncalibrated".
 * ──────────────────────────────────────────────────────────────────────── */
import { loadOverrides } from "../lib/tuning";
import { ENGINES } from "./enginesConfig";
import { GAME } from "./gameConfig";
import { LOBBY } from "./lobbyConfig";

export interface TuningKnob {
  id: string;
  section: string;
  label: string;
  unit?: string;
  min: number;
  max: number;
  step: number;
  /** File value — what Reset restores. */
  def: number | null;
  get: () => number | null;
  set: (v: number | null) => void;
  nullable?: boolean;
  experimental?: boolean;
}

/** Helper: knob bound to a mutable number field. */
function num(
  id: string,
  section: string,
  label: string,
  target: Record<string, number>,
  key: string,
  range: [number, number, number],
  unit?: string,
): TuningKnob {
  return {
    id,
    section,
    label,
    unit,
    min: range[0],
    max: range[1],
    step: range[2],
    def: target[key],
    get: () => target[key],
    set: (v) => {
      if (v !== null) target[key] = v;
    },
  };
}

/** Helper: knob bound to a nullable (null = adapter default) field. */
function opt(
  id: string,
  section: string,
  label: string,
  target: Record<string, number | null>,
  key: string,
  range: [number, number, number],
  extra?: { unit?: string; experimental?: boolean },
): TuningKnob {
  return {
    id,
    section,
    label,
    unit: extra?.unit,
    min: range[0],
    max: range[1],
    step: range[2],
    def: null,
    get: () => target[key],
    set: (v) => {
      target[key] = v;
    },
    nullable: true,
    experimental: extra?.experimental,
  };
}

export const TUNING_KNOBS: TuningKnob[] = [
  /* ── Lobby ─────────────────────────────────────────────────────────── */
  num("lobby.hero.maxWidth", "Lobby", "Table max width", LOBBY.hero, "maxWidth", [480, 1200, 10], "px"),
  num("lobby.hero.reservedHeight", "Lobby", "Table height reserve", LOBBY.hero, "reservedHeight", [220, 480, 5], "px"),
  num("lobby.layout.pageMaxWidth", "Lobby", "Page max width", LOBBY.layout, "pageMaxWidth", [1100, 2200, 10], "px"),
  num("lobby.layout.railWidth", "Lobby", "Roster rail width", LOBBY.layout, "railWidth", [280, 480, 5], "px"),
  num("lobby.departure.durationMs", "Lobby", "Departure duration", LOBBY.departure, "durationMs", [0, 800, 10], "ms"),
  num("lobby.departure.blurPx", "Lobby", "Hero blur", LOBBY.departure, "blurPx", [0, 8, 0.5], "px"),
  num("lobby.hero.seatPortraitSize", "Lobby", "Seat portrait", LOBBY.hero, "seatPortraitSize", [36, 80, 1], "px"),
  num("lobby.roster.rowPortraitSize", "Lobby", "Row portrait", LOBBY.roster, "rowPortraitSize", [32, 64, 1], "px"),

  /* ── Game screen ───────────────────────────────────────────────────── */
  num("game.board.heightReserve", "Game", "Board height reserve", GAME.board, "heightReserve", [140, 320, 5], "px"),
  num("game.sidebar.width", "Game", "Sidebar width", GAME.sidebar, "width", [260, 420, 5], "px"),
  num("game.playerCard.avatarSize", "Game", "Bot avatar", GAME.playerCard, "avatarSize", [24, 56, 1], "px"),

  /* ── Engines — experimental (breaks calibration) ───────────────────── */
  opt("sf.maxUciElo", "Engines (uncalibrated)", "Stockfish max UCI Elo", ENGINES.stockfish.overrides, "maxUciElo", [1320, 3190, 5], { experimental: true }),
  opt("sf.depth", "Engines (uncalibrated)", "Stockfish depth", ENGINES.stockfish.overrides, "depth", [1, 30, 1], { experimental: true }),
  opt("sf.moveTimeMs", "Engines (uncalibrated)", "Stockfish move time", ENGINES.stockfish.overrides, "moveTimeMs", [50, 5000, 50], { unit: "ms", experimental: true }),
  opt("maia.temperature", "Engines (uncalibrated)", "Maia temperature", ENGINES.maia.overrides, "temperature", [0.5, 1.5, 0.05], { experimental: true }),

  /* ── Engines — environment (safe) ──────────────────────────────────── */
  opt("sf.threads", "Engine environment", "Threads", ENGINES.stockfish.env, "threads", [1, 8, 1]),
  opt("sf.hashMb", "Engine environment", "Hash", ENGINES.stockfish.env, "hashMb", [16, 1024, 16], { unit: "MB" }),
  opt("sf.multiPv", "Engine environment", "MultiPV", ENGINES.stockfish.env, "multiPv", [1, 4, 1]),
];

/** Re-apply persisted knob values over the file defaults. Dev builds
 *  only — a production build always boots from the config files. */
export function applyStoredOverrides(): void {
  if (!import.meta.env.DEV) return;
  const stored = loadOverrides();
  for (const knob of TUNING_KNOBS) {
    if (knob.id in stored) {
      try {
        knob.set(stored[knob.id]);
      } catch {
        /* knob was renamed/removed — stale override ignored */
      }
    }
  }
}

// Runs at import time, before the first render.
applyStoredOverrides();
