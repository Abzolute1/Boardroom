import type { Color, PieceSymbol, Square } from "chess.js";

/**
 * Engine-agnostic bot description (§11). Phase 2: carries the full character
 * recipe (Maia temperature / Stockfish error model / Lab overrides) so one
 * game screen can be driven entirely by this profile (§6).
 */
export interface BotProfile {
  id: string;
  name: string;
  engine: "stockfish" | "maia";
  elo: number;
  limits: GoLimits;
  /** Two-letter monogram for the avatar tile. */
  avatar?: string;
  /** Avatar tile accent color (hex). */
  color?: string;
  /** One-line personality shown on the character card. */
  personality?: string;
  /** Maia sampling temperature (0 = argmax). Maia bots only. */
  temperature?: number;
  /** Stockfish "Contempt" UCI option (0–100). Stockfish bots only. */
  contempt?: number;
  /** Stockfish bots only: inject organic errors via errorModel.ts (§3). */
  errorModel?: boolean;
  /** Human-feel reply delay range in ms; randomized within (§4.2). */
  delayMinMs?: number;
  delayMaxMs?: number;
  /** Play faster (×0.5 delay) when |eval| > 3 in the bot's favor (§4.2). */
  speedsUpWhenWinning?: boolean;
  /**
   * Roster characters: from char_config.CanResign.
   * false → never call the resign model for this bot.
   * undefined (Pure / custom Lab) → fall back to GAME.rules.botCanResign only.
   */
  canResign?: boolean;
  /** Full Lab recipe; present only for user-built bots (§5). */
  lab?: LabRecipe;
  /** Visually marked "Custom" on the Characters tab (§5). */
  custom?: boolean;
}

export interface GoLimits {
  depth?: number;
  movetimeMs?: number;
  nodes?: number;
}

/** Custom Lab recipe (§5). Every knob the user can turn on a self-built bot. */
export interface LabRecipe {
  engine: "maia" | "stockfish";
  /** Maia: 1100–1900. Stockfish: 1320–3190. */
  strength: number;
  /** Stockfish only: base error chance per move, 0–25 (%). */
  errorFrequencyPct: number;
  /** Stockfish only: centipawn cap of injected errors, 30–600. */
  errorSizeCp: number;
  /** Stockfish only: refutation-depth gate on injected errors. */
  onlyHardToSee: boolean;
  /** Stockfish only: Contempt 0–100. */
  contempt: number;
  /** Both engines, 0–1: Maia → temperature; Stockfish → MultiPV-3 randomization. */
  variety: number;
  speedsUpWhenWinning: boolean;
  tilts: boolean;
  /** Double the variety for moves 1–10. */
  openingVariety: boolean;
}

export interface TimeControl {
  id: string;
  label: string;
  /** Base time per side in ms; null = no clock. */
  baseMs: number | null;
  incMs: number;
}

export type ColorChoice = "white" | "black" | "random";

export interface GameSetup {
  /** Character id, "custom:<id>", "pure-maia", or "pure-stockfish". */
  botId: string;
  /** Pure-tab / lab strength selection backing the chosen botId. */
  pureEngine?: "maia" | "stockfish";
  pureMaiaElo?: number;
  pureMaiaTemperature?: number;
  pureStockfishElo?: number;
  /** Lab recipe when botId refers to an unsaved "Test this bot" configuration. */
  testLab?: LabRecipe;
  timeControl: TimeControl;
  colorChoice: ColorChoice;
  /** @deprecated v1 saves carried the elo directly; kept for migration. */
  elo?: number;
}

export type MaiaDeviceSetting = "auto" | "cuda" | "cpu";

export interface Settings {
  boardTheme: string;
  pieceSet: string;
  sounds: {
    volume: number; // 0..1
    muted: boolean;
    toggles: {
      move: boolean;
      capture: boolean;
      check: boolean;
      castle: boolean;
      gameEnd: boolean;
      lowTime: boolean;
    };
  };
  behavior: {
    legalDots: boolean;
    lastMoveHighlight: boolean;
    checkHighlight: boolean;
    coordinates: boolean;
    boardAnimation: boolean;
    evalBar: boolean;
    autoQueen: boolean; // reserved for future (picker is default)
    /** Show the live backend diagnostics panel next to the board. */
    debugMode: boolean;
  };
  /** Settings → Engine: Maia execution-provider override (§2.2). */
  maiaDevice: MaiaDeviceSetting;
  lastSetup: {
    /** @deprecated Phase 1 elo slider value; now lives in pure.stockfishElo. */
    elo: number;
    timeControlId: string;
    customMinutes: number;
    customIncrement: number;
    colorChoice: ColorChoice;
    /** Last-used selections, per Play tab (§6). */
    tab: "characters" | "custom" | "pure";
    characterBotId: string;
    customBotId: string | null;
    pure: {
      engine: "maia" | "stockfish";
      maiaElo: number;
      maiaTemperature: number;
      stockfishElo: number;
    };
  };
}

export interface BestMoveEvent {
  engineId: string;
  uci: string;
  ponder?: string;
}

/** Scores are White-relative (normalized in Rust). */
export interface InfoEvent {
  engineId: string;
  depth?: number;
  scoreCp?: number;
  mateIn?: number;
  /** Total positions searched so far (UCI `nodes`). */
  nodes?: number;
  /** Search speed, nodes per second (UCI `nps`). */
  nps?: number;
  pv: string[];
}

export type GameResultReason =
  | "checkmate"
  | "stalemate"
  | "threefold"
  | "insufficient"
  | "fifty-move"
  | "resignation"
  | "timeout"
  | "draw-agreement";

export interface GameResult {
  /** 'w' | 'b' | 'draw' */
  outcome: Color | "draw";
  reason: GameResultReason;
  reasonLabel: string;
  /** Phase 4: bot's personality line (e.g. on resignation), shown under the reason. */
  flavor?: string;
}

/** How a move entered the game (§5 animation needs this). */
export type MoveSource = "drag" | "click" | "engine" | "premove" | "takeback" | "navigation";

export interface MoveRecord {
  san: string;
  uci: string;
  fen: string;
  color: Color;
  source: MoveSource;
}

export interface Premove {
  from: Square;
  to: Square;
}

export interface PieceOnSquare {
  square: Square;
  type: PieceSymbol;
  color: Color;
}

/** Serialized unfinished game for current_game.json (§9). */
export interface SavedGame {
  version: 1;
  bot: BotProfile;
  userColor: Color;
  setup: GameSetup;
  moves: MoveRecord[];
  clocks: { w: number; b: number; incMs: number; enabled: boolean };
  savedAt: string;
}

export interface HistoryEntry {
  date: string;
  /** §7: bot identity. Legacy entries are migrated to "stockfish-custom". */
  botId: string;
  botElo: number;
  botName: string;
  timeControl: string;
  userColor: Color;
  result: "1-0" | "0-1" | "1/2-1/2";
  reason: string;
  pgn: string;
}

/** §7: per-bot record vs the user, persisted in stats.json. */
export interface BotStats {
  wins: number;
  draws: number;
  losses: number;
  /** ISO date of the last finished game vs this bot; null if never played. */
  lastPlayed: string | null;
  /** Consecutive games vs this bot without a loss (W or D keeps it alive). */
  unbeatenStreak: number;
}

/** §5: a saved Custom Lab bot, persisted in custom_bots.json (cap 20). */
export interface CustomBot {
  id: string;
  name: string;
  recipe: LabRecipe;
  createdAt: string;
}

export interface EngineVerifyResult {
  ok: boolean;
  path: string;
  engineName?: string;
  error?: string;
}
