import { Chess, type Color, type Square } from "chess.js";
import { create } from "zustand";
import {
  ANALYSIS_DEPTH,
  DRAW_ACCEPT_DEAD_CP,
  DRAW_ACCEPT_LOSING_CP,
  DRAW_ACCEPT_MIN_MOVE,
  LOW_TIME_WARNING_MS,
  PREMOVE_CLOCK_COST_MS,
  PURE_MAIA_ID,
  PURE_STOCKFISH_ID,
  botReplyDelayMs,
  eloLabel,
  limitsForElo,
} from "../constants";
import { characterToBotProfile, getCharacter } from "../lib/characters";
import { labBotProfile, loadCustomBots } from "../lib/customBots";
import { reportDebug, useDebugStore } from "../lib/debug";
import {
  UciMoveProposer,
  engineGo,
  engineGoMultiPv,
  engineSetOption,
  engineSpawn,
  engineStop,
  onEngineInfo,
} from "../lib/engine";
import { GAME } from "../config/gameConfig";
import { updateTilt, type TiltState } from "../lib/errorModel";
import { appendJsonArray, deleteFile, writeJson } from "../lib/persistence";
import { loadPremoveModel, pickPremoveCandidate, predictInstantP, recaptureAvailable } from "../lib/premoveModel";
import { proposeMaiaMove, proposeStockfishMove } from "../lib/proposers";
import { loadResignModel, predictResignP, resignFlavorFor } from "../lib/resignModel";
import {
  decideThinkTime,
  eloBracket,
  extractPositionFeatures,
  hasMateInOne,
  logThinkTime,
  refreshTimeModelPresence,
  samplePaceFactor,
  sampleThinkSecondsOrNull,
  timeModelActiveVersionCached,
  timeModelPresentCached,
  OPENING_FLAG_GUARD_MOVES,
  type ThinkLogEntry,
} from "../lib/timeModel";
import { playSound } from "../lib/sounds";
import { recordResult } from "../lib/stats";
import { recordUserGame } from "../lib/userRating";
import type {
  BotProfile,
  GameResult,
  GameSetup,
  HistoryEntry,
  MoveRecord,
  MoveSource,
  Premove,
  SavedGame,
} from "../types";
import { useSettingsStore } from "./settingsStore";

/* ── Non-reactive module state ───────────────────────────────────────── */

/** chess.js is the single source of truth for game state (§2). */
let chess = new Chess();
/** Play-engine proposer; null for Maia bots, which need no play engine (§6). */
let proposer: UciMoveProposer | null = null;

/** Truth-pass instrumentation: stable id of the current game, regenerated at
 * every game start (used by the v2 think-log schema). */
let currentGameId = "";
function newGameId(): string {
  currentGameId = `g-${Date.now().toString(36)}-${Math.floor(Math.random() * 1e6).toString(36)}`;
  return currentGameId;
}
let analysisEngineId: string | null = null;
let botGen = 0; // increment to cancel a pending bot reply
let analysisGen = 0; // increment to cancel stale analysis
let analysisFen: string | null = null; // fen the analysis engine is looking at
let clockTimer: ReturnType<typeof setInterval> | null = null;
let infoListenerReady = false;
/** Whether the current play engine has a non-default Contempt set (§5). */
let contemptApplied = false;
/** §3.4 tilt: active window after a big self-inflicted eval loss. */
let tiltState: TiltState = { tiltActive: false, movesRemaining: 0 };
/** Phase 3: this game's latent pace factor for the time model (1 = neutral).
 * Re-drawn per game in startGame so each game has its own clock "style". */
let gamePaceFactor = 1;
/** §3.4 tilt: awaiting the analysis eval of the bot's last played move. */
let pendingTiltCheck: { fen: string; preMoveEvalBotCp: number } | null = null;
/**
 * Phase 4: monotone counter bumped on every eval-cache write. Lets
 * awaitCurrentEvals tell a FRESH eval (arrived after the user's move) apart
 * from an older cached entry at the same FEN.
 */
let evalWriteCount = 0;
/**
 * Phase 4: bot premove computed during the user's turn (low-time games).
 * gen-scoped via the botGen idiom; consumed (or discarded) in attemptMove.
 */
interface BotPremove {
  /** Predicted user move (MultiPV-1 for the side to move). */
  u1Uci: string;
  /** Bot's reply from the reply search's top-3. */
  b1Uci: string;
  /** Bot-relative cost of b1 vs the best reply, in cp. */
  costCp: number;
  gen: number;
}
let botPremove: BotPremove | null = null;

const START_FEN = new Chess().fen();
const sleep = (ms: number) => new Promise((r) => setTimeout(r, ms));

export interface EvalInfo {
  scoreCp: number | null;
  mateIn: number | null;
  depth: number;
}

interface GameStore {
  phase: "idle" | "playing" | "over";
  bot: BotProfile | null;
  userColor: Color;
  setup: GameSetup | null;
  moves: MoveRecord[];
  /** null = live position; otherwise index into position list for review. */
  viewPly: number | null;
  clocks: { w: number; b: number; incMs: number; enabled: boolean };
  premove: Premove | null;
  result: GameResult | null;
  botThinking: boolean;
  drawDeclinedAtPly: number | null;
  /** Cached evals keyed by FEN (White-relative), fed by the analysis engine. */
  evals: Record<string, EvalInfo>;
  toast: { id: number; message: string } | null;
  enginesReady: boolean;
  /** Bump on every applied move so the Board can animate. */
  lastMoveUci: string | null;
  /** Incremented per game; the Board remounts on change (clean piece tracking). */
  gameId: number;

  initEngines: () => Promise<void>;
  startGame: (setup: GameSetup) => Promise<void>;
  resumeGame: (saved: SavedGame) => Promise<void>;
  attemptMove: (from: Square, to: Square, promotion?: string, source?: MoveSource) => boolean;
  setPremove: (premove: Premove | null) => void;
  takeback: () => void;
  offerDraw: () => void;
  resign: () => void;
  rematch: () => void;
  exitToSetup: () => void;
  setViewPly: (ply: number | null) => void;
  showToast: (message: string) => void;
  dismissToast: () => void;
}

/**
 * Resolve a GameSetup to the BotProfile that drives the game screen (§6).
 * Throws on unknown bot ids — callers show a toast and abort the game start.
 */
export async function resolveBotProfile(setup: GameSetup): Promise<BotProfile> {
  // Pure Stockfish — and legacy Phase 1 setups, which carry no botId (§9).
  if (!setup.botId || setup.botId === PURE_STOCKFISH_ID) {
    const elo =
      setup.pureStockfishElo ??
      setup.elo ??
      useSettingsStore.getState().settings.lastSetup.pure.stockfishElo;
    // Phase 1 profile shape, byte-identical: none of the Phase 2 fields
    // (delay fallback, no error model, no speed-up, no contempt).
    return { id: PURE_STOCKFISH_ID, name: eloLabel(elo), engine: "stockfish", elo, limits: limitsForElo(elo) };
  }
  if (setup.botId === PURE_MAIA_ID) {
    const elo = setup.pureMaiaElo ?? useSettingsStore.getState().settings.lastSetup.pure.maiaElo;
    return {
      id: PURE_MAIA_ID,
      name: `Maia ${elo}`,
      engine: "maia",
      elo,
      temperature: setup.pureMaiaTemperature ?? 0,
      limits: {},
    };
  }
  // Unsaved "Test this bot" configuration straight from the Lab (§5).
  if (setup.botId === "lab-test") {
    if (!setup.testLab) throw new Error("lab-test setup without a testLab recipe");
    return labBotProfile("Test Bot", setup.testLab, "lab-test", false);
  }
  if (setup.botId.startsWith("custom:")) {
    const id = setup.botId.slice("custom:".length);
    const bot = (await loadCustomBots()).find((b) => b.id === id);
    if (!bot) throw new Error(`unknown custom bot: ${id}`);
    return labBotProfile(bot.name, bot.recipe, bot.id, true);
  }
  const def = getCharacter(setup.botId);
  if (!def) throw new Error(`unknown bot id: ${setup.botId}`);
  return characterToBotProfile(def);
}

/** The UciMoveProposer keeps its engine id private; the error model's
 * MultiPV searches need it, so recover the runtime field via a single cast. */
function playEngineId(): string {
  return (proposer as unknown as { engineId?: string } | null)?.engineId ?? "play";
}

/** White-relative cp from an eval-cache entry (mate mapped to ±100 000). */
function whiteCpOf(ev: EvalInfo | undefined): number | null {
  if (!ev) return null;
  return ev.mateIn != null ? ev.mateIn * 100_000 : ev.scoreCp;
}

const clampCp = (v: number, lo: number, hi: number) => Math.min(hi, Math.max(lo, v));

/** Phase 4: eval features shared by the v2 time model and the resign model. */
export interface CurrentEvalFeatures {
  /** White-relative eval of the live position, clamped ±1000. */
  evalCpNormalized: number;
  /** evalCur − evalPrev (White-relative), clamped ±2000. */
  evalSwingCp: number;
}

const EVAL_WAIT_TIMEOUT_MS = 1500;
const EVAL_WAIT_POLL_MS = 50;

/**
 * Phase 4: wait for a FRESH analysis eval of the live position (the state
 * right after the user's move) plus the cached eval of the position before
 * it. "Fresh" means the eval-cache entry was written after this call started
 * — an older entry at the same FEN is never accepted, and an entry for any
 * other FEN is ignored. The previous ply's eval should already be cached
 * from the user's own think. Returns null when either is missing after the
 * wait (eval bar off, analysis engine absent, engine too slow) — callers
 * silently fall back to v1 / play-on behavior.
 */
async function awaitCurrentEvals(): Promise<CurrentEvalFeatures | null> {
  const s0 = useGameStore.getState();
  if (s0.phase !== "playing" || s0.viewPly !== null) return null;
  analyzeDisplayed(); // ensure the live FEN has actually been requested
  const curFen = currentFen();
  const prevFen = positions(s0.moves).at(-2) ?? null;
  const baseline = evalWriteCount;
  const deadline = Date.now() + EVAL_WAIT_TIMEOUT_MS;
  while (Date.now() < deadline) {
    const s = useGameStore.getState();
    if (s.phase !== "playing") return null;
    const evalCur = whiteCpOf(s.evals[curFen]);
    const evalPrev = prevFen ? whiteCpOf(s.evals[prevFen]) : null;
    if (evalCur !== null && evalPrev !== null && evalWriteCount > baseline) {
      return {
        evalCpNormalized: clampCp(evalCur, -1000, 1000),
        evalSwingCp: clampCp(evalCur - evalPrev, -2000, 2000),
      };
    }
    await sleep(EVAL_WAIT_POLL_MS);
  }
  return null;
}

/** §3.4: only Stockfish error-model bots tilt. Lab bots only when the
 * "Tilts" toggle is on; roster Stockfish characters always (no lab recipe). */
function botUsesTilt(bot: BotProfile): boolean {
  if (bot.engine !== "stockfish" || !bot.errorModel) return false;
  return bot.lab ? bot.lab.tilts : true;
}

function resetTilt(): void {
  tiltState = { tiltActive: false, movesRemaining: 0 };
  pendingTiltCheck = null;
}

/**
 * §3.4 tilt hook, called where the analysis engine delivers an eval into the
 * cache: when the eval belongs to the position right after the bot's last
 * played move, measure the move's eval loss (bot-relative) and feed
 * updateTilt — exactly one updateTilt call per bot move (the botTurn-start
 * fallback below covers the cases where analysis never delivers).
 */
function onAnalysisEval(fen: string, whiteCp: number | null): void {
  if (!pendingTiltCheck || pendingTiltCheck.fen !== fen || whiteCp === null) return;
  const s = useGameStore.getState();
  if (!s.bot || !botUsesTilt(s.bot)) {
    pendingTiltCheck = null;
    return;
  }
  const botColor: Color = s.userColor === "w" ? "b" : "w";
  const postBotCp = botColor === "w" ? whiteCp : -whiteCp;
  const loss = pendingTiltCheck.preMoveEvalBotCp - postBotCp;
  tiltState = updateTilt(loss, tiltState.movesRemaining);
  pendingTiltCheck = null;
}

/** §4.2 human-feel delay: per-bot range, else the Phase 1 elo fallback;
 * ×0.5 when the bot is winning by more than +3 (bot-perspective). */
function botDelay(bot: BotProfile, fen: string, botColor: Color): BotTiming {
  let delay =
    bot.delayMinMs != null
      ? bot.delayMinMs + Math.random() * Math.max(0, (bot.delayMaxMs ?? bot.delayMinMs) - bot.delayMinMs)
      : botReplyDelayMs(bot.elo); // Phase 1 fallback
  let speedUpApplied = false;
  // Undefined speedsUpWhenWinning = no speed-up (keeps Pure Stockfish
  // Phase-1-identical).
  if (bot.speedsUpWhenWinning === true) {
    const whiteCp = whiteCpOf(useGameStore.getState().evals[fen]);
    if (whiteCp !== null) {
      const botCp = botColor === "w" ? whiteCp : -whiteCp;
      if (botCp > 300) {
        delay *= 0.5;
        speedUpApplied = true;
      }
    }
  }
  return { delayMs: delay, speedUpApplied, path: "fallback" as const };
}

/**
 * Pure-mode detection (§6 / Phase 3): Pure Maia, Pure Stockfish, and legacy
 * Phase 1 profiles (resumed saves carry no Phase 2 fields at all). Pure bots
 * keep the scripted Phase 2 delay path — the learned time model never runs
 * for them. Characters always carry delayMinMs; Lab bots always carry lab.
 */
function isPureProfile(bot: BotProfile): boolean {
  if (bot.id === PURE_MAIA_ID || bot.id === PURE_STOCKFISH_ID) return true;
  return bot.engine === "stockfish" && bot.delayMinMs == null && !bot.errorModel && !bot.lab;
}

/**
 * Engine safety cap (Phase 3): the play engine's thinking is hard-capped at
 * min(normal tier limit, remaining clock − 0.5s) so the ENGINE can never
 * cause a flag — flags come only from the time model. Depth-tier bots
 * (>2600) additionally get movetimeMs = remaining − 0.5s. Applies to Pure
 * Stockfish too (its proposal semantics are otherwise untouched).
 */
function capEngineLimitsForClock(bot: BotProfile, remainingMs: number | null): BotProfile {
  if (bot.engine !== "stockfish" || remainingMs === null) return bot;
  const capMs = Math.max(remainingMs - 500, 50);
  const movetimeMs = Math.min(bot.limits.movetimeMs ?? Infinity, capMs);
  if (movetimeMs === bot.limits.movetimeMs) return bot;
  return { ...bot, limits: { ...bot.limits, movetimeMs } };
}

interface BotTiming {
  delayMs: number;
  speedUpApplied: boolean;
  /** Truth-pass instrumentation: which delivery path this timing came from. */
  path: "instant" | "sample" | "fallback";
  /** The think-log entry for THIS decision. Written by the CALLER (botTurn)
   * only after the supersede check passes and the move is validated — never
   * inside botTiming, which can belong to a superseded duplicate turn (the
   * phantom-instant logging bug). */
  log?: ThinkLogEntry;
}

/**
 * Phase 3 bot timing: for non-Pure bots with a clock and the time model
 * installed, sample the learned think time; otherwise the scripted Phase 2
 * delay. The model path is fully overlapped with the engine proposal by the
 * caller, and every fallback is silent (debug log only) so behavior without
 * the model is bit-identical to Phase 2.
 *
 * Phase 4 additions:
 *  - Instant moves: before the time model is consulted, the instant-move
 *    model (premoveModel.ts) may short-circuit this move to a 100–300ms
 *    reply — no sample, no pace factor.
 *  - Time model v2: when the v2 artifact is active and `evalFeatures` holds
 *    fresh evals (awaitCurrentEvals, shared with the resignation check),
 *    both eval fields go into the sample ctx; otherwise the v1 ctx is sent
 *    exactly as before.
 */
async function botTiming(
  bot: BotProfile,
  fen: string,
  botColor: Color,
  evalFeatures: CurrentEvalFeatures | null,
  opts?: { forbidInstant?: boolean },
): Promise<BotTiming> {
  const fallback = (): BotTiming => botDelay(bot, fen, botColor);
  if (isPureProfile(bot)) return fallback();
  const s = useGameStore.getState();
  // The model is trained on clocked games; no clock → scripted delay.
  const baseMs = s.setup?.timeControl.baseMs;
  if (!s.clocks.enabled || baseMs == null) return fallback();

  const clockRemainingMs = s.clocks[botColor];
  const moveNumber = Math.floor(chess.history().length / 2) + 1;
  const bracket = eloBracket(bot.elo);

  // Phase 4: instant-move roll, BEFORE the time model is consulted.
  // Truth-pass pipeline-order rule: skipped when the caller flagged the move
  // as an INJECTED error (forbidInstant) — calculated mistakes must arrive
  // with a sampled think, never instantly.
  const premoveModel = await loadPremoveModel();
  const instantP = opts?.forbidInstant
    ? 0
    : predictInstantP(premoveModel, {
        botElo: bot.elo,
        clockRemainingS: clockRemainingMs / 1000,
        incrementS: s.clocks.incMs / 1000,
        moveNumber,
        legalMoves: chess.moves().length,
        inCheck: chess.inCheck(),
        recaptureAvailable: recaptureAvailable(chess),
        initialClockS: baseMs / 1000,
      });
  if (instantP > 0 && Math.random() < instantP) {
    const delayMs = 100 + Math.random() * 200;
    reportDebug({
      category: "timing",
      summary: `${bot.name} instant move (P=${instantP.toFixed(3)})`,
      detail: { bot: bot.id, bracket, moveNumber, delayMs: Math.round(delayMs) },
    });
    return {
      delayMs,
      speedUpApplied: false,
      path: "instant",
      log: {
        ts: new Date().toISOString(),
        botId: bot.id,
        botName: bot.name,
        bracket,
        moveNumber,
        clockBeforeMs: clockRemainingMs,
        sampleMs: delayMs,
        appliedMs: delayMs,
        willFlag: false,
        clampedReason: null,
        kind: "instant",
      },
    };
  }

  // Cached presence, warmed once on first use (startGame also refreshes it).
  if (!timeModelPresentCached() && !(await refreshTimeModelPresence())) return fallback();
  try {
    // Phase 4/v3: eval-aware model generations send both eval fields;
    // anything else is the v1 ctx.
    const active = timeModelActiveVersionCached();
    const evalFields =
      (active === "v2" || active === "v3") && evalFeatures
        ? { evalCpNormalized: evalFeatures.evalCpNormalized, evalSwingCp: evalFeatures.evalSwingCp }
        : null;
    const sampleS = await sampleThinkSecondsOrNull({
      bracket,
      initialClockS: baseMs / 1000,
      clockRemainingS: clockRemainingMs / 1000,
      incrementS: s.clocks.incMs / 1000,
      moveNumber,
      ...extractPositionFeatures(chess),
      paceFactor: gamePaceFactor,
      ...(evalFields ?? {}),
    });
    if (sampleS === null) {
      reportDebug({
        category: "timing",
        summary: "Time model sample failed — scripted delay",
        detail: { bot: bot.id },
      });
      return fallback();
    }
    // Mate-in-1 probe only runs when the sample would flag past the opening.
    const sampleMs = sampleS * 1000;
    const mateInOne =
      sampleMs > clockRemainingMs && moveNumber > OPENING_FLAG_GUARD_MOVES
        ? hasMateInOne(chess)
        : false;
    const decision = decideThinkTime({ sampleS, clockRemainingMs, moveNumber, mateInOne });
    const modelLabel = evalFields ? "time model v2" : "time model v1 (eval unavailable)";
    reportDebug({
      category: "timing",
      summary: decision.willFlag
        ? `${bot.name} will flag (sampled ${Math.round(decision.sampleMs)}ms)`
        : `${bot.name} thinks ${Math.round(decision.appliedMs)}ms (${modelLabel})`,
      detail: {
        bot: bot.id,
        bracket,
        moveNumber,
        clockRemainingMs,
        sampleMs: Math.round(decision.sampleMs),
        appliedMs: Math.round(decision.appliedMs),
        willFlag: decision.willFlag,
        clampedReason: decision.clampedReason,
        model: modelLabel,
      },
    });
    return {
      delayMs: decision.appliedMs,
      speedUpApplied: false,
      path: "sample",
      log: {
        ts: new Date().toISOString(),
        botId: bot.id,
        botName: bot.name,
        bracket,
        moveNumber,
        clockBeforeMs: clockRemainingMs,
        sampleMs: decision.sampleMs,
        appliedMs: decision.appliedMs,
        willFlag: decision.willFlag,
        clampedReason: decision.clampedReason,
      },
    };
  } catch (e) {
    reportDebug({
      category: "timing",
      summary: "Time model error — scripted delay",
      detail: { bot: bot.id, error: String(e) },
    });
    return fallback();
  }
}

/** Debug-panel diagnostics: game-start entry, plus (Maia bots only) a
 * fire-and-forget backend status check so the panel can show the live
 * device (CUDA/CPU), fallback reason and load state. */
function reportGameStart(bot: BotProfile): void {
  newGameId();
  reportDebug({
    category: "system",
    summary: `Game started vs ${bot.name}`,
    detail: {
      botId: bot.id,
      engine: bot.engine,
      elo: bot.elo,
      temperature: bot.temperature ?? null,
      errorModel: bot.errorModel ?? null,
      contempt: bot.contempt ?? null,
    },
  });
  if (bot.engine !== "maia") return;
  void import("../lib/maia")
    .then((m) => m.maiaStatus())
    .then((st) =>
      reportDebug({
        category: "maia",
        summary: st.device ? `Maia running on ${st.device.toUpperCase()}` : `Maia ${st.loadState}`,
        detail: {
          device: st.device,
          deviceSetting: st.deviceSetting,
          fallbackReason: st.fallbackReason,
          loadState: st.loadState,
          modelPresent: st.modelPresent,
          modelSizeBytes: st.modelSizeBytes,
          error: st.error,
        },
      }),
    )
    .catch((e) =>
      reportDebug({ category: "maia", summary: "Maia status check failed", detail: { error: String(e) } }),
    );
}

/** §3.3: hand the analysis engine to the error model's refutation checks. */
async function pauseAnalysis(): Promise<void> {
  analysisGen++; // invalidate in-flight analysis results
  if (analysisEngineId) await engineStop(analysisEngineId).catch(() => {});
}

function resumeAnalysis(): void {
  analysisFen = null; // force a fresh `go` for the displayed position
  analyzeDisplayed();
}

/** Play-engine lifecycle per bot engine type (§6): Stockfish bots get a
 * configured UCI proposer; Maia bots need no play engine at all. */
async function configureEnginesForBot(bot: BotProfile): Promise<void> {
  if (bot.engine === "stockfish") {
    if (!proposer) proposer = await UciMoveProposer.create();
    await proposer.setStrength(bot.elo);
    await proposer.newGame();
    if (bot.contempt != null) {
      await engineSetOption(playEngineId(), "Contempt", String(bot.contempt));
      contemptApplied = true;
    } else if (contemptApplied) {
      // A previous character left Contempt set — restore the default so
      // Pure Stockfish stays the zero-interference path (§6).
      await engineSetOption(playEngineId(), "Contempt", "0");
      contemptApplied = false;
    }
  } else if (proposer) {
    const p = proposer;
    proposer = null;
    await p.dispose().catch(() => {});
  }
}

function currentFen(): string {
  return chess.fen();
}

/** Persist the unfinished game after every move (§9). */
function persistCurrentGame(): void {
  const s = useGameStore.getState();
  if (s.phase === "idle" || !s.bot || !s.setup) return;
  const saved: SavedGame = {
    version: 1,
    bot: s.bot,
    userColor: s.userColor,
    setup: s.setup,
    moves: s.moves,
    clocks: s.clocks,
    savedAt: new Date().toISOString(),
  };
  void writeJson("current_game.json", saved);
}

/** Play the right move sound for a just-applied move. */
function playMoveSound(move: { san: string; captured?: string; flags: string }): void {
  const toggles = useSettingsStore.getState().settings.sounds.toggles;
  const isCastle = move.flags.includes("k") || move.flags.includes("q");
  const isCheck = chess.inCheck();
  if (isCheck && toggles.check) playSound("check");
  else if (isCastle && toggles.castle) playSound("castle");
  else if (move.captured && toggles.capture) playSound("capture");
  else if (toggles.move) playSound("move");
}

/** Analysis engine lifecycle (§3): only search when a game is live, the eval
 * bar is enabled, and the displayed position changed. */
function analyzeDisplayed(): void {
  const s = useGameStore.getState();
  const evalBarOn = useSettingsStore.getState().settings.behavior.evalBar;
  if (!analysisEngineId || s.phase !== "playing" || !evalBarOn) return;
  const fen = s.viewPly === null ? currentFen() : positions(s.moves)[s.viewPly];
  if (fen === analysisFen) return;
  analysisFen = fen;
  const my = ++analysisGen;
  const engineId = analysisEngineId;
  void (async () => {
    try {
      await engineStop(engineId);
      if (my !== analysisGen) return;
      await engineGo(engineId, fen, { depth: ANALYSIS_DEPTH });
    } catch {
      // engine gone or superseded; ignore
    }
  })();
}

function stopAnalysis(): void {
  analysisGen++;
  analysisFen = null;
  if (analysisEngineId) void engineStop(analysisEngineId).catch(() => {});
}

function startClock(): void {
  stopClock();
  clockTimer = setInterval(() => {
    const s = useGameStore.getState();
    if (s.phase !== "playing" || !s.clocks.enabled) return;
    const turn = chess.turn();
    const next = { ...s.clocks, [turn]: s.clocks[turn] - 100 };
    // Low-time warning for the user (§6).
    const userClock = next[s.userColor];
    const toggles = useSettingsStore.getState().settings.sounds.toggles;
    if (userClock <= LOW_TIME_WARNING_MS && userClock + 100 > LOW_TIME_WARNING_MS && toggles.lowTime) {
      playSound("lowTime");
    }
    useGameStore.setState({ clocks: next });
    if (next[turn] <= 0) {
      endGame({
        outcome: turn === "w" ? "b" : "w",
        reason: "timeout",
        reasonLabel: turn === s.userColor ? "Lost on time" : "Won on time",
      });
    }
  }, 100);
}

function stopClock(): void {
  if (clockTimer) clearInterval(clockTimer);
  clockTimer = null;
}

/** Terminal bookkeeping: sound, PGN/history, cleanup (§6, §9). */
function endGame(result: GameResult): void {
  const s = useGameStore.getState();
  if (s.phase !== "playing") return;
  botGen++; // cancel any pending bot reply
  if (proposer?.stop) void proposer.stop().catch(() => {});
  stopAnalysis();
  stopClock();

  const toggles = useSettingsStore.getState().settings.sounds.toggles;
  if (toggles.gameEnd) {
    if (result.reason === "checkmate") playSound("checkmate");
    else if (result.outcome === "draw") playSound("gameEndDraw");
    else playSound(result.outcome === s.userColor ? "gameEndWin" : "gameEndLoss");
  }

  useGameStore.setState({ phase: "over", result, botThinking: false, premove: null });

  // Record history + clear the resume file.
  if (s.setup && s.bot) {
    const pgnResult = result.outcome === "draw" ? "1/2-1/2" : result.outcome === "w" ? "1-0" : "0-1";
    chess.header("Event", "Boardroom Casual Game", "Site", "Boardroom", "Date", new Date().toISOString().slice(0, 10).replaceAll("-", "."), "White", s.userColor === "w" ? "You" : `${s.bot.name} (${s.bot.elo})`, "Black", s.userColor === "b" ? "You" : `${s.bot.name} (${s.bot.elo})`, "Result", pgnResult);
    const entry: HistoryEntry = {
      date: new Date().toISOString(),
      botId: s.bot.id,
      botElo: s.bot.elo,
      botName: s.bot.name,
      timeControl: s.setup.timeControl.label,
      userColor: s.userColor,
      result: pgnResult as HistoryEntry["result"],
      reason: result.reasonLabel,
      pgn: chess.pgn(),
    };
    void appendJsonArray("history.json", entry);
    // §7: per-bot stats, from the USER's perspective. Fire-and-forget —
    // stats persistence must never block the UI.
    const userOutcome = result.outcome === "draw" ? "draw" : result.outcome === s.userColor ? "win" : "loss";
    recordResult(s.bot.id, userOutcome).catch((e) => console.warn("[stats] failed to record result", e));
    // User-strength estimate: only anchor bots move it (Lab bots are a no-op
    // inside recordUserGame). Same fire-and-forget pattern as stats.
    recordUserGame(s.bot, userOutcome).catch((e) => console.warn("[userRating] failed to record game", e));
  }
  void deleteFile("current_game.json");
}

/** Apply a move already validated by chess.js and run all post-move flow. */
function applyValidatedMove(record: MoveRecord, san: string, verboseMove: { captured?: string; flags: string; san: string }): void {
  const s = useGameStore.getState();
  // Increment for the side that just moved.
  const mover = record.color;
  const clocks = s.clocks.enabled
    ? { ...s.clocks, [mover]: s.clocks[mover] + s.clocks.incMs }
    : s.clocks;
  useGameStore.setState({
    moves: [...s.moves, record],
    clocks,
    lastMoveUci: record.uci,
    viewPly: null, // snap back to live on any new move
  });
  playMoveSound({ san, captured: verboseMove.captured, flags: verboseMove.flags });
  persistCurrentGame();
  checkTerminal();
}

/** Detect game end via chess.js and produce the result. */
function checkTerminal(): boolean {
  const s = useGameStore.getState();
  if (s.phase !== "playing") return true;
  if (!chess.isGameOver()) {
    analyzeDisplayed();
    return false;
  }
  if (chess.isCheckmate()) {
    const loser = chess.turn();
    endGame({
      outcome: loser === "w" ? "b" : "w",
      reason: "checkmate",
      reasonLabel: "Checkmate",
    });
  } else if (chess.isStalemate()) {
    endGame({ outcome: "draw", reason: "stalemate", reasonLabel: "Draw by stalemate" });
  } else if (chess.isThreefoldRepetition()) {
    endGame({ outcome: "draw", reason: "threefold", reasonLabel: "Draw by threefold repetition" });
  } else if (chess.isInsufficientMaterial()) {
    endGame({ outcome: "draw", reason: "insufficient", reasonLabel: "Draw by insufficient material" });
  } else {
    endGame({ outcome: "draw", reason: "fifty-move", reasonLabel: "Draw by fifty-move rule" });
  }
  return true;
}

/* ── Phase 4: bot resignation ────────────────────────────────────────── */

/** Bots never resign before a minimum full-move number.
 * Global gate: GAME.rules.botCanResign (gameConfig.ts).
 * Per-character gate: char_config.CanResign (live lookup — not only the
 * BotProfile snapshot from game start, so config edits apply next move). */

/**
 * Whether this bot is allowed to resign.
 * Roster characters: only if char_config.CanResign === true (false is hard off).
 * Non-roster (Pure / Lab): bot.canResign !== false (legacy default allow).
 */
function botAllowsResign(bot: BotProfile): boolean {
  const roster = getCharacter(bot.id);
  if (roster) return roster.CanResign === true;
  if (bot.canResign === false) return false;
  return true;
}

/**
 * Resignation check (non-Pure bots only, called before the engine proposal
 * with the shared fresh evals). Hard gates: move number, consideration
 * threshold, The Machine exemption, and — by construction — fresh analysis
 * evals only (no evals → play on, no exceptions). The model's own floor
 * (deficit < 200 → P = 0) lives in predictResignP. Returns true when the
 * bot resigned and the game ended.
 */
async function maybeResign(
  bot: BotProfile,
  botColor: Color,
  evalFeatures: CurrentEvalFeatures,
): Promise<boolean> {
  // Hard kill: never load/run the resign network if config says no.
  if (!GAME.rules.botCanResign || !botAllowsResign(bot)) return false;

  const s = useGameStore.getState();
  const botRelCp = botColor === "w" ? evalFeatures.evalCpNormalized : -evalFeatures.evalCpNormalized;
  const deficitCp = -botRelCp;
  const model = await loadResignModel();
  if (!model || deficitCp <= model.consider_threshold_cp) return false;
  const p = predictResignP(model, {
    deficitCp,
    moveNumber: chess.moveNumber(),
    clockRemainingS: s.clocks.enabled ? s.clocks[botColor] / 1000 : null,
    botElo: bot.elo,
  });
  if (p <= 0 || Math.random() >= p) return false;
  reportDebug({
    category: "timing",
    summary: `${bot.name} resigns (deficit ${Math.round(deficitCp)}cp, P=${p.toFixed(3)})`,
    detail: { bot: bot.id, deficitCp: Math.round(deficitCp), moveNumber: chess.moveNumber() },
  });
  useGameStore.setState({ botThinking: false });
  endGame({
    outcome: s.userColor,
    reason: "resignation",
    reasonLabel: "Bot resigned",
    flavor: resignFlavorFor(bot.id),
  });
  return true;
}

/* ── Phase 4: bot premoves (true premoves, computed on the user's turn) ── */

/** Compute a premove only when the bot's clock dropped below this. */
const PREMOVE_TRIGGER_MS = 10_000;
/** Flag safety: never compute/execute a premove at or below this remainder. */
const PREMOVE_MIN_REMAINING_MS = 400;
const PREMOVE_SEARCH_DEPTH = 8;
/** Accept only premove replies within this bot-relative cost of the best. */
const PREMOVE_MAX_COST_CP = 50;

/**
 * After the bot's move lands and the turn passes to the user: when the game
 * is clocked and the bot is low on time, predict the user's move (MultiPV-1)
 * and pre-compute the reply. Spec deviation: the spec asks for the play
 * engine, but Maia bots have none — the analysis engine substitutes there.
 * Result lands in module state, gen-scoped; attemptMove consumes it.
 */
function maybeComputeBotPremove(bot: BotProfile, botColor: Color, gen: number): void {
  botPremove = null;
  const s = useGameStore.getState();
  if (s.phase !== "playing" || chess.turn() !== s.userColor) return;
  if (isPureProfile(bot) || !s.clocks.enabled) return;
  const remaining = s.clocks[botColor];
  if (remaining >= PREMOVE_TRIGGER_MS || remaining <= PREMOVE_MIN_REMAINING_MS) return;
  const engineId = proposer ? playEngineId() : analysisEngineId;
  if (!engineId) return;
  const fen = currentFen();
  void (async () => {
    try {
      // 1) Predict the user's move: MultiPV-3 on the live position, take #1.
      const userSearch = await engineGoMultiPv(engineId, fen, { depth: PREMOVE_SEARCH_DEPTH }, 3);
      if (gen !== botGen) return;
      const u1Uci = userSearch.lines[0]?.uci;
      if (!u1Uci) return;
      // 2) Push u1 on a clone, then MultiPV-3 the reply for the bot.
      const clone = new Chess(fen);
      try {
        clone.move({ from: u1Uci.slice(0, 2), to: u1Uci.slice(2, 4), promotion: u1Uci[4] });
      } catch {
        return;
      }
      const replySearch = await engineGoMultiPv(engineId, clone.fen(), { depth: PREMOVE_SEARCH_DEPTH }, 3);
      if (gen !== botGen) return;
      const candidate = pickPremoveCandidate(replySearch.lines, botColor);
      if (!candidate) return;
      botPremove = { u1Uci, b1Uci: candidate.b1Uci, costCp: candidate.costCp, gen };
      reportDebug({
        category: "timing",
        summary: `Bot premove armed: ${u1Uci} → ${candidate.b1Uci} (cost ${Math.round(candidate.costCp)}cp)`,
        detail: { bot: bot.id, u1: u1Uci, b1: candidate.b1Uci, costCp: Math.round(candidate.costCp) },
      });
    } catch {
      // engine busy or gone — simply no premove this turn
    }
  })();
}

/**
 * Consume the cached premove when the user's move lands. Accepts only when
 * the user played the predicted u1, b1 is still legal and cheap (≤ 50cp),
 * and the bot's clock can afford the ≤300ms execution delay. Any mismatch →
 * discard and let botTurn proceed normally. Returns true when the premove
 * was taken (the reply lands after a uniform 100–300ms delay).
 */
function tryPlayBotPremove(userUci: string): boolean {
  const pre = botPremove;
  botPremove = null; // consumed either way
  if (!pre || pre.gen !== botGen || pre.u1Uci !== userUci || pre.costCp > PREMOVE_MAX_COST_CP) return false;
  const s = useGameStore.getState();
  if (s.phase !== "playing" || !s.bot) return false;
  const bot = s.bot;
  const botColor: Color = s.userColor === "w" ? "b" : "w";
  // Flag safety: a premove never costs more than 300ms.
  if (s.clocks.enabled && s.clocks[botColor] < PREMOVE_MIN_REMAINING_MS) return false;
  const from = pre.b1Uci.slice(0, 2) as Square;
  const to = pre.b1Uci.slice(2, 4) as Square;
  const promotion = pre.b1Uci.length > 4 ? pre.b1Uci[4] : undefined;
  try {
    // chess.js validation in the NEW position (§2 rule 1) before committing.
    const test = new Chess(currentFen());
    test.move({ from, to, promotion });
  } catch {
    return false;
  }
  const gen = botGen;
  const moveNumber = Math.floor(chess.history().length / 2) + 1;
  const clockBeforeMs = s.clocks[botColor];
  const delayMs = 100 + Math.random() * 200;
  useGameStore.setState({ botThinking: true });
  void (async () => {
    await sleep(delayMs);
    if (gen !== botGen) return; // superseded (takeback / game end)
    const st = useGameStore.getState();
    if (st.phase !== "playing") return;
    // Re-check the clock at execution time; below 400ms, fall through to the
    // normal bot turn instead (the Phase 3 engine safety cap stays in force).
    if (st.clocks.enabled && st.clocks[botColor] < PREMOVE_MIN_REMAINING_MS) {
      useGameStore.setState({ botThinking: false });
      void botTurn();
      return;
    }
    let mv;
    try {
      mv = chess.move({ from, to, promotion });
    } catch {
      useGameStore.setState({ botThinking: false });
      void botTurn();
      return;
    }
    useGameStore.setState({ botThinking: false });
    applyValidatedMove(
      { san: mv.san, uci: pre.b1Uci, fen: currentFen(), color: mv.color, source: "engine" },
      mv.san,
      mv,
    );
    logThinkTime({
      ts: new Date().toISOString(),
      botId: bot.id,
      botName: bot.name,
      bracket: eloBracket(bot.elo),
      moveNumber,
      clockBeforeMs,
      sampleMs: delayMs,
      appliedMs: delayMs,
      willFlag: false,
      clampedReason: null,
      kind: "premove",
    });
    reportDebug({
      category: "timing",
      summary: `premove: ${mv.san}`,
      detail: { bot: bot.id, u1: pre.u1Uci, costCp: Math.round(pre.costCp), delayMs: Math.round(delayMs) },
    });
    if (checkTerminalAfter()) return;
    // Same post-move flow as a normal bot reply: re-arm a premove for the
    // next user move, then execute a queued user premove if any.
    maybeComputeBotPremove(bot, botColor, gen);
    await executePremoveIfAny();
  })();
  return true;
}

/** Bot reply with human-feel timing (§4): never faster than 300ms. */
async function botTurn(): Promise<void> {
  const s = useGameStore.getState();
  if (s.phase !== "playing" || !s.bot) return;
  if (chess.turn() === s.userColor) return;
  const bot = s.bot;
  if (bot.engine === "stockfish" && !proposer) return; // play engine required
  useGameStore.setState({ botThinking: true });
  const my = ++botGen;
  const fen = currentFen();
  const botColor: Color = s.userColor === "w" ? "b" : "w";

  // §3.4 tilt fallback: resolve the measurement of the bot's PREVIOUS move
  // if the analysis-delivery hook has not already done so (eval bar off,
  // instant premove, …). Exactly one updateTilt call per bot move either way.
  if (botUsesTilt(bot) && pendingTiltCheck) {
    const postWhiteCp = whiteCpOf(useGameStore.getState().evals[pendingTiltCheck.fen]);
    const postBotCp = postWhiteCp === null ? null : botColor === "w" ? postWhiteCp : -postWhiteCp;
    // No post-move eval available → skip the measurement (loss 0), but still
    // decrement the tilt window.
    const loss = postBotCp === null ? 0 : pendingTiltCheck.preMoveEvalBotCp - postBotCp;
    tiltState = updateTilt(loss, tiltState.movesRemaining);
    pendingTiltCheck = null;
  }

  try {
    // Phase 4: fresh evals, shared per move between the v2 time model and
    // the resignation model. Resignation is DECOUPLED from the eval bar
    // (2026-08): botCanResign in config/gameConfig.ts decides alone — the
    // model now requests its own evals when the bar is off. The v2/v3
    // time model still only receives fresh evals when the bar is on, so
    // the calibrated v1-timing-with-bar-off design is preserved.
    let evalFeatures: CurrentEvalFeatures | null = null;
    const clocked = s.clocks.enabled && s.setup?.timeControl.baseMs != null;
    // Live CanResign from char_config (and global gameConfig). Roster bots
    // with CanResign: false never become resign candidates.
    const resignCandidate =
      GAME.rules.botCanResign &&
      botAllowsResign(bot) &&
      bot.id !== "the-machine" &&
      chess.moveNumber() >= GAME.rules.botResignMinMove;
    const evalBarOn = useSettingsStore.getState().settings.behavior.evalBar;
    if (!isPureProfile(bot) && (evalBarOn || resignCandidate)) {
      const activeTm = timeModelActiveVersionCached();
      const needsV2Evals = evalBarOn && clocked && (activeTm === "v2" || activeTm === "v3");
      if (needsV2Evals || resignCandidate) {
        evalFeatures = await awaitCurrentEvals();
        if (my !== botGen) return; // superseded while waiting
        if (useGameStore.getState().phase !== "playing") return;
        // Resignation runs BEFORE the engine proposal (analysis eval only).
        if (resignCandidate && evalFeatures && (await maybeResign(bot, botColor, evalFeatures))) return;
      }
    }

    const rawMovePromise: Promise<{ uci: string; injected: boolean; errorCpLoss?: number; fromRepertoire?: boolean }> =
      bot.engine === "maia"
        ? // Maia: no error model, no play engine — evals come from the
          // analysis engine only (§6 eval-source rule). The game id seeds the
          // per-game repertoire pick (Workstream C); a bare string (legacy
          // shape / test mocks) is a non-repertoire move.
          proposeMaiaMove(bot, fen, chess.moveNumber(), currentGameId).then((r) =>
            typeof r === "string"
              ? { uci: r, injected: false }
              : { uci: r.uci, injected: false, fromRepertoire: r.fromRepertoire },
          )
        : proposeStockfishMove({
            // Phase 3: hard-cap the play engine at remaining clock − 0.5s so
            // the engine itself can never flag the bot.
            bot: capEngineLimitsForClock(bot, s.clocks.enabled ? s.clocks[botColor] : null),
            fen,
            botColor,
            playProposer: proposer!,
            playEngineId: playEngineId(),
            analysisEngineId: analysisEngineId ?? "",
            context: {
              legalMoveCount: chess.moves().length,
              botClockMs: s.clocks.enabled ? s.clocks[botColor] : null,
              tiltActive: tiltState.tiltActive,
              fullMoveNumber: chess.moveNumber(),
              // White-relative eval of the current fen from the analysis
              // cache; 0 until the engine's first eval for it lands.
              currentEvalCp: whiteCpOf(s.evals[fen]) ?? 0,
            },
            pauseAnalysis,
            resumeAnalysis,
          });
    // Debug panel: wall time of the pure move proposal, measured separately
    // from the human-feel delay the bot is made to wait out below.
    const proposalStart = performance.now();
    let proposalMs = 0;
    const movePromise = rawMovePromise.then((r) => {
      proposalMs = Math.round(performance.now() - proposalStart);
      return r;
    });
    // Phase 3: the learned think time is sampled concurrently with the
    // engine proposal; the move lands when the sample elapses OR the engine
    // returns, whichever is LATER (Promise.all). In the willFlag case the
    // full sampled duration is waited out — the running clock hits 0 mid-
    // think and the clock interval ends the game on timeout; the botGen /
    // phase checks below then abort this turn before any move is applied.
    const timingPromise = botTiming(bot, fen, botColor, evalFeatures);
    const [moveResult, timing] = await Promise.all([
      movePromise,
      timingPromise.then((t) => sleep(t.delayMs).then(() => t)),
    ]);
    // Tolerant normalization: proposeStockfishMove returns provenance; a
    // bare string (legacy shape / test mocks) is a non-injected move.
    const { uci, injected, errorCpLoss, fromRepertoire } =
      typeof moveResult === "string"
        ? { uci: moveResult, injected: false, errorCpLoss: undefined, fromRepertoire: false }
        : {
            injected: moveResult.injected ?? false,
            errorCpLoss: moveResult.errorCpLoss,
            fromRepertoire: moveResult.fromRepertoire ?? false,
            uci: moveResult.uci,
          };
    // Truth-pass pipeline-order rule, extended in Workstream C to repertoire
    // moves: an INJECTED error or a REPERTOIRE move may never arrive
    // instantly (calculated mistakes and rehearsed opening lines both need a
    // sampled think). If the concurrent timing picked the instant path,
    // re-time through the normal sampler (instant roll suppressed) and wait
    // the extra time.
    let finalTiming = timing;
    if ((injected || fromRepertoire) && timing.path === "instant") {
      const retime = await botTiming(bot, fen, botColor, evalFeatures, { forbidInstant: true });
      if (my !== botGen) return;
      await sleep(Math.max(0, retime.delayMs - timing.delayMs));
      finalTiming = retime;
    }
    if (my !== botGen) return; // superseded (takeback / game end / flag)
    const state = useGameStore.getState();
    if (state.phase !== "playing") return; // game ended during the think
    // §3.4 tilt: pre-move eval (bot-relative) for the loss measurement,
    // captured BEFORE the move lands; null = not cached yet → skip.
    const preWhiteCp = botUsesTilt(bot) ? whiteCpOf(state.evals[fen]) : null;
    const preMoveEvalBotCp =
      preWhiteCp === null ? null : botColor === "w" ? preWhiteCp : -preWhiteCp;
    // chess.js validates even the engine's move (§2 rule 1).
    const from = uci.slice(0, 2) as Square;
    const to = uci.slice(2, 4) as Square;
    const promotion = uci.length > 4 ? uci[4] : undefined;
    let mv;
    try {
      mv = chess.move({ from, to, promotion });
    } catch {
      console.error("[game] engine proposed illegal move", uci);
      endGame({ outcome: state.userColor, reason: "resignation", reasonLabel: "Engine error — you win" });
      return;
    }
    useGameStore.setState({ botThinking: false });
    applyValidatedMove(
      { san: mv.san, uci, fen: currentFen(), color: mv.color, source: "engine" },
      mv.san,
      mv,
    );
    // Truth-pass instrumentation: the timing log is written ONLY here — after
    // the supersede check and move validation — so aborted duplicate turns
    // can no longer leave phantom entries (the move-8 double-entry bug).
    // Schema v2 adds gameId + injection provenance (old logs stay readable —
    // all new fields optional).
    if (finalTiming.log) {
      logThinkTime({
        ...finalTiming.log,
        v: 2,
        gameId: currentGameId,
        injected: bot.errorModel === true ? injected : undefined,
        errorCpLoss: injected ? errorCpLoss : undefined,
        deliveryPath: finalTiming.path === "instant" ? "instant" : "think",
      });
    }
    reportDebug({
      category: "timing",
      summary: `${bot.name} played ${mv.san}`,
      detail: { proposalMs, delayMs: Math.round(finalTiming.delayMs), speedUpApplied: finalTiming.speedUpApplied, engine: bot.engine, injected },
    });
    // Arm the tilt measurement for the post-move fen; resolved by
    // onAnalysisEval or the botTurn-start fallback above.
    if (preMoveEvalBotCp !== null) {
      pendingTiltCheck = { fen: currentFen(), preMoveEvalBotCp };
    }
    if (checkTerminalAfter()) return;
    // Phase 4: low on time → pre-compute a premove during the user's turn.
    maybeComputeBotPremove(bot, botColor, my);
    await executePremoveIfAny();
  } catch (e) {
    if (my === botGen) {
      useGameStore.setState({ botThinking: false });
      console.error("[game] bot turn failed", e);
    }
  }
}

function checkTerminalAfter(): boolean {
  return useGameStore.getState().phase !== "playing";
}

/** After the bot's move lands, execute a queued premove if legal (§5). */
async function executePremoveIfAny(): Promise<void> {
  const s = useGameStore.getState();
  const pre = s.premove;
  if (!pre || s.phase !== "playing" || chess.turn() !== s.userColor) {
    if (pre) useGameStore.setState({ premove: null });
    return;
  }
  useGameStore.setState({ premove: null });
  // Premoves auto-queen (chess.com convention).
  let mv;
  try {
    mv = chess.move({ from: pre.from, to: pre.to, promotion: "q" });
  } catch {
    return; // illegal in the new position: cancel silently
  }
  // Premove costs 0.1s, never 0s; flag only if the clock truly expires.
  const clocks = { ...s.clocks };
  if (clocks.enabled) {
    clocks[s.userColor] = clocks[s.userColor] - PREMOVE_CLOCK_COST_MS;
  }
  useGameStore.setState({ clocks });
  applyValidatedMove({ san: mv.san, uci: pre.from + pre.to + (mv.promotion ?? ""), fen: currentFen(), color: mv.color, source: "premove" }, mv.san, mv);
  if (clocks.enabled && clocks[s.userColor] <= 0) {
    endGame({ outcome: s.userColor === "w" ? "b" : "w", reason: "timeout", reasonLabel: "Lost on time" });
    return;
  }
  if (!checkTerminalAfter()) await botTurn();
}

export const useGameStore = create<GameStore>((set, get) => ({
  phase: "idle",
  bot: null,
  userColor: "w",
  setup: null,
  moves: [],
  viewPly: null,
  clocks: { w: 0, b: 0, incMs: 0, enabled: false },
  premove: null,
  result: null,
  botThinking: false,
  drawDeclinedAtPly: null,
  evals: {},
  toast: null,
  enginesReady: false,
  lastMoveUci: null,
  gameId: 0,

  initEngines: async () => {
    if (get().enginesReady) return;
    // Analysis info events feed the eval cache, keyed by the analyzed FEN.
    if (!infoListenerReady) {
      infoListenerReady = true;
      void onEngineInfo((ev) => {
        // Debug panel: live search stats for whichever engine emitted the
        // event — the analysis engine AND the play engine (normally ignored).
        if (useDebugStore.getState().enabled) {
          const side =
            ev.engineId === analysisEngineId ? "analysis" : ev.engineId === playEngineId() ? "play" : null;
          if (side) {
            useDebugStore.getState().setLatest(side, {
              depth: ev.depth ?? 0,
              scoreCp: ev.scoreCp ?? null,
              mateIn: ev.mateIn ?? null,
              nodes: ev.nodes,
              nps: ev.nps,
            });
          }
        }
        if (ev.engineId !== analysisEngineId || !analysisFen) return;
        const fen = analysisFen;
        const prev = useGameStore.getState().evals[fen];
        const depth = ev.depth ?? 0;
        if (prev && prev.depth > depth) return; // keep the deeper result
        const entry: EvalInfo = { scoreCp: ev.scoreCp ?? null, mateIn: ev.mateIn ?? null, depth };
        useGameStore.setState({
          evals: {
            ...useGameStore.getState().evals,
            [fen]: entry,
          },
        });
        evalWriteCount++; // Phase 4: freshness marker for awaitCurrentEvals
        onAnalysisEval(fen, whiteCpOf(entry)); // §3.4 tilt measurement hook
      });
    }
    // The analysis engine (eval bar) always runs. The play proposer is NOT
    // created here: only Stockfish bots need one, so it is created lazily
    // per game in configureEnginesForBot (§6).
    analysisEngineId = await engineSpawn("analysis");
    set({ enginesReady: true });
  },

  startGame: async (setup) => {
    await get().initEngines();
    let bot: BotProfile;
    try {
      bot = await resolveBotProfile(setup);
    } catch (e) {
      console.warn("[game] could not resolve bot", e);
      get().showToast("That bot isn't available — pick another opponent");
      return;
    }
    botGen++;
    stopAnalysis();
    stopClock();
    chess = new Chess();
    resetTilt();
    botPremove = null;
    // Phase 4: refresh the presence/version cache up front so the pace
    // factor below draws from the table set of the ACTIVE model generation.
    await refreshTimeModelPresence();
    // Phase 3/4: draw this game's latent pace factor (per-game clock style;
    // only used by the time-model path — Pure bots never sample). v2 tables
    // when the v2 artifact is active, v1 tables otherwise.
    gamePaceFactor = isPureProfile(bot)
      ? 1
      : samplePaceFactor(eloBracket(bot.elo), Math.random, timeModelActiveVersionCached() ?? "v1");
    const userColor: Color =
      setup.colorChoice === "random" ? (Math.random() < 0.5 ? "w" : "b") : setup.colorChoice === "white" ? "w" : "b";
    await configureEnginesForBot(bot);
    set({
      phase: "playing",
      bot,
      userColor,
      setup,
      moves: [],
      viewPly: null,
      clocks: {
        w: setup.timeControl.baseMs ?? 0,
        b: setup.timeControl.baseMs ?? 0,
        incMs: setup.timeControl.incMs,
        enabled: setup.timeControl.baseMs !== null,
      },
      premove: null,
      result: null,
      botThinking: false,
      drawDeclinedAtPly: null,
      evals: {},
      lastMoveUci: null,
      gameId: get().gameId + 1,
    });
    persistCurrentGame();
    reportGameStart(bot);
    startClock();
    analyzeDisplayed();
    if (chess.turn() !== userColor) void botTurn();
  },

  resumeGame: async (saved) => {
    await get().initEngines();
    botGen++;
    stopAnalysis();
    stopClock();
    chess = new Chess();
    resetTilt();
    try {
      for (const m of saved.moves) chess.move(m.san);
    } catch {
      get().showToast("Saved game was corrupted — starting fresh");
      void deleteFile("current_game.json");
      return;
    }
    // Phase 1 saves resume unchanged: their bot profile simply lacks the
    // (optional) Phase 2 fields → Pure Stockfish, exactly as before (§9).
    const bot = saved.bot;
    botPremove = null;
    // Phase 4: refresh the presence/version cache so the pace-factor draw
    // uses the active model generation's tables.
    await refreshTimeModelPresence();
    // Phase 3/4: a resumed game gets a fresh pace factor (the original per-game
    // draw is not persisted; a new draw is indistinguishable in feel).
    gamePaceFactor = isPureProfile(bot)
      ? 1
      : samplePaceFactor(eloBracket(bot.elo), Math.random, timeModelActiveVersionCached() ?? "v1");
    await configureEnginesForBot(bot);
    set({
      phase: "playing",
      bot,
      userColor: saved.userColor,
      setup: saved.setup,
      moves: saved.moves,
      viewPly: null,
      clocks: saved.clocks,
      premove: null,
      result: null,
      botThinking: false,
      drawDeclinedAtPly: null,
      evals: {},
      lastMoveUci: saved.moves.at(-1)?.uci ?? null,
      gameId: get().gameId + 1,
    });
    reportGameStart(bot);
    startClock();
    analyzeDisplayed();
    if (chess.turn() !== saved.userColor) void botTurn();
  },

  attemptMove: (from, to, promotion, source = "click") => {
    const s = get();
    if (s.phase !== "playing" || s.viewPly !== null) return false;
    if (chess.turn() !== s.userColor) return false;
    let mv;
    try {
      mv = chess.move({ from, to, promotion });
    } catch {
      return false; // illegal moves never reach game logic beyond chess.js
    }
    set({ premove: null });
    applyValidatedMove(
      { san: mv.san, uci: from + to + (promotion ?? ""), fen: currentFen(), color: mv.color, source },
      mv.san,
      mv,
    );
    if (!checkTerminalAfter()) {
      // Phase 4: a cached bot premove matching this move bypasses botTurn
      // entirely (no engine proposal, no time model — 100–300ms reply).
      if (!tryPlayBotPremove(from + to + (promotion ?? ""))) void botTurn();
    }
    return true;
  },

  setPremove: (premove) => set({ premove }),

  takeback: () => {
    const s = get();
    if (s.phase !== "playing" || s.moves.length === 0) return;
    botGen++; // cancel any pending bot reply
    if (proposer?.stop) void proposer.stop().catch(() => {});
    resetTilt(); // §3.4: recompute conservatively — tilt does not survive undo
    // Full move pair when the bot already replied; just the user's move otherwise.
    let undos = chess.turn() === s.userColor ? 2 : 1;
    undos = Math.min(undos, s.moves.length);
    const moves = [...s.moves];
    for (let i = 0; i < undos; i++) {
      chess.undo();
      moves.pop();
    }
    set({
      moves,
      viewPly: null,
      botThinking: false,
      premove: null,
      lastMoveUci: moves.at(-1)?.uci ?? null,
    });
    persistCurrentGame();
    analyzeDisplayed();
    if (chess.turn() !== s.userColor) void botTurn();
  },

  offerDraw: () => {
    const s = get();
    if (s.phase !== "playing" || chess.turn() !== s.userColor || !s.bot) return;
    // Acceptance rules (§4).
    const fen = currentFen();
    const ev = s.evals[fen];
    const whiteCp = ev?.mateIn != null ? ev.mateIn * 100_000 : ev?.scoreCp ?? 0;
    const botColor: Color = s.userColor === "w" ? "b" : "w";
    const botCp = botColor === "w" ? whiteCp : -whiteCp;
    const moveNumber = Math.floor(s.moves.length / 2) + 1;
    const theoreticallyDrawn =
      chess.isThreefoldRepetition() || chess.isInsufficientMaterial() || chess.isDrawByFiftyMoves();
    const botLosing = botCp <= DRAW_ACCEPT_LOSING_CP;
    const deadDrawn = Math.abs(botCp) <= DRAW_ACCEPT_DEAD_CP && moveNumber >= DRAW_ACCEPT_MIN_MOVE;
    if (theoreticallyDrawn || botLosing || deadDrawn) {
      endGame({ outcome: "draw", reason: "draw-agreement", reasonLabel: "Draw by agreement" });
    } else {
      set({ drawDeclinedAtPly: s.moves.length });
      get().showToast("Bot declines the draw");
    }
  },

  resign: () => {
    const s = get();
    if (s.phase !== "playing") return;
    endGame({
      outcome: s.userColor === "w" ? "b" : "w",
      reason: "resignation",
      reasonLabel: "You resigned",
    });
  },

  rematch: () => {
    const s = get();
    if (!s.setup) return;
    const setup: GameSetup = {
      ...s.setup,
      colorChoice: s.userColor === "w" ? "black" : "white", // colors swapped (§6)
    };
    void get().startGame(setup);
  },

  exitToSetup: () => {
    botGen++;
    if (proposer?.stop) void proposer.stop().catch(() => {});
    stopAnalysis();
    stopClock();
    chess = new Chess();
    set({
      phase: "idle",
      bot: null,
      setup: null,
      moves: [],
      viewPly: null,
      premove: null,
      result: null,
      botThinking: false,
      evals: {},
      lastMoveUci: null,
    });
  },

  setViewPly: (ply) => {
    set({ viewPly: ply });
    analyzeDisplayed();
  },

  showToast: (message) => set({ toast: { id: Date.now(), message } }),
  dismissToast: () => set({ toast: null }),
}));

/* ── Derived helpers (not in the store to keep it serializable-shaped) ── */

export function liveFen(): string {
  return chess.fen();
}

export function positions(moves: MoveRecord[]): string[] {
  return [START_FEN, ...moves.map((m) => m.fen)];
}

export function chessInstance(): Chess {
  return chess;
}

/** Re-arm analysis when the eval bar is toggled on mid-game. */
export function reanalyze(): void {
  analysisFen = null;
  analyzeDisplayed();
}

export function stopAnalysisExternal(): void {
  stopAnalysis();
}
