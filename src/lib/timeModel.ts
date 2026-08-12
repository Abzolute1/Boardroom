import { invoke } from "@tauri-apps/api/core";
import { BaseDirectory, exists, mkdir, readTextFile, writeTextFile } from "@tauri-apps/plugin-fs";
import { Chess } from "chess.js";

/**
 * Learned time-management model (Phase 3) — typed wrapper over the Rust
 * time-model commands (src-tauri/src/time_model.rs), plus the pure decision
 * logic that turns a raw sample into the delay a bot actually waits out.
 *
 * Scope rule (§6 honesty): the model drives Characters and Lab bots ONLY.
 * Pure Maia / Pure Stockfish (and legacy Phase 1 profiles) keep the scripted
 * Phase 2 delay path untouched — gameStore checks `isPureProfile` before
 * ever calling into this module.
 *
 * Fallback rule: anything missing or failing here (model not installed,
 * sample invoke rejects, no-clock game) means the caller silently keeps the
 * scripted botDelay. Phase 2 behavior is bit-identical without the model.
 */

export type TimeModelDevice = "auto" | "cuda" | "cpu";
/** Which trained model generation is active: v3 (2026-06 retrain) wins. */
export type TimeModelVersion = "v1" | "v2" | "v3";

export interface TimeModelStatus {
  present: boolean;
  sizeBytes: number | null;
  /** v1 artifact installed (11-dim position-only model). */
  v1Present: boolean;
  /** v2 artifact installed (18-dim, eval-aware). */
  v2Present: boolean;
  /** v3 artifact installed (2026-06 retrain, 2x-width; preferred). */
  v3Present: boolean;
  /** "v3" when the v3 file exists, else "v2", else "v1", else null. */
  activeVersion: TimeModelVersion | null;
  /** Requested execution provider. */
  device: TimeModelDevice;
  /** Provider actually in use once loaded ("cuda" | "cpu"), null when absent. */
  activeDevice: string | null;
  fallbackReason: string | null;
}

/** Feature context for one think-time sample (Rust: time_model_sample). */
export interface TimeSampleContext {
  /** Strength bracket 0..7 — see eloBracket. */
  bracket: number;
  initialClockS: number;
  clockRemainingS: number;
  incrementS: number;
  moveNumber: number;
  legalMoves: number;
  pieces: number;
  inCheck: boolean;
  captures: number;
  /**
   * Per-game latent pace factor (multiplies the sample). Drawn once per game
   * via samplePaceFactor — this is what produces human per-game styles (and
   * realistic per-bracket flag rates; see training/fit_pace_sigma.py).
   */
  paceFactor?: number;
  /**
   * Phase 4 v2 feature: White-relative eval of the current position in cp,
   * clamped ±1000 by the caller. Send BOTH eval fields together → the v2
   * 18-dim model handles the sample (when installed); omit both → v1 exactly
   * as before.
   */
  evalCpNormalized?: number;
  /** Phase 4 v2 feature: evalCur − evalPrev in cp, clamped ±2000. */
  evalSwingCp?: number;
}

/* ── Invoke wrappers ─────────────────────────────────────────────────── */

/** Cached presence flag so the game loop never awaits a status round-trip. */
let cachedPresent: boolean | null = null;
/** Cached active version, refreshed alongside the presence flag. */
let cachedActiveVersion: TimeModelVersion | null = null;

export async function getTimeModelStatus(): Promise<TimeModelStatus> {
  const st = await invoke<TimeModelStatus>("time_model_status");
  cachedPresent = st.present;
  cachedActiveVersion = st.activeVersion;
  return st;
}

/** True only when a status check has confirmed the model is installed. */
export function timeModelPresentCached(): boolean {
  return cachedPresent === true;
}

/** Active model generation from the last status check (null when unknown). */
export function timeModelActiveVersionCached(): TimeModelVersion | null {
  return cachedActiveVersion;
}

/** Refresh the cached presence flag (called at game start; false on error). */
export async function refreshTimeModelPresence(): Promise<boolean> {
  try {
    return (await getTimeModelStatus()).present;
  } catch {
    cachedPresent = false;
    cachedActiveVersion = null;
    return false;
  }
}

export async function timeModelSetDevice(device: TimeModelDevice): Promise<TimeModelStatus> {
  const st = await invoke<TimeModelStatus>("time_model_set_device", { device });
  cachedPresent = st.present;
  cachedActiveVersion = st.activeVersion;
  return st;
}

export async function timeModelDelete(): Promise<void> {
  await invoke<void>("time_model_delete");
  cachedPresent = false;
  cachedActiveVersion = null;
}

/** Copies the trained model from the repo's training/output/ into app data. */
export async function timeModelInstall(): Promise<TimeModelStatus> {
  const st = await invoke<TimeModelStatus>("time_model_install");
  cachedPresent = st.present;
  cachedActiveVersion = st.activeVersion;
  return st;
}

/** RAW sampled think seconds, UNCLAMPED. Rejects when the model is absent. */
export function timeModelSample(ctx: TimeSampleContext): Promise<number> {
  return invoke<number>("time_model_sample", { ctx });
}

/**
 * Sample think seconds; null = caller falls back to the scripted delay.
 * This IS the fallback seam: any invoke failure (model missing mid-game,
 * backend error) degrades to Phase 2 behavior without surfacing an error.
 */
export async function sampleThinkSecondsOrNull(ctx: TimeSampleContext): Promise<number | null> {
  try {
    return await timeModelSample(ctx);
  } catch {
    return null;
  }
}

/**
 * Per-bracket pace parameters for the per-game latent pace factor
 * (g = shift · exp(σ·z)). Fitted by training/fit_pace_sigma.py against
 * training/output/pace_sigma.json so simulated flag rates match measured
 * per-bracket human rates. `shift` is a downward "time-discipline" offset —
 * strong humans resign instead of riding the clock to zero, so their
 * effective flag rate is lower than raw time usage produces. Index =
 * eloBracket (0..7); bracket 0 reuses the 1000-1200 values. Regenerate by
 * re-running the fit script and copying the values here.
 */
export const PACE_SIGMA: readonly number[] = [0.475, 0.475, 0.393, 0.152, 0.188, 0.094, 0.047, 0.006];
export const PACE_SHIFT: readonly number[] = [1, 1, 0.963, 1, 1, 1, 0.953, 0.925];

/**
 * Phase 4 v2 pace tables: same latent-factor construction as v1, refitted
 * alongside the 18-dim eval-aware model. The v1 tables stay untouched — a
 * game running under v1 keeps its original calibration.
 */
export const PACE_SIGMA_V2: readonly number[] = [0.188, 0.188, 0.012, 0.012, 0.094, 0.006, 0.023, 0.023];
export const PACE_SHIFT_V2: readonly number[] = [1.0, 1.0, 0.958, 0.939, 0.916, 0.963, 0.916, 0.812];

/**
 * Phase v3 pace tables (training/output/pace_sigma_v3_wide.json): refitted
 * for the 2026-06 retrain against the v3 flag simulation. Notably flatter
 * than v2 — 2026 measured flag rates are nearly bracket-invariant
 * (14.5%→17.4%, RISING slightly with rating; see dataset_report_v3.md).
 */
export const PACE_SIGMA_V3: readonly number[] = [0.012, 0.012, 0.006, 0.0, 0.012, 0.023, 0.0, 0.0];
export const PACE_SHIFT_V3: readonly number[] = [0.963, 0.963, 0.902, 0.967, 0.953, 1.0, 0.948, 0.925];

/**
 * Draw this game's pace factor for a bot: g = shift_bracket ·
 * exp(σ_bracket · z), z ~ N(0,1) (Box–Muller). One draw per game gives each
 * game its own "style" — a deliberate bot this game, a brisk one the next —
 * and drives realistic rating-scaled flagging. `version` selects the table
 * set (v3/v2 when an eval-aware model is active, v1 otherwise).
 */
export function samplePaceFactor(
  bracket: number,
  rng: () => number = Math.random,
  version: TimeModelVersion = "v1",
): number {
  const sigmas = version === "v3" ? PACE_SIGMA_V3 : version === "v2" ? PACE_SIGMA_V2 : PACE_SIGMA;
  const shifts = version === "v3" ? PACE_SHIFT_V3 : version === "v2" ? PACE_SHIFT_V2 : PACE_SHIFT;
  const i = Math.min(Math.max(bracket, 0), sigmas.length - 1);
  const sigma = sigmas[i];
  const shift = shifts[i];
  if (sigma <= 0) return shift;
  const u1 = 1 - rng(); // (0, 1]
  const u2 = rng();
  const z = Math.sqrt(-2 * Math.log(u1)) * Math.cos(2 * Math.PI * u2);
  return shift * Math.exp(sigma * z);
}

/* ── Pure decision logic (unit-tested) ───────────────────────────────── */

/**
 * Bot elo → model strength bracket (0..7):
 * <1000 → 0 (clamp low), then 200-wide bands 1000–2200 → 1..6, ≥2200 → 7.
 */
export function eloBracket(elo: number): number {
  if (elo < 1000) return 0;
  if (elo >= 2200) return 7;
  return Math.floor((elo - 1000) / 200) + 1;
}

/** Position features for the sample context, from a chess.js instance. */
export function extractPositionFeatures(chess: Chess): {
  legalMoves: number;
  pieces: number;
  inCheck: boolean;
  captures: number;
} {
  const moves = chess.moves({ verbose: true });
  let captures = 0;
  for (const m of moves) if (m.captured) captures++;
  let pieces = 0;
  for (const row of chess.board()) {
    for (const p of row) if (p) pieces++;
  }
  return { legalMoves: moves.length, pieces, inCheck: chess.inCheck(), captures };
}

/**
 * Exact mate-in-1 probe: enumerate legal moves on a clone and test
 * isCheckmate. Cheap (≤ a few dozen push/pop cycles) and only called when a
 * sample would otherwise flag the bot.
 */
export function hasMateInOne(chess: Chess): boolean {
  const clone = new Chess(chess.fen());
  for (const m of clone.moves({ verbose: true })) {
    clone.move({ from: m.from, to: m.to, promotion: m.promotion });
    if (clone.isCheckmate()) return true;
    clone.undo();
  }
  return false;
}

export type ClampReason = "opening" | "mate-in-1" | null;

export interface ThinkDecision {
  /** Raw sample in ms (what the model said, unclamped). */
  sampleMs: number;
  /** Delay the bot actually waits out (clamped when an exception applies). */
  appliedMs: number;
  /** True when the sampled think exceeds the clock and no exception applies —
   * the bot intentionally flags (rating-scaled time trouble). */
  willFlag: boolean;
  clampedReason: ClampReason;
}

/** Opening flag-protection window: bots never flag on or before this move. */
export const OPENING_FLAG_GUARD_MOVES = 8;
/** Clamp target for the flag exceptions: remaining − 0.5s, floored at 0.1s. */
const FLAG_CLAMP_MARGIN_MS = 500;
const FLAG_CLAMP_FLOOR_MS = 100;

/**
 * Turn a raw sample into the applied think delay.
 *
 * Flag logic (intentional, rating-scaled): when the sample exceeds the
 * remaining clock the bot flags — the caller waits the FULL sampled duration
 * and the running clock expires mid-think. Two exceptions clamp the sample
 * to remaining − 0.5s instead:
 *   (a) the opening (moveNumber ≤ 8), and
 *   (b) the bot has mate-in-1 on the board (it always converts).
 */
export function decideThinkTime(args: {
  sampleS: number;
  clockRemainingMs: number;
  moveNumber: number;
  mateInOne: boolean;
}): ThinkDecision {
  const sampleMs = Math.max(0, args.sampleS * 1000);
  if (sampleMs <= args.clockRemainingMs) {
    return { sampleMs, appliedMs: sampleMs, willFlag: false, clampedReason: null };
  }
  const clampedReason: ClampReason =
    args.moveNumber <= OPENING_FLAG_GUARD_MOVES ? "opening" : args.mateInOne ? "mate-in-1" : null;
  if (clampedReason !== null) {
    const appliedMs = Math.max(args.clockRemainingMs - FLAG_CLAMP_MARGIN_MS, FLAG_CLAMP_FLOOR_MS);
    return { sampleMs, appliedMs, willFlag: false, clampedReason };
  }
  return { sampleMs, appliedMs: sampleMs, willFlag: true, clampedReason: null };
}

/* ── Think-time logging (fire-and-forget, never blocks the game loop) ── */

export interface ThinkLogEntry {
  ts: string;
  botId: string;
  botName: string;
  bracket: number;
  moveNumber: number;
  clockBeforeMs: number;
  sampleMs: number;
  appliedMs: number;
  willFlag: boolean;
  clampedReason: ClampReason;
  /** Phase 4: unset = time-model sample; "instant"/"premove" bypass it. */
  kind?: "instant" | "premove";
  /** Truth-pass schema v2 (all optional — old logs stay readable): */
  v?: 2;
  /** Stable id of the game this move belongs to. */
  gameId?: string;
  /** Stockfish error model only: whether this move was an injected error. */
  injected?: boolean;
  /** The injected error's measured cp loss at decision time. */
  errorCpLoss?: number;
  /** How the played move was delivered. */
  deliveryPath?: "think" | "instant" | "premove";
}

const THINK_LOG_FILE = "think_times.log";

/** Serializes appends so interleaved writes cannot lose lines. */
let logQueue: Promise<void> = Promise.resolve();

/** Append one JSON line to think_times.log in the app data dir. */
export function logThinkTime(entry: ThinkLogEntry): void {
  logQueue = logQueue.then(() => appendLogLine(JSON.stringify(entry))).catch(() => {});
}

async function appendLogLine(line: string): Promise<void> {
  try {
    await mkdir("", { baseDir: BaseDirectory.AppData, recursive: true });
  } catch {
    // already exists
  }
  let prev = "";
  try {
    if (await exists(THINK_LOG_FILE, { baseDir: BaseDirectory.AppData })) {
      prev = await readTextFile(THINK_LOG_FILE, { baseDir: BaseDirectory.AppData });
    }
  } catch {
    // unreadable → start fresh rather than fail the game
  }
  await writeTextFile(THINK_LOG_FILE, prev + line + "\n", { baseDir: BaseDirectory.AppData });
}
