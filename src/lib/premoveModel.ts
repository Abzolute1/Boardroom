import { Chess, type Color } from "chess.js";
import type { PvLine } from "./engine";
import { eloBracket } from "./timeModel";

/**
 * Instant-move model (Phase 4): predicts P(bot replies instantly) from a
 * logistic regression trained offline (public/models/premove_model.json).
 *
 * Two consumers in gameStore:
 *   - "instant" moves: a roll below P bypasses the time model for this move
 *     (100–300ms delay instead, no pace factor),
 *   - true premoves: computed during the user's turn when the bot is low on
 *     time (engine-based, see gameStore.maybeComputeBotPremove).
 *
 * Loader mirrors openingBook.ts: lazy fetch from public/, a missing or
 * corrupt model degrades to P = 0 (feature silently off).
 */

export interface PremoveCalibration {
  bands: string[]; // e.g. [">60s", "30-60s", "10-30s", "<10s"]
  move_buckets?: string[]; // v2 variant C: ["1-10","10-20","20-30","30+"]
  /** bracket label -> [band][bucket] shifts (variant C). */
  shift_normal: Record<string, number[][]>;
  /** bracket label -> [band] shifts. */
  shift_recapture: Record<string, number[]>;
}

export interface PremoveModelFile {
  kind: "logistic-regression";
  version?: number; // 1 (or absent) = v1 layout; >=2 = clock-relative layout (v2/v3)
  variant?: string; // v2+: "A_keep_move_number" | "B_drop_move_number" | v3 blueprint tags
  mean: number[]; // numerics (6 for v1, 7-8 for v2 depending on variant)
  std: number[];
  weights: number[]; // 8 + numerics.length
  bias: number;
  bracket_bias: number[]; // [8]
  calibration?: PremoveCalibration;
}

export interface InstantFeatures {
  /** Bot elo (mapped to a 0..7 bracket internally via eloBracket). */
  botElo: number;
  clockRemainingS: number;
  incrementS: number;
  moveNumber: number;
  legalMoves: number;
  inCheck: boolean;
  recaptureAvailable: boolean;
  /** Time control base seconds (v2's clock-relative features). Optional: v1 ignores it. */
  initialClockS?: number;
}

const BRACKET_LABELS = [
  "600-1000", "1000-1200", "1200-1400", "1400-1600",
  "1600-1800", "1800-2000", "2000-2200", "2200+",
];

let modelPromise: Promise<PremoveModelFile | null> | null = null;

async function fetchModel(url: string): Promise<PremoveModelFile | null> {
  const r = await fetch(url);
  if (!r.ok) throw new Error(`premove model HTTP ${r.status}`);
  const m = (await r.json()) as PremoveModelFile;
  return m && m.kind === "logistic-regression" && Array.isArray(m.weights) ? m : null;
}

/**
 * Lazy-load once; prefers the v3 2026-06 retrain, then the v2 clock-relative
 * model, then v1 (feature-flag rule). Null on any failure (silent
 * degrade, P = 0 everywhere).
 */
export function loadPremoveModel(): Promise<PremoveModelFile | null> {
  if (!modelPromise) {
    modelPromise = fetchModel(`${import.meta.env.BASE_URL}models/premove_model_v3.json`)
      .catch(() => fetchModel(`${import.meta.env.BASE_URL}models/premove_model_v2.json`))
      .catch(() => fetchModel(`${import.meta.env.BASE_URL}models/premove_model.json`))
      .catch(() => null);
  }
  return modelPromise;
}

const ln1p = (x: number) => Math.log1p(Math.max(0, x));

/** Clock band index for the v2 calibration (bands: >60s, 30-60s, 10-30s, <10s). */
function bandIndex(clockS: number): number {
  if (clockS > 60) return 0;
  if (clockS > 30) return 1;
  if (clockS > 10) return 2;
  return 3;
}

/** Move-bucket index for the v2 calibration (1-10, 10-20, 20-30, 30+). */
function bucketIndex(moveNumber: number): number {
  if (moveNumber <= 10) return 0;
  if (moveNumber <= 20) return 1;
  if (moveNumber <= 30) return 2;
  return 3;
}

/**
 * P(instant reply). v1 layout: [0..7] bracket one-hot, then standardized
 * [ln1p(clock), increment, ln1p(moveNumber), legalMoves, inCheck, recapture].
 * v2 (variant C): [ln1p(clock), increment, legalMoves, inCheck, recapture,
 * ln1p(initialClock)] — then applies the calibration shift (normal rows:
 * per bracket × band × move-bucket; recapture rows: per bracket × band).
 * NaN-safe: any non-finite input or absent model → 0 (never instant).
 */
export function predictInstantP(model: PremoveModelFile | null, f: InstantFeatures): number {
  if (!model) return 0;
  const bracket = Math.min(Math.max(eloBracket(f.botElo), 0), 7);
  const isV2 = (model.version ?? 1) >= 2; // v2 and v3 share the variant-C layout
  const numerics: number[] = isV2
    ? [
        ln1p(f.clockRemainingS),
        f.incrementS,
        f.legalMoves,
        f.inCheck ? 1 : 0,
        f.recaptureAvailable ? 1 : 0,
        ln1p(f.initialClockS ?? f.clockRemainingS),
      ]
    : [
        ln1p(f.clockRemainingS),
        f.incrementS,
        ln1p(f.moveNumber),
        f.legalMoves,
        f.inCheck ? 1 : 0,
        f.recaptureAvailable ? 1 : 0,
      ];
  if (numerics.length !== model.weights.length - 8) return 0; // layout mismatch — safe off
  const x = new Array<number>(model.weights.length).fill(0);
  x[bracket] = 1;
  for (let i = 0; i < numerics.length; i++) {
    const std = model.std[i];
    x[8 + i] = Number.isFinite(numerics[i]) && std > 0 ? (numerics[i] - model.mean[i]) / std : 0;
  }
  let logit = model.bias + (model.bracket_bias[bracket] ?? 0);
  for (let i = 0; i < model.weights.length; i++) logit += (model.weights[i] ?? 0) * x[i];
  if (isV2 && model.calibration) {
    const band = bandIndex(f.clockRemainingS);
    if (f.recaptureAvailable) {
      logit += model.calibration.shift_recapture?.[BRACKET_LABELS[bracket]]?.[band] ?? 0;
    } else {
      logit += model.calibration.shift_normal?.[BRACKET_LABELS[bracket]]?.[band]?.[bucketIndex(f.moveNumber)] ?? 0;
    }
  }
  if (!Number.isFinite(logit)) return 0;
  return 1 / (1 + Math.exp(-logit));
}

/**
 * Recapture detection (Phase 4): true when the last move was a capture AND
 * the side to move has a legal capture landing on the same square.
 */
export function recaptureAvailable(chess: Chess): boolean {
  const history = chess.history({ verbose: true });
  const last = history.at(-1);
  if (!last?.captured) return false;
  return chess
    .moves({ verbose: true })
    .some((m) => Boolean(m.captured) && m.to === last.to);
}

export interface PremoveCandidate {
  b1Uci: string;
  /** Bot-relative cost vs the best reply, in cp (0 when b1 IS the best). */
  costCp: number;
}

/**
 * Pick the bot's premove reply from a MultiPV reply search. The candidate
 * always comes from the engine's top-N (the caller searches MultiPV-3);
 * which of those lines is picked is randomized (rng) so premoves are not
 * always the engine's #1 — costCp records the bot-relative price of that
 * pick vs the best line, and the caller rejects candidates that cost too
 * much. Scores arrive White-relative (mate → ±100 000).
 */
export function pickPremoveCandidate(
  lines: PvLine[],
  botColor: Color,
  rng: () => number = Math.random,
): PremoveCandidate | null {
  const scored = lines.filter((l) => l.scoreCp !== null || l.mate !== null);
  if (scored.length === 0) return null;
  const botRel = (l: (typeof scored)[number]): number => {
    const whiteCp = l.scoreCp ?? Math.sign(l.mate!) * 100_000;
    return botColor === "w" ? whiteCp : -whiteCp;
  };
  const bestBotRel = Math.max(...scored.map(botRel));
  const pick = scored[Math.floor(rng() * scored.length)] ?? scored[0];
  return { b1Uci: pick.uci, costCp: bestBotRel - botRel(pick) };
}
