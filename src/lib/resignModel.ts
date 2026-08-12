import { eloBracket } from "./timeModel";

/**
 * Bot resignation model (Phase 4): logistic regression predicting P(resign)
 * from the bot's deficit, game phase, clock and strength bracket
 * (public/models/resign_model.json).
 *
 * Hard gates live in the caller (gameStore): never before move 15, never
 * when the deficit is under the consideration threshold, never for Pure
 * bots or The Machine, and never without a fresh analysis eval. The model's
 * own hard floor: deficit < floor_deficit_cp → P = 0.
 *
 * Loader mirrors openingBook.ts: lazy fetch from public/, a missing or
 * corrupt model degrades to P = 0 (bots never resign).
 */

export interface ResignModelFile {
  weights: number[]; // [11]
  bias: number;
  bracket_bias: number[]; // [8]
  clock_impute_s: number;
  consider_threshold_cp: number;
  floor_deficit_cp: number;
}

export interface ResignFeatures {
  /** Bot-POV deficit in cp (positive = the bot is worse). */
  deficitCp: number;
  moveNumber: number;
  /** Bot's remaining clock in seconds; null = unclocked → imputed. */
  clockRemainingS: number | null;
  botElo: number;
}

let modelPromise: Promise<ResignModelFile | null> | null = null;

/** Lazy-load once; prefers the v3 2026-06 retrain, falls back to v1. Null
 * on any failure (silent degrade, P = 0 everywhere). */
export function loadResignModel(): Promise<ResignModelFile | null> {
  if (!modelPromise) {
    modelPromise = fetch(`${import.meta.env.BASE_URL}models/resign_model_v3.json`)
      .then((r) => {
        if (!r.ok) throw new Error(`resign model v3 HTTP ${r.status}`);
        return r.json() as Promise<ResignModelFile>;
      })
      .catch(() =>
        fetch(`${import.meta.env.BASE_URL}models/resign_model.json`)
          .then((r) => {
            if (!r.ok) throw new Error(`resign model HTTP ${r.status}`);
            return r.json() as Promise<ResignModelFile>;
          }),
      )
      .then((m) => (m && Array.isArray(m.weights) ? m : null))
      .catch(() => null);
  }
  return modelPromise;
}

const ln1p = (x: number) => Math.log1p(Math.max(0, x));

/**
 * P(bot resigns). Feature layout (model contract):
 *   [0] deficitCp/1000, [1] ln1p(moveNumber), [2] ln1p(clockRemainingS),
 *   [3..10] bracket one-hot; logit = w·x + bias + bracket_bias[bracket].
 * Hard floor: deficit < floor_deficit_cp → 0. Clock missing → clock_impute_s.
 * NaN-safe: any non-finite input or absent model → 0 (play on).
 */
export function predictResignP(model: ResignModelFile | null, f: ResignFeatures): number {
  if (!model) return 0;
  if (!Number.isFinite(f.deficitCp) || f.deficitCp < model.floor_deficit_cp) return 0;
  const bracket = Math.min(Math.max(eloBracket(f.botElo), 0), 7);
  const clockS = f.clockRemainingS != null && Number.isFinite(f.clockRemainingS) ? f.clockRemainingS : model.clock_impute_s;
  const x = new Array<number>(11).fill(0);
  x[0] = f.deficitCp / 1000;
  x[1] = ln1p(f.moveNumber);
  x[2] = ln1p(clockS);
  x[3 + bracket] = 1;
  let logit = model.bias + (model.bracket_bias[bracket] ?? 0);
  for (let i = 0; i < 11; i++) logit += (model.weights[i] ?? 0) * x[i];
  if (!Number.isFinite(logit)) return 0;
  return 1 / (1 + Math.exp(-logit));
}

/**
 * Per-character resignation flavor, shown on the result card under the
 * reason label. The Machine never resigns (no line); Lab/custom bots get
 * the neutral default.
 */
export const RESIGN_FLAVOR: Record<string, string> = {
  "rookie-ruby": "Wait, what happened?",
  "beginner-ben": "Hmm. That didn't work.",
  "casual-clara": "Ah well — rematch?",
  "club-player-carl": "The middlegame got away from me again.",
  "steady-sofia": "You earned that one.",
  "tactician-theo": "I saw it coming a move too late.",
  "club-champion-chloe": "Not my year, apparently. Well played.",
  "expert-elias": "The position is lost. I play the truth.",
  "veteran-viktor": "Well played.",
  "master-mira": "My evaluation agrees with yours. Good game.",
  "grandmaster-goran": "One mistake was enough. Precise work.",
};

export const RESIGN_FLAVOR_DEFAULT = "The bot resigns.";

export function resignFlavorFor(botId: string): string {
  return RESIGN_FLAVOR[botId] ?? RESIGN_FLAVOR_DEFAULT;
}
