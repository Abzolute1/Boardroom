/* ────────────────────────────────────────────────────────────────────────
 * Boardroom — engines config
 *
 * Strength and environment knobs for Stockfish and Maia.
 *
 * EVERY value defaults to null = "adapter default": Boardroom behaves
 * exactly as lib/engine.ts / lib/maia.ts currently do until you set a
 * number here. This file changes nothing by itself — the wiring steps
 * (where the adapters read these values) are in the README, Step 2.
 *
 * Respect the two sections:
 *   overrides — EXPERIMENTAL. They change what a bot's displayed rating
 *               MEANS (the ratings are calibrated research anchors). Fine
 *               for tuning sessions; ship with them back at null.
 *   env       — machine settings. No rating meaning; tweak freely.
 * ──────────────────────────────────────────────────────────────────────── */

export const ENGINES = {
  stockfish: {
    /** EXPERIMENTAL — strength calibration (badged "uncalibrated" in the
     *  tuning drawer). Applies from the next new game. */
    overrides: {
      /** UCI_Elo option (SF 18 range is roughly 1320–3190).
       *  null = whatever the adapter currently sends. */
      maxUciElo: null as number | null,
      /** Search depth cap per move. null = adapter default. */
      depth: null as number | null,
      /** Fixed thinking time per move, ms. null = adapter default. */
      moveTimeMs: null as number | null,
    },
    /** Environment — no rating meaning. */
    env: {
      threads: null as number | null, // 1–8
      hashMb: null as number | null, // 16–1024
      multiPv: null as number | null, // 1–4 (eval bar / analysis lines)
    },
  },
  maia: {
    /** EXPERIMENTAL — the research locks every Maia character at native
     *  temperature 1.0; that's what makes the learned distributions
     *  honest. Exposed for experiments only. */
    overrides: {
      temperature: null as number | null, // null = 1.0 (research value)
    },
  },
};
