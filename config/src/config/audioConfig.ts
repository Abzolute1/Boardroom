/* ────────────────────────────────────────────────────────────────────────
 * Boardroom — audio config
 *
 * Volume knobs for the sound player (lib/sounds.ts). Wiring is one line
 * per play call — see README Step 3. Nothing changes until wired.
 * ──────────────────────────────────────────────────────────────────────── */

export const AUDIO = {
  /** Master multiplier applied to every event, 0–1. */
  master: 1.0,
  /** Per-event multipliers, 0–1. Keys must match the event names your
   *  sounds.ts uses — adjust to fit. */
  events: {
    move: 1.0,
    capture: 1.0,
    check: 1.0,
    gameEnd: 1.0,
    illegal: 1.0,
  } as Record<string, number>,
};
