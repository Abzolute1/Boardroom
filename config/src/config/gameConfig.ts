/* ────────────────────────────────────────────────────────────────────────
 * Boardroom — game screen config
 *
 * The in-game layout and interaction knobs. GameScreen.tsx reads GAME.*;
 * edit here, save, hot-reload. (Draw-spam guard stays in constants.ts —
 * it's shared with the game store, so it must have ONE home.)
 * ──────────────────────────────────────────────────────────────────────── */

export const GAME = {
  board: {
    /** Vertical pixels the board column reserves for the two player cards,
     *  page padding and the top nav. Board size = min(100%, 100vh −
     *  heightReserve). Lower → bigger board; raise it if cards clip. */
    heightReserve: 200,
  },
  sidebar: {
    /** Move list + action buttons column width on desktop, px (was the
     *  lg:w-80 class = 320). */
    width: 320,
  },
  playerCard: {
    /** Bot avatar tile next to the clock, px. */
    avatarSize: 32,
  },
  shortcuts: {
    /** Single-key shortcuts, case-insensitive. Arrow/Home/End move
     *  navigation stays fixed — those are platform conventions. */
    flip: "f",
    takeback: "t",
    newGame: "n",
  },
  motion: {
    /** Arrival fade when entering /play (backlog item). 0 = instant. */
    arrivalFadeMs: 0,
  },
};
