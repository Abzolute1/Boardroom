/* ────────────────────────────────────────────────────────────────────────
 * Boardroom — data paths config
 *
 * Where data files live. Values match lib/repertoires.ts and App.tsx
 * TODAY — wiring them (README Step 4, optional) just gives you one place
 * to point at different data later (e.g. a test repertoire file).
 * ──────────────────────────────────────────────────────────────────────── */

export const DATA = {
  repertoires: {
    /** Fetched as `${import.meta.env.BASE_URL}${dir}${file}`.
     *  Primary falls back to legacy on a failed fetch. */
    dir: "repertoires/",
    primary: "openings_v2.json",
    fallback: "openings.json",
  },
  /** Autosave file behind the resume-on-launch dialog (lib/persistence.ts). */
  savedGameFile: "current_game.json",
};
