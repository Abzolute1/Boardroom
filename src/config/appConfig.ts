/* ────────────────────────────────────────────────────────────────────────
 * Boardroom — app config
 *
 * App-wide feature flags and defaults. Small on purpose: if a knob only
 * concerns one screen, it belongs in THAT screen's config instead.
 * ──────────────────────────────────────────────────────────────────────── */

export const APP = {
  title: "Boardroom",
  features: {
    /** Lobby pill tabs — set false to hide one while iterating. If the
     *  persisted selection points at a hidden tab, PlayScreen falls back
     *  to Characters. */
    tabs: {
      characters: true,
      custom: true,
      pure: true,
    } as Record<"characters" | "custom" | "pure", boolean>,
  },
};
