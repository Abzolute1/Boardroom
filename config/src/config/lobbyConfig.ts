/* ────────────────────────────────────────────────────────────────────────
 * Boardroom — lobby config
 *
 * Every knob you're likely to touch while iterating on the boarding screen,
 * collected into one typed object. PlayScreen.tsx reads LOBBY.* — edit the
 * values here, save, and Vite hot-reloads. No component surgery needed.
 *
 * Pure data only: this file imports nothing from components, so it can
 * never create an import cycle.
 * ──────────────────────────────────────────────────────────────────────── */
import type { ColorChoice } from "../types";

export type TcCategory = "bullet" | "blitz" | "rapid" | "classical";

export interface TcPreset {
  /** Must match a preset id in components/GameOptions.tsx. */
  id: string;
  label: string;
}

export interface TcGroup {
  id: TcCategory;
  label: string;
  presets: TcPreset[];
}

export const LOBBY = {
  /* ── Page layout ──────────────────────────────────────────────────────
   * The old cap was Tailwind's max-w-6xl (1152px) — that, plus the 680px
   * hero cap below, is why the table felt small on a 1440p native window
   * (and a Tauri WebView has no browser zoom to compensate). */
  layout: {
    /** Overall lobby width cap, px. */
    pageMaxWidth: 1500,
    /** Roster rail width on desktop (lg breakpoint and up), px. */
    railWidth: 380,
  },

  /* ── Hero: the table ────────────────────────────────────────────────── */
  hero: {
    /** Hard width cap for the table panel, px (was 680). The opponent seat
     *  and signature strip live inside the panel, so the board itself is
     *  ~40px narrower than this number. */
    maxWidth: 920,
    /** Vertical pixels the panel must share with the page header, page
     *  padding, opponent seat and signature strip. The panel width also
     *  clamps to (100vh − reservedHeight), so the board always fits the
     *  window height without scrolling.
     *  Lower → bigger board. Raise it if the panel ever overflows. */
    reservedHeight: 310,
    /** Opponent-seat portrait diameter, px. */
    seatPortraitSize: 52,
  },

  /* ── Departure transition (blur → game start) ───────────────────────── */
  departure: {
    /** Duration, ms. "Not annoyingly slow": 250–400 is the sweet spot.
     *  prefers-reduced-motion overrides this to 0 automatically. */
    durationMs: 320,
    /** Idle blur on the hero board, px. Set 0 to disable the teaser. */
    blurPx: 3,
    /** Idle saturation (1 = full color). */
    saturate: 0.92,
    /** Idle scale — the tiny settle-in on departure. 1 disables it. */
    idleScale: 0.995,
  },

  /* ── Roster rail rows ───────────────────────────────────────────────── */
  roster: {
    rowPortraitSize: 44,
    rowRadius: 12,
  },

  /* ── Compact time controls ────────────────────────────────────────────
   * TODO — verify ids against components/GameOptions.tsx before shipping:
   * the preset id strings ("1+0" style), customId, noClockId, and the
   * ColorChoice values in `colors` below. A mismatch never white-screens:
   * resolveTimeControl is wrapped and falls back to fallbackId. */
  timeControls: {
    chipMinWidth: 62,
    customId: "custom", // TODO: verify against GameOptions.tsx
    noClockId: "none", // TODO: verify against GameOptions.tsx
    fallbackId: "10+0", // must exist in GameOptions' preset list
    defaultGroup: "rapid" as TcCategory,
    groups: [
      {
        id: "bullet",
        label: "Bullet",
        presets: [
          { id: "1+0", label: "1 + 0" },
          { id: "2+1", label: "2 + 1" },
        ],
      },
      {
        id: "blitz",
        label: "Blitz",
        presets: [
          { id: "3+0", label: "3 + 0" },
          { id: "3+2", label: "3 + 2" },
          { id: "5+0", label: "5 + 0" },
          { id: "5+3", label: "5 + 3" },
        ],
      },
      {
        id: "rapid",
        label: "Rapid",
        presets: [
          { id: "10+0", label: "10 + 0" },
          { id: "10+5", label: "10 + 5" },
          { id: "15+10", label: "15 + 10" },
        ],
      },
      {
        id: "classical",
        label: "Classical",
        presets: [{ id: "30+20", label: "30 + 20" }],
      },
    ] as TcGroup[],
  },

  /* ── Play-as segmented control ──────────────────────────────────────── */
  colors: [
    { id: "white" as ColorChoice, label: "White", glyph: "♔" },
    { id: "random" as ColorChoice, label: "Random", glyph: "⚄" },
    { id: "black" as ColorChoice, label: "Black", glyph: "♚" },
  ] as { id: ColorChoice; label: string; glyph: string }[],

  /* ── Quips — one line per character, on the collapsed roster row ──────
   * The longer personality text stays in the (i) modal (honesty rule).
   * Keys are the real character ids from lib/characters.ts. */
  quips: {
    "rookie-ruby": "Oops — was that piece important?",
    "beginner-ben": "I saw this opening in a video once.",
    "casual-clara": "No pressure. It's just chess.",
    "club-player-carl": "Opening prep: bulletproof. After that, vibes.",
    "steady-sofia": "I don't give gifts. Earn it.",
    "tactician-theo": "That fork? Saw it three moves ago.",
    "club-champion-chloe": "Club champion. Three years running.",
    "expert-elias": "The position tells me what to play.",
    "veteran-viktor": "Thirty years of patterns. Yours are showing.",
    "master-mira": "You have a plan. I have the refutation.",
    "grandmaster-goran": "Every mistake you make, I write down.",
    "the-machine": "I do not hate you. I calculate you.",
  } as Record<string, string>,

  /* ── Hero captions ──────────────────────────────────────────────────── */
  copy: {
    /** Prefix before the signature line's opening name. */
    signaturePrefix: "Signature: ",
    /** When the top line has no opening name. */
    signatureFallback: "A page from their repertoire",
    /** While repertoire data is still loading. */
    loading: "Repertoire loading…",
    /** Stockfish-souled bots have no repertoire — the bare board is their truth. */
    stockfish: "No habits. No tells.",
    /** During the departure transition. */
    departing: "Starting position. Good luck.",
    /** Custom (Lab) bots — no learned repertoire yet. */
    custom: "Fresh from the Lab.",
  },
};
