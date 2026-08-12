import { create } from "zustand";

/**
 * Debug-mode diagnostics store (Settings → Behavior → "Debug panel").
 *
 * Producers anywhere in the app call `reportDebug(...)`; it is a no-op unless
 * debug mode is enabled, so instrumentation stays cheap and side-effect free
 * in normal play. This module imports nothing from the app (no cycles) and
 * has no side effects at import time, so tests can import it unmocked.
 */

export type DebugEntry = {
  /** Date.now(), added by reportDebug. */
  ts: number;
  category: "maia" | "stockfish" | "error-model" | "book" | "openings" | "timing" | "system";
  summary: string;
  detail?: Record<string, string | number | boolean | null>;
};

/** Live per-engine search stats shown in the DebugPanel's "Live search" section. */
export interface LiveSearchStats {
  depth: number;
  scoreCp: number | null;
  mateIn: number | null;
  nodes?: number;
  nps?: number;
  /** Date.now() of the last info event that fed this entry. */
  updatedAt: number;
}

export const DEBUG_BUFFER_CAP = 200;

interface DebugStore {
  /** Mirrors settings.behavior.debugMode (wired up in App.tsx). */
  enabled: boolean;
  /** Ring buffer of the last DEBUG_BUFFER_CAP entries, oldest → newest. */
  entries: DebugEntry[];
  latest: {
    analysis: LiveSearchStats | null;
    play: LiveSearchStats | null;
  };
  setEnabled: (on: boolean) => void;
  setLatest: (engine: "analysis" | "play", stats: Omit<LiveSearchStats, "updatedAt">) => void;
  clear: () => void;
}

export const useDebugStore = create<DebugStore>((set, get) => ({
  enabled: false,
  entries: [],
  latest: { analysis: null, play: null },

  setEnabled: (on) => {
    if (get().enabled === on) return;
    set({ enabled: on });
  },

  setLatest: (engine, stats) =>
    set((s) => ({
      latest: { ...s.latest, [engine]: { ...stats, updatedAt: Date.now() } },
    })),

  clear: () => set({ entries: [], latest: { analysis: null, play: null } }),
}));

/** Append an entry to the decision log. No-op when debug mode is off. */
export function reportDebug(e: Omit<DebugEntry, "ts">): void {
  const s = useDebugStore.getState();
  if (!s.enabled) return;
  const entry: DebugEntry = { ...e, ts: Date.now() };
  const entries = s.entries.length >= DEBUG_BUFFER_CAP ? [...s.entries.slice(1), entry] : [...s.entries, entry];
  useDebugStore.setState({ entries });
}
