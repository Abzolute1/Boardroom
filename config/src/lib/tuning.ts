/* ────────────────────────────────────────────────────────────────────────
 * Boardroom — tuning bus
 *
 * The machinery behind the dev tuning drawer:
 *   - a tiny pub/sub so components re-render when a knob moves
 *   - localStorage persistence for knob overrides (dev sessions)
 *
 * Components call useTuningVersion() once at the top; the drawer mutates
 * the config objects (lobbyConfig etc.) and calls emitTuning(), and every
 * subscribed screen re-renders with the new values. The config objects
 * stay the single source of truth — the drawer never duplicates them.
 * ──────────────────────────────────────────────────────────────────────── */
import { useEffect, useState } from "react";

type Listener = () => void;
const listeners = new Set<Listener>();

/** Notify all subscribed components that a knob changed. */
export function emitTuning(): void {
  listeners.forEach((l) => l());
}

/** Subscribe the calling component to knob changes. Returns a version
 *  counter — ignore the value; its change is what re-renders you. */
export function useTuningVersion(): number {
  const [v, setV] = useState(0);
  useEffect(() => {
    const bump = () => setV((x) => x + 1);
    listeners.add(bump);
    return () => {
      listeners.delete(bump);
    };
  }, []);
  return v;
}

/* ── Override persistence ─────────────────────────────────────────────── */

const STORAGE_KEY = "boardroom.tuning.v1";

export function loadOverrides(): Record<string, number | null> {
  try {
    const raw = localStorage.getItem(STORAGE_KEY);
    return raw ? (JSON.parse(raw) as Record<string, number | null>) : {};
  } catch {
    return {};
  }
}

export function saveOverride(id: string, value: number | null): void {
  const all = loadOverrides();
  if (value === null) delete all[id];
  else all[id] = value;
  try {
    localStorage.setItem(STORAGE_KEY, JSON.stringify(all));
  } catch {
    /* storage full / blocked — session-only tuning still works */
  }
}

export function clearOverrides(): void {
  try {
    localStorage.removeItem(STORAGE_KEY);
  } catch {
    /* ignore */
  }
}
