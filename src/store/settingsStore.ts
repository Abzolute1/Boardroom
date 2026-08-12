import { create } from "zustand";
import { DEFAULT_SETTINGS } from "../constants";
import { debounce, readJson, writeJson } from "../lib/persistence";
import { configureSounds } from "../lib/sounds";
import type { Settings } from "../types";

const FILE = "settings.json";

const persistDebounced = debounce((settings: Settings) => {
  void writeJson(FILE, settings);
}, 500);

interface SettingsStore {
  settings: Settings;
  loaded: boolean;
  /** Transient piece-set preview while hovering the settings grid (§8). */
  previewPieceSet: string | null;
  setPreviewPieceSet: (set: string | null) => void;
  load: () => Promise<void>;
  update: (patch: Partial<Settings>) => void;
  updateSounds: (patch: Partial<Settings["sounds"]>) => void;
  updateSoundToggles: (patch: Partial<Settings["sounds"]["toggles"]>) => void;
  updateBehavior: (patch: Partial<Settings["behavior"]>) => void;
  updateLastSetup: (patch: Partial<Settings["lastSetup"]>) => void;
}

function applySideEffects(settings: Settings): void {
  configureSounds(settings.sounds.volume, settings.sounds.muted);
  persistDebounced(settings);
}

export const useSettingsStore = create<SettingsStore>((set, get) => ({
  settings: DEFAULT_SETTINGS,
  loaded: false,
  previewPieceSet: null,
  setPreviewPieceSet: (set_) => set({ previewPieceSet: set_ }),

  load: async () => {
    const saved = await readJson<Settings>(FILE);
    // Deep-merge with defaults so new keys added in later versions appear.
    const settings: Settings = saved
      ? {
          ...DEFAULT_SETTINGS,
          ...saved,
          sounds: {
            ...DEFAULT_SETTINGS.sounds,
            ...saved.sounds,
            toggles: { ...DEFAULT_SETTINGS.sounds.toggles, ...saved.sounds?.toggles },
          },
          behavior: { ...DEFAULT_SETTINGS.behavior, ...saved.behavior },
          lastSetup: { ...DEFAULT_SETTINGS.lastSetup, ...saved.lastSetup },
        }
      : DEFAULT_SETTINGS;
    configureSounds(settings.sounds.volume, settings.sounds.muted);
    set({ settings, loaded: true });
  },

  update: (patch) => {
    const prev = get().settings;
    const settings = { ...prev, ...patch };
    set({ settings });
    applySideEffects(settings);
    // Live-apply the Maia device override (§2.2). Dynamic import guards
    // against import cycles with the engine layer.
    if (patch.maiaDevice && patch.maiaDevice !== prev.maiaDevice) {
      const device = patch.maiaDevice;
      void import("../lib/maia").then((m) => m.maiaSetDevice(device)).catch(() => {});
    }
  },

  updateSounds: (patch) => {
    const settings = { ...get().settings, sounds: { ...get().settings.sounds, ...patch } };
    set({ settings });
    applySideEffects(settings);
  },

  updateSoundToggles: (patch) => {
    const s = get().settings;
    const settings = {
      ...s,
      sounds: { ...s.sounds, toggles: { ...s.sounds.toggles, ...patch } },
    };
    set({ settings });
    applySideEffects(settings);
  },

  updateBehavior: (patch) => {
    const s = get().settings;
    const settings = { ...s, behavior: { ...s.behavior, ...patch } };
    set({ settings });
    applySideEffects(settings);
  },

  updateLastSetup: (patch) => {
    const s = get().settings;
    const settings = { ...s, lastSetup: { ...s.lastSetup, ...patch } };
    set({ settings });
    applySideEffects(settings);
  },
}));
