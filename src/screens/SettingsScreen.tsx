import { useEffect, useMemo, useState, type ReactNode } from "react";
import { useNavigate } from "react-router-dom";
import { Search } from "lucide-react";
import MaiaDownload from "../components/MaiaDownload";
import Toggle from "../components/Toggle";
import { BOARD_THEMES, PIECE_SETS } from "../constants";
import {
  maiaDeleteModel,
  maiaSetDevice,
  maiaStatus,
  type MaiaStatus,
} from "../lib/maia";
import { pieceUrl } from "../lib/pieces";
import {
  getTimeModelStatus,
  timeModelDelete,
  timeModelInstall,
  timeModelSetDevice,
  type TimeModelDevice,
  type TimeModelStatus,
} from "../lib/timeModel";
import { reanalyze, stopAnalysisExternal } from "../store/gameStore";
import { useSettingsStore } from "../store/settingsStore";
import type { MaiaDeviceSetting, Settings } from "../types";

/**
 * Settings panel (§8): searchable, everything applies live, changes persist
 * immediately (debounced 500ms in the store).
 */

interface Entry {
  section: string;
  name: string;
  desc: string;
  control: ReactNode;
}

const SHORTCUTS: [string, string][] = [
  ["F", "Flip board"],
  ["← / →", "Navigate move list (review mode)"],
  ["Home / End", "Jump to start / live position"],
  ["Esc", "Clear annotations, cancel premove"],
  ["T", "Takeback"],
  ["N", "New game"],
];

export default function SettingsScreen() {
  const { settings, update, updateSounds, updateSoundToggles, updateBehavior, setPreviewPieceSet } =
    useSettingsStore();
  const [query, setQuery] = useState("");
  const navigate = useNavigate();

  // Esc closes the settings panel (§5).
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      const target = e.target as HTMLElement;
      if (target.matches("input, textarea, select")) return;
      if (e.key === "Escape") navigate(-1);
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [navigate]);

  const entries: Entry[] = [
    /* ── Board ── */
    {
      section: "Board",
      name: "Board theme",
      desc: "Square colors of the chess board",
      control: (
        <div className="grid grid-cols-3 gap-2">
          {BOARD_THEMES.map((t) => (
            <button
              key={t.id}
              onClick={() => update({ boardTheme: t.id })}
              className="flex cursor-pointer flex-col items-center gap-1 rounded-lg p-2 transition-transform hover:scale-[1.03]"
              style={{
                background: "var(--panel-2)",
                outline: settings.boardTheme === t.id ? "2px solid var(--accent)" : "none",
              }}
            >
              <span className="flex h-8 w-8 overflow-hidden rounded">
                <span className="h-full w-1/2" style={{ background: t.light }} />
                <span className="h-full w-1/2" style={{ background: t.dark }} />
              </span>
              <span className="text-xs">{t.name}</span>
            </button>
          ))}
        </div>
      ),
    },
    {
      section: "Board",
      name: "Coordinates",
      desc: "Show a–h and 1–8 labels inside the board edges",
      control: (
        <Toggle
          on={settings.behavior.coordinates}
          onChange={(v) => updateBehavior({ coordinates: v })}
        />
      ),
    },

    /* ── Pieces ── */
    {
      section: "Pieces",
      name: "Piece set",
      desc: "Hover a set to preview it on the board; click to keep it",
      control: (
        <div className="grid grid-cols-3 gap-2">
          {PIECE_SETS.map((set) => (
            <button
              key={set}
              onClick={() => update({ pieceSet: set })}
              onMouseEnter={() => setPreviewPieceSet(set)}
              onMouseLeave={() => setPreviewPieceSet(null)}
              className="flex cursor-pointer flex-col items-center gap-1 rounded-lg p-2 capitalize transition-transform hover:scale-[1.03]"
              style={{
                background: "var(--panel-2)",
                outline: settings.pieceSet === set ? "2px solid var(--accent)" : "none",
              }}
            >
              <span className="flex">
                <img src={pieceUrl(set, "w", "n")} alt="" className="h-8 w-8" draggable={false} />
                <img src={pieceUrl(set, "b", "n")} alt="" className="h-8 w-8" draggable={false} />
              </span>
              <span className="text-xs">{set}</span>
            </button>
          ))}
        </div>
      ),
    },

    /* ── Sounds ── */
    {
      section: "Sounds",
      name: "Master volume",
      desc: "Overall sound volume",
      control: (
        <input
          type="range"
          min={0}
          max={100}
          value={Math.round(settings.sounds.volume * 100)}
          onChange={(e) => updateSounds({ volume: Number(e.target.value) / 100 })}
          className="w-48 accent-[var(--accent)]"
        />
      ),
    },
    {
      section: "Sounds",
      name: "Mute all",
      desc: "Silence every sound",
      control: <Toggle on={settings.sounds.muted} onChange={(v) => updateSounds({ muted: v })} />,
    },
    ...(
      [
        ["move", "Move sounds", "Play a sound when either side moves"],
        ["capture", "Capture sounds", "Distinct sound for captures"],
        ["check", "Check sounds", "Distinct sound when a king is checked"],
        ["castle", "Castle sounds", "Distinct sound for castling"],
        ["gameEnd", "Game-end sounds", "Win / loss / draw stingers"],
        ["lowTime", "Low-time warning", "Warning sound at 10 seconds remaining"],
      ] as [keyof Settings["sounds"]["toggles"], string, string][]
    ).map(([key, name, desc]) => ({
      section: "Sounds",
      name,
      desc,
      control: (
        <Toggle on={settings.sounds.toggles[key]} onChange={(v) => updateSoundToggles({ [key]: v })} />
      ),
    })),

    /* ── Engine ── */
    {
      section: "Engine",
      name: "Maia device",
      desc: "Execution provider for the Maia neural network",
      control: <MaiaDeviceControl />,
    },
    {
      section: "Engine",
      name: "Maia model",
      desc: "The Maia 2 neural network weights (~89 MB, one-time download)",
      control: <MaiaModelControl />,
    },
    {
      section: "Engine",
      name: "Time model",
      desc: "Learned human think-time model for bot clock behavior (Characters and Lab bots)",
      control: <TimeModelControl />,
    },

    /* ── Behavior ── */
    {
      section: "Behavior",
      name: "Legal move dots",
      desc: "Show dots and capture rings for legal targets when a piece is selected",
      control: <Toggle on={settings.behavior.legalDots} onChange={(v) => updateBehavior({ legalDots: v })} />,
    },
    {
      section: "Behavior",
      name: "Last-move highlight",
      desc: "Tint the from/to squares of the previous move",
      control: (
        <Toggle on={settings.behavior.lastMoveHighlight} onChange={(v) => updateBehavior({ lastMoveHighlight: v })} />
      ),
    },
    {
      section: "Behavior",
      name: "Check highlight",
      desc: "Red glow on the checked king's square",
      control: <Toggle on={settings.behavior.checkHighlight} onChange={(v) => updateBehavior({ checkHighlight: v })} />,
    },
    {
      section: "Behavior",
      name: "Board animation",
      desc: "Animate piece movement (~180ms slide)",
      control: <Toggle on={settings.behavior.boardAnimation} onChange={(v) => updateBehavior({ boardAnimation: v })} />,
    },
    {
      section: "Behavior",
      name: "Eval bar",
      desc: "Show the engine evaluation bar next to the board",
      control: (
        <Toggle
          on={settings.behavior.evalBar}
          onChange={(v) => {
            updateBehavior({ evalBar: v });
            // Analysis engine idles when off, re-arms when on (§3 lifecycle).
            if (v) reanalyze();
            else stopAnalysisExternal();
          }}
        />
      ),
    },
    {
      section: "Behavior",
      name: "Debug panel",
      desc: "Show a live backend diagnostics panel next to the board: engine device, thinking time, search nodes, error-model decisions.",
      control: <Toggle on={settings.behavior.debugMode} onChange={(v) => updateBehavior({ debugMode: v })} />,
    },
    {
      section: "Behavior",
      name: "Auto-queen promotion",
      desc: "Reserved for a future release — the promotion picker is always used",
      control: <Toggle on={settings.behavior.autoQueen} onChange={(v) => updateBehavior({ autoQueen: v })} disabled />,
    },
  ];

  const q = query.trim().toLowerCase();
  const filtered = useMemo(
    () => (q ? entries.filter((e) => `${e.name} ${e.desc}`.toLowerCase().includes(q)) : entries),
    // eslint-disable-next-line react-hooks/exhaustive-deps
    [q, settings],
  );

  const sections = useMemo(() => {
    const order = ["Board", "Pieces", "Sounds", "Engine", "Behavior", "Shortcuts"];
    const map = new Map<string, Entry[]>();
    for (const e of filtered) {
      map.set(e.section, [...(map.get(e.section) ?? []), e]);
    }
    return order.filter((s) => map.has(s) || (s === "Engine" || s === "Shortcuts") && !q).map((s) => [s, map.get(s) ?? []] as const);
  }, [filtered, q]);

  return (
    <div className="mx-auto flex h-full w-full max-w-3xl flex-col gap-4 overflow-y-auto p-6">
      <div className="flex items-center gap-3">
        <h1 className="text-2xl font-bold">Settings</h1>
        <div className="relative flex-1">
          <Search size={16} className="absolute left-3 top-1/2 -translate-y-1/2 text-[var(--text-dim)]" />
          <input
            value={query}
            onChange={(e) => setQuery(e.target.value)}
            placeholder="Search settings…"
            className="w-full rounded-lg bg-[var(--panel)] py-2 pl-9 pr-3 text-sm outline-none placeholder:text-[var(--text-dim)] focus:ring-1 focus:ring-[var(--accent)]"
          />
        </div>
      </div>

      {sections.map(([section, items]) => (
        <section key={section}>
          <h2 className="mb-2 text-sm font-bold uppercase tracking-wider text-[var(--text-dim)]">{section}</h2>
          <div className="flex flex-col gap-2">
            {section === "Engine" && <EngineInfo />}
            {section === "Shortcuts" && (
              <div className="rounded-lg p-3" style={{ background: "var(--panel)" }}>
                {SHORTCUTS.map(([key, action]) => (
                  <div key={key} className="flex items-center justify-between py-1 text-sm">
                    <span>{action}</span>
                    <kbd className="rounded bg-[var(--panel-2)] px-2 py-0.5 font-mono text-xs">{key}</kbd>
                  </div>
                ))}
              </div>
            )}
            {items.map((e) => (
              <div
                key={e.name}
                className="flex items-center justify-between gap-4 rounded-lg p-3"
                style={{ background: "var(--panel)" }}
              >
                <div className="min-w-0">
                  <div className="text-sm font-semibold">{e.name}</div>
                  <div className="text-xs text-[var(--text-dim)]">{e.desc}</div>
                </div>
                <div className="shrink-0">{e.control}</div>
              </div>
            ))}
          </div>
        </section>
      ))}
      {filtered.length === 0 && q && (
        <div className="p-4 text-sm text-[var(--text-dim)]">No settings match “{query}”.</div>
      )}
    </div>
  );
}

/** Read-only engine status (allocation is fixed by §3). */
function EngineInfo() {
  const cores = navigator.hardwareConcurrency || 4;
  return (
    <div className="rounded-lg p-3 text-sm" style={{ background: "var(--panel)" }}>
      <div className="font-semibold">Stockfish 18 (bundled, native AVX2)</div>
      <div className="mt-1 text-xs text-[var(--text-dim)]">
        Play engine: {Math.max(1, cores - 2)} threads · 512 MB hash — Analysis engine: 2 threads ·
        128 MB hash · analysis depth 14
      </div>
    </div>
  );
}

/** Live Maia device status + Auto / CUDA / CPU override (§2.2). */
function MaiaDeviceControl() {
  const { settings, update } = useSettingsStore();
  const [status, setStatus] = useState<MaiaStatus | null>(null);

  useEffect(() => {
    void maiaStatus().then(setStatus).catch(() => setStatus(null));
  }, []);

  const choose = async (device: MaiaDeviceSetting) => {
    update({ maiaDevice: device }); // persists + live-applies via the store
    try {
      setStatus(await maiaSetDevice(device));
    } catch {
      // status refresh is best-effort
    }
  };

  const statusText = !status
    ? "checking…"
    : !status.modelPresent || !status.device
      ? "not loaded"
      : status.device === "cuda"
        ? "CUDA"
        : status.fallbackReason
          ? `CPU (auto-fallback: ${status.fallbackReason})`
          : "CPU";

  // Spec: CPU fallback must warn in Settings.
  const warnCpu = status?.device === "cpu" && settings.maiaDevice !== "cpu";

  return (
    <div className="flex flex-col items-end gap-1.5">
      <div className="text-xs text-[var(--text-dim)]">{statusText}</div>
      <div className="flex gap-1">
        {(["auto", "cuda", "cpu"] as const).map((d) => (
          <button
            key={d}
            onClick={() => void choose(d)}
            className="cursor-pointer rounded-lg px-3 py-1.5 text-xs capitalize transition-colors"
            style={{
              background: settings.maiaDevice === d ? "var(--accent)" : "var(--panel-2)",
              color: settings.maiaDevice === d ? "#161512" : "var(--text)",
              fontWeight: settings.maiaDevice === d ? 700 : 400,
            }}
          >
            {d}
          </button>
        ))}
      </div>
      {warnCpu && (
        <div className="max-w-56 text-right text-xs" style={{ color: "var(--danger)" }}>
          CUDA was requested but unavailable — Maia is running on CPU and will be slower.
        </div>
      )}
    </div>
  );
}

/** Maia model presence / size with re-download and delete (§2.2, §7). */
function MaiaModelControl() {
  const [status, setStatus] = useState<MaiaStatus | null>(null);
  const [confirming, setConfirming] = useState(false);
  const [downloading, setDownloading] = useState(false);

  const refresh = () => void maiaStatus().then(setStatus).catch(() => setStatus(null));
  useEffect(refresh, []);

  if (downloading) {
    return (
      <div className="w-72">
        <MaiaDownload
          onDone={() => {
            setDownloading(false);
            refresh();
          }}
          onCancel={() => {
            setDownloading(false);
            refresh();
          }}
        />
      </div>
    );
  }

  const sizeMb =
    status?.modelSizeBytes != null ? (status.modelSizeBytes / 1_000_000).toFixed(1) : null;

  return (
    <div className="flex flex-col items-end gap-1.5">
      <div className="text-xs text-[var(--text-dim)]">
        {!status
          ? "checking…"
          : status.modelPresent
            ? `Present${sizeMb ? ` · ${sizeMb} MB` : ""}`
            : "Not downloaded"}
      </div>
      {!confirming ? (
        <div className="flex gap-1">
          <button
            onClick={() => setDownloading(true)}
            className="cursor-pointer rounded-lg px-3 py-1.5 text-xs transition-colors hover:bg-[var(--panel-2)]"
            style={{ background: "var(--panel-2)" }}
          >
            Re-download
          </button>
          {status?.modelPresent && (
            <button
              onClick={() => setConfirming(true)}
              className="cursor-pointer rounded-lg px-3 py-1.5 text-xs transition-colors hover:bg-[var(--panel-2)]"
              style={{ color: "var(--danger)" }}
            >
              Delete
            </button>
          )}
        </div>
      ) : (
        <div className="flex items-center gap-1 text-xs">
          <span className="mr-1 text-[var(--text-dim)]">Delete the model?</span>
          <button
            onClick={() => {
              setConfirming(false);
              void maiaDeleteModel().then(refresh).catch(refresh);
            }}
            className="cursor-pointer rounded-lg px-3 py-1.5 font-semibold text-white"
            style={{ background: "var(--danger)" }}
          >
            Delete
          </button>
          <button
            onClick={() => setConfirming(false)}
            className="cursor-pointer rounded-lg px-3 py-1.5 transition-colors hover:bg-[var(--panel-2)]"
          >
            Cancel
          </button>
        </div>
      )}
    </div>
  );
}

/** Phase 3 time model: presence/size, device override, install and delete.
 * Mirrors the Maia controls, but the model is a local copy from the repo's
 * training/output/ — no download progress UI. */
function TimeModelControl() {
  const [status, setStatus] = useState<TimeModelStatus | null>(null);
  const [confirming, setConfirming] = useState(false);
  const [installing, setInstalling] = useState(false);
  const [installError, setInstallError] = useState<string | null>(null);

  const refresh = () => void getTimeModelStatus().then(setStatus).catch(() => setStatus(null));
  useEffect(refresh, []);

  const choose = async (device: TimeModelDevice) => {
    try {
      setStatus(await timeModelSetDevice(device));
    } catch {
      // status refresh is best-effort
    }
  };

  const install = async () => {
    setInstalling(true);
    setInstallError(null);
    try {
      setStatus(await timeModelInstall());
    } catch (e) {
      setInstallError(String(e));
      refresh();
    } finally {
      setInstalling(false);
    }
  };

  const sizeKb = status?.sizeBytes != null ? Math.round(status.sizeBytes / 1000) : null;
  const deviceText = status?.activeDevice
    ? status.activeDevice.toUpperCase() +
      (status.fallbackReason ? ` (auto-fallback: ${status.fallbackReason})` : "")
    : null;

  return (
    <div className="flex flex-col items-end gap-1.5">
      <div className="text-xs text-[var(--text-dim)]">
        {!status
          ? "checking…"
          : status.present
            ? `${(status.activeVersion ?? "").toUpperCase()}${sizeKb !== null ? ` · ${sizeKb} KB` : ""}${deviceText ? ` · ${deviceText}` : ""}`
            : "Not installed"}
      </div>
      {status?.present && (
        <div className="flex gap-1">
          {(["auto", "cuda", "cpu"] as const).map((d) => (
            <button
              key={d}
              onClick={() => void choose(d)}
              className="cursor-pointer rounded-lg px-3 py-1.5 text-xs capitalize transition-colors"
              style={{
                background: status.device === d ? "var(--accent)" : "var(--panel-2)",
                color: status.device === d ? "#161512" : "var(--text)",
                fontWeight: status.device === d ? 700 : 400,
              }}
            >
              {d}
            </button>
          ))}
        </div>
      )}
      {!confirming ? (
        <div className="flex gap-1">
          <button
            onClick={() => void install()}
            disabled={installing}
            className="cursor-pointer rounded-lg px-3 py-1.5 text-xs transition-colors hover:brightness-125 disabled:cursor-not-allowed disabled:opacity-50"
            style={{ background: "var(--panel-2)" }}
          >
            {installing ? "Installing…" : status?.present ? "Reinstall from training output" : "Install from training output"}
          </button>
          {status?.present && (
            <button
              onClick={() => setConfirming(true)}
              className="cursor-pointer rounded-lg px-3 py-1.5 text-xs transition-colors hover:bg-[var(--panel-2)]"
              style={{ color: "var(--danger)" }}
            >
              Delete
            </button>
          )}
        </div>
      ) : (
        <div className="flex items-center gap-1 text-xs">
          <span className="mr-1 text-[var(--text-dim)]">Delete the time model?</span>
          <button
            onClick={() => {
              setConfirming(false);
              void timeModelDelete().then(refresh).catch(refresh);
            }}
            className="cursor-pointer rounded-lg px-3 py-1.5 font-semibold text-white"
            style={{ background: "var(--danger)" }}
          >
            Delete
          </button>
          <button
            onClick={() => setConfirming(false)}
            className="cursor-pointer rounded-lg px-3 py-1.5 transition-colors hover:bg-[var(--panel-2)]"
          >
            Cancel
          </button>
        </div>
      )}
      {installError && (
        <div className="max-w-64 text-right text-xs" style={{ color: "var(--danger)" }}>
          {installError}
        </div>
      )}
    </div>
  );
}
