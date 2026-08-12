import { useEffect, useState } from "react";
import { HashRouter, Link, Route, Routes, useLocation, useNavigate } from "react-router-dom";
import { Crown, Settings as SettingsIcon, Swords, UserRound } from "lucide-react";
import { useDebugStore } from "./lib/debug";
import { engineVerify } from "./lib/engine";
import { initErrorModelCalibration } from "./lib/errorModel";
import { maiaSetDevice } from "./lib/maia";
import { deleteFile, readJson } from "./lib/persistence";
import { initSounds } from "./lib/sounds";
import { initUserRating } from "./lib/userRating";
import TuningDrawer from "./components/dev/TuningDrawer";
import AnalysisScreen from "./screens/AnalysisScreen";
import GameScreen from "./screens/GameScreen";
import PlayScreen from "./screens/PlayScreen";
import ProfileScreen from "./screens/ProfileScreen";
import SettingsScreen from "./screens/SettingsScreen";
import { useGameStore } from "./store/gameStore";
import { useSettingsStore } from "./store/settingsStore";
import type { EngineVerifyResult, SavedGame } from "./types";

export default function App() {
  return (
    <HashRouter>
      <Shell />
    </HashRouter>
  );
}

function Shell() {
  const settingsLoaded = useSettingsStore((s) => s.loaded);
  const loadSettings = useSettingsStore((s) => s.load);
  const toast = useGameStore((s) => s.toast);
  const dismissToast = useGameStore((s) => s.dismissToast);
  const [verify, setVerify] = useState<EngineVerifyResult | null>(null);
  const [resume, setResume] = useState<SavedGame | null>(null);

  useEffect(() => {
    initSounds();
    void loadSettings();
    void engineVerify().then(setVerify);
    // Phase 3: swap in calibrated error-model tables if the override file
    // exists (fire-and-forget; absent/invalid → hand-tuned defaults).
    void initErrorModelCalibration();
    // Phase 4: load the user-strength estimate into its module cache
    // (fire-and-forget; absent/invalid file → 1200/350 seed).
    void initUserRating();
    void readJson<SavedGame>("current_game.json").then((saved) => {
      if (saved && saved.moves) setResume(saved);
    });
  }, [loadSettings]);

  // Apply the persisted Maia device override once settings + engine verify are
  // done (§2.2). Fire-and-forget: a missing model or slow init never blocks startup.
  useEffect(() => {
    if (!settingsLoaded || !verify?.ok) return;
    void maiaSetDevice(useSettingsStore.getState().settings.maiaDevice).catch(() => {});
  }, [settingsLoaded, verify]);

  // Mirror settings.behavior.debugMode into the debug store (kept here rather
  // than inside lib/debug.ts so the debug module stays import-side-effect free).
  useEffect(() => {
    const apply = (on: boolean) => useDebugStore.getState().setEnabled(on);
    apply(useSettingsStore.getState().settings.behavior.debugMode);
    return useSettingsStore.subscribe((s) => apply(s.settings.behavior.debugMode));
  }, []);

  useEffect(() => {
    if (!toast) return;
    const t = setTimeout(dismissToast, 3000);
    return () => clearTimeout(t);
  }, [toast, dismissToast]);

  if (!settingsLoaded || verify === null) {
    return (
      <div className="flex h-full items-center justify-center text-[var(--text-dim)]">Loading…</div>
    );
  }

  if (!verify.ok) {
    return (
      <div className="flex h-full items-center justify-center p-8">
        <div className="max-w-lg rounded-xl p-8" style={{ background: "var(--panel)" }}>
          <h1 className="mb-2 text-xl font-bold text-[var(--danger)]">Chess engine not found</h1>
          <p className="mb-3 text-sm">
            Boardroom bundles Stockfish and could not start it. Expected binary path:
          </p>
          <code className="mb-3 block rounded bg-[var(--panel-2)] p-2 text-xs">
            {verify.path || "resources/engines/stockfish (or system stockfish)"}
          </code>
          <p className="text-sm text-[var(--text-dim)]">{verify.error}</p>
        </div>
      </div>
    );
  }

  return (
    <div className="flex h-full flex-col">
      <TopNav />
      <main className="min-h-0 flex-1">
        <Routes>
          <Route path="/" element={<PlayScreen />} />
          <Route path="/play" element={<GameScreen />} />
          <Route path="/analysis" element={<AnalysisScreen />} />
          <Route path="/profile" element={<ProfileScreen />} />
          <Route path="/settings" element={<SettingsScreen />} />
        </Routes>
      </main>
      {resume && <ResumeDialog saved={resume} onClose={() => setResume(null)} />}
      {/* Dev-only tuning drawer — renders nothing in production builds. */}
      <TuningDrawer />
      {toast && (
        <div
          className="fixed bottom-6 left-1/2 z-50 -translate-x-1/2 rounded-lg px-4 py-2 text-sm shadow-lg"
          style={{ background: "var(--panel-2)", border: "1px solid var(--accent)" }}
        >
          {toast.message}
        </div>
      )}
    </div>
  );
}

/** Nav is future-ready (§11): adding Puzzles/Openings is a one-line change. */
const NAV_ITEMS: { to: string; label: string; icon: React.ReactNode }[] = [
  { to: "/", label: "Play", icon: <Swords size={16} /> },
  { to: "/profile", label: "Profile", icon: <UserRound size={16} /> },
  // Phase 2+: { to: "/puzzles", label: "Puzzles", icon: <Puzzle size={16} /> },
  // Phase 2+: { to: "/openings", label: "Openings", icon: <BookOpen size={16} /> },
];

function TopNav() {
  const location = useLocation();
  return (
    <header
      className="flex h-12 shrink-0 items-center gap-4 px-4"
      style={{ background: "var(--panel)", borderBottom: "1px solid rgba(255,255,255,0.06)" }}
    >
      <Link to="/" className="flex items-center gap-2 font-bold" style={{ color: "var(--accent)" }}>
        <Crown size={18} />
        Boardroom
      </Link>
      <nav className="flex items-center gap-1">
        {NAV_ITEMS.map((item) => (
          <Link
            key={item.to}
            to={item.to}
            className="flex items-center gap-1.5 rounded-lg px-3 py-1.5 text-sm transition-colors hover:bg-[var(--panel-2)]"
            style={{
              color: location.pathname === item.to ? "var(--accent)" : "var(--text)",
              fontWeight: location.pathname === item.to ? 600 : 400,
            }}
          >
            {item.icon}
            {item.label}
          </Link>
        ))}
      </nav>
      <div className="flex-1" />
      <Link
        to="/settings"
        className="rounded-lg p-2 transition-colors hover:bg-[var(--panel-2)]"
        title="Settings"
        style={{ color: location.pathname === "/settings" ? "var(--accent)" : "var(--text)" }}
      >
        <SettingsIcon size={18} />
      </Link>
    </header>
  );
}

/** Resume offer on launch when an unfinished game exists (§9). */
function ResumeDialog({ saved, onClose }: { saved: SavedGame; onClose: () => void }) {
  const navigate = useNavigate();
  const resumeGame = useGameStore((s) => s.resumeGame);
  return (
    <div className="fixed inset-0 z-40 flex items-center justify-center bg-black/60">
      <div className="w-96 p-6" style={{ background: "var(--panel)", borderRadius: "var(--radius)" }}>
        <h2 className="mb-2 text-lg font-bold">Unfinished game</h2>
        <p className="mb-4 text-sm text-[var(--text-dim)]">
          Resume your game vs {saved.bot.name} ({saved.bot.elo})?
        </p>
        <div className="flex justify-end gap-2">
          <button
            className="cursor-pointer rounded-lg px-4 py-2 text-sm transition-colors hover:bg-[var(--panel-2)]"
            onClick={() => {
              void deleteFile("current_game.json");
              onClose();
            }}
          >
            Discard
          </button>
          <button
            className="cursor-pointer rounded-lg px-4 py-2 text-sm font-semibold text-[#161512]"
            style={{ background: "var(--accent)" }}
            onClick={() => {
              void resumeGame(saved).then(() => navigate("/play"));
              onClose();
            }}
          >
            Resume
          </button>
        </div>
      </div>
    </div>
  );
}
