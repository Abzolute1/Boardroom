import { useEffect, useMemo, useState } from "react";
import { useNavigate } from "react-router-dom";
import { Chess } from "chess.js";
import {
  Atom,
  ChevronDown,
  FlaskConical,
  Info,
  Pencil,
  Play,
  Trash2,
  Users,
} from "lucide-react";
import { RecipeModal } from "../components/CharacterCard";
import GameOptions, { resolveTimeControl } from "../components/GameOptions";
import LabForm from "../components/LabForm";
import MaiaDownload from "../components/MaiaDownload";
import Board from "../components/Board";
import {
  BOARD_THEMES,
  ELO_ANCHORS,
  ELO_MAX,
  ELO_MIN,
  MAIA_ELO_MAX,
  MAIA_ELO_MIN,
  PURE_MAIA_ID,
  PURE_STOCKFISH_ID,
  eloLabel,
} from "../constants";
import { CHARACTER_ROSTER, getCharacter, type CharacterDef } from "../lib/characters";
import { deleteCustomBot, loadCustomBots } from "../lib/customBots";
import { maiaStatus } from "../lib/maia";
import {
  ensureRepertoiresLoaded,
  getCachedRepertoire,
  repertoireNames,
  type Repertoire,
  type RepertoireLine,
} from "../lib/repertoires";
import { formatRecord, loadStats } from "../lib/stats";
import { useGameStore } from "../store/gameStore";
import { useSettingsStore } from "../store/settingsStore";
import type { BotStats, ColorChoice, CustomBot, GameSetup, LabRecipe } from "../types";
import rubyImg from "../assets/portraits/ruby.png";
import benImg from "../assets/portraits/ben.png";
import claraImg from "../assets/portraits/clara.png";
import carlImg from "../assets/portraits/carl.png";
import sofiaImg from "../assets/portraits/sofia.png";
import theoImg from "../assets/portraits/theo.png";
import chloeImg from "../assets/portraits/chloe.png";
import eliasImg from "../assets/portraits/elias.png";
import viktorImg from "../assets/portraits/viktor.png";
import miraImg from "../assets/portraits/mira.png";
import goranImg from "../assets/portraits/goran.png";
import machineImg from "../assets/portraits/machine.png";

/** Snap threshold for the named Elo anchors (§4). */
const SNAP = 25;

type Tab = "characters" | "custom" | "pure";

const TABS: { id: Tab; label: string; icon: React.ReactNode }[] = [
  { id: "characters", label: "Characters", icon: <Users size={14} /> },
  { id: "custom", label: "Custom", icon: <FlaskConical size={14} /> },
  { id: "pure", label: "Pure", icon: <Atom size={14} /> },
];

const CUSTOM_COLOR = "#64748B"; // neutral monogram tile for custom bots

const START_FEN = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1";

/** Departure beat: hero board unblurs into the starting position before we
 * navigate to /play. Kept short on purpose — "not annoyingly slow". */
const REDUCED_MOTION =
  typeof window !== "undefined" &&
  typeof window.matchMedia === "function" &&
  window.matchMedia("(prefers-reduced-motion: reduce)").matches;
const DEPART_MS = REDUCED_MOTION ? 0 : 320;

const delay = (ms: number) => new Promise<void>((r) => setTimeout(r, ms));

/* ────────────────────────────────────────────────────────────────────────
 * Quips — one line per character, shown on the collapsed roster row.
 * The longer personality text stays in the (i) modal (honesty rule).
 * Keys are the real character ids from lib/characters.ts.
 * ──────────────────────────────────────────────────────────────────────── */
const QUIPS: Record<string, string> = {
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
};

/** Portrait assets (src/assets/portraits/), keyed by character id from
 * lib/characters.ts. Any key that misses falls back to the monogram tile —
 * degrades, never breaks. */
const PORTRAITS: Record<string, string> = {
  "rookie-ruby": rubyImg,
  "beginner-ben": benImg,
  "casual-clara": claraImg,
  "club-player-carl": carlImg,
  "steady-sofia": sofiaImg,
  "tactician-theo": theoImg,
  "club-champion-chloe": chloeImg,
  "expert-elias": eliasImg,
  "veteran-viktor": viktorImg,
  "master-mira": miraImg,
  "grandmaster-goran": goranImg,
  "the-machine": machineImg,
};

function Portrait({
  id,
  monogram,
  color,
  size,
}: {
  id: string;
  monogram: string;
  color: string;
  size: number;
}) {
  const src = PORTRAITS[id];
  if (src) {
    return (
      <img
        src={src}
        alt=""
        width={size}
        height={size}
        className="shrink-0 rounded-lg object-cover"
        style={{ width: size, height: size }}
      />
    );
  }
  return (
    <div
      className="flex shrink-0 items-center justify-center rounded-lg font-bold text-white/90"
      style={{
        width: size,
        height: size,
        background: color,
        fontSize: size * 0.38,
        letterSpacing: "-0.02em",
      }}
    >
      {monogram}
    </div>
  );
}

/* ────────────────────────────────────────────────────────────────────────
 * Signature position — the hero board shows the selected bot's most
 * characteristic opening: the highest-weight White line in its repertoire
 * pool (learned from data, not scripted). Note: sampleLines() returns the
 * pool in weighted-random PICK order, so the signature must re-sort by
 * weight — white[0] is a random draw, not the most-played line.
 * ──────────────────────────────────────────────────────────────────────── */
function pickSignatureLine(rep: Repertoire | null): RepertoireLine | null {
  if (!rep || rep.white.length === 0) return null;
  return [...rep.white].sort((a, b) => b.weight - a.weight)[0];
}

function playLine(moves: string[]): string {
  const chess = new Chess();
  for (const m of moves.slice(0, 20)) {
    try {
      if (/^[a-h][1-8][a-h][1-8][qrbn]?$/.test(m)) {
        chess.move({ from: m.slice(0, 2), to: m.slice(2, 4), promotion: m[4] });
      } else {
        chess.move(m);
      }
    } catch {
      break; // stop at the first unparseable move — show what we have
    }
  }
  return chess.fen();
}

interface HeroPosition {
  fen: string;
  caption: string;
  moves: string[];
}

function signaturePositionFor(def: CharacterDef | null): HeroPosition {
  if (def && def.engine === "maia") {
    const rep = getCachedRepertoire(def.id, def.rating);
    const line = pickSignatureLine(rep);
    if (line) {
      return {
        fen: playLine(line.moves),
        caption: line.name ? `Signature: ${line.name}` : "A page from their repertoire",
        moves: line.moves.slice(0, 20),
      };
    }
    return { fen: START_FEN, caption: "Repertoire loading…", moves: [] };
  }
  // Stockfish-souled bots have no repertoire — the bare board is their truth.
  return { fen: START_FEN, caption: "No habits. No tells.", moves: [] };
}

/** ["e4","e5","Nf3","Nc6"] → numbered move pairs for the signature strip. */
function moveChips(sans: string[]): React.ReactNode[] {
  const out: React.ReactNode[] = [];
  for (let i = 0; i < sans.length; i += 2) {
    out.push(
      <span key={i} className="whitespace-nowrap">
        <span style={{ color: "var(--accent)" }}>{i / 2 + 1}.</span> {sans[i]}
        {sans[i + 1] ? ` ${sans[i + 1]}` : ""}
      </span>,
    );
  }
  return out;
}

/* ────────────────────────────────────────────────────────────────────────
 * Compact time controls — lobby "Option A": category pills + a single chip
 * row, quiet Custom / No clock links, segmented color choice. The full
 * GameOptions component still serves the Lab and Pure tabs.
 *
 * TODO — verify against components/GameOptions.tsx before shipping:
 *   1. Preset id strings below ("1+0" style) must match GameOptions' ids.
 *   2. CUSTOM_TC_ID / NOCLOCK_TC_ID must match its custom/no-clock ids.
 *   3. ColorChoice values ("white" | "random" | "black") must match.
 * A mismatch never white-screens: resolveTimeControl is wrapped in the
 * screen body and falls back to the default rapid preset.
 * ──────────────────────────────────────────────────────────────────────── */
type TcCategory = "bullet" | "blitz" | "rapid" | "classical";

const TC_GROUPS: { id: TcCategory; label: string; presets: { id: string; label: string }[] }[] = [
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
];

const CUSTOM_TC_ID = "custom"; // TODO: verify against GameOptions.tsx
const NOCLOCK_TC_ID = "none"; // TODO: verify against GameOptions.tsx
const FALLBACK_TC_ID = "10+0"; // must exist in GameOptions' preset list

const COLOR_CHOICES: { id: ColorChoice; label: string; glyph: string }[] = [
  { id: "white" as ColorChoice, label: "White", glyph: "♔" },
  { id: "random" as ColorChoice, label: "Random", glyph: "⚄" },
  { id: "black" as ColorChoice, label: "Black", glyph: "♚" },
];

function CompactTimeControls({
  tcId,
  customMin,
  customInc,
  color,
  onTcId,
  onCustomMin,
  onCustomInc,
  onColor,
}: {
  tcId: string;
  customMin: number;
  customInc: number;
  color: ColorChoice;
  onTcId: (id: string) => void;
  onCustomMin: (m: number) => void;
  onCustomInc: (s: number) => void;
  onColor: (c: ColorChoice) => void;
}) {
  const [group, setGroup] = useState<TcCategory>(
    () => TC_GROUPS.find((g) => g.presets.some((p) => p.id === tcId))?.id ?? "rapid",
  );
  const active = TC_GROUPS.find((g) => g.id === group) ?? TC_GROUPS[2];

  return (
    <div className="flex flex-col gap-2.5">
      {/* Category pills */}
      <div
        className="flex gap-0.5 rounded-full p-0.5"
        style={{ background: "var(--panel)" }}
      >
        {TC_GROUPS.map((g) => (
          <button
            key={g.id}
            onClick={() => setGroup(g.id)}
            className="flex-1 cursor-pointer rounded-full px-2 py-1 text-[11px] transition-colors"
            style={{
              background: group === g.id ? "var(--panel-3)" : "transparent",
              color: group === g.id ? "var(--text)" : "var(--text-dim)",
              fontWeight: group === g.id ? 600 : 400,
            }}
          >
            {g.label}
          </button>
        ))}
      </div>

      {/* One chip row for the active category */}
      <div className="flex flex-wrap gap-1.5">
        {active.presets.map((p) => (
          <button
            key={p.id}
            onClick={() => onTcId(p.id)}
            className="min-w-[62px] flex-1 cursor-pointer rounded-lg px-2 py-1.5 font-mono text-xs tabular-nums transition-colors"
            style={{
              background: tcId === p.id ? "var(--accent)" : "var(--panel)",
              color: tcId === p.id ? "#161512" : "var(--text)",
              fontWeight: tcId === p.id ? 700 : 400,
            }}
          >
            {p.label}
          </button>
        ))}
      </div>

      {/* Quiet other options */}
      <div className="flex items-center gap-3 px-0.5 text-[11px]">
        <button
          onClick={() => onTcId(CUSTOM_TC_ID)}
          className="cursor-pointer transition-colors"
          style={{
            color: tcId === CUSTOM_TC_ID ? "var(--accent)" : "var(--text-dim)",
            fontWeight: tcId === CUSTOM_TC_ID ? 600 : 400,
          }}
        >
          Custom
        </button>
        <button
          onClick={() => onTcId(NOCLOCK_TC_ID)}
          className="cursor-pointer transition-colors"
          style={{
            color: tcId === NOCLOCK_TC_ID ? "var(--accent)" : "var(--text-dim)",
            fontWeight: tcId === NOCLOCK_TC_ID ? 600 : 400,
          }}
        >
          No clock
        </button>
        {tcId === CUSTOM_TC_ID && (
          <span className="flex items-center gap-1.5 text-[var(--text-dim)]">
            <input
              type="number"
              value={customMin}
              min={1}
              onChange={(e) => onCustomMin(Math.max(1, Number(e.target.value) || 1))}
              className="w-14 rounded-md px-1.5 py-0.5 font-mono text-[11px] tabular-nums"
              style={{ background: "var(--panel)", color: "var(--text)" }}
            />
            min
            <input
              type="number"
              value={customInc}
              min={0}
              onChange={(e) => onCustomInc(Math.max(0, Number(e.target.value) || 0))}
              className="w-14 rounded-md px-1.5 py-0.5 font-mono text-[11px] tabular-nums"
              style={{ background: "var(--panel)", color: "var(--text)" }}
            />
            inc
          </span>
        )}
      </div>

      {/* Play as */}
      <div className="flex gap-1.5">
        {COLOR_CHOICES.map((c) => (
          <button
            key={c.id}
            onClick={() => onColor(c.id)}
            className="flex flex-1 cursor-pointer items-center justify-center gap-1.5 rounded-lg px-2 py-1.5 text-xs transition-colors"
            style={{
              background: color === c.id ? "var(--accent)" : "var(--panel)",
              color: color === c.id ? "#161512" : "var(--text)",
              fontWeight: color === c.id ? 700 : 400,
            }}
          >
            <span className="text-sm leading-none">{c.glyph}</span>
            {c.label}
          </button>
        ))}
      </div>
    </div>
  );
}

export default function PlayScreen() {
  const navigate = useNavigate();
  const startGame = useGameStore((s) => s.startGame);
  const showToast = useGameStore((s) => s.showToast);
  const { settings, updateLastSetup } = useSettingsStore();
  const last = settings.lastSetup;

  /* ── Last-used choices, restored on mount (§6) ─────────────────────── */
  const [tab, setTabState] = useState<Tab>(last.tab);
  const [tcId, setTcId] = useState(last.timeControlId);
  const [customMin, setCustomMin] = useState(last.customMinutes);
  const [customInc, setCustomInc] = useState(last.customIncrement);
  const [color, setColor] = useState<ColorChoice>(last.colorChoice);
  const [selectedId, setSelectedId] = useState<string>(
    last.customBotId
      ? `custom:${last.customBotId}`
      : getCharacter(last.characterBotId)
        ? last.characterBotId
        : CHARACTER_ROSTER[0].id,
  );
  const [pureEngine, setPureEngine] = useState<"maia" | "stockfish">(last.pure.engine);
  const [pureMaiaElo, setPureMaiaElo] = useState(last.pure.maiaElo);
  const [pureMaiaTemp, setPureMaiaTemp] = useState(last.pure.maiaTemperature);
  const [pureSfElo, setPureSfElo] = useState(last.pure.stockfishElo);

  /* ── Transient state ───────────────────────────────────────────────── */
  const [customBots, setCustomBots] = useState<CustomBot[]>([]);
  const [stats, setStats] = useState<Record<string, BotStats>>({});
  const [editBot, setEditBot] = useState<CustomBot | null>(null);
  const [deleteTarget, setDeleteTarget] = useState<CustomBot | null>(null);
  const [info, setInfo] = useState<{ title: string; rows: [string, string][] } | null>(null);
  const [starting, setStarting] = useState(false);
  /** Departure transition: hero unblurs into the starting position, then we
   * navigate to /play. */
  const [departing, setDeparting] = useState(false);
  /** When set, the Maia model download gate replaces the whole panel (§2.1). */
  const [gate, setGate] = useState<(() => Promise<void>) | null>(null);
  /** Flip once the repertoire data file has loaded so the hero re-renders. */
  const [repertoiresReady, setRepertoiresReady] = useState(false);

  const refreshCustomBots = () => void loadCustomBots().then(setCustomBots).catch(() => {});
  const refreshStats = () => void loadStats().then(setStats).catch(() => {});

  // Phase 4: lazy-load the opening repertoires once; the hero board reads
  // them via getCachedRepertoire and falls back to startpos until this resolves.
  useEffect(() => {
    let alive = true;
    void ensureRepertoiresLoaded().then(() => {
      if (alive) setRepertoiresReady(true);
    });
    return () => {
      alive = false;
    };
  }, []);

  // Refresh saved bots + records whenever the Characters tab gains focus.
  useEffect(() => {
    if (tab === "characters") {
      refreshCustomBots();
      refreshStats();
    }
  }, [tab]);

  // If the persisted custom-bot selection no longer exists, fall back.
  useEffect(() => {
    if (selectedId.startsWith("custom:")) {
      const id = selectedId.slice(7);
      if (!customBots.some((b) => b.id === id)) {
        setSelectedId(
          getCharacter(last.characterBotId) ? last.characterBotId : CHARACTER_ROSTER[0].id,
        );
      }
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [customBots]);

  const timeControl = useMemo(() => {
    try {
      return resolveTimeControl(tcId, customMin, customInc);
    } catch {
      // Unknown preset id (see compact-picker TODO above) — never white-screen.
      return resolveTimeControl(FALLBACK_TC_ID, 10, 0);
    }
  }, [tcId, customMin, customInc]);

  const setTab = (t: Tab) => {
    setTabState(t);
    updateLastSetup({ tab: t });
  };

  /* ── Hero board state ──────────────────────────────────────────────── */
  const selectedDef = selectedId.startsWith("custom:")
    ? null
    : (getCharacter(selectedId) ?? null);
  const selectedCustom = selectedId.startsWith("custom:")
    ? (customBots.find((b) => b.id === selectedId.slice(7)) ?? null)
    : null;

  const hero = useMemo((): HeroPosition => {
    if (departing) return { fen: START_FEN, caption: "Starting position. Good luck.", moves: [] };
    if (selectedCustom) return { fen: START_FEN, caption: "Fresh from the Lab.", moves: [] };
    return signaturePositionFor(selectedDef);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [departing, selectedId, selectedCustom, repertoiresReady]);

  const heroName = selectedCustom
    ? selectedCustom.name
    : (selectedDef?.name ?? "Pick an opponent");

  const theme = BOARD_THEMES.find((t) => t.id === settings.boardTheme) ?? BOARD_THEMES[0];

  /* ── Shared play flow: every tab funnels through startGame(setup) ───── */
  const begin = (
    setup: GameSetup,
    needsMaia: boolean,
    persist: Partial<typeof last>,
    opts?: { depart?: boolean },
  ): void => {
    updateLastSetup({
      timeControlId: tcId,
      customMinutes: customMin,
      customIncrement: customInc,
      colorChoice: color,
      tab,
      ...persist,
    });
    const launch = async () => {
      setStarting(true);
      try {
        if (opts?.depart && DEPART_MS > 0) {
          // Blur fades out into the starting position while the engine spins
          // up underneath — the two overlap, so it never feels slow.
          setDeparting(true);
          await Promise.all([startGame(setup), delay(DEPART_MS)]);
        } else {
          await startGame(setup);
        }
        navigate("/play");
      } catch (e) {
        console.error("[play] failed to start game", e);
        setDeparting(false);
        setStarting(false);
      }
    };
    if (!needsMaia) {
      void launch();
      return;
    }
    // Maia model download gate (§2.1): any Maia-based game needs the model.
    void (async () => {
      try {
        const st = await maiaStatus();
        if (!st.modelPresent) setGate(() => launch);
        else await launch();
      } catch (e) {
        console.error("[play] maia status check failed", e);
        setGate(() => launch);
      }
    })();
  };

  /* ── Tab-specific play actions ─────────────────────────────────────── */
  const playSelected = () => {
    if (selectedId.startsWith("custom:")) {
      const bot = customBots.find((b) => b.id === selectedId.slice(7));
      if (!bot) return;
      begin(
        { botId: selectedId, timeControl, colorChoice: color },
        bot.recipe.engine === "maia",
        { customBotId: bot.id },
        { depart: true },
      );
    } else {
      const def = getCharacter(selectedId);
      if (!def) return;
      begin(
        { botId: def.id, timeControl, colorChoice: color },
        def.engine === "maia",
        { characterBotId: def.id, customBotId: null },
        { depart: true },
      );
    }
  };

  const testLab = (recipe: LabRecipe) =>
    begin(
      { botId: "lab-test", testLab: recipe, timeControl, colorChoice: color },
      recipe.engine === "maia",
      {},
    );

  const purePersist = (engine: "maia" | "stockfish"): Partial<typeof last> => ({
    pure: { engine, maiaElo: pureMaiaElo, maiaTemperature: pureMaiaTemp, stockfishElo: pureSfElo },
  });

  const playPureMaia = () =>
    begin(
      {
        botId: PURE_MAIA_ID,
        pureEngine: "maia",
        pureMaiaElo,
        pureMaiaTemperature: pureMaiaTemp,
        timeControl,
        colorChoice: color,
      },
      true,
      purePersist("maia"),
    );

  const playPureStockfish = () =>
    begin(
      {
        botId: PURE_STOCKFISH_ID,
        pureEngine: "stockfish",
        pureStockfishElo: pureSfElo,
        timeControl,
        colorChoice: color,
      },
      false,
      purePersist("stockfish"),
    );

  /* ── Card info / edit / delete ─────────────────────────────────────── */
  /** "London System, Caro-Kann, …" for Maia bots; undefined for Stockfish
   * bots and until the repertoire data has loaded. */
  const openingsFor = (
    engine: "maia" | "stockfish",
    botId: string,
    botElo: number,
  ): string | undefined => {
    if (engine !== "maia") return undefined;
    const rep = getCachedRepertoire(botId, botElo);
    if (!rep) return undefined;
    const names = [...new Set([...repertoireNames(rep, "w"), ...repertoireNames(rep, "b")])];
    return names.length > 0 ? names.join(", ") : undefined;
  };

  const showCharacterInfo = (def: CharacterDef) => {
    const rows: [string, string][] = [
      ["Engine", def.engine === "maia" ? "Maia (human-trained)" : "Stockfish"],
      ["Rating", `${def.rating}`],
    ];
    if (def.engine === "maia") {
      rows.push(["Temperature", def.temperature?.toFixed(2) ?? "0"]);
      const openings = openingsFor(def.engine, def.id, def.rating);
      if (openings) rows.push(["Openings", openings]);
    } else {
      rows.push(["Organic error model", def.errorModel ? "On" : "Off"]);
      rows.push(["Contempt", def.contempt !== undefined ? `${def.contempt}` : "0"]);
    }
    rows.push(["Reply delay", `${def.delayMinMs}–${def.delayMaxMs} ms`]);
    rows.push(["Speeds up when winning", "Yes"]);
    rows.push(["Personality", def.personality]);
    setInfo({ title: def.name, rows });
  };

  const showCustomInfo = (bot: CustomBot) => {
    const r = bot.recipe;
    const rows: [string, string][] = [
      ["Engine", r.engine === "maia" ? "Maia" : "Stockfish"],
      ["Strength", `${r.strength}`],
      ["Error frequency", `${r.errorFrequencyPct}%`],
      ["Error size", `${r.errorSizeCp}cp`],
      ["Only hard-to-see errors", r.onlyHardToSee ? "On" : "Off"],
      ["Fighting spirit / Contempt", `${r.contempt}`],
      ["Move variety", r.variety.toFixed(2)],
      ["Speeds up when winning", r.speedsUpWhenWinning ? "On" : "Off"],
      ["Tilts", r.tilts ? "On" : "Off"],
      ["Opening variety", r.openingVariety ? "On" : "Off"],
    ];
    const openings = openingsFor(r.engine, bot.id, r.strength);
    if (openings) rows.push(["Openings", openings]);
    setInfo({ title: bot.name, rows });
  };

  const confirmDeleteBot = async () => {
    if (!deleteTarget) return;
    try {
      await deleteCustomBot(deleteTarget.id);
      showToast(`Deleted ${deleteTarget.name}`);
      if (selectedId === `custom:${deleteTarget.id}`) {
        setSelectedId(
          getCharacter(last.characterBotId) ? last.characterBotId : CHARACTER_ROSTER[0].id,
        );
      }
      if (editBot?.id === deleteTarget.id) setEditBot(null);
      refreshCustomBots();
    } catch (e) {
      console.error("[play] delete custom bot failed", e);
    } finally {
      setDeleteTarget(null);
    }
  };

  /* ── Maia download gate (full-panel state, §2.1) ───────────────────── */
  if (gate) {
    return (
      <div className="flex h-full items-center justify-center p-6">
        <div
          className="flex w-full max-w-md flex-col gap-4 p-8"
          style={{ background: "var(--panel)", borderRadius: "var(--radius)" }}
        >
          <h1 className="text-xl font-bold">One more thing: Maia's brain</h1>
          <p className="text-sm text-[var(--text-dim)]">
            This opponent runs on Maia 2, a neural network trained on real human games. It needs a
            one-time ~89 MB download before your first Maia game — then it stays on your machine.
          </p>
          <MaiaDownload
            onDone={() => {
              const launch = gate;
              setGate(null);
              void launch();
            }}
            onCancel={() => setGate(null)}
          />
        </div>
      </div>
    );
  }

  const gameOptions = (
    <GameOptions
      tcId={tcId}
      customMin={customMin}
      customInc={customInc}
      color={color}
      onTcId={setTcId}
      onCustomMin={setCustomMin}
      onCustomInc={setCustomInc}
      onColor={setColor}
    />
  );

  /* ── Roster rows (shared header for characters + customs) ──────────── */
  const rowHeader = (args: {
    id: string;
    name: string;
    rating: number;
    monogram: string;
    color: string;
    quip: string;
    record?: string;
    custom?: boolean;
    expanded: boolean;
    onClick: () => void;
  }) => (
    <button
      onClick={args.onClick}
      className="flex w-full cursor-pointer items-center gap-3 px-3 py-2 text-left transition-colors"
      style={{
        background: args.expanded ? "var(--panel-2)" : "transparent",
        borderRadius: args.expanded ? "12px 12px 0 0" : "12px",
      }}
    >
      <Portrait id={args.id} monogram={args.monogram} color={args.color} size={44} />
      <div className="min-w-0 flex-1">
        <div className="flex items-baseline gap-2">
          <span className="truncate text-sm font-semibold">{args.name}</span>
          <span className="shrink-0 text-xs font-semibold" style={{ color: "var(--accent)" }}>
            {args.rating}
          </span>
          {args.custom && (
            <FlaskConical size={12} className="shrink-0 text-[var(--text-dim)]" />
          )}
        </div>
        <div className="truncate text-xs text-[var(--text-dim)]">{args.quip}</div>
      </div>
      {args.record && (
        <span className="shrink-0 font-mono text-[11px] text-[var(--text-dim)] tabular-nums">
          {args.record}
        </span>
      )}
      <ChevronDown
        size={14}
        className="shrink-0 text-[var(--text-dim)] transition-transform"
        style={{ transform: args.expanded ? "rotate(180deg)" : "none" }}
      />
    </button>
  );

  const expandedBody = (onInfo: () => void, extra?: React.ReactNode) => (
    <div
      className="flex flex-col gap-3 px-3 pt-1 pb-3"
      style={{
        background: "var(--panel-2)",
        borderRadius: "0 0 12px 12px",
      }}
    >
      <CompactTimeControls
        tcId={tcId}
        customMin={customMin}
        customInc={customInc}
        color={color}
        onTcId={setTcId}
        onCustomMin={setCustomMin}
        onCustomInc={setCustomInc}
        onColor={setColor}
      />
      <div className="flex items-center gap-2">
        <button
          onClick={playSelected}
          disabled={starting}
          className="flex flex-1 cursor-pointer items-center justify-center gap-2 rounded-xl px-5 py-2.5 font-bold text-[#161512] transition-colors disabled:cursor-not-allowed disabled:opacity-50"
          style={{ background: "var(--accent)" }}
        >
          <Play size={18} />
          {starting ? "Starting…" : "Play"}
        </button>
        <button
          onClick={onInfo}
          title="What's under the hood"
          className="cursor-pointer rounded-xl p-2.5 text-[var(--text-dim)] transition-colors hover:bg-[var(--panel-3)] hover:text-[var(--text)]"
        >
          <Info size={16} />
        </button>
        {extra}
      </div>
    </div>
  );

  return (
    <div className="mx-auto flex h-full w-full max-w-6xl flex-col gap-4 overflow-y-auto p-6">
      <div className="flex flex-wrap items-end justify-between gap-3">
        <div>
          <h1 className="text-2xl font-bold">The Boardroom</h1>
          <p className="text-sm text-[var(--text-dim)]">Pick an opponent and play</p>
        </div>
        {/* Tabs as small pills */}
        <div className="flex gap-1 rounded-full p-1" style={{ background: "var(--panel)" }}>
          {TABS.map((t) => (
            <button
              key={t.id}
              onClick={() => setTab(t.id)}
              className="flex cursor-pointer items-center gap-1.5 rounded-full px-3.5 py-1.5 text-xs transition-colors"
              style={{
                background: tab === t.id ? "var(--accent)" : "transparent",
                color: tab === t.id ? "#161512" : "var(--text-dim)",
                fontWeight: tab === t.id ? 700 : 400,
              }}
            >
              {t.icon}
              {t.label}
            </button>
          ))}
        </div>
      </div>

      {/* ── Characters tab: the lobby ───────────────────────────────── */}
      {tab === "characters" && (
        <div className="flex flex-col gap-6 lg:flex-row lg:items-start">
          {/* Hero: the table. Blurred signature position until Play. */}
          <div className="flex min-w-0 flex-1 flex-col items-center lg:sticky lg:top-0">
            <div
              className="w-full max-w-[680px] rounded-2xl p-4 sm:p-5"
              style={{
                background:
                  "radial-gradient(120% 90% at 50% 28%, var(--panel-2) 0%, var(--panel) 72%)",
                boxShadow: "var(--shadow-2), inset 0 0 0 1px var(--border)",
              }}
            >
              {/* Opponent seat — the far side of the table */}
              <div className="mb-4 flex items-center gap-3">
                <Portrait
                  id={selectedId}
                  monogram={
                    selectedCustom
                      ? selectedCustom.name.slice(0, 2)
                      : (selectedDef?.monogram ?? "?")
                  }
                  color={selectedCustom ? CUSTOM_COLOR : (selectedDef?.color ?? "var(--panel-3)")}
                  size={52}
                />
                <div className="min-w-0 flex-1">
                  <div className="flex items-baseline gap-2">
                    <span className="truncate font-bold">{heroName}</span>
                    <span
                      className="shrink-0 text-sm font-semibold"
                      style={{ color: "var(--accent)" }}
                    >
                      {selectedCustom ? selectedCustom.recipe.strength : selectedDef?.rating}
                    </span>
                  </div>
                  <div className="truncate text-xs text-[var(--text-dim)]">
                    {selectedCustom
                      ? "Custom bot"
                      : selectedDef
                        ? (QUIPS[selectedDef.id] ?? selectedDef.personality)
                        : ""}
                  </div>
                </div>
                {formatRecord(stats[selectedId]) && (
                  <div className="shrink-0 text-right">
                    <div className="font-mono text-sm font-semibold tabular-nums">
                      {formatRecord(stats[selectedId])}
                    </div>
                    <div className="text-[10px] tracking-wide text-[var(--text-dim)] uppercase">
                      your record
                    </div>
                  </div>
                )}
              </div>

              {/* The board */}
              <div className="w-full" style={{ aspectRatio: "1 / 1" }}>
                <div
                  className="h-full w-full"
                  style={{
                    filter: departing ? "blur(0px) saturate(1)" : "blur(3px) saturate(0.92)",
                    transform: departing ? "scale(1)" : "scale(0.995)",
                    transition: `filter ${DEPART_MS}ms ease, transform ${DEPART_MS}ms ease`,
                    pointerEvents: "none",
                  }}
                >
                  <Board
                    fen={hero.fen}
                    orientation="w"
                    canMove={false}
                    canPremove={false}
                    interactive={false}
                    userColor="w"
                    live={false}
                    premove={null}
                    lastMoveUci={null}
                    theme={theme}
                    pieceSet={settings.pieceSet}
                    showLegalDots={false}
                    showLastMove={false}
                    showCheck={false}
                    showCoords={false}
                    animate={settings.behavior.boardAnimation}
                    onMove={() => false}
                    onPremove={() => {}}
                  />
                </div>
              </div>

              {/* Signature strip — their most-played line, learned from data */}
              <div className="mt-4 text-center">
                {hero.moves.length > 0 && (
                  <div className="flex flex-wrap items-center justify-center gap-x-2.5 gap-y-1 font-mono text-xs text-[var(--text-dim)] tabular-nums">
                    {moveChips(hero.moves)}
                  </div>
                )}
                <div className="mt-1 text-[11px] text-[var(--text-dim)]">{hero.caption}</div>
              </div>
            </div>
          </div>

          {/* Roster rail */}
          <div className="flex w-full shrink-0 flex-col gap-1.5 lg:w-[380px]">
            {CHARACTER_ROSTER.map((def) => {
              const expanded = selectedId === def.id;
              return (
                <div
                  key={def.id}
                  className="transition-colors"
                  style={{
                    background: expanded ? "var(--panel-2)" : "var(--panel)",
                    borderRadius: 12,
                  }}
                >
                  {rowHeader({
                    id: def.id,
                    name: def.name,
                    rating: def.rating,
                    monogram: def.monogram,
                    color: def.color,
                    quip: QUIPS[def.id] ?? def.personality,
                    record: formatRecord(stats[def.id]) || undefined,
                    expanded,
                    onClick: () => setSelectedId(def.id),
                  })}
                  {expanded && expandedBody(() => showCharacterInfo(def))}
                </div>
              );
            })}

            {customBots.length > 0 && (
              <div className="mt-2 mb-1 px-1 text-[11px] font-semibold tracking-wide text-[var(--text-dim)] uppercase">
                From the Lab
              </div>
            )}
            {customBots.map((bot) => {
              const rowId = `custom:${bot.id}`;
              const expanded = selectedId === rowId;
              return (
                <div
                  key={bot.id}
                  style={{
                    background: expanded ? "var(--panel-2)" : "var(--panel)",
                    borderRadius: 12,
                  }}
                >
                  {rowHeader({
                    id: rowId,
                    name: bot.name,
                    rating: bot.recipe.strength,
                    monogram: bot.name.slice(0, 2),
                    color: CUSTOM_COLOR,
                    quip: "Custom bot",
                    record: formatRecord(stats[rowId]) || undefined,
                    custom: true,
                    expanded,
                    onClick: () => setSelectedId(rowId),
                  })}
                  {expanded &&
                    expandedBody(
                      () => showCustomInfo(bot),
                      <>
                        <button
                          onClick={() => {
                            setEditBot(bot);
                            setTab("custom");
                          }}
                          title="Edit in the Lab"
                          className="cursor-pointer rounded-xl p-2.5 text-[var(--text-dim)] transition-colors hover:bg-[var(--panel-3)] hover:text-[var(--text)]"
                        >
                          <Pencil size={16} />
                        </button>
                        <button
                          onClick={() => setDeleteTarget(bot)}
                          title="Delete"
                          className="cursor-pointer rounded-xl p-2.5 text-[var(--text-dim)] transition-colors hover:bg-[var(--panel-3)] hover:text-[var(--danger)]"
                        >
                          <Trash2 size={16} />
                        </button>
                      </>,
                    )}
                </div>
              );
            })}
          </div>
        </div>
      )}

      {/* ── Custom tab (the Lab, §5) — unchanged ────────────────────── */}
      {tab === "custom" && (
        <>
          <div
            className="flex flex-col gap-5 rounded-xl p-5"
            style={{ background: "var(--panel)" }}
          >
            <div>
              <h2 className="text-lg font-bold">{editBot ? `Editing ${editBot.name}` : "The Lab"}</h2>
              <p className="text-xs text-[var(--text-dim)]">
                Build your own opponent. Every knob is honestly labeled — what you set is what it
                does.
              </p>
            </div>
            <LabForm
              key={editBot?.id ?? "new"}
              editing={editBot}
              busy={starting}
              onTest={testLab}
              onSaved={() => {
                setEditBot(null);
                refreshCustomBots();
              }}
            />
            {editBot && (
              <button
                onClick={() => setEditBot(null)}
                className="cursor-pointer self-start rounded-lg px-3 py-1.5 text-xs text-[var(--text-dim)] transition-colors hover:bg-[var(--panel-2)]"
              >
                Stop editing — build a new bot
              </button>
            )}
          </div>
          {gameOptions}
        </>
      )}

      {/* ── Pure tab (the sterile lab bench, §6) — unchanged ────────── */}
      {tab === "pure" && (
        <>
          <div className="grid grid-cols-1 gap-4 xl:grid-cols-2">
            <section
              className="flex flex-col gap-4 rounded-xl p-5"
              style={{
                background: "var(--panel)",
                outline: pureEngine === "maia" ? "1px solid var(--accent)" : "none",
              }}
            >
              <div>
                <h2 className="text-lg font-bold">Pure Maia</h2>
                <p className="mt-1 text-xs text-[var(--text-dim)]">
                  The neural network exactly as its researchers built it. No added personality, no
                  injected mistakes — its human-likeness is learned from real games.
                </p>
              </div>
              <div>
                <div className="mb-1 flex items-baseline justify-between">
                  <label htmlFor="pure-maia-elo" className="text-sm font-semibold">
                    Rating
                  </label>
                  <span className="text-sm font-semibold" style={{ color: "var(--accent)" }}>
                    {pureMaiaElo}
                  </span>
                </div>
                <input
                  id="pure-maia-elo"
                  type="range"
                  min={MAIA_ELO_MIN}
                  max={MAIA_ELO_MAX}
                  step={10}
                  value={pureMaiaElo}
                  onChange={(e) => {
                    setPureMaiaElo(Number(e.target.value));
                    setPureEngine("maia");
                  }}
                  className="w-full accent-[var(--accent)]"
                />
              </div>
              <div>
                <div className="mb-1 flex items-baseline justify-between">
                  <label htmlFor="pure-maia-temp" className="text-sm font-semibold">
                    Temperature
                  </label>
                  <span className="text-sm font-semibold" style={{ color: "var(--accent)" }}>
                    {pureMaiaTemp.toFixed(2)}
                  </span>
                </div>
                <input
                  id="pure-maia-temp"
                  type="range"
                  min={0}
                  max={1}
                  step={0.05}
                  value={pureMaiaTemp}
                  onChange={(e) => {
                    setPureMaiaTemp(Number(e.target.value));
                    setPureEngine("maia");
                  }}
                  className="w-full accent-[var(--accent)]"
                />
              </div>
              <button
                onClick={playPureMaia}
                disabled={starting}
                className="mt-auto flex cursor-pointer items-center justify-center gap-2 rounded-xl px-6 py-3 font-bold text-[#161512] transition-colors disabled:cursor-not-allowed disabled:opacity-50"
                style={{ background: "var(--accent)" }}
              >
                <Play size={18} />
                Play Pure Maia
              </button>
            </section>

            <section
              className="flex flex-col gap-4 rounded-xl p-5"
              style={{
                background: "var(--panel)",
                outline: pureEngine === "stockfish" ? "1px solid var(--accent)" : "none",
              }}
            >
              <div>
                <h2 className="text-lg font-bold">Pure Stockfish</h2>
                <p className="mt-1 text-xs text-[var(--text-dim)]">
                  Raw Stockfish with its official strength limiter. No blunder injection, no
                  personality.
                </p>
              </div>
              {/* Phase 1 Elo slider with snap-to-anchors, unchanged */}
              <div>
                <div className="mb-2 flex items-baseline justify-between">
                  <label htmlFor="pure-sf-elo" className="text-sm font-semibold">
                    Strength
                  </label>
                  <span className="text-sm text-[var(--text-dim)]">
                    <span className="font-semibold text-[var(--text)]">{eloLabel(pureSfElo)}</span>{" "}
                    · {pureSfElo}
                  </span>
                </div>
                <input
                  id="pure-sf-elo"
                  type="range"
                  min={ELO_MIN}
                  max={ELO_MAX}
                  step={10}
                  value={pureSfElo}
                  onChange={(e) => {
                    const raw = Number(e.target.value);
                    for (const a of ELO_ANCHORS) {
                      if (Math.abs(raw - a.elo) <= SNAP) {
                        setPureSfElo(a.elo);
                        setPureEngine("stockfish");
                        return;
                      }
                    }
                    setPureSfElo(raw);
                    setPureEngine("stockfish");
                  }}
                  className="w-full accent-[var(--accent)]"
                />
                <div className="relative mt-1 h-8 text-[10px] text-[var(--text-dim)]">
                  {ELO_ANCHORS.map((a) => (
                    <button
                      key={a.elo}
                      className="absolute -translate-x-1/2 cursor-pointer text-center leading-tight transition-colors hover:text-[var(--text)]"
                      style={{ left: `${((a.elo - ELO_MIN) / (ELO_MAX - ELO_MIN)) * 100}%` }}
                      onClick={() => {
                        setPureSfElo(a.elo);
                        setPureEngine("stockfish");
                      }}
                      title={`${a.label} (${a.elo})`}
                    >
                      |<br />
                      {a.label}
                    </button>
                  ))}
                </div>
              </div>
              <button
                onClick={playPureStockfish}
                disabled={starting}
                className="mt-auto flex cursor-pointer items-center justify-center gap-2 rounded-xl px-6 py-3 font-bold text-[#161512] transition-colors disabled:cursor-not-allowed disabled:opacity-50"
                style={{ background: "var(--accent)" }}
              >
                <Play size={18} />
                Play Pure Stockfish
              </button>
            </section>
          </div>
          {gameOptions}
        </>
      )}

      {/* Info modal (honesty rule §4.1) */}
      {info && <RecipeModal title={info.title} rows={info.rows} onClose={() => setInfo(null)} />}

      {/* Delete custom bot confirmation */}
      {deleteTarget && (
        <div
          className="fixed inset-0 z-40 flex items-center justify-center bg-black/60"
          onClick={() => setDeleteTarget(null)}
        >
          <div
            className="w-80 p-5"
            style={{ background: "var(--panel)", borderRadius: "var(--radius)" }}
            onClick={(e) => e.stopPropagation()}
          >
            <div className="mb-1 text-lg font-semibold">Delete {deleteTarget.name}?</div>
            <div className="mb-4 text-sm text-[var(--text-dim)]">
              This custom bot will be removed permanently.
            </div>
            <div className="flex justify-end gap-2">
              <button
                className="cursor-pointer rounded-lg px-4 py-2 text-sm transition-colors hover:bg-[var(--panel-2)]"
                onClick={() => setDeleteTarget(null)}
              >
                Cancel
              </button>
              <button
                className="cursor-pointer rounded-lg px-4 py-2 text-sm font-semibold text-white"
                style={{ background: "var(--danger)" }}
                onClick={confirmDeleteBot}
              >
                Delete
              </button>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
