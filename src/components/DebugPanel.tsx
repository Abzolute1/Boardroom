import { useEffect, useState } from "react";
import { ChevronDown, ChevronLeft, ChevronRight, RefreshCw } from "lucide-react";
import { maiaStatus, type MaiaStatus } from "../lib/maia";
import { useDebugStore, type DebugEntry, type LiveSearchStats } from "../lib/debug";

/**
 * Live backend diagnostics panel (Settings → Behavior → "Debug panel").
 * Docked as a left column on the game screen by GameScreen; renders nothing
 * on its own when debug mode is off (GameScreen gates it, this is a guard).
 */

const CATEGORY_COLORS: Record<DebugEntry["category"], string> = {
  maia: "#a78bfa", // violet
  stockfish: "#38bdf8", // sky
  "error-model": "#fbbf24", // amber
  book: "#34d399", // emerald
  openings: "#fb923c", // orange
  timing: "#a1a1aa", // zinc
  system: "#fb7185", // rose
};

/** 1234567 → "1.2M", 850000 → "850k", 1234 → "1,234". */
function fmtCount(n: number | undefined): string {
  if (n == null) return "—";
  if (n >= 1_000_000) return `${(n / 1_000_000).toFixed(1)}M`;
  if (n >= 10_000) return `${Math.round(n / 1_000)}k`;
  return n.toLocaleString("en-US");
}

/** White-relative eval: centipawns → "+1.25", mate → "M4" / "-M3". */
function fmtEval(s: LiveSearchStats | null): string {
  if (!s) return "—";
  if (s.mateIn != null) return `${s.mateIn > 0 ? "" : "-"}M${Math.abs(s.mateIn)}`;
  if (s.scoreCp != null) return `${s.scoreCp >= 0 ? "+" : ""}${(s.scoreCp / 100).toFixed(2)}`;
  return "—";
}

function fmtTime(ts: number): string {
  const d = new Date(ts);
  const p = (n: number) => String(n).padStart(2, "0");
  return `${p(d.getHours())}:${p(d.getMinutes())}:${p(d.getSeconds())}`;
}

function fmtBytes(bytes: number | null): string {
  if (bytes == null) return "—";
  return `${(bytes / 1_000_000).toFixed(1)} MB`;
}

export default function DebugPanel() {
  const enabled = useDebugStore((s) => s.enabled);
  const latest = useDebugStore((s) => s.latest);
  const entries = useDebugStore((s) => s.entries);
  const [collapsed, setCollapsed] = useState(false);
  const [maia, setMaia] = useState<MaiaStatus | null>(null);
  const [expanded, setExpanded] = useState<number | null>(null);

  const refreshMaia = () => void maiaStatus().then(setMaia).catch(() => setMaia(null));
  useEffect(refreshMaia, []);

  if (!enabled) return null;

  if (collapsed) {
    return (
      <div className="flex shrink-0 flex-col items-center gap-2 self-start rounded-lg p-2 lg:self-stretch" style={{ background: "var(--panel)" }}>
        <button
          title="Expand debug panel"
          onClick={() => setCollapsed(false)}
          className="cursor-pointer rounded p-1 transition-colors hover:bg-[var(--panel-2)]"
        >
          <ChevronRight size={16} />
        </button>
        <span className="text-[10px] font-semibold uppercase tracking-wider text-[var(--text-dim)]" style={{ writingMode: "vertical-rl" }}>
          Debug
        </span>
      </div>
    );
  }

  const maiaDeviceText = !maia
    ? "checking…"
    : !maia.modelPresent || !maia.device
      ? `not loaded (${maia.loadState})`
      : maia.device === "cuda"
        ? "CUDA"
        : maia.fallbackReason
          ? `CPU (fallback: ${maia.fallbackReason})`
          : "CPU";

  const log = entries.slice(-50).reverse();

  return (
    <div
      className="flex max-h-96 w-full shrink-0 flex-col overflow-hidden rounded-lg lg:max-h-none lg:w-[300px]"
      style={{ background: "var(--panel)" }}
    >
      {/* Header */}
      <div className="flex shrink-0 items-center justify-between px-3 py-2" style={{ borderBottom: "1px solid rgba(255,255,255,0.06)" }}>
        <span className="text-xs font-bold uppercase tracking-wider text-[var(--text-dim)]">Debug</span>
        <button
          title="Collapse debug panel"
          onClick={() => setCollapsed(true)}
          className="cursor-pointer rounded p-1 transition-colors hover:bg-[var(--panel-2)]"
        >
          <ChevronLeft size={14} />
        </button>
      </div>

      <div className="flex min-h-0 flex-1 flex-col gap-3 overflow-y-auto p-3 text-xs">
        {/* ── Backend ── */}
        <section>
          <div className="mb-1 flex items-center justify-between">
            <SectionTitle>Backend</SectionTitle>
            <button
              title="Refresh Maia status"
              onClick={refreshMaia}
              className="cursor-pointer rounded p-1 text-[var(--text-dim)] transition-colors hover:bg-[var(--panel-2)] hover:text-[var(--text)]"
            >
              <RefreshCw size={12} />
            </button>
          </div>
          <div className="rounded-lg p-2" style={{ background: "var(--panel-2)" }}>
            <Row label="Maia device" value={maiaDeviceText} accent={maia?.device === "cuda"} />
            <Row
              label="Maia model"
              value={!maia ? "checking…" : maia.modelPresent ? `present · ${fmtBytes(maia.modelSizeBytes)}` : "not downloaded"}
            />
            {maia?.error && <Row label="Maia error" value={maia.error} danger />}
            <Row label="Stockfish" value="bundled (verified at startup)" />
          </div>
        </section>

        {/* ── Live search ── */}
        <section>
          <SectionTitle>Live search</SectionTitle>
          <div className="flex flex-col gap-1.5">
            <SearchCard title="Play engine" stats={latest.play} showEval={false} />
            <SearchCard title="Analysis engine" stats={latest.analysis} showEval />
          </div>
        </section>

        {/* ── Decision log ── */}
        <section className="flex min-h-0 flex-col">
          <SectionTitle>Decision log</SectionTitle>
          {log.length === 0 ? (
            <div className="text-[var(--text-dim)]">No events yet — start a game.</div>
          ) : (
            <div className="flex flex-col gap-0.5">
              {log.map((e) => (
                <div key={`${e.ts}-${e.summary}`}>
                  <button
                    onClick={() => setExpanded(expanded === e.ts ? null : e.ts)}
                    className="flex w-full cursor-pointer items-center gap-1.5 rounded px-1 py-0.5 text-left transition-colors hover:bg-[var(--panel-2)]"
                  >
                    <span className="font-mono text-[10px] text-[var(--text-dim)]">{fmtTime(e.ts)}</span>
                    <span
                      className="shrink-0 rounded px-1 text-[9px] font-bold uppercase"
                      style={{ color: CATEGORY_COLORS[e.category], background: "rgba(255,255,255,0.05)" }}
                    >
                      {e.category}
                    </span>
                    <span className="min-w-0 flex-1 truncate">{e.summary}</span>
                    {e.detail && <ChevronDown size={10} className={`shrink-0 transition-transform ${expanded === e.ts ? "rotate-180" : ""}`} />}
                  </button>
                  {expanded === e.ts && e.detail && (
                    <div className="ml-2 mt-0.5 rounded p-1.5 font-mono text-[10px]" style={{ background: "var(--panel-2)" }}>
                      {Object.entries(e.detail).map(([k, v]) => (
                        <div key={k} className="flex justify-between gap-2">
                          <span className="text-[var(--text-dim)]">{k}</span>
                          <span>{v === null ? "—" : String(v)}</span>
                        </div>
                      ))}
                    </div>
                  )}
                </div>
              ))}
            </div>
          )}
        </section>
      </div>
    </div>
  );
}

function SectionTitle({ children }: { children: React.ReactNode }) {
  return <div className="mb-1 text-[10px] font-bold uppercase tracking-wider text-[var(--text-dim)]">{children}</div>;
}

function Row({ label, value, accent, danger }: { label: string; value: string; accent?: boolean; danger?: boolean }) {
  return (
    <div className="flex items-baseline justify-between gap-2 py-0.5">
      <span className="shrink-0 text-[var(--text-dim)]">{label}</span>
      <span
        className="min-w-0 truncate text-right font-mono"
        style={danger ? { color: "var(--danger)" } : accent ? { color: "var(--accent)" } : undefined}
      >
        {value}
      </span>
    </div>
  );
}

function SearchCard({ title, stats, showEval }: { title: string; stats: LiveSearchStats | null; showEval: boolean }) {
  return (
    <div className="rounded-lg p-2" style={{ background: "var(--panel-2)" }}>
      <div className="mb-0.5 flex items-baseline justify-between">
        <span className="font-semibold">{title}</span>
        {showEval && <span className="font-mono font-semibold">{fmtEval(stats)}</span>}
      </div>
      <div className="flex gap-3 font-mono text-[11px] text-[var(--text-dim)]">
        <span>d {stats ? stats.depth : "—"}</span>
        <span>{fmtCount(stats?.nodes)} nodes</span>
        <span>{fmtCount(stats?.nps)} nps</span>
      </div>
    </div>
  );
}
