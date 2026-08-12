import { useEffect, useState } from "react";
import { LEGACY_BOT_ID, PURE_MAIA_ID, PURE_STOCKFISH_ID } from "../constants";
import { CHARACTER_ROSTER } from "../lib/characters";
import { loadCustomBots } from "../lib/customBots";
import { formatRecord, loadStats } from "../lib/stats";
import { getUserRatingState, type UserRatingState } from "../lib/userRating";
import type { BotStats, CustomBot } from "../types";

/**
 * Profile screen: the user's estimated strength (Glicko-1 over bot games),
 * per-bot records, and recent estimate updates. The honesty rule applies:
 * the estimate is always labeled as bot-games-only, never a real rating.
 */

interface BotRow {
  id: string;
  name: string;
  rating: number;
  stats?: BotStats;
}

function lastPlayedLabel(s?: BotStats): string {
  if (!s?.lastPlayed) return "—";
  return new Date(s.lastPlayed).toLocaleDateString();
}

export default function ProfileScreen() {
  const [rating, setRating] = useState<UserRatingState>(() => getUserRatingState());
  const [stats, setStats] = useState<Record<string, BotStats>>({});
  const [customBots, setCustomBots] = useState<CustomBot[]>([]);

  useEffect(() => {
    setRating(getUserRatingState());
    void loadStats().then(setStats).catch(() => {});
    void loadCustomBots().then(setCustomBots).catch(() => {});
  }, []);

  const estimate = Math.round(rating.estimate);
  const rd = Math.round(rating.rd);

  /* ── Per-bot records ─────────────────────────────────────────────── */
  const nameById = new Map<string, string>(CHARACTER_ROSTER.map((c) => [c.id, c.name]));
  nameById.set(PURE_MAIA_ID, "Pure Maia");
  nameById.set(PURE_STOCKFISH_ID, "Pure Stockfish");
  nameById.set(LEGACY_BOT_ID, "Stockfish (Phase 1)");
  for (const b of customBots) nameById.set(b.id, b.name);

  const rows: BotRow[] = [
    ...CHARACTER_ROSTER.map((c) => ({
      id: c.id,
      name: c.name,
      rating: c.rating,
      stats: stats[c.id],
    })),
    ...customBots.map((b) => ({
      id: b.id,
      name: b.name,
      rating: b.recipe.strength,
      // Phase 2 quirk: endGame records under the RAW custom id while the
      // Play tab reads `custom:${id}` — check both, prefer the raw record.
      stats: stats[b.id] ?? stats[`custom:${b.id}`],
    })),
  ].filter((r) => r.stats && r.stats.wins + r.stats.draws + r.stats.losses > 0);

  const recent = rating.history.slice(-10).reverse();

  return (
    <div className="mx-auto flex h-full w-full max-w-4xl flex-col gap-5 overflow-y-auto p-6">
      <div>
        <h1 className="text-2xl font-bold">Profile</h1>
        <p className="text-sm text-[var(--text-dim)]">Your estimated strength and record vs the roster</p>
      </div>

      {/* ── Estimate card ──────────────────────────────────────────── */}
      <section
        className="flex flex-col gap-2 rounded-xl p-5"
        style={{ background: "var(--panel)" }}
      >
        <div className={rating.gamesCount === 0 ? "opacity-50" : undefined}>
          <div className="text-lg">
            Estimated rating:{" "}
            <span className="font-bold" style={{ color: "var(--accent)" }}>
              ~{estimate}
            </span>{" "}
            <span className="text-sm text-[var(--text-dim)]">
              (±{rd}, from {rating.gamesCount} bot game{rating.gamesCount === 1 ? "" : "s"})
            </span>
          </div>
        </div>
        <p className="text-xs text-[var(--text-dim)]">
          Estimated from your games against bots — not a real-world rating.
        </p>
        {rating.gamesCount === 0 && (
          <p className="text-xs text-[var(--text-dim)]">
            No rated bot games yet — play a few bot games to converge.
          </p>
        )}
      </section>

      {/* ── Per-bot records ────────────────────────────────────────── */}
      <section
        className="flex flex-col gap-3 rounded-xl p-5"
        style={{ background: "var(--panel)" }}
      >
        <h2 className="text-lg font-bold">Records vs bots</h2>
        {rows.length === 0 ? (
          <p className="text-sm text-[var(--text-dim)]">No finished games yet.</p>
        ) : (
          <table className="w-full text-sm">
            <thead>
              <tr className="text-left text-xs text-[var(--text-dim)]">
                <th className="pb-2 font-normal">Bot</th>
                <th className="pb-2 font-normal">Rating</th>
                <th className="pb-2 font-normal">W–D–L</th>
                <th className="pb-2 text-right font-normal">Last played</th>
              </tr>
            </thead>
            <tbody>
              {rows.map((r) => (
                <tr key={r.id} style={{ borderTop: "1px solid rgba(255,255,255,0.06)" }}>
                  <td className="py-2">{r.name}</td>
                  <td className="py-2 text-[var(--text-dim)]">{r.rating}</td>
                  <td className="py-2 font-semibold">{formatRecord(r.stats)}</td>
                  <td className="py-2 text-right text-[var(--text-dim)]">{lastPlayedLabel(r.stats)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        )}
      </section>

      {/* ── Recent estimate updates ────────────────────────────────── */}
      <section
        className="flex flex-col gap-3 rounded-xl p-5"
        style={{ background: "var(--panel)" }}
      >
        <h2 className="text-lg font-bold">Recent estimate updates</h2>
        {recent.length === 0 ? (
          <p className="text-sm text-[var(--text-dim)]">
            Nothing yet — only games vs the roster, Pure bots, and the default bot count.
          </p>
        ) : (
          <ul className="flex flex-col text-sm">
            {recent.map((h, i) => (
              <li
                key={`${h.ts}-${i}`}
                className="flex items-baseline justify-between gap-3 py-1.5"
                style={{ borderTop: i === 0 ? "none" : "1px solid rgba(255,255,255,0.06)" }}
              >
                <span>
                  {h.score === 1 ? "Won" : h.score === 0.5 ? "Drew" : "Lost"} vs{" "}
                  {nameById.get(h.botId) ?? h.botId} ({h.botElo})
                </span>
                <span className="shrink-0 text-[var(--text-dim)]">
                  → ~{Math.round(h.estimateAfter)}{" "}
                  <span className="text-xs">(±{Math.round(h.rdAfter)})</span>
                </span>
              </li>
            ))}
          </ul>
        )}
      </section>
    </div>
  );
}
