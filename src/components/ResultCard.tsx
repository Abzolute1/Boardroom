import { Copy, Plus, RotateCcw, Sparkles, Trophy, X } from "lucide-react";
import type { Color } from "chess.js";
import type { GameResult } from "../types";

/**
 * Result card overlay shown on the board when the game ends (§6).
 * Not a full-screen modal — the board stays visible behind it.
 * Dismissible (X button or Esc from the parent) so the user can inspect
 * the final board and step back through the moves; a small result chip
 * (rendered by the parent while dismissed) reopens it.
 */
export default function ResultCard({
  result,
  userColor,
  botName,
  botElo,
  onRematch,
  onNewGame,
  onCopyPgn,
  onAnalyze,
  onDismiss,
}: {
  result: GameResult;
  userColor: Color;
  botName: string;
  botElo: number;
  onRematch: () => void;
  onNewGame: () => void;
  onCopyPgn: () => void;
  /** Open post-game analysis (Stockfish + Elo estimator). */
  onAnalyze?: () => void;
  onDismiss: () => void;
}) {
  const userWon = result.outcome === userColor;
  const score =
    result.outcome === "draw" ? "½–½" : result.outcome === "w" ? "1–0" : "0–1";
  const title =
    result.outcome === "draw"
      ? "Draw"
      : userWon
        ? "You won"
        : `${botName} wins`;

  return (
    <div className="result-overlay absolute inset-0 z-30 flex items-center justify-center bg-black/55 backdrop-blur-[2px]">
      <div
        className="result-card relative flex w-72 flex-col items-center gap-3 p-6"
        style={{
          background: "var(--panel)",
          borderRadius: "var(--radius)",
          border: userWon
            ? "1px solid rgba(212, 175, 55, 0.45)"
            : "1px solid var(--border-strong)",
          boxShadow: userWon
            ? "0 20px 56px rgba(0,0,0,0.65), 0 0 44px rgba(212,175,55,0.18)"
            : "0 20px 56px rgba(0,0,0,0.65)",
        }}
      >
        <button
          className="absolute right-2 top-2 cursor-pointer rounded-md p-1 text-[var(--text-dim)] transition-colors hover:bg-[var(--panel-2)] hover:text-[var(--text)]"
          onClick={onDismiss}
          title="Dismiss — review the board (Esc)"
          aria-label="Dismiss result dialog"
        >
          <X size={16} />
        </button>

        {userWon && (
          <Trophy size={30} style={{ color: "var(--accent)" }} aria-hidden />
        )}

        <div
          className="text-4xl font-bold tracking-wide"
          style={
            result.outcome === "draw"
              ? { color: "var(--text-dim)" }
              : userWon
                ? {
                    color: "var(--accent)",
                    textShadow: "0 0 24px rgba(212,175,55,0.45)",
                  }
                : undefined
          }
        >
          {score}
        </div>
        <div className="text-lg font-semibold">{title}</div>
        <div className="text-sm text-[var(--text-dim)]">
          {result.reasonLabel} · vs {botName} ({botElo})
        </div>
        {result.flavor && (
          <div className="text-sm italic text-[var(--text-dim)]">“{result.flavor}”</div>
        )}

        <div className="mt-2 flex w-full flex-col gap-2">
          {onAnalyze && (
            <button
              className="flex cursor-pointer items-center justify-center gap-2 rounded-lg px-4 py-2 font-semibold text-[#161512] transition-colors"
              style={{ background: "var(--accent)" }}
              onClick={onAnalyze}
            >
              <Sparkles size={16} />
              Analyze game
            </button>
          )}
          <button
            className={`flex cursor-pointer items-center justify-center gap-2 rounded-lg px-4 py-2 font-semibold transition-colors ${
              onAnalyze ? "text-[var(--text)] hover:brightness-125" : "text-[#161512]"
            }`}
            style={{ background: onAnalyze ? "var(--panel-2)" : "var(--accent)" }}
            onClick={onRematch}
          >
            <RotateCcw size={16} />
            Rematch
          </button>
          <button
            className="flex cursor-pointer items-center justify-center gap-2 rounded-lg px-4 py-2 font-semibold transition-colors hover:brightness-125"
            style={{ background: "var(--panel-2)" }}
            onClick={onNewGame}
          >
            <Plus size={16} />
            New Game
          </button>
          <button
            className="flex cursor-pointer items-center justify-center gap-2 rounded-lg px-4 py-2 text-sm text-[var(--text-dim)] transition-colors hover:text-[var(--text)]"
            onClick={onCopyPgn}
          >
            <Copy size={14} />
            Copy PGN
          </button>
        </div>
      </div>
    </div>
  );
}
