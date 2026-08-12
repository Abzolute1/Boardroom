import { Chess, type Color, type Square } from "chess.js";
import { useCallback, useEffect, useMemo, useState } from "react";
import { useNavigate } from "react-router-dom";
import {
  ArrowLeftRight,
  Flag,
  Handshake,
  Undo2,
  Plus,
  ChevronUp,
} from "lucide-react";
import Board from "../components/Board";
import CapturedTray from "../components/CapturedTray";
import Clock from "../components/Clock";
import DebugPanel from "../components/DebugPanel";
import EvalBar from "../components/EvalBar";
import MonogramTile from "../components/MonogramTile";
import MoveList from "../components/MoveList";
import ResultCard from "../components/ResultCard";
import ThinkingDots from "../components/ThinkingDots";
import { BOARD_THEMES, DRAW_SPAM_GUARD_HALFMOVES } from "../constants";
import { GAME } from "../config/gameConfig";
import { useTuningVersion } from "../lib/tuning";
import { capturedSummary } from "../lib/chess-utils";
import type { MoveSource } from "../types";
import { chessInstance, liveFen, positions, useGameStore } from "../store/gameStore";
import { useAnalysisStore } from "../store/analysisStore";
import { useSettingsStore } from "../store/settingsStore";

export default function GameScreen() {
  const navigate = useNavigate();
  const g = useGameStore();
  const settings = useSettingsStore((s) => s.settings);
  useTuningVersion(); // re-render when a tuning-drawer knob moves
  const [orientation, setOrientation] = useState<Color>(g.userColor);
  const [confirmNew, setConfirmNew] = useState(false);
  // Game-end dialog dismissal (2026-08 consolidation): X/Esc hides the
  // result card so the final board and move navigation stay usable; a small
  // result chip reopens it. Never touches game state — dismiss/reopen only
  // toggles this local flag.
  const [resultDismissed, setResultDismissed] = useState(false);

  // Reset orientation to the user's color when a new game starts.
  useEffect(() => {
    setOrientation(g.userColor);
  }, [g.setup, g.userColor]);

  // A fresh result (or a fresh game) re-shows the result card.
  useEffect(() => {
    setResultDismissed(false);
  }, [g.result]);

  const theme = BOARD_THEMES.find((t) => t.id === settings.boardTheme) ?? BOARD_THEMES[0];
  // Hovering a set in Settings previews it on the board instantly (§8).
  const previewSet = useSettingsStore((s) => s.previewPieceSet);
  const activePieceSet = previewSet ?? settings.pieceSet;

  const posList = useMemo(() => positions(g.moves), [g.moves]);
  const displayedFen = g.viewPly === null ? liveFen() : posList[g.viewPly];
  const displayedChess = useMemo(() => new Chess(displayedFen), [displayedFen]);
  const turn: Color = g.moves.length % 2 === 0 ? "w" : "b";
  const playing = g.phase === "playing";
  const live = g.viewPly === null;
  const canMove = playing && live && turn === g.userColor;
  const canPremove = playing && live && turn !== g.userColor;

  const captured = useMemo(() => capturedSummary(displayedChess), [displayedChess]);
  const botColor: Color = g.userColor === "w" ? "b" : "w";
  const eval_ = g.evals[displayedFen];

  const drawDisabled =
    !playing ||
    turn !== g.userColor ||
    (g.drawDeclinedAtPly !== null && g.moves.length < g.drawDeclinedAtPly + DRAW_SPAM_GUARD_HALFMOVES);

  const flip = useCallback(() => setOrientation((o) => (o === "w" ? "b" : "w")), []);

  const copyPgn = useCallback(() => {
    void navigator.clipboard.writeText(chessInstance().pgn());
    g.showToast("PGN copied to clipboard");
  }, [g]);

  const openAnalysis = useCallback(() => {
    if (!g.result || !g.bot || !g.setup) return;
    const pgn = chessInstance().pgn();
    useAnalysisStore.getState().setPending({
      moves: g.moves,
      pgn,
      bot: g.bot,
      userColor: g.userColor,
      result: g.result,
      timeControlLabel: g.setup.timeControl.label,
    });
    useAnalysisStore.getState().setViewPly(null);
    navigate("/analysis");
  }, [g, navigate]);

  const newGame = useCallback(() => {
    if (g.phase === "playing") setConfirmNew(true);
    else {
      g.exitToSetup();
      navigate("/");
    }
  }, [g, navigate]);

  /* ── Keyboard shortcuts (§5) ───────────────────────────────────────── */
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      const target = e.target as HTMLElement;
      if (target.matches("input, textarea, select, [contenteditable]")) return;
      // Configurable single-key shortcuts (config/gameConfig.ts).
      const key = e.key.toLowerCase();
      if (key === GAME.shortcuts.flip) {
        flip();
        return;
      }
      if (key === GAME.shortcuts.takeback) {
        g.takeback();
        return;
      }
      if (key === GAME.shortcuts.newGame) {
        newGame();
        return;
      }
      // Fixed navigation keys (platform conventions).
      switch (e.key) {
        case "ArrowLeft": {
          e.preventDefault();
          const cur = g.viewPly ?? g.moves.length;
          g.setViewPly(Math.max(0, cur - 1));
          break;
        }
        case "ArrowRight": {
          e.preventDefault();
          if (g.viewPly === null) break;
          const next = g.viewPly + 1;
          g.setViewPly(next >= g.moves.length ? null : next);
          break;
        }
        case "Home":
          e.preventDefault();
          g.setViewPly(0);
          break;
        case "End":
          e.preventDefault();
          g.setViewPly(null);
          break;
        case "Escape":
          if (g.phase === "over" && g.result) setResultDismissed(true);
          break;
        default:
          break;
      }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [flip, g, newGame]);

  if (!g.bot || !g.setup) return null;

  const topColor = orientation === "w" ? "b" : "w";
  const topIsBot = topColor === botColor;

  const playerCard = (isBot: boolean) => {
    const color = isBot ? botColor : g.userColor;
    return (
      <div className="flex w-full items-center justify-between gap-2 px-1 py-1">
        <div className="flex min-w-0 items-center gap-2">
          {isBot && g.bot!.avatar && (
            <MonogramTile
              monogram={g.bot!.avatar}
              color={g.bot!.color ?? "var(--panel-2)"}
              size={GAME.playerCard.avatarSize}
            />
          )}
          <div className="min-w-0">
            <div className="flex items-center truncate text-sm font-semibold">
              {isBot ? `${g.bot!.name} (${g.bot!.elo})` : "You"}
              {isBot && g.botThinking && <ThinkingDots />}
            </div>
            <CapturedTray
              captured={color === "w" ? captured.byWhite : captured.byBlack}
              materialDiff={captured.diff}
              forColor={color}
              pieceSet={activePieceSet}
            />
          </div>
        </div>
        <Clock ms={g.clocks[color]} active={playing && turn === color} enabled={g.clocks.enabled} />
      </div>
    );
  };

  return (
    <div
      className="flex h-full min-h-0 flex-col gap-4 p-4 lg:flex-row"
      style={{ "--game-sidebar-w": `${GAME.sidebar.width}px` } as React.CSSProperties}
    >
      {/* Debug panel (left column, only when enabled in Settings) */}
      {settings.behavior.debugMode && <DebugPanel />}

      {/* Board column */}
      <div className="flex min-w-0 flex-1 items-center justify-center">
        <div
          className="flex h-full max-h-full flex-col justify-center"
          style={{ width: `min(100%, calc(100vh - ${GAME.board.heightReserve}px))` }}
        >
          {playerCard(topIsBot)}
          <div className="flex min-h-0 flex-1 items-stretch gap-2">
            <EvalBar
              ev={eval_}
              orientation={orientation}
              visible={settings.behavior.evalBar}
            />
            <div className="relative min-w-0 flex-1">
              <Board
                key={g.gameId}
                fen={displayedFen}
                orientation={orientation}
                canMove={canMove}
                canPremove={canPremove}
                interactive={playing && live}
                userColor={g.userColor}
                live={live}
                premove={g.premove}
                lastMoveUci={live ? g.lastMoveUci : null}
                theme={theme}
                pieceSet={activePieceSet}
                showLegalDots={settings.behavior.legalDots}
                showLastMove={settings.behavior.lastMoveHighlight && live}
                showCheck={settings.behavior.checkHighlight}
                showCoords={settings.behavior.coordinates}
                animate={settings.behavior.boardAnimation}
                onMove={(from: Square, to: Square, promotion?: string, source?: MoveSource) =>
                  g.attemptMove(from, to, promotion, source)
                }
                onPremove={g.setPremove}
              />
              {g.phase === "over" && g.result && !resultDismissed && (
                <ResultCard
                  result={g.result}
                  userColor={g.userColor}
                  botName={g.bot.name}
                  botElo={g.bot.elo}
                  onRematch={g.rematch}
                  onNewGame={() => {
                    g.exitToSetup();
                    navigate("/");
                  }}
                  onCopyPgn={copyPgn}
                  onAnalyze={openAnalysis}
                  onDismiss={() => setResultDismissed(true)}
                />
              )}
              {g.phase === "over" && g.result && resultDismissed && (
                <button
                  className="absolute right-2 top-2 z-20 cursor-pointer rounded-lg px-3 py-1.5 text-xs font-semibold shadow-lg transition-transform hover:scale-105"
                  style={{ background: "var(--panel)", color: "var(--text)" }}
                  onClick={() => setResultDismissed(false)}
                  title="Show game result"
                >
                  {g.result.outcome === "draw" ? "½–½" : g.result.outcome === "w" ? "1–0" : "0–1"}
                  {" · "}
                  {g.result.outcome === "draw"
                    ? "Draw"
                    : g.result.outcome === g.userColor
                      ? "You won"
                      : `${g.bot.name} wins`}
                </button>
              )}
            </div>
          </div>
          {playerCard(!topIsBot)}
        </div>
      </div>

      {/* Sidebar */}
      <div className="flex w-full shrink-0 flex-col gap-3 lg:w-[var(--game-sidebar-w)]">
        {!live && (
          <button
            className="flex cursor-pointer items-center justify-center gap-2 rounded-lg px-3 py-2 text-sm font-semibold text-[#161512]"
            style={{ background: "var(--accent)" }}
            onClick={() => g.setViewPly(null)}
          >
            <ChevronUp size={16} /> Reviewing move {Math.ceil((g.viewPly ?? 0) / 2)} — return to live
          </button>
        )}
        <MoveList moves={g.moves} viewPly={g.viewPly} onSelect={g.setViewPly} />
        <div className="grid grid-cols-5 gap-2">
          <SideButton label="Flip" title="Flip board (F)" onClick={flip}>
            <ArrowLeftRight size={18} />
          </SideButton>
          <SideButton label="Back" title="Takeback (T)" onClick={g.takeback} disabled={!playing || g.moves.length === 0}>
            <Undo2 size={18} />
          </SideButton>
          <SideButton label="Draw" title="Offer draw" onClick={g.offerDraw} disabled={drawDisabled}>
            <Handshake size={18} />
          </SideButton>
          <SideButton label="Resign" title="Resign" onClick={g.resign} disabled={!playing || !GAME.rules.allowResign}>
            <Flag size={18} />
          </SideButton>
          <SideButton label="New" title="New game (N)" onClick={newGame}>
            <Plus size={18} />
          </SideButton>
        </div>
      </div>

      {/* Confirm new game mid-game */}
      {confirmNew && (
        <div className="fixed inset-0 z-40 flex items-center justify-center bg-black/60" onClick={() => setConfirmNew(false)}>
          <div
            className="w-80 p-5"
            style={{ background: "var(--panel)", borderRadius: "var(--radius)" }}
            onClick={(e) => e.stopPropagation()}
          >
            <div className="mb-1 text-lg font-semibold">Start a new game?</div>
            <div className="mb-4 text-sm text-[var(--text-dim)]">The current game will be abandoned.</div>
            <div className="flex justify-end gap-2">
              <button
                className="cursor-pointer rounded-lg px-4 py-2 text-sm transition-colors hover:bg-[var(--panel-2)]"
                onClick={() => setConfirmNew(false)}
              >
                Cancel
              </button>
              <button
                className="cursor-pointer rounded-lg px-4 py-2 text-sm font-semibold text-[#161512]"
                style={{ background: "var(--accent)" }}
                onClick={() => {
                  setConfirmNew(false);
                  g.exitToSetup();
                  navigate("/");
                }}
              >
                New game
              </button>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}

function SideButton({
  children,
  label,
  title,
  onClick,
  disabled,
}: {
  children: React.ReactNode;
  label: string;
  title: string;
  onClick: () => void;
  disabled?: boolean;
}) {
  return (
    <button
      title={title}
      onClick={onClick}
      disabled={disabled}
      className="flex cursor-pointer flex-col items-center gap-1 rounded-lg px-1 py-2 text-[11px] transition-colors hover:bg-[var(--panel-2)] disabled:cursor-not-allowed disabled:opacity-40"
      style={{ background: "var(--panel)" }}
    >
      {children}
      {label}
    </button>
  );
}
