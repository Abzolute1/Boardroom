/**
 * Post-game Stockfish analysis engine (no ChessAnalyzes UI).
 * Uses Boardroom's Tauri UCI MultiPV bridge.
 */

import { Chess } from "chess.js";
import type { Color } from "chess.js";
import {
  calculatePlayerAccuracy,
  evaluateMove,
  mateToCp,
  type MoveClassification,
  type MoveEvalResult,
} from "./analysisLogic";
import { engineGoMultiPv, engineNewGame, engineQuit, engineSpawn, engineStop } from "./engine";
import type { MoveRecord } from "../types";

export interface AnalyzedMove {
  ply: number;
  san: string;
  uci: string;
  fenBefore: string;
  fenAfter: string;
  color: Color;
  evaluation: MoveEvalResult;
  bestMoveUci: string | null;
  bestMoveSan: string | null;
}

export interface GameAnalysisReport {
  moves: AnalyzedMove[];
  whiteAccuracy: number;
  blackAccuracy: number;
  summary: {
    white: Record<MoveClassification, number>;
    black: Record<MoveClassification, number>;
  };
  depth: number;
  aborted?: boolean;
}

export interface AnalysisProgress {
  done: number;
  total: number;
  currentSan?: string;
}

const EMPTY_COUNTS = (): Record<MoveClassification, number> => ({
  Best: 0,
  Excellent: 0,
  Good: 0,
  Inaccuracy: 0,
  Mistake: 0,
  Blunder: 0,
});

function bestSan(fen: string, uci: string | null): string | null {
  if (!uci || uci.length < 4) return null;
  try {
    const c = new Chess(fen);
    const from = uci.slice(0, 2);
    const to = uci.slice(2, 4);
    const promotion = uci.length > 4 ? uci[4] : undefined;
    const m = c.move({ from: from as never, to: to as never, promotion: promotion as never });
    return m?.san ?? null;
  } catch {
    return null;
  }
}

/**
 * Analyze every move of a finished game with Stockfish MultiPV-1 at `depth`.
 * Progress callbacks fire after each ply. Cancel by setting `signal.aborted`.
 */
export async function analyzeGame(
  moves: MoveRecord[],
  opts: {
    depth?: number;
    onProgress?: (p: AnalysisProgress) => void;
    signal?: { aborted: boolean };
  } = {},
): Promise<GameAnalysisReport> {
  const depth = opts.depth ?? 14;
  const startFen = new Chess().fen();
  const fensBefore: string[] = [startFen];
  {
    const walk = new Chess();
    for (const m of moves) {
      walk.move({
        from: m.uci.slice(0, 2) as never,
        to: m.uci.slice(2, 4) as never,
        promotion: m.uci.length > 4 ? (m.uci[4] as never) : undefined,
      });
      fensBefore.push(walk.fen());
    }
  }

  const engineId = await engineSpawn("analysis");
  try {
    await engineNewGame(engineId);
    // Full strength for analysis
    // (strength options are set on play engines; analysis is unconstrained by default)

    const analyzed: AnalyzedMove[] = [];
    const total = moves.length;

    for (let i = 0; i < moves.length; i++) {
      if (opts.signal?.aborted) {
        return {
          moves: analyzed,
          whiteAccuracy: 0,
          blackAccuracy: 0,
          summary: { white: EMPTY_COUNTS(), black: EMPTY_COUNTS() },
          depth,
          aborted: true,
        };
      }

      const move = moves[i];
      const fenBefore = fensBefore[i];
      const fenAfter = fensBefore[i + 1];

      opts.onProgress?.({ done: i, total, currentSan: move.san });

      // Stop any prior search before a new go
      try {
        await engineStop(engineId);
      } catch {
        /* ignore */
      }

      const before = await engineGoMultiPv(engineId, fenBefore, { depth }, 1);
      const after = await engineGoMultiPv(engineId, fenAfter, { depth }, 1);

      const beforeLine = before.lines[0];
      const afterLine = after.lines[0];

      const scoreBefore = mateToCp(beforeLine?.mate ?? null, beforeLine?.scoreCp ?? null);
      const scoreAfter = mateToCp(afterLine?.mate ?? null, afterLine?.scoreCp ?? null);
      const bestUci = beforeLine?.uci ?? null;

      const evaluation = evaluateMove({
        side: move.color === "w" ? "white" : "black",
        moveUci: move.uci,
        bestMoveUci: bestUci,
        scoreBeforeWhite: scoreBefore,
        scoreAfterWhite: scoreAfter,
      });

      analyzed.push({
        ply: i + 1,
        san: move.san,
        uci: move.uci,
        fenBefore,
        fenAfter,
        color: move.color,
        evaluation,
        bestMoveUci: bestUci,
        bestMoveSan: bestSan(fenBefore, bestUci),
      });
    }

    opts.onProgress?.({ done: total, total });

    const whiteMoves = analyzed.filter((m) => m.color === "w");
    const blackMoves = analyzed.filter((m) => m.color === "b");

    const whiteSummary = EMPTY_COUNTS();
    const blackSummary = EMPTY_COUNTS();
    for (const m of whiteMoves) whiteSummary[m.evaluation.classification]++;
    for (const m of blackMoves) blackSummary[m.evaluation.classification]++;

    return {
      moves: analyzed,
      whiteAccuracy: calculatePlayerAccuracy(whiteMoves),
      blackAccuracy: calculatePlayerAccuracy(blackMoves),
      summary: { white: whiteSummary, black: blackSummary },
      depth,
    };
  } finally {
    try {
      await engineQuit(engineId);
    } catch {
      /* ignore */
    }
  }
}
