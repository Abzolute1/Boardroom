/**
 * Move classification + accuracy (ported from ChessAnalyzes analysis_logic.py).
 * Lichess-style win% and accuracy formulas.
 */

export type MoveClassification =
  | "Best"
  | "Excellent"
  | "Good"
  | "Inaccuracy"
  | "Mistake"
  | "Blunder";

const MATE_SCORE = 30000;

/** Centipawn → win percentage (0–100), white-relative input. */
export function cpToWinPercentage(cp: number): number {
  const capped = Math.max(-10000, Math.min(10000, cp));
  return 50 + 50 * (2 / (1 + Math.exp(-0.00368208 * capped)) - 1);
}

export interface MoveEvalInput {
  /** 'white' | 'black' side that played the move */
  side: "white" | "black";
  /** UCI of the move played */
  moveUci: string;
  /** Best move UCI in the position before (MultiPV-1) */
  bestMoveUci: string | null;
  /** White-relative cp (or mate converted) before the move */
  scoreBeforeWhite: number;
  /** White-relative cp after the move (best reply eval) */
  scoreAfterWhite: number;
}

export interface MoveEvalResult {
  classification: MoveClassification;
  scoreBefore: number;
  scoreAfter: number;
  scoreLoss: number;
  winPercentageLoss: number;
  winAfter: number;
}

/** Convert mate scores to large cp for classification (White-relative). */
export function mateToCp(mate: number | null | undefined, scoreCp: number | null | undefined): number {
  if (mate != null && mate !== 0) {
    // Positive mate = White mates; negative = Black mates.
    const sign = mate > 0 ? 1 : -1;
    return sign * (MATE_SCORE - Math.min(100, Math.abs(mate)) * 10);
  }
  return scoreCp ?? 0;
}

export function evaluateMove(input: MoveEvalInput): MoveEvalResult {
  const scoreBeforeWhite = input.scoreBeforeWhite;
  const scoreAfterWhite = input.scoreAfterWhite;

  const winPctBeforeWhite = cpToWinPercentage(scoreBeforeWhite);
  const winPctAfterWhite = cpToWinPercentage(scoreAfterWhite);

  let playerWinBefore: number;
  let playerWinAfter: number;
  let scorePlayerBefore: number;
  let scorePlayerAfter: number;

  if (input.side === "white") {
    playerWinBefore = winPctBeforeWhite;
    playerWinAfter = winPctAfterWhite;
    scorePlayerBefore = scoreBeforeWhite;
    scorePlayerAfter = scoreAfterWhite;
  } else {
    playerWinBefore = 100 - winPctBeforeWhite;
    playerWinAfter = 100 - winPctAfterWhite;
    scorePlayerBefore = -scoreBeforeWhite;
    scorePlayerAfter = -scoreAfterWhite;
  }

  const winPercentageLoss = Math.max(0, playerWinBefore - playerWinAfter);
  const centipawnLoss = Math.max(0, scorePlayerBefore - scorePlayerAfter);

  let classification: MoveClassification = "Good";

  if (scorePlayerBefore > MATE_SCORE / 2 && scorePlayerAfter < MATE_SCORE / 2) {
    classification = "Blunder";
  } else if (scorePlayerBefore > -200 && scorePlayerAfter < -MATE_SCORE / 2) {
    classification = "Blunder";
  } else if (winPercentageLoss >= 30.0) {
    classification = "Blunder";
  } else if (winPercentageLoss >= 20.0) {
    classification = "Mistake";
  } else if (winPercentageLoss >= 10.0) {
    classification = "Inaccuracy";
  } else if (input.bestMoveUci && input.moveUci === input.bestMoveUci) {
    classification = "Best";
  } else if (winPercentageLoss < 3.0) {
    classification = "Excellent";
  }

  return {
    classification,
    scoreBefore: scoreBeforeWhite,
    scoreAfter: scoreAfterWhite,
    scoreLoss: centipawnLoss,
    winPercentageLoss: Math.round(winPercentageLoss * 100) / 100,
    winAfter: Math.round(playerWinAfter * 100) / 100,
  };
}

export function calculatePlayerAccuracy(
  moves: Array<{ evaluation: { winPercentageLoss: number; winAfter: number } }>,
): number {
  if (!moves.length) return 0;

  const winLosses = moves.map((m) => Number(m.evaluation.winPercentageLoss) || 0);
  const winPositions = moves.map((m) => Number(m.evaluation.winAfter) || 50);

  const moveAccuracies = winLosses.map((loss) =>
    Math.max(0, Math.min(100, 103.1668 * Math.exp(-0.04354 * loss) - 3.1669 + 1)),
  );

  const harmonicSum = moveAccuracies.reduce((s, acc) => s + 1.0 / Math.max(0.01, acc), 0);
  const harmonicMean = harmonicSum > 0 ? moveAccuracies.length / harmonicSum : 0;

  const n = moveAccuracies.length;
  // Short games: harmonic mean alone is stable (volatility window needs more plies).
  if (n < 3) {
    return Math.round(Math.max(0, Math.min(100, harmonicMean)) * 10) / 10;
  }

  const windowSize = Math.max(2, Math.min(8, Math.floor(n / 10) || 2));
  const windows: number[][] = [];

  if (n >= windowSize) {
    const first = winPositions.slice(0, windowSize);
    for (let i = 0; i < Math.min(windowSize - 2, n); i++) windows.push(first);
    for (let i = 0; i <= winPositions.length - windowSize; i++) {
      windows.push(winPositions.slice(i, i + windowSize));
    }
  } else {
    for (let i = 0; i < n; i++) windows.push(winPositions.slice());
  }

  // Pad / trim so every move has a weight
  while (windows.length < n) windows.push(winPositions.slice());
  const weights: number[] = [];
  for (let i = 0; i < n; i++) {
    const window = windows[i] ?? winPositions;
    if (window.length > 1) {
      const mean = window.reduce((a, b) => a + b, 0) / window.length;
      const variance = window.reduce((s, x) => s + (x - mean) ** 2, 0) / window.length;
      const std = Math.sqrt(variance);
      weights.push(Math.max(0.5, Math.min(12.0, std)));
    } else {
      weights.push(0.5);
    }
  }

  let weightedMean = harmonicMean;
  const wSum = weights.reduce((a, b) => a + b, 0);
  if (wSum > 0) {
    weightedMean = moveAccuracies.reduce((s, acc, i) => s + acc * weights[i], 0) / wSum;
  }

  const finalAccuracy = (harmonicMean + weightedMean) / 2.0;
  if (!Number.isFinite(finalAccuracy)) {
    return Math.round(Math.max(0, Math.min(100, harmonicMean)) * 10) / 10;
  }
  return Math.round(Math.max(0, Math.min(100, finalAccuracy)) * 10) / 10;
}
