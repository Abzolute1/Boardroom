import { Chess, type Color, type PieceSymbol, type Square } from "chess.js";

/** Piece values for the material indicator. */
const VALUES: Record<PieceSymbol, number> = { p: 1, n: 3, b: 3, r: 5, q: 9, k: 0 };
const START_COUNT: Record<PieceSymbol, number> = { p: 8, n: 2, b: 2, r: 2, q: 1, k: 1 };
const ORDER: PieceSymbol[] = ["q", "r", "b", "n", "p"];

export interface CapturedSummary {
  /** Pieces captured BY white (i.e. black pieces missing from the board). */
  byWhite: PieceSymbol[];
  byBlack: PieceSymbol[];
  /** Positive = White is ahead by N points. */
  diff: number;
}

export function capturedSummary(chess: Chess): CapturedSummary {
  const remaining: Record<Color, Record<PieceSymbol, number>> = {
    w: { p: 0, n: 0, b: 0, r: 0, q: 0, k: 0 },
    b: { p: 0, n: 0, b: 0, r: 0, q: 0, k: 0 },
  };
  for (const row of chess.board()) {
    for (const cell of row) {
      if (cell) remaining[cell.color][cell.type]++;
    }
  }
  const missing = (color: Color): PieceSymbol[] => {
    const out: PieceSymbol[] = [];
    for (const t of ORDER) {
      for (let i = 0; i < START_COUNT[t] - remaining[color][t]; i++) out.push(t);
    }
    return out;
  };
  const material = (color: Color) =>
    ORDER.reduce((sum, t) => sum + remaining[color][t] * VALUES[t], 0);
  return {
    byWhite: missing("b"),
    byBlack: missing("w"),
    diff: material("w") - material("b"),
  };
}

export function squareToCoords(square: Square): { file: number; rank: number } {
  return { file: square.charCodeAt(0) - 97, rank: square.charCodeAt(1) - 49 };
}

export function coordsToSquare(file: number, rank: number): Square {
  return (String.fromCharCode(97 + file) + String.fromCharCode(49 + rank)) as Square;
}

/** Format remaining milliseconds as a clock string. */
export function formatClock(ms: number): string {
  const clamped = Math.max(0, ms);
  const totalSeconds = clamped / 1000;
  const minutes = Math.floor(totalSeconds / 60);
  const seconds = Math.floor(totalSeconds % 60);
  if (minutes >= 1) {
    return `${minutes}:${seconds.toString().padStart(2, "0")}`;
  }
  // Sub-minute: show tenths so bullet feels alive.
  const tenths = Math.floor((clamped % 1000) / 100);
  return `${seconds}.${tenths}`;
}

/** Map a White-relative cp/mate score to a 0..1 fill fraction for White. */
export function evalFraction(scoreCp: number | null, mateIn: number | null): number {
  if (mateIn !== null) return mateIn > 0 ? 1 : mateIn < 0 ? 0 : 0.5;
  if (scoreCp === null) return 0.5;
  // Logistic mapping, standard winning-chances curve.
  return 1 / (1 + Math.pow(10, -scoreCp / 400));
}

export function evalLabel(scoreCp: number | null, mateIn: number | null): string {
  if (mateIn !== null) {
    const n = Math.abs(mateIn);
    return mateIn > 0 ? `M${n}` : `−M${n}`;
  }
  if (scoreCp === null) return "–";
  const pawns = scoreCp / 100;
  return pawns >= 0 ? `+${pawns.toFixed(1)}` : pawns.toFixed(1);
}
