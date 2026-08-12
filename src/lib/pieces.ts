import type { Color, PieceSymbol } from "chess.js";
import { PIECE_SETS } from "../constants";

/**
 * Piece SVG loader. All six lila piece sets are bundled; imports are eager
 * so switching sets is instant (§8: hover previews the set on the board).
 */

const modules = import.meta.glob("../assets/pieces/**/*.svg", {
  eager: true,
  query: "?url",
  import: "default",
}) as Record<string, string>;

function key(set: string, color: Color, type: PieceSymbol): string {
  return `../assets/pieces/${set}/${color}${type.toUpperCase()}.svg`;
}

export function pieceUrl(set: string, color: Color, type: PieceSymbol): string {
  const url = modules[key(set, color, type)];
  if (!url) {
    // Fall back to cburnett if a set is incomplete.
    return modules[key("cburnett", color, type)] ?? "";
  }
  return url;
}

export function allSets(): readonly string[] {
  return PIECE_SETS;
}
