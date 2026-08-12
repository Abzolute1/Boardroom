import type { Color, PieceSymbol } from "chess.js";
import { pieceUrl } from "../lib/pieces";

/**
 * Captured pieces tray: small icons of the pieces THIS player has captured,
 * grouped by type, plus a +N material indicator for the player ahead (§6).
 */
export default function CapturedTray({
  captured,
  materialDiff,
  forColor,
  pieceSet,
}: {
  captured: PieceSymbol[];
  /** White-relative material diff. */
  materialDiff: number;
  forColor: Color;
  pieceSet: string;
}) {
  const ahead = forColor === "w" ? materialDiff : -materialDiff;
  return (
    <div className="flex h-6 items-center">
      {captured.map((t, i) => (
        <img
          key={i}
          src={pieceUrl(pieceSet, forColor === "w" ? "b" : "w", t)}
          alt={t}
          className="h-5 w-5"
          style={{ marginLeft: i === 0 ? 0 : -8 }}
          draggable={false}
        />
      ))}
      {ahead > 0 && <span className="ml-1 text-xs font-semibold text-[var(--text-dim)]">+{ahead}</span>}
    </div>
  );
}
