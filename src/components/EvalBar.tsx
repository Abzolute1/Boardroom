import type { Color } from "chess.js";
import { evalFraction, evalLabel } from "../lib/chess-utils";
import type { EvalInfo } from "../store/gameStore";

/**
 * Thin vertical eval bar glued to the board's left edge (§6). White fill
 * grows from the bottom. Scores are White-relative (normalized in Rust).
 * Smooth ~300ms transitions, never jumpy.
 */
export default function EvalBar({
  ev,
  orientation,
  visible,
}: {
  ev: EvalInfo | undefined;
  orientation: Color;
  visible: boolean;
}) {
  if (!visible) return null;
  const fracWhite = evalFraction(ev?.scoreCp ?? null, ev?.mateIn ?? null);
  // White fill measured from the bottom when White is at the bottom.
  const fracBottom = orientation === "w" ? fracWhite : 1 - fracWhite;
  const label = ev ? evalLabel(ev.scoreCp, ev.mateIn) : "…";
  const labelOnWhite = fracBottom > 0.5;

  return (
    <div className="flex w-5 flex-col items-center">
      <div className="relative h-full w-3 overflow-hidden rounded-full bg-neutral-100">
        <div
          className="absolute bottom-0 left-0 w-full bg-neutral-800"
          style={{
            height: `${(1 - fracBottom) * 100}%`,
            transition: "height 300ms ease",
          }}
        />
      </div>
      <div
        className="mt-1 rounded px-1 text-[10px] font-semibold"
        style={{
          background: labelOnWhite ? "#f5f5f4" : "#262421",
          color: labelOnWhite ? "#262421" : "#e8e6e3",
          transition: "background 300ms ease, color 300ms ease",
        }}
      >
        {label}
      </div>
    </div>
  );
}
