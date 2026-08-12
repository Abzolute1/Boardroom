import { useEffect, useRef } from "react";
import type { MoveRecord } from "../types";

/**
 * Scrollable two-column move list (§6). Clicking a move enters review mode;
 * clicking the current move (or the live button) returns to live.
 */
export default function MoveList({
  moves,
  viewPly,
  onSelect,
}: {
  moves: MoveRecord[];
  /** null = live; otherwise 1-based ply being viewed (index+1). */
  viewPly: number | null;
  onSelect: (ply: number | null) => void;
}) {
  const scrollRef = useRef<HTMLDivElement>(null);
  const livePly = moves.length;

  // Auto-scroll to the latest move.
  useEffect(() => {
    const el = scrollRef.current;
    if (el) el.scrollTop = el.scrollHeight;
  }, [livePly]);

  const pairs: { n: number; white?: MoveRecord; black?: MoveRecord }[] = [];
  for (let i = 0; i < moves.length; i += 2) {
    pairs.push({ n: i / 2 + 1, white: moves[i], black: moves[i + 1] });
  }

  const cell = (mv: MoveRecord | undefined, ply: number) => {
    if (!mv) return <span className="flex-1" />;
    const isViewed = viewPly === ply;
    const isLive = viewPly === null && ply === livePly;
    return (
      <button
        className="move-list flex-1 cursor-pointer rounded px-2 py-0.5 text-left text-sm transition-colors hover:bg-[var(--panel-2)]"
        style={{
          background: isViewed ? "var(--accent)" : isLive ? "var(--panel-2)" : "transparent",
          color: isViewed ? "#161512" : "var(--text)",
        }}
        onClick={() => onSelect(ply === livePly ? null : ply)}
      >
        {mv.san}
      </button>
    );
  };

  return (
    <div ref={scrollRef} className="min-h-0 flex-1 overflow-y-auto rounded-lg bg-[var(--panel)] p-2">
      {pairs.length === 0 && (
        <div className="p-2 text-sm text-[var(--text-dim)]">Moves will appear here</div>
      )}
      {pairs.map((p, i) => (
        <div key={p.n} className="flex items-center gap-1">
          <span className="move-list w-8 text-right text-sm text-[var(--text-dim)]">{p.n}.</span>
          {cell(p.white, i * 2 + 1)}
          {cell(p.black, i * 2 + 2)}
        </div>
      ))}
    </div>
  );
}
