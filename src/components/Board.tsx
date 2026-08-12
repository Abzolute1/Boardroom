import { Chess, type Color, type PieceSymbol, type Square } from "chess.js";
import {
  useCallback,
  useEffect,
  useMemo,
  useRef,
  useState,
  type PointerEvent as ReactPointerEvent,
} from "react";
import type { BoardTheme } from "../constants";
import { coordsToSquare, squareToCoords } from "../lib/chess-utils";
import { pieceUrl } from "../lib/pieces";
import type { MoveSource, Premove } from "../types";

/**
 * Custom board component (§5) — SVG pieces on an HTML grid, no board library.
 *
 * Animation system (FLIP-style, stable identity):
 * - Every rendered piece carries a persistent numeric ID across position
 *   updates; React keys by that ID, never by square.
 * - On each position update, pieces are matched against the previous render
 *   in priority order: (1) unmoved — same color+type+square, (2) the mover —
 *   old piece on lastMove.from landing on lastMove.to (promotion included),
 *   (3) nearest same color+type, (4) nearest same color (promotion reversals
 *   on takeback). Because square occupancy is unique, step 1 always binds the
 *   correct physical piece, so unrelated pieces NEVER animate, teleport, or
 *   re-render with transitions.
 * - Only pieces whose square actually changed get a CSS transform transition
 *   (180ms ease-out). Pieces that didn't move keep an identical transform —
 *   no transition can fire.
 * - Move source matters: drag-committed moves (and user promotions) plant the
 *   piece instantly — it is already under the cursor. Engine, click-click,
 *   premove and takeback moves keep the slide.
 * - Review navigation, game (re)start and board flips suppress all piece
 *   transitions for that commit.
 */

type ArrowColor = "green" | "red" | "yellow" | "blue";

interface Arrow {
  from: Square;
  to: Square;
  color: ArrowColor;
}

interface Circle {
  square: Square;
  color: ArrowColor;
}

interface TrackedPiece {
  id: number;
  type: PieceSymbol;
  color: Color;
  square: Square;
  fading?: boolean;
  /** When true, this commit must not transition the piece's transform. */
  noAnim?: boolean;
}

interface PromotionPending {
  from: Square;
  to: Square;
  color: Color;
}

interface DragState {
  from: Square;
  type: PieceSymbol;
  color: Color;
  /** cursor position relative to the board, 0..1 */
  x: number;
  y: number;
  active: boolean; // past the movement threshold
  snapBack?: boolean; // animating back to origin after an illegal drop
  committed?: boolean; // drop committed; pinned at destination until fen lands
}

export interface BoardProps {
  fen: string;
  orientation: Color;
  /** User may move (their turn, live view, game on). */
  canMove: boolean;
  /** Bot's turn: user may set a premove. */
  canPremove: boolean;
  interactive: boolean;
  userColor: Color;
  /** True when showing the live position (not review/navigation). */
  live: boolean;
  premove: Premove | null;
  lastMoveUci: string | null;
  theme: BoardTheme;
  pieceSet: string;
  showLegalDots: boolean;
  showLastMove: boolean;
  showCheck: boolean;
  showCoords: boolean;
  animate: boolean;
  onMove: (from: Square, to: Square, promotion?: string, source?: MoveSource) => boolean;
  onPremove: (p: Premove | null) => void;
}

let nextPieceId = 1;

function arrowColorFor(e: { shiftKey: boolean; ctrlKey: boolean; altKey: boolean }): ArrowColor {
  if (e.shiftKey) return "red";
  if (e.ctrlKey) return "yellow";
  if (e.altKey) return "blue";
  return "green";
}

const ARROW_COLORS: Record<ArrowColor, string> = {
  green: "rgba(21, 128, 61, 0.75)",
  red: "rgba(185, 28, 28, 0.75)",
  yellow: "rgba(202, 138, 4, 0.75)",
  blue: "rgba(29, 78, 216, 0.75)",
};

function dist(a: Square, b: Square): number {
  const ca = squareToCoords(a);
  const cb = squareToCoords(b);
  return Math.abs(ca.file - cb.file) + Math.abs(ca.rank - cb.rank);
}

export default function Board(props: BoardProps) {
  const {
    fen,
    orientation,
    canMove,
    canPremove,
    interactive,
    userColor,
    live,
    premove,
    lastMoveUci,
    theme,
    pieceSet,
    showLegalDots,
    showLastMove,
    showCheck,
    showCoords,
    animate,
    onMove,
    onPremove,
  } = props;

  const boardRef = useRef<HTMLDivElement>(null);
  const [selected, setSelected] = useState<Square | null>(null);
  const [drag, setDrag] = useState<DragState | null>(null);
  const [hoverSquare, setHoverSquare] = useState<Square | null>(null);
  const [arrows, setArrows] = useState<Arrow[]>([]);
  const [circles, setCircles] = useState<Circle[]>([]);
  const [promotion, setPromotion] = useState<PromotionPending | null>(null);
  const [flipFade, setFlipFade] = useState(false);
  const rightDrag = useRef<{ from: Square; color: ArrowColor } | null>(null);
  const downInfo = useRef<{ square: Square; x: number; y: number; wasSelected: boolean } | null>(null);
  const [reducedMotion, setReducedMotion] = useState(false);

  /** Move committed by drag or user promotion — its piece must plant instantly. */
  const pendingInstantRef = useRef<{ from: Square; to: Square } | null>(null);
  const dragRef = useRef<DragState | null>(null);
  dragRef.current = drag;
  const liveRef = useRef(live);
  const prevLiveRef = useRef(live);
  liveRef.current = live;
  const lastMoveUciRef = useRef(lastMoveUci);
  lastMoveUciRef.current = lastMoveUci;

  useEffect(() => {
    const mq = window.matchMedia("(prefers-reduced-motion: reduce)");
    setReducedMotion(mq.matches);
    const cb = (e: MediaQueryListEvent) => setReducedMotion(e.matches);
    mq.addEventListener("change", cb);
    return () => mq.removeEventListener("change", cb);
  }, []);

  const animateMoves = animate && !reducedMotion;

  const chess = useMemo(() => new Chess(fen), [fen]);

  /* ── Position → tracked pieces (stable identity, FLIP) ────────────── */

  const rawPieces = useMemo(() => {
    const out: { type: PieceSymbol; color: Color; square: Square }[] = [];
    for (const row of chess.board()) {
      for (const cell of row) {
        if (cell) out.push({ type: cell.type, color: cell.color, square: cell.square });
      }
    }
    return out;
  }, [chess]);

  const [tracked, setTracked] = useState<TrackedPiece[]>([]);

  useEffect(() => {
    // Live-boundary crossing (entering/leaving review mode) suppresses all
    // transitions for this commit — navigation must never slide pieces.
    const bothLive = liveRef.current && prevLiveRef.current;
    prevLiveRef.current = liveRef.current;

    setTracked((prev) => {
      const pool = prev.filter((p) => !p.fading).map((p) => ({ ...p }));
      const next: TrackedPiece[] = [];
      const globalNoAnim = !bothLive;

      const uci = lastMoveUciRef.current;
      const mvFrom = uci && uci.length >= 4 ? (uci.slice(0, 2) as Square) : null;
      const mvTo = uci && uci.length >= 4 ? (uci.slice(2, 4) as Square) : null;
      const isPromotionUci = !!uci && uci.length === 5;
      const instant = pendingInstantRef.current;

      const takeAt = (idx: number) => pool.splice(idx, 1)[0];

      for (const rp of rawPieces) {
        let matched: TrackedPiece | undefined;

        // (1) Unmoved piece: same color+type still on this square.
        let idx = pool.findIndex(
          (p) => p.type === rp.type && p.color === rp.color && p.square === rp.square,
        );
        if (idx >= 0) {
          matched = takeAt(idx);
        }

        // (2) The mover: old piece on lastMove.from landing on lastMove.to
        // (promotions morph the pawn into the chosen piece).
        if (!matched && mvFrom && mvTo === rp.square) {
          idx = pool.findIndex(
            (p) =>
              p.color === rp.color &&
              p.square === mvFrom &&
              (p.type === rp.type || (isPromotionUci && p.type === "p")),
          );
          if (idx >= 0) matched = takeAt(idx);
        }

        // (3) Nearest same color+type (castling rook, etc.).
        if (!matched) {
          idx = pool.reduce(
            (best, p, i) =>
              p.type === rp.type && p.color === rp.color &&
              (best === -1 || dist(p.square, rp.square) < dist(pool[best].square, rp.square))
                ? i
                : best,
            -1,
          );
          if (idx >= 0) matched = takeAt(idx);
        }

        // (4) Nearest same color, any type (promotion reversal on takeback).
        if (!matched) {
          idx = pool.reduce(
            (best, p, i) =>
              p.color === rp.color &&
              (best === -1 || dist(p.square, rp.square) < dist(pool[best].square, rp.square))
                ? i
                : best,
            -1,
          );
          if (idx >= 0) matched = takeAt(idx);
        }

        if (matched) {
          const moved = matched.square !== rp.square || matched.type !== rp.type;
          const isInstant =
            !!instant && instant.to === rp.square && instant.from === matched.square;
          next.push({
            ...matched,
            type: rp.type,
            square: rp.square,
            noAnim: !moved || globalNoAnim || isInstant || !animateMoves,
          });
        } else {
          // Spawn (game start, resume): appear instantly, never slide in.
          next.push({ id: nextPieceId++, type: rp.type, color: rp.color, square: rp.square, noAnim: true });
        }
      }

      // Leftovers were captured: fade them out (only in live play).
      const fading = bothLive && animateMoves ? pool.map((p) => ({ ...p, fading: true })) : [];
      return [...next, ...fading];
    });

    // The committed drag ghost is pinned at the destination until this
    // position update lands — clear it in the same commit so there is no
    // frame where the piece appears back at the origin.
    if (dragRef.current?.committed) setDrag(null);
    pendingInstantRef.current = null;

    const t = setTimeout(() => setTracked((cur) => cur.filter((p) => !p.fading)), 130);
    return () => clearTimeout(t);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [rawPieces]);

  /* ── Board geometry ────────────────────────────────────────────────── */

  /** Display coordinates (0..7 from top-left of the rendered board). */
  const displayPos = useCallback(
    (square: Square): { x: number; y: number } => {
      const { file, rank } = squareToCoords(square);
      return orientation === "w" ? { x: file, y: 7 - rank } : { x: 7 - file, y: rank };
    },
    [orientation],
  );

  // Board flip: suppress all transitions for the flipped commit so pieces
  // can't glide across the board mid-animation; the cross-fade covers it.
  const prevOrientationRef = useRef(orientation);
  const flipJustHappened = prevOrientationRef.current !== orientation;
  useEffect(() => {
    if (prevOrientationRef.current !== orientation) {
      prevOrientationRef.current = orientation;
      if (!reducedMotion) {
        setFlipFade(true);
        const t = setTimeout(() => setFlipFade(false), 200);
        return () => clearTimeout(t);
      }
    }
  }, [orientation, reducedMotion]);

  const squareAtPoint = useCallback(
    (clientX: number, clientY: number): Square | null => {
      const rect = boardRef.current?.getBoundingClientRect();
      if (!rect) return null;
      const fx = (clientX - rect.left) / rect.width;
      const fy = (clientY - rect.top) / rect.height;
      if (fx < 0 || fx >= 1 || fy < 0 || fy >= 1) return null;
      const dx = Math.floor(fx * 8);
      const dy = Math.floor(fy * 8);
      return orientation === "w"
        ? coordsToSquare(dx, 7 - dy)
        : coordsToSquare(7 - dx, dy);
    },
    [orientation],
  );

  /* ── Legal targets for dots/rings ──────────────────────────────────── */

  const legalTargets = useMemo(() => {
    const from = drag?.from ?? selected;
    if (!from || !showLegalDots || !canMove) return [];
    try {
      return chess
        .moves({ square: from, verbose: true })
        .map((m) => ({ to: m.to, capture: !!m.captured }));
    } catch {
      return [];
    }
  }, [chess, drag?.from, selected, showLegalDots, canMove]);

  /* ── Check highlight ───────────────────────────────────────────────── */

  const checkSquare = useMemo(() => {
    if (!showCheck || !chess.inCheck()) return null;
    const turn = chess.turn();
    for (const row of chess.board()) {
      for (const cell of row) {
        if (cell && cell.type === "k" && cell.color === turn) return cell.square;
      }
    }
    return null;
  }, [chess, showCheck]);

  /* ── Last move highlight ───────────────────────────────────────────── */

  const lastMove = useMemo(() => {
    if (!showLastMove || !lastMoveUci || lastMoveUci.length < 4) return null;
    return { from: lastMoveUci.slice(0, 2) as Square, to: lastMoveUci.slice(2, 4) as Square };
  }, [showLastMove, lastMoveUci]);

  /* ── Move / premove attempt ────────────────────────────────────────── */

  const isPromotionMove = useCallback(
    (from: Square, to: Square): boolean => {
      const piece = chess.get(from);
      if (!piece || piece.type !== "p") return false;
      const { rank } = squareToCoords(to);
      return (piece.color === "w" && rank === 7) || (piece.color === "b" && rank === 0);
    },
    [chess],
  );

  const isLegalTarget = useCallback(
    (from: Square, to: Square): boolean =>
      chess.moves({ square: from, verbose: true }).some((m) => m.to === to),
    [chess],
  );

  /**
   * Commit a user move. Returns "moved" | "promotion" | "illegal".
   * Drag-sourced moves and promotions are registered as instant (no slide).
   */
  const commitUserMove = useCallback(
    (from: Square, to: Square, source: MoveSource): "moved" | "promotion" | "illegal" => {
      if (!isLegalTarget(from, to)) return "illegal";
      if (isPromotionMove(from, to)) {
        // Piece plants at the destination while the picker is open.
        setPromotion({ from, to, color: userColor });
        return "promotion";
      }
      if (source === "drag") pendingInstantRef.current = { from, to };
      const ok = onMove(from, to, undefined, source);
      if (!ok) pendingInstantRef.current = null;
      return ok ? "moved" : "illegal";
    },
    [isLegalTarget, isPromotionMove, onMove, userColor],
  );

  /* ── Pointer handling ──────────────────────────────────────────────── */

  const clearAnnotations = useCallback(() => {
    setArrows([]);
    setCircles([]);
  }, []);

  const onPointerDown = (e: ReactPointerEvent<HTMLDivElement>) => {
    const square = squareAtPoint(e.clientX, e.clientY);
    if (e.button === 2) {
      if (square) rightDrag.current = { from: square, color: arrowColorFor(e) };
      return;
    }
    if (e.button !== 0 || !interactive) return;
    clearAnnotations(); // any left-click clears annotations (§5)
    if (promotion) {
      setPromotion(null); // clicking elsewhere cancels the promotion
      return;
    }
    if (!square) return;
    if (!canMove && !canPremove) return;

    const piece = chess.get(square);
    downInfo.current = {
      square,
      x: e.clientX,
      y: e.clientY,
      wasSelected: selected === square,
    };

    // Second click of click-click on a destination square (empty or enemy).
    // Pressing ANOTHER own piece instead re-selects it and starts its drag
    // in the same press — no dead click, the flow is never broken.
    if (selected && square !== selected && (!piece || piece.color !== userColor)) {
      if (canMove) {
        commitUserMove(selected, square, "click");
      } else if (canPremove) {
        const p = chess.get(selected);
        if (p && p.color === userColor) onPremove({ from: selected, to: square });
      }
      setSelected(null);
      return;
    }

    if (piece && piece.color === userColor) {
      setSelected(square);
      const rect = boardRef.current!.getBoundingClientRect();
      setDrag({
        from: square,
        type: piece.type,
        color: piece.color,
        x: (e.clientX - rect.left) / rect.width,
        y: (e.clientY - rect.top) / rect.height,
        active: false,
      });
    } else {
      setSelected(null);
      if (premove) onPremove(null);
    }
  };

  useEffect(() => {
    if (!drag && !rightDrag.current) return;

    const onMove_ = (e: PointerEvent) => {
      if (dragRef.current && !dragRef.current.committed) {
        const rect = boardRef.current?.getBoundingClientRect();
        if (!rect) return;
        const x = (e.clientX - rect.left) / rect.width;
        const y = (e.clientY - rect.top) / rect.height;
        const distPx = Math.hypot(
          e.clientX - (downInfo.current?.x ?? 0),
          e.clientY - (downInfo.current?.y ?? 0),
        );
        setDrag((d) => (d && !d.committed ? { ...d, x, y, active: d.active || distPx > 5 } : d));
        setHoverSquare(squareAtPoint(e.clientX, e.clientY));
      }
    };

    const onUp = (e: PointerEvent) => {
      if (e.button === 2 && rightDrag.current) {
        const start = rightDrag.current;
        rightDrag.current = null;
        const square = squareAtPoint(e.clientX, e.clientY);
        if (square && square !== start.from) {
          // Commit arrow (dedupe: same from/to replaces).
          setArrows((prev) => [
            ...prev.filter((a) => !(a.from === start.from && a.to === square)),
            { from: start.from, to: square, color: start.color },
          ]);
        } else if (square) {
          // Simple right-click: toggle circle + cancel premove.
          setCircles((prev) =>
            prev.some((c) => c.square === square)
              ? prev.filter((c) => c.square !== square)
              : [...prev, { square, color: start.color }],
          );
          if (premove) onPremove(null);
        }
        return;
      }
      const cur = dragRef.current;
      if (!cur || cur.committed) return;
      const dropSquare = squareAtPoint(e.clientX, e.clientY);
      const wasClick = !cur.active;
      if (wasClick) {
        // Click-click: clicking the already-selected piece deselects it.
        setDrag(null);
        setHoverSquare(null);
        if (downInfo.current?.wasSelected) setSelected(null);
        return;
      }
      setHoverSquare(null);
      if (!dropSquare || dropSquare === cur.from) {
        setDrag(null); // dropped outside or back on origin: piece stays put
        return;
      }
      if (canMove) {
        const result = commitUserMove(cur.from, dropSquare, "drag");
        if (result === "moved") {
          // Keep the ghost pinned at the destination until the position
          // update lands (the tracking effect clears it in the same commit).
          const pos = displayPos(dropSquare);
          setDrag({
            ...cur,
            x: (pos.x + 0.5) / 8,
            y: (pos.y + 0.5) / 8,
            active: true,
            committed: true,
          });
          setSelected(null);
        } else if (result === "promotion") {
          setDrag(null); // picker plants the piece at the destination
          setSelected(null);
        } else {
          // Illegal drop: snap back to the origin with a quick animation.
          const origin = displayPos(cur.from);
          setDrag({ ...cur, x: (origin.x + 0.5) / 8, y: (origin.y + 0.5) / 8, snapBack: true });
          setTimeout(() => setDrag((d) => (d?.snapBack ? null : d)), 140);
        }
      } else if (canPremove) {
        const p = chess.get(cur.from);
        if (p && p.color === userColor) onPremove({ from: cur.from, to: dropSquare });
        setDrag(null);
        setSelected(null);
      } else {
        setDrag(null);
      }
    };

    window.addEventListener("pointermove", onMove_);
    window.addEventListener("pointerup", onUp);
    return () => {
      window.removeEventListener("pointermove", onMove_);
      window.removeEventListener("pointerup", onUp);
    };
  }, [drag, commitUserMove, squareAtPoint, premove, onPremove, canMove, canPremove, chess, userColor, displayPos]);

  /* ── Clear annotations when a move lands (§5) ──────────────────────── */

  useEffect(() => {
    if (lastMoveUci) clearAnnotations();
  }, [lastMoveUci, clearAnnotations]);

  /* ── Esc: clear annotations, cancel premove/selection/promotion ────── */

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (e.key !== "Escape") return;
      clearAnnotations();
      setSelected(null);
      setPromotion(null);
      setDrag(null);
      if (premove) onPremove(null);
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [clearAnnotations, premove, onPremove]);

  /* ── Render helpers ────────────────────────────────────────────────── */

  const squareColor = (square: Square): string => {
    const { file, rank } = squareToCoords(square);
    const light = (file + rank) % 2 === 1;
    return light ? theme.light : theme.dark;
  };

  const squares: Square[] = [];
  for (let dy = 0; dy < 8; dy++) {
    for (let dx = 0; dx < 8; dx++) {
      squares.push(orientation === "w" ? coordsToSquare(dx, 7 - dy) : coordsToSquare(7 - dx, dy));
    }
  }

  const premoveGhost = premove ? chess.get(premove.from) : undefined;

  const promotionSquares = (p: PromotionPending): Square[] => {
    const { file, rank } = squareToCoords(p.to);
    const dir = p.color === "w" ? -1 : 1; // column extends toward board center
    const out: Square[] = [];
    for (let i = 0; i < 4; i++) {
      const r = rank + dir * i;
      if (r >= 0 && r < 8) out.push(coordsToSquare(file, r));
    }
    return out;
  };

  return (
    <div
      ref={boardRef}
      className="relative aspect-square w-full touch-none overflow-hidden rounded-lg"
      style={{
        opacity: flipFade ? 0.25 : 1,
        transition: "opacity 180ms ease",
        boxShadow:
          "0 14px 44px rgba(0,0,0,0.6), 0 0 0 1px rgba(255,255,255,0.07), inset 0 0 0 1px rgba(0,0,0,0.25)",
      }}
      onPointerDown={onPointerDown}
      onContextMenu={(e) => e.preventDefault()}
    >
      {/* Square layer */}
      <div className="absolute inset-0 grid grid-cols-8 grid-rows-8">
        {squares.map((sq) => {
          const { file, rank } = squareToCoords(sq);
          const isLight = (file + rank) % 2 === 1;
          const grad = isLight ? theme.lightGradient : theme.darkGradient;
          return (
            <div
              key={sq}
              className="relative"
              style={{
                background: grad
                  ? `linear-gradient(135deg, ${grad[0]}, ${grad[1]})`
                  : squareColor(sq),
              }}
            >
              {showCoords && (
                <>
                  {(orientation === "w" ? file === 0 : file === 7) && (
                    <span
                      className="absolute left-0.5 top-0 text-[10px] font-semibold"
                      style={{ color: isLight ? theme.dark : theme.light }}
                    >
                      {sq[1]}
                    </span>
                  )}
                  {(orientation === "w" ? rank === 0 : rank === 7) && (
                    <span
                      className="absolute bottom-0 right-0.5 text-[10px] font-semibold"
                      style={{ color: isLight ? theme.dark : theme.light }}
                    >
                      {sq[0]}
                    </span>
                  )}
                </>
              )}
            </div>
          );
        })}
      </div>

      {/* Highlight layer */}
      <div className="pointer-events-none absolute inset-0">
        {lastMove &&
          [lastMove.from, lastMove.to].map((sq) => (
            <Highlight key={`lm-${sq}`} pos={displayPos(sq)} color="rgba(255, 213, 79, 0.35)" />
          ))}
        {premove &&
          [premove.from, premove.to].map((sq) => (
            <Highlight key={`pm-${sq}`} pos={displayPos(sq)} color="rgba(59, 130, 246, 0.30)" />
          ))}
        {selected && <Highlight pos={displayPos(selected)} color="rgba(255, 213, 79, 0.35)" />}
        {drag?.active && !drag.committed && (
          <Highlight pos={displayPos(drag.from)} color="rgba(0, 0, 0, 0.25)" />
        )}
        {drag?.active &&
          !drag.committed &&
          hoverSquare &&
          legalTargets.some((t) => t.to === hoverSquare) && (
            <Highlight pos={displayPos(hoverSquare)} color="rgba(255, 255, 255, 0.25)" />
          )}
        {checkSquare && (
          <div
            className="check-glow absolute"
            style={{
              left: `${(displayPos(checkSquare).x / 8) * 100}%`,
              top: `${(displayPos(checkSquare).y / 8) * 100}%`,
              width: "12.5%",
              height: "12.5%",
              background:
                "radial-gradient(circle, rgba(220,38,38,0.85) 0%, rgba(220,38,38,0.35) 55%, transparent 75%)",
            }}
          />
        )}
        {/* Legal move dots / capture rings */}
        {(drag || selected) &&
          legalTargets.map((t) => {
            const pos = displayPos(t.to);
            return (
              <div
                key={`dot-${t.to}`}
                className="absolute"
                style={{
                  left: `${(pos.x / 8) * 100}%`,
                  top: `${(pos.y / 8) * 100}%`,
                  width: "12.5%",
                  height: "12.5%",
                  display: "flex",
                  alignItems: "center",
                  justifyContent: "center",
                }}
              >
                {t.capture ? (
                  <div
                    style={{
                      width: "92%",
                      height: "92%",
                      borderRadius: "50%",
                      border: "5px solid rgba(0,0,0,0.25)",
                    }}
                  />
                ) : (
                  <div
                    style={{
                      width: "30%",
                      height: "30%",
                      borderRadius: "50%",
                      background: "rgba(0,0,0,0.25)",
                    }}
                  />
                )}
              </div>
            );
          })}
      </div>

      {/* Piece layer — keyed by persistent piece ID, never by square */}
      <div className="pointer-events-none absolute inset-0">
        {tracked.map((p) => {
          const isDragOrigin =
            !!drag &&
            (drag.active || !!drag.committed) &&
            drag.from === p.square &&
            !p.fading &&
            p.type === drag.type &&
            p.color === drag.color;
          const isPromotionOrigin = !!promotion && promotion.from === p.square && !p.fading;
          if (isDragOrigin || isPromotionOrigin) return null;
          const pos = displayPos(p.square);
          const transition =
            animateMoves && !p.noAnim && !flipJustHappened
              ? "transform 180ms ease-out, opacity 120ms ease-out"
              : "none";
          return (
            <img
              key={p.id}
              src={pieceUrl(pieceSet, p.color, p.type)}
              alt=""
              draggable={false}
              className="piece-anim absolute"
              style={{
                left: 0,
                top: 0,
                width: "12.5%",
                height: "12.5%",
                transform: `translate(${pos.x * 100}%, ${pos.y * 100}%)${p.fading ? " scale(0.6)" : ""}`,
                opacity: p.fading ? 0 : 1,
                transition,
                zIndex: p.fading ? 1 : 2,
              }}
            />
          );
        })}
        {/* Premove ghost at destination */}
        {premove && premoveGhost && (
          <img
            src={pieceUrl(pieceSet, premoveGhost.color, premoveGhost.type)}
            alt=""
            draggable={false}
            className="absolute"
            style={{
              left: 0,
              top: 0,
              width: "12.5%",
              height: "12.5%",
              transform: `translate(${displayPos(premove.to).x * 100}%, ${displayPos(premove.to).y * 100}%)`,
              opacity: 0.55,
              zIndex: 3,
            }}
          />
        )}
        {/* While the promotion picker is open, the pawn is planted at the
            destination square (behind the picker column). */}
        {promotion && (
          <img
            src={pieceUrl(pieceSet, promotion.color, "p")}
            alt=""
            draggable={false}
            className="absolute"
            style={{
              left: 0,
              top: 0,
              width: "12.5%",
              height: "12.5%",
              transform: `translate(${displayPos(promotion.to).x * 100}%, ${displayPos(promotion.to).y * 100}%)`,
              zIndex: 3,
            }}
          />
        )}
        {/* Drag layer: piece follows the cursor, slightly enlarged; when the
            drop is committed it stays pinned at the destination until the
            position update lands (no snap-back, no slide). */}
        {drag && (drag.active || drag.committed) && (
          <img
            src={pieceUrl(pieceSet, drag.color, drag.type)}
            alt=""
            draggable={false}
            className="absolute"
            style={{
              left: 0,
              top: 0,
              width: "12.5%",
              height: "12.5%",
              transform: `translate(calc(${drag.x * 800}% - 50%), calc(${drag.y * 800}% - 50%))${
                drag.snapBack || drag.committed ? "" : " scale(1.12)"
              }`,
              transition: drag.snapBack ? "transform 130ms ease-out" : "none",
              zIndex: 10,
            }}
          />
        )}
      </div>

      {/* Annotation layer (arrows + circles) */}
      <svg className="pointer-events-none absolute inset-0 h-full w-full" viewBox="0 0 800 800">
        <defs>
          {(["green", "red", "yellow", "blue"] as ArrowColor[]).map((c) => (
            <marker
              key={c}
              id={`arrowhead-${c}`}
              markerWidth="4"
              markerHeight="4"
              refX="2.2"
              refY="2"
              orient="auto"
            >
              <path d="M0,0 L4,2 L0,4 z" fill={ARROW_COLORS[c]} />
            </marker>
          ))}
        </defs>
        {arrows.map((a, i) => {
          const p1 = displayPos(a.from);
          const p2 = displayPos(a.to);
          const x1 = p1.x * 100 + 50;
          const y1 = p1.y * 100 + 50;
          const x2 = p2.x * 100 + 50;
          const y2 = p2.y * 100 + 50;
          // Shorten the line so the head doesn't cover the target piece.
          const dx = x2 - x1;
          const dy = y2 - y1;
          const len = Math.hypot(dx, dy) || 1;
          const sx = x2 - (dx / len) * 18;
          const sy = y2 - (dy / len) * 18;
          return (
            <line
              key={i}
              x1={x1}
              y1={y1}
              x2={sx}
              y2={sy}
              stroke={ARROW_COLORS[a.color]}
              strokeWidth={16}
              strokeLinecap="round"
              markerEnd={`url(#arrowhead-${a.color})`}
            />
          );
        })}
        {circles.map((c, i) => {
          const p = displayPos(c.square);
          return (
            <circle
              key={i}
              cx={p.x * 100 + 50}
              cy={p.y * 100 + 50}
              r={44}
              fill="none"
              stroke={ARROW_COLORS[c.color]}
              strokeWidth={10}
            />
          );
        })}
      </svg>

      {/* Promotion picker: vertical column overlay on the destination square */}
      {promotion && (
        <div className="absolute inset-0 z-20" onPointerDown={(e) => e.stopPropagation()}>
          <div className="absolute inset-0 bg-black/40" onPointerDown={() => setPromotion(null)} />
          {promotionSquares(promotion).map((sq, i) => {
            const pos = displayPos(sq);
            const pieces: PieceSymbol[] = ["q", "r", "b", "n"];
            return (
              <button
                key={sq}
                className="absolute flex items-center justify-center transition-transform hover:scale-110"
                style={{
                  left: `${(pos.x / 8) * 100}%`,
                  top: `${(pos.y / 8) * 100}%`,
                  width: "12.5%",
                  height: "12.5%",
                  padding: "0.6%",
                  background: "var(--panel-2)",
                  border: "1px solid var(--border-strong)",
                  borderRadius: "10px",
                  boxShadow: "var(--shadow-2)",
                  zIndex: 21,
                }}
                onPointerDown={(e) => {
                  e.stopPropagation();
                  const choice = pieces[i];
                  // User promotion: promoted piece appears at the destination,
                  // never slides from the origin.
                  pendingInstantRef.current = { from: promotion.from, to: promotion.to };
                  const ok = onMove(promotion.from, promotion.to, choice, "drag");
                  if (!ok) pendingInstantRef.current = null;
                  setPromotion(null);
                  setSelected(null);
                }}
              >
                <img src={pieceUrl(pieceSet, promotion.color, pieces[i])} alt={pieces[i]} className="h-full w-full" draggable={false} />
              </button>
            );
          })}
        </div>
      )}
    </div>
  );
}

function Highlight({ pos, color }: { pos: { x: number; y: number }; color: string }) {
  return (
    <div
      className="absolute"
      style={{
        left: `${(pos.x / 8) * 100}%`,
        top: `${(pos.y / 8) * 100}%`,
        width: "12.5%",
        height: "12.5%",
        background: color,
      }}
    />
  );
}
