import { Chess } from "chess.js";
import { reportDebug } from "./debug";

/**
 * Rating-conditioned opening book (Phase 2.5).
 *
 * Maia 2 was never trained on the first ~5 plies, so its opening policy is a
 * degenerate, Elo-invariant average — every Maia bot opens the same way. The
 * fix (the same one CSSLab ships on maiachess.com): for the first BOOK_MAX_PLY
 * plies, sample from real games played by the bot's rating band, then hand
 * over to Maia. The book itself is generated offline by
 * scripts/gen-opening-book.mjs into public/books/opening_book.json.
 */

/** Book coverage in plies (half-moves) from game start. */
export const BOOK_MAX_PLY = 12;

type BandCounts = Record<string, number>; // uci -> count
type PositionEntry = Record<string, BandCounts>; // band -> counts
type Book = Record<string, PositionEntry>; // fenKey -> entry

interface BookFile {
  meta: { source: string; games: number; generated: string };
  book: Book;
}

const BAND_MIN = 1000;
const BAND_MAX = 2000;

let bookPromise: Promise<Book> | null = null;

/**
 * Lazy-load the book once. public/ assets are served at the app root under
 * both vite dev and Tauri's asset protocol; the HashRouter fragment never
 * enters the URL path, so a BASE_URL-relative fetch is stable. A missing or
 * corrupt book degrades to "always miss" (Maia plays raw) rather than
 * breaking games.
 */
function loadBook(): Promise<Book> {
  if (!bookPromise) {
    bookPromise = fetch(`${import.meta.env.BASE_URL}books/opening_book.json`)
      .then((r) => {
        if (!r.ok) throw new Error(`opening book HTTP ${r.status}`);
        return r.json() as Promise<BookFile>;
      })
      .then((f) => f.book ?? {})
      .catch(() => ({}));
  }
  return bookPromise;
}

/** First 4 FEN fields: board, turn, castling, ep (drop the clocks). */
function fenKey(fen: string): string {
  return fen.trim().split(/\s+/).slice(0, 4).join(" ");
}

function bandFor(elo: number): number {
  return Math.min(BAND_MAX, Math.max(BAND_MIN, Math.round(elo / 100) * 100));
}

/** Exact band, then ±100, then the "all" fallback. */
function bandOrder(elo: number): string[] {
  const exact = bandFor(elo);
  const order = [String(exact)];
  if (exact + 100 <= BAND_MAX) order.push(String(exact + 100));
  if (exact - 100 >= BAND_MIN) order.push(String(exact - 100));
  order.push("all");
  return order;
}

/** Never emit an illegal book move: validate against chess.js. */
function isLegal(fen: string, uci: string): boolean {
  try {
    const chess = new Chess(fen);
    const from = uci.slice(0, 2);
    const to = uci.slice(2, 4);
    const promotion = uci.length > 4 ? uci.slice(4, 5) : undefined;
    return chess
      .moves({ verbose: true })
      .some((m) => m.from === from && m.to === to && (m.promotion ?? undefined) === promotion);
  } catch {
    return false;
  }
}

/**
 * Sample a book move for `fen` at `elo`. Returns a UCI string, or null on a
 * book miss (unknown position/band, or an illegal entry — never emit those).
 * `ply` is only used for debug reporting; the caller gates on BOOK_MAX_PLY.
 */
export async function lookupBookMove(
  fen: string,
  elo: number,
  ply: number,
  rng: () => number = Math.random,
): Promise<string | null> {
  const book = await loadBook();
  const entry = book[fenKey(fen)];
  for (const band of entry ? bandOrder(elo) : []) {
    const counts = entry[band];
    if (!counts) continue;
    const entries = Object.entries(counts);
    const total = entries.reduce((sum, [, n]) => sum + n, 0);
    if (total <= 0) continue;
    let r = rng() * total;
    let picked = entries[entries.length - 1][0];
    for (const [uci, n] of entries) {
      r -= n;
      if (r < 0) {
        picked = uci;
        break;
      }
    }
    const weight = counts[picked] / total;
    if (!isLegal(fen, picked)) {
      reportDebug({
        category: "book",
        summary: "Book entry illegal — treated as miss",
        detail: { ply, band, uci: picked },
      });
      return null;
    }
    reportDebug({
      category: "book",
      summary: `Book move ${picked}`,
      detail: { ply, band, candidates: entries.length, weight: Number(weight.toFixed(4)) },
    });
    return picked;
  }
  if (ply <= BOOK_MAX_PLY) {
    reportDebug({
      category: "book",
      summary: "Book miss",
      detail: { ply, elo, band: bandFor(elo) },
    });
  }
  return null;
}
