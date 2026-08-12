import { Chess } from "chess.js";
import { eloBracket } from "./timeModel";

/**
 * Character opening repertoires (Phase 4; rebuilt in the 2026-08
 * consolidation, Workstream C — see training/output/repertoire_audit.md).
 *
 * The rating-conditioned opening book (openingBook.ts) gives each rating band
 * its opening flavor, but every bot in a band still opens identically. This
 * module gives each individual bot a FIXED pool of 4–8 White openings and
 * 4–8 Black defenses sampled once (deterministically, seeded from the bot's
 * id) from the bot's rating bracket in public/repertoires/openings_v2.json —
 * mined offline from our own parsed datasets (2017-06 + 2026-06, first 10
 * plies, frequency-weighted; incumbent openings.json is the fallback). During
 * the first REPERTOIRE_MAX_PLY plies a Maia bot follows its repertoire while
 * the game stays in-tree; the moment the game leaves every sampled line, play
 * falls back to the opening book, then to Maia.
 *
 * Determinism rule: the same bot id always draws the same POOL (seeded PRNG,
 * no Math.random), so roster characters keep a stable identity and custom Lab
 * bots keep whatever their creation-time id drew. Per-GAME variety comes from
 * the caller passing a per-game seeded rng (gameSeedRng(botId, gameId)) to
 * repertoireMoveForFen — the line chosen varies per game within the stable
 * pool, so openings repeat only at binomial chance. A missing or corrupt data
 * file degrades to "no repertoire" — the feature silently turns off and
 * behavior is identical to before.
 */

/** Repertoire coverage in plies (half-moves) from game start: moves 1–10. */
export const REPERTOIRE_MAX_PLY = 20;

export interface RepertoireLine {
  /** ECO family name, e.g. "Scotch Game". */
  name: string;
  /** SAN tokens from the start position (first 8 plies of the line). */
  moves: string[];
  /** Sampling weight: the line's game count in the bot's bracket. */
  weight: number;
}

export interface Repertoire {
  white: RepertoireLine[];
  black: RepertoireLine[];
}

interface RepertoireEntry {
  name: string;
  sans: string;
  count: number;
  freq: number;
}

type Bracket = { white: RepertoireEntry[]; black: RepertoireEntry[] };

interface RepertoireFile {
  meta: { source: string; first_plies: number; top_n: number; eco: string; generated: string };
  brackets: Record<string, Bracket>;
}

/** eloBracket (0..7, timeModel.ts) → the data file's bracket labels. */
const BRACKET_LABELS = [
  "600-1000",
  "1000-1200",
  "1200-1400",
  "1400-1600",
  "1600-1800",
  "1800-2000",
  "2000-2200",
  "2200+",
];

let dataPromise: Promise<Record<string, Bracket>> | null = null;
/** Resolved brackets once the load attempt has finished ({} on failure). */
let loadedBrackets: Record<string, Bracket> | null = null;

/**
 * Lazy-load the data file once, preferring the v2 rebuild (2026-08
 * consolidation: 2017-06 + 2026-06, 10 plies, top-100) with the Phase-4 file
 * as fallback — the same chain pattern as openingBook.ts/premoveModel.ts.
 * Silent degrade to empty on any error.
 */
function loadRepertoires(): Promise<Record<string, Bracket>> {
  if (!dataPromise) {
    const fetchFile = (name: string) =>
      fetch(`${import.meta.env.BASE_URL}repertoires/${name}`).then((r) => {
        if (!r.ok) throw new Error(`repertoires HTTP ${r.status}`);
        return r.json() as Promise<RepertoireFile>;
      });
    dataPromise = fetchFile("openings_v2.json")
      .catch(() => fetchFile("openings.json"))
      .then((f) => f.brackets ?? {})
      .catch(() => ({}));
    void dataPromise.then((b) => {
      loadedBrackets = b;
    });
  }
  return dataPromise;
}

/** Resolves when the one-time load attempt has finished (ok or failed). */
export async function ensureRepertoiresLoaded(): Promise<void> {
  await loadRepertoires();
}

/* ── Deterministic seeded sampling ───────────────────────────────────── */

/** FNV-1a string hash → 32-bit seed. */
function hashString(s: string): number {
  let h = 2166136261 >>> 0;
  for (let i = 0; i < s.length; i++) {
    h ^= s.charCodeAt(i);
    h = Math.imul(h, 16777619);
  }
  return h >>> 0;
}

/** mulberry32 PRNG: tiny, fast, deterministic across platforms. */
function mulberry32(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a |= 0;
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

/** Sample 4–8 lines weighted by count, without replacement. */
function sampleLines(entries: RepertoireEntry[], rng: () => number): RepertoireLine[] {
  const n = 4 + Math.floor(rng() * 5); // 4 to 8
  const pool: RepertoireLine[] = entries.map((e) => ({
    name: e.name,
    moves: e.sans.trim().split(/\s+/),
    weight: e.count,
  }));
  const picked: RepertoireLine[] = [];
  const k = Math.min(n, pool.length); // fixed bound: pool shrinks as we splice
  for (let i = 0; i < k; i++) {
    const total = pool.reduce((sum, l) => sum + l.weight, 0);
    if (total <= 0) break;
    let r = rng() * total;
    let idx = pool.length - 1;
    for (let j = 0; j < pool.length; j++) {
      r -= pool[j].weight;
      if (r < 0) {
        idx = j;
        break;
      }
    }
    picked.push(pool.splice(idx, 1)[0]);
  }
  return picked;
}

/**
 * Per-game rng (Workstream C): seed = hash(botId | gameSeed). The bot's POOL
 * stays seeded by botId alone (identity persists across sessions), but the
 * in-game line/continuation picks use this — so the same character opens
 * differently every game, repeating only at chance.
 */
export function gameSeedRng(botId: string, gameSeed: string): () => number {
  return mulberry32(hashString(`${botId}|${gameSeed}`));
}

const repertoireCache = new Map<string, Repertoire | null>();

function computeRepertoire(botId: string, botElo: number): Repertoire | null {
  const key = `${botId}:${botElo}`;
  if (repertoireCache.has(key)) return repertoireCache.get(key) ?? null;
  let rep: Repertoire | null = null;
  const bracket = loadedBrackets?.[BRACKET_LABELS[eloBracket(botElo)]];
  if (bracket && bracket.white.length > 0 && bracket.black.length > 0) {
    const rng = mulberry32(hashString(botId));
    rep = { white: sampleLines(bracket.white, rng), black: sampleLines(bracket.black, rng) };
  }
  repertoireCache.set(key, rep);
  return rep;
}

/**
 * The bot's fixed repertoire POOL: 4–8 White openings + 4–8 Black defenses
 * drawn deterministically (seeded from `botId`) from the bot's rating
 * bracket. Null when the data file is absent/empty for the bracket — feature
 * off. The pool is the character's identity; per-game variety comes from the
 * caller's rng (see gameSeedRng).
 */
export async function getRepertoire(botId: string, botElo: number): Promise<Repertoire | null> {
  await loadRepertoires();
  return computeRepertoire(botId, botElo);
}

/**
 * Sync variant for rendering: null until the data file has finished loading
 * (callers trigger ensureRepertoiresLoaded and re-render afterwards).
 */
export function getCachedRepertoire(botId: string, botElo: number): Repertoire | null {
  if (!loadedBrackets) return null;
  return computeRepertoire(botId, botElo);
}

/* ── In-game move selection ──────────────────────────────────────────── */

function linesFor(rep: Repertoire, color: "w" | "b"): RepertoireLine[] {
  return color === "w" ? rep.white : rep.black;
}

/** Weighted pick among candidate continuations. */
function pickWeighted<T extends { weight: number }>(candidates: T[], rng: () => number): T {
  const total = candidates.reduce((sum, c) => sum + c.weight, 0);
  let r = rng() * total;
  for (const c of candidates) {
    r -= c.weight;
    if (r < 0) return c;
  }
  return candidates[candidates.length - 1];
}

/**
 * The repertoire's next move given the game's SAN history. During the first
 * REPERTOIRE_MAX_PLY plies: if `sanHistory` is an exact prefix of ≥1 of the
 * bot's lines for `color`, the next move is sampled among the matching
 * continuations, weighted by line weight; otherwise null (the game has left
 * the tree). The picked SAN is validated with chess.js against the replayed
 * position before it is returned — a corrupt line entry degrades to null.
 */
export function repertoireMove(
  repertoire: Repertoire,
  color: "w" | "b",
  sanHistory: string[],
  rng: () => number = Math.random,
): string | null {
  if (sanHistory.length >= REPERTOIRE_MAX_PLY) return null;
  const matching = linesFor(repertoire, color).filter(
    (line) =>
      line.moves.length > sanHistory.length &&
      sanHistory.every((san, i) => line.moves[i] === san),
  );
  if (matching.length === 0) return null;
  const picked = pickWeighted(matching, rng);
  try {
    const chess = new Chess();
    for (const san of sanHistory) chess.move(san);
    return chess.move(picked.moves[sanHistory.length]).san;
  } catch {
    return null;
  }
}

export interface RepertoireHit {
  /** SAN as played from the current position (chess.js-normalized). */
  san: string;
  /** UCI — the format proposeMaiaMove must return. */
  uci: string;
  /** Name of the repertoire line the move comes from. */
  line: string;
}

/** First 4 FEN fields (board, turn, castling, ep), like openingBook.fenKey. */
function fenKey(fen: string): string {
  return fen.trim().split(/\s+/).slice(0, 4).join(" ");
}

/**
 * Position-based variant of repertoireMove for callers that have a FEN but
 * no SAN history (proposeMaiaMove — gameStore passes only the FEN). Every
 * game starts from the standard initial position, so a line is "on-tree"
 * exactly when replaying it from the start reaches the current position.
 * Same gates (ply cap, chess.js validation) and the same weighted pick.
 */
export function repertoireMoveForFen(
  repertoire: Repertoire,
  fen: string,
  rng: () => number = Math.random,
): RepertoireHit | null {
  const parts = fen.trim().split(/\s+/);
  const turn = parts[1] === "b" ? "b" : "w";
  const fullMove = Number(parts[5] ?? "1");
  const pliesPlayed = (fullMove - 1) * 2 + (turn === "b" ? 1 : 0);
  if (!Number.isFinite(fullMove) || pliesPlayed >= REPERTOIRE_MAX_PLY) return null;
  const target = fenKey(fen);
  const candidates: { san: string; weight: number; line: string }[] = [];
  for (const line of linesFor(repertoire, turn)) {
    const chess = new Chess();
    for (let k = 0; k < line.moves.length; k++) {
      if (fenKey(chess.fen()) === target) {
        candidates.push({ san: line.moves[k], weight: line.weight, line: line.name });
        break;
      }
      try {
        chess.move(line.moves[k]);
      } catch {
        break; // corrupt line entry — skip it
      }
    }
  }
  if (candidates.length === 0) return null;
  const picked = pickWeighted(candidates, rng);
  // Convert to UCI on the real position via chess.js — the same validation
  // path book moves get (an illegal pick throws and degrades to null).
  try {
    const mv = new Chess(fen).move(picked.san);
    return { san: mv.san, uci: mv.from + mv.to + (mv.promotion ?? ""), line: picked.line };
  } catch {
    return null;
  }
}

/** Unique opening names in the bot's repertoire for one color, for display. */
export function repertoireNames(repertoire: Repertoire, color: "w" | "b"): string[] {
  return [...new Set(linesFor(repertoire, color).map((l) => l.name))];
}
