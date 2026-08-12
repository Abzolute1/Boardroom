import type { BotProfile } from "../types";
import { PURE_MAIA_ID } from "../constants";
import { reportDebug } from "./debug";
import { maybeInjectError, type ErrorModelContext } from "./errorModel";
import { engineGoMultiPv, type UciMoveProposer } from "./engine";
import { maiaMove, maiaOpponentElo } from "./maia";
import { BOOK_MAX_PLY, lookupBookMove } from "./openingBook";
import { REPERTOIRE_MAX_PLY, gameSeedRng, getRepertoire, repertoireMoveForFen } from "./repertoires";

/**
 * Move-choice orchestration (Phase 2): given a resolved BotProfile, produce
 * the bot's next UCI move. Called from gameStore.botTurn; chess.js still
 * validates the returned move there (§2 rule 1).
 */

/** §5 opening variety: doubled variety for the first 10 moves. */
const OPENING_VARIETY_FULLMOVES = 10;
/** §5 Stockfish variety: candidates within this cp loss of the best line. */
const VARIETY_MAX_CP_LOSS = 15;
/** §5 Stockfish variety searches MultiPV-3. */
const VARIETY_MULTIPV = 3;

/**
 * Maia path: opening repertoire → opening book → pure Maia + temperature.
 *
 * Opening repertoire (Phase 4, expanded in the 2026-08 consolidation): each
 * bot has a fixed POOL of 4–8 openings per color drawn deterministically
 * from its rating bracket (repertoires.ts). While the game stays on one of
 * those lines (first REPERTOIRE_MAX_PLY plies), the bot plays the line's
 * next move — that is where per-CHARACTER opening identity comes from. The
 * continuation pick uses a per-game seeded rng (gameSeedRng over the
 * caller's `gameSeed` — gameStore passes the current game id), so the same
 * character varies its openings per game within the stable pool.
 * Off-tree (or no data file) falls through to:
 *
 * Opening book (Phase 2.5): Maia 2 was never trained on the first ~5 plies,
 * so its opening policy is a degenerate, Elo-invariant average and every Maia
 * bot used to open identically (...Nf6 against everything). For the first
 * BOOK_MAX_PLY plies we instead sample a move from the rating-conditioned
 * opening book (real games from the bot's band) — that is where each band's
 * opening identity now comes from. Pure Maia skips the book and stays the
 * raw zero-interference path (§6).
 *
 * The Lab "opening variety" toggle doubles the sampling temperature on moves
 * 1–10 (§5); roster and Pure Maia bots carry no lab recipe, so their
 * temperature is used exactly as given.
 *
 * Returns the UCI move plus `fromRepertoire` provenance: gameStore uses it
 * to keep repertoire moves off the instant/premove timing path (a rehearsed
 * opening move still arrives with a normal fast-opening think).
 */
export async function proposeMaiaMove(
  bot: BotProfile,
  fen: string,
  fullMoveNumber: number,
  gameSeed?: string,
): Promise<{ uci: string; fromRepertoire: boolean }> {
  if (bot.id !== PURE_MAIA_ID) {
    // Plies already played, derived from the FEN itself (the caller's
    // fullMoveNumber is chess.moveNumber(); the bot's side comes from the
    // FEN turn field).
    const turn = fen.trim().split(/\s+/)[1];
    const ply = (fullMoveNumber - 1) * 2 + (turn === "b" ? 1 : 0);
    // Phase 4: fixed per-character repertoire, tried before the book. Maia
    // bots only — this function never serves Stockfish-brained bots, but
    // guard anyway. repertoireMoveForFen validates with chess.js, same as
    // the book path below.
    if (bot.engine === "maia" && ply < REPERTOIRE_MAX_PLY) {
      const repertoire = await getRepertoire(bot.id, bot.elo);
      const rng = gameSeed !== undefined ? gameSeedRng(bot.id, gameSeed) : Math.random;
      const hit = repertoire ? repertoireMoveForFen(repertoire, fen, rng) : null;
      if (hit) {
        reportDebug({
          category: "openings",
          summary: `${bot.name} plays ${hit.san} (${hit.line})`,
          detail: { bot: bot.id, elo: bot.elo, ply, line: hit.line },
        });
        return { uci: hit.uci, fromRepertoire: true };
      }
    }
    if (ply <= BOOK_MAX_PLY) {
      const bookMove = await lookupBookMove(fen, bot.elo, ply);
      if (bookMove) {
        reportDebug({
          category: "book",
          summary: `${bot.name} plays book move ${bookMove}`,
          detail: { bot: bot.id, elo: bot.elo, ply },
        });
        return { uci: bookMove, fromRepertoire: false };
      }
    }
  }
  let temperature = bot.temperature ?? 0;
  if (bot.lab?.openingVariety && fullMoveNumber <= OPENING_VARIETY_FULLMOVES) {
    temperature *= 2;
  }
  return { uci: await maiaMove(fen, bot.elo, maiaOpponentElo(bot.elo), temperature), fromRepertoire: false };
}

/**
 * Stockfish path: error injection (§3) → variety pick (§5) → best move.
 * Returns the UCI move (not yet validated — gameStore does that via
 * chess.js) plus injection provenance for the truth-pass pipeline-order
 * rule and injection-event logging: `injected` = the error model actually
 * changed the move; `errorCpLoss` = its measured cp loss at decision time.
 */
export async function proposeStockfishMove(args: {
  bot: BotProfile;
  fen: string;
  botColor: "w" | "b";
  /** For the plain best-move fallback. */
  playProposer: UciMoveProposer;
  /** For MultiPV searches on the play engine. */
  playEngineId: string;
  /** For refutation-depth checks (§3.3) on the analysis engine. */
  analysisEngineId: string;
  context: ErrorModelContext;
  /** gameStore hooks: stop the displayed analysis so the analysis engine can
   * run refutation checks undisturbed, then resume it afterwards. */
  pauseAnalysis: () => Promise<void>;
  resumeAnalysis: () => void;
}): Promise<{ uci: string; injected: boolean; errorCpLoss?: number }> {
  const { bot, fen, botColor, playProposer, playEngineId, analysisEngineId, context } = args;
  const toBotRel = (whiteRelCp: number): number => (botColor === "w" ? whiteRelCp : -whiteRelCp);

  // 1) Organic error injection (§3). maybeInjectError does its own MultiPV-5
  //    harvest internally — the variety step below only runs when no error
  //    was injected, so there is no double-fetch.
  if (bot.errorModel) {
    const result = await maybeInjectError({
      fen,
      botElo: bot.elo,
      botColor,
      context,
      // Lab recipes replace the §3.1–3.2 rating-scaled tables (§5).
      lab: bot.lab
        ? {
            errorFrequencyPct: bot.lab.errorFrequencyPct,
            errorSizeCp: bot.lab.errorSizeCp,
            onlyHardToSee: bot.lab.onlyHardToSee,
          }
        : undefined,
      getMultiPv: (f, n) => engineGoMultiPv(playEngineId, f, bot.limits, n),
      analyzeCp: async (f, depth) => {
        await args.pauseAnalysis();
        try {
          const r = await engineGoMultiPv(analysisEngineId, f, { depth }, 1);
          const l = r.lines[0];
          return l?.scoreCp ?? (l?.mate ? Math.sign(l.mate) * 10000 : 0);
        } finally {
          args.resumeAnalysis();
        }
      },
    });
    if (result.kind === "error") {
      return { uci: result.move, injected: true, errorCpLoss: result.cpLoss };
    }
  }

  // 2) Move variety (§5, Lab Stockfish bots only): with probability v, pick
  //    uniformly among MultiPV-3 lines within 15cp (bot-relative) of the best.
  if (bot.lab && bot.lab.variety > 0) {
    let v = bot.lab.variety;
    // Opening variety doubles v (clamped to 1) on moves 1–10.
    if (bot.lab.openingVariety && context.fullMoveNumber <= OPENING_VARIETY_FULLMOVES) {
      v = Math.min(1, v * 2);
    }
    if (Math.random() < v) {
      const { lines } = await engineGoMultiPv(playEngineId, fen, bot.limits, VARIETY_MULTIPV);
      const best = lines.find((l) => l.multipv === 1) ?? lines[0];
      if (best && best.scoreCp !== null && best.mate === null) {
        const bestBotRel = toBotRel(best.scoreCp);
        const pool = lines.filter(
          (l) =>
            l.scoreCp !== null &&
            l.mate === null &&
            bestBotRel - toBotRel(l.scoreCp) <= VARIETY_MAX_CP_LOSS,
        );
        if (pool.length > 0) return { uci: pool[Math.floor(Math.random() * pool.length)].uci, injected: false };
      }
      // Scores missing or mate-scored: fall back to line 1.
      if (best) return { uci: best.uci, injected: false };
    }
  }

  // 3) Plain best move from the play engine.
  return { uci: (await playProposer.proposeMove(fen, bot.limits)).uci, injected: false };
}
