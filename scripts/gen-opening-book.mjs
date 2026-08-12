/**
 * One-shot codegen: build the rating-conditioned opening book for Maia bots.
 *
 * Maia 2 was never trained on the first ~5 plies, so its opening policy is a
 * degenerate, Elo-invariant average. This script mines real rated Lichess
 * games (2013-01: every game has WhiteElo/BlackElo) and records, for the
 * first 12 plies of each game, which moves each rating band actually plays.
 * At runtime src/lib/openingBook.ts samples from this book before handing
 * over to Maia (the same fix CSSLab ships on maiachess.com).
 *
 * Output: public/books/opening_book.json
 *   { "meta": { source, games, generated },
 *     "book": { "<fenKey>": { "<band>": { "<uci>": count } } } }
 * fenKey = first 4 FEN fields (board, turn, castling, ep).
 * band   = nearest 100 of (WhiteElo+BlackElo)/2 clamped to 1000..2000,
 *          plus an "all" band over every rated game (runtime fallback).
 *
 * Usage: node scripts/gen-opening-book.mjs
 */

import { createReadStream, createWriteStream } from "node:fs";
import { mkdir, stat, writeFile } from "node:fs/promises";
import { Readable } from "node:stream";
import { pipeline } from "node:stream/promises";
import { fileURLToPath } from "node:url";
import { Decompress } from "fzstd";
import { Chess } from "chess.js";

const SOURCE_URL =
  "https://database.lichess.org/standard/lichess_db_standard_rated_2013-01.pgn.zst";
const CACHE_FILE = fileURLToPath(new URL("./.opening-book-cache.pgn.zst", import.meta.url));
const OUT_FILE = fileURLToPath(new URL("../public/books/opening_book.json", import.meta.url));

const BOOK_MAX_PLY = 12; // half-moves from game start
const MIN_GAME_PLIES = 20; // skip bullet-abort stubs
const MIN_MOVE_COUNT = 2; // prune one-off moves per position/band
const MAX_MOVES_PER_POSITION = 16;
const BAND_MIN = 1000;
const BAND_MAX = 2000;

/** book: fenKey -> band -> uci -> count */
const book = new Map();

function bandFor(whiteElo, blackElo) {
  const avg = (whiteElo + blackElo) / 2;
  return Math.min(BAND_MAX, Math.max(BAND_MIN, Math.round(avg / 100) * 100));
}

function addMove(fenKey, band, uci) {
  let bands = book.get(fenKey);
  if (!bands) book.set(fenKey, (bands = new Map()));
  let moves = bands.get(band);
  if (!moves) bands.set(band, (moves = new Map()));
  moves.set(uci, (moves.get(uci) ?? 0) + 1);
}

function fenKey(fen) {
  return fen.split(" ").slice(0, 4).join(" ");
}

/** Strip comments {…}, NAGs $n, and recursive variations (…) from movetext. */
function cleanMovetext(raw) {
  let s = raw.replace(/\{[^}]*\}/g, " ").replace(/\$\d+/g, " ");
  let prev;
  do {
    prev = s;
    s = s.replace(/\([^()]*\)/g, " ");
  } while (s !== prev);
  return s;
}

/**
 * Replay one game. For each of the first BOOK_MAX_PLY plies, record the
 * position the move was played FROM (that is what the runtime looks up) plus
 * the UCI of the move actually played. Records are buffered and committed
 * only if the game reaches MIN_GAME_PLIES.
 */
function processGame(tags, movetext, stats) {
  const whiteElo = Number(tags.WhiteElo);
  const blackElo = Number(tags.BlackElo);
  if (!Number.isFinite(whiteElo) || !Number.isFinite(blackElo) || whiteElo <= 0 || blackElo <= 0) {
    stats.skippedNoRating++;
    return;
  }
  const band = String(bandFor(whiteElo, blackElo));

  const chess = new Chess();
  const pending = [];
  let ply = 0;
  for (const tok of movetext.split(/\s+/)) {
    if (!tok || /^\d+\.+$/.test(tok)) continue;
    if (tok === "1-0" || tok === "0-1" || tok === "1/2-1/2" || tok === "*") break;
    let move;
    try {
      const key = ply < BOOK_MAX_PLY ? fenKey(chess.fen()) : null;
      move = chess.move(tok);
      if (key) pending.push([key, move.from + move.to + (move.promotion ?? "")]);
    } catch {
      stats.skippedIllegal++;
      return;
    }
    ply++;
    if (ply >= MIN_GAME_PLIES) break; // long game: no need to replay the rest
  }
  if (ply < MIN_GAME_PLIES) {
    stats.skippedShort++;
    return;
  }
  for (const [key, uci] of pending) {
    addMove(key, band, uci);
    addMove(key, "all", uci);
  }
  stats.games++;
  stats.bands.set(band, (stats.bands.get(band) ?? 0) + 1);
}

async function download() {
  try {
    const s = await stat(CACHE_FILE);
    if (s.size > 1_000_000) {
      console.log(`using cached download (${(s.size / 1e6).toFixed(1)} MB)`);
      return;
    }
  } catch {
    /* no cache yet */
  }
  console.log(`downloading ${SOURCE_URL} …`);
  const res = await fetch(SOURCE_URL);
  if (!res.ok || !res.body) throw new Error(`download failed: HTTP ${res.status}`);
  await pipeline(Readable.fromWeb(res.body), createWriteStream(CACHE_FILE));
  console.log("download complete");
}

async function parseAll() {
  const stats = {
    games: 0,
    skippedNoRating: 0,
    skippedShort: 0,
    skippedIllegal: 0,
    bands: new Map(),
  };

  let tags = null;
  let movetextLines = [];
  const flushGame = () => {
    if (tags && movetextLines.length > 0) {
      processGame(tags, cleanMovetext(movetextLines.join(" ")), stats);
    }
    tags = null;
    movetextLines = [];
  };
  const handleLine = (line) => {
    const t = line.trim();
    if (t.startsWith("[Event ")) {
      flushGame();
      tags = {};
    }
    if (tags === null) return;
    if (t.startsWith("[")) {
      const m = /^\[(\w+)\s+"(.*)"\]$/.exec(t);
      if (m) tags[m[1]] = m[2];
    } else if (t.length > 0) {
      movetextLines.push(t);
    }
  };

  const decoder = new TextDecoder();
  let tail = "";
  const d = new Decompress();
  const done = new Promise((resolve, reject) => {
    d.ondata = (chunk, final) => {
      tail += decoder.decode(chunk, { stream: !final });
      let idx;
      while ((idx = tail.indexOf("\n")) >= 0) {
        handleLine(tail.slice(0, idx));
        tail = tail.slice(idx + 1);
      }
      if (final) {
        if (tail.trim()) handleLine(tail);
        flushGame();
        resolve();
      }
    };
    d.onerror = (e) => reject(e);
  });

  for await (const chunk of createReadStream(CACHE_FILE)) {
    d.push(chunk, false);
  }
  d.push(new Uint8Array(0), true);
  await done;
  return stats;
}

function pruneAndSerialize() {
  const out = {};
  let positions = 0;
  for (const [key, bands] of book) {
    const bandObj = {};
    for (const [band, moves] of bands) {
      const entries = [...moves.entries()]
        .filter(([, count]) => count >= MIN_MOVE_COUNT)
        .sort((a, b) => b[1] - a[1])
        .slice(0, MAX_MOVES_PER_POSITION);
      if (entries.length > 0) bandObj[band] = Object.fromEntries(entries);
    }
    if (Object.keys(bandObj).length > 0) {
      out[key] = bandObj;
      positions++;
    }
  }
  return { out, positions };
}

function sanityPrint(out) {
  const chess = new Chess();
  chess.move("e4");
  const key = fenKey(chess.fen());
  const entry = out[key];
  console.log(`\nposition after 1.e4 (${key}):`);
  for (const band of ["1200", "1800"]) {
    const moves = entry?.[band];
    if (!moves) {
      console.log(`  band ${band}: (no data)`);
      continue;
    }
    const total = Object.values(moves).reduce((a, b) => a + b, 0);
    const top = Object.entries(moves)
      .sort((a, b) => b[1] - a[1])
      .slice(0, 6)
      .map(([uci, n]) => `${uci} ${((100 * n) / total).toFixed(1)}%`)
      .join("  ");
    console.log(`  band ${band}: ${top}`);
  }
}

const main = async () => {
  await download();
  console.log("parsing …");
  const stats = await parseAll();
  const { out, positions } = pruneAndSerialize();

  await mkdir(fileURLToPath(new URL("../public/books", import.meta.url)), { recursive: true });
  const json = JSON.stringify({
    meta: { source: SOURCE_URL, games: stats.games, generated: new Date().toISOString() },
    book: out,
  });
  await writeFile(OUT_FILE, json);

  console.log(`\ngames used:            ${stats.games}`);
  console.log(`skipped (no rating):   ${stats.skippedNoRating}`);
  console.log(`skipped (< ${MIN_GAME_PLIES} plies): ${stats.skippedShort}`);
  console.log(`skipped (illegal PGN): ${stats.skippedIllegal}`);
  console.log("games per band:");
  for (const [band, n] of [...stats.bands.entries()].sort((a, b) => Number(a[0]) - Number(b[0]))) {
    console.log(`  ${band}: ${n}`);
  }
  console.log(`positions in book:     ${positions}`);
  console.log(`file size:             ${(json.length / 1e6).toFixed(2)} MB`);
  sanityPrint(out);
};

main().catch((e) => {
  console.error(e);
  process.exit(1);
});
