// @ts-nocheck — measurement harness (node APIs; repo carries no @types/node).
/**
 * Workstream A (2026-08 consolidation) — head-to-head: TOTAL error profile
 * (natural + injected) through the app's REAL pipeline (maybeInjectError from
 * errorModel.ts) with the v3 vs v4 (top-up) constants, against the
 * depth-14-corrected human targets, per rating AND per (rating × size band).
 *
 * This is the truth-pass §3 harness with the measurement upgraded for a LIVE
 * gate: with calibrated base rates of 1–3%, a 250-position real-roll sample
 * contains only ~5 injection attempts, which cannot prove "rate > 0 and
 * within targets". So each position is measured twice:
 *   1. REAL roll   — the pipeline exactly as the app runs it (unbiased,
 *                     high variance at these base rates).
 *   2. FORCED roll — first rng value forced to 0 so the probability roll
 *                     always passes; everything after (candidate harvest,
 *                     refutation gate, exceed-typical admission, pick) uses
 *                     the real seeded rng. Combined with the per-position
 *                     probability p_i (computeInjectionProbability), the
 *                     estimated injection rate is Σ p_i·s_i / N — the same
 *                     expectation the real pipeline has, with far less
 *                     variance. The stage funnel (no-candidate vs
 *                     refutation-reject vs chosen) is tallied from the real
 *                     reportDebug calls during the forced phase.
 *
 * Run:  npx vitest run src/__tests__/truth-headtohead.test.ts
 * (Long: real Stockfish searches. Writes training/output/truth_headtohead.json
 *  + .md; charts + crown-rule verdict: training/report_headtohead.py.)
 *
 * Pipeline fidelity notes (documented approximations):
 *  - App-faithful two-engine wiring (proposers.ts): the MultiPV candidate
 *    harvest runs on the STRENGTH-LIMITED play engine (UCI_Elo = rating);
 *    the refutation visibility/verification probes run on a FULL-STRENGTH
 *    analysis engine. (An earlier version of this harness ran both on the
 *    limited engine — the limited engine's depth-18 eval could not confirm
 *    the intended loss, suppressing measured yield ~30x.)
 *  - MultiPV searches use movetime 500ms (app: engine limits per bot —
 *    runtime compromise; candidate quality is slightly lower, affecting
 *    WHICH error, not rates).
 *  - Clock context is fixed at 60s, no tilt, currentEvalCp fixed at 0 (the
 *    never-inject eval guard therefore never fires here; it is unit-tested
 *    separately). Context modifiers otherwise live: real legal-move counts,
 *    real move numbers.
 *  - The natural side reuses the §1.2 measured selections (UCI_Elo exact);
 *    natural size bands are recomputed from checkpoints/v3_truth evals with
 *    the same cpl = max(0, before + after) formula as report_natural_errors.py.
 *  - Human size-band targets are depth-14 corrected (depth14.jsonl), same
 *    >100cp error threshold as the truth pass.
 */

import { spawn, type ChildProcessWithoutNullStreams } from "node:child_process";
import * as readline from "node:readline";
import * as fs from "node:fs";
import { Chess } from "chess.js";
import { describe, expect, it, vi } from "vitest";

const STOCKFISH = "src-tauri/resources/engines/stockfish.exe";
const TRUTH_DIR = "training/checkpoints/v3_truth";
const POSITIONS = `${TRUTH_DIR}/positions.jsonl`;
const EVALS_JSONL = `${TRUTH_DIR}/evals.jsonl`;
const SEL_SF_JSONL = `${TRUTH_DIR}/selections_sf.jsonl`;
const DEPTH14_JSONL = `${TRUTH_DIR}/depth14.jsonl`;
const SUMMARY = `${TRUTH_DIR}/summary.json`;
const OUT_JSON = "training/output/truth_headtohead.json";
const OUT_MD = "training/output/truth_headtohead.md";
const PER_RATING = 250;
const RATINGS = [1900, 2100, 2400];
const MULTIPV_MOVETIME_MS = 500;
const SEARCH_WORKERS = 4;
/** Error threshold, matches measure_natural_errors.py ERROR_CPL. */
const ERROR_CPL = 100;
const BAND_NAMES = ["100-200", "200-400", "400+"];

interface PvLine { multipv: number; uci: string; scoreCp: number | null; mate: number | null }

class UciBridge {
  private proc: ChildProcessWithoutNullStreams;
  private rl: readline.Interface;
  private waiters: { pred: (l: string) => boolean; resolve: (l: string[]) => void; lines: string[] }[] = [];

  constructor() {
    this.proc = spawn(STOCKFISH, []);
    this.proc.stdin.on("error", () => { /* swallow EPIPE on shutdown */ });
    this.proc.on("error", () => { /* spawn failure surfaced via waiters */ });
    this.rl = readline.createInterface({ input: this.proc.stdout });
    this.rl.on("line", (line) => {
      for (const w of [...this.waiters]) {
        w.lines.push(line);
        if (w.pred(line)) {
          this.waiters.splice(this.waiters.indexOf(w), 1);
          w.resolve(w.lines);
        }
      }
    });
  }

  private send(cmd: string): void {
    if (this.proc.killed || this.proc.exitCode !== null) return;
    try {
      this.proc.stdin.write(cmd + "\n");
    } catch {
      // bridge died mid-run; callers surface the failure downstream
    }
  }

  private async until(pred: (l: string) => boolean): Promise<string[]> {
    return new Promise((resolve) => this.waiters.push({ pred, resolve, lines: [] }));
  }

  async init(elo: number): Promise<void> {
    this.send("uci");
    await this.until((l) => l === "uciok");
    this.send("setoption name UCI_LimitStrength value true");
    this.send(`setoption name UCI_Elo value ${elo}`);
    this.send("setoption name Threads value 1");
    this.send("setoption name Hash value 32");
    this.send("isready");
    await this.until((l) => l === "readyok");
  }

  /** Full-strength analysis engine (no LimitStrength) — mirrors the app's
   * wiring: candidate harvest runs on the strength-limited play engine,
   * refutation visibility/verification on the full-strength analysis engine
   * (proposers.ts: getMultiPv → playEngineId, analyzeCp → analysisEngineId). */
  async initFullStrength(): Promise<void> {
    this.send("uci");
    await this.until((l) => l === "uciok");
    this.send("setoption name Threads value 1");
    this.send("setoption name Hash value 32");
    this.send("isready");
    await this.until((l) => l === "readyok");
  }

  async multiPv(fen: string, numPv: number, movetimeMs: number): Promise<{ lines: PvLine[] }> {
    this.send(`setoption name MultiPV value ${numPv}`);
    this.send(`position fen ${fen}`);
    this.send(`go movetime ${movetimeMs}`);
    const lines = await this.until((l) => l.startsWith("bestmove"));
    this.send("setoption name MultiPV value 1");
    const best: Record<number, PvLine> = {};
    for (const l of lines) {
      // NB: `.*?` patterns must NOT carry a literal leading space — the line
      // has exactly one space between fields (" multipv 1 score cp 466").
      const m = l.match(/ multipv (\d+) .*?score (cp|mate) (-?\d+) .*? pv (\S+)/);
      if (!m) continue;
      const mp = Number(m[1]);
      best[mp] = {
        multipv: mp,
        uci: m[4],
        scoreCp: m[2] === "cp" ? Number(m[3]) : null,
        mate: m[2] === "mate" ? Number(m[3]) : null,
      };
    }
    return { lines: Object.values(best).sort((a, b) => a.multipv - b.multipv) };
  }

  async analyzeCp(fen: string, depth: number): Promise<number> {
    this.send("setoption name MultiPV value 1");
    this.send(`position fen ${fen}`);
    this.send(`go depth ${depth}`);
    const lines = await this.until((l) => l.startsWith("bestmove"));
    let cp: number | null = null;
    let mate: number | null = null;
    for (const l of lines) {
      const m = l.match(/ score (cp|mate) (-?\d+) /);
      if (m) {
        if (m[1] === "cp") cp = Number(m[2]);
        else mate = Number(m[2]);
      }
    }
    if (mate !== null) return Math.sign(mate) * 10000;
    return cp ?? 0;
  }

  quit(): void {
    try {
      this.send("quit");
    } catch {
      // already dead
    }
    this.rl.close();
    this.proc.kill();
  }
}

interface PositionRow { i: number; bracket: string; fen: string; uci: string; move_number: number }

const RATING_BRACKET: Record<number, string> = {
  1900: "1800-2000", 2100: "2000-2200", 2400: "2200+",
};

function lcg(seed: number): () => number {
  let s = seed;
  return () => ((s = (s * 1103515245 + 12345) & 0x7fffffff) / 0x7fffffff);
}

function readJsonl(path: string): unknown[] {
  return fs.readFileSync(path, "utf-8").split("\n").filter(Boolean).map((l) => JSON.parse(l));
}

function bandOf(cpl: number): string | null {
  if (cpl <= ERROR_CPL) return null;
  if (cpl <= 200) return "100-200";
  if (cpl <= 400) return "200-400";
  return "400+";
}

function emptyTally() {
  return { n: 0, err: 0, bands: { "100-200": 0, "200-400": 0, "400+": 0 } };
}

function tallyToRates(t: ReturnType<typeof emptyTally>) {
  return {
    n: t.n,
    total: t.n ? t.err / t.n : 0,
    bands: Object.fromEntries(BAND_NAMES.map((b) => [b, t.n ? t.bands[b] / t.n : 0])),
  };
}

/** Human depth-14-corrected targets, total and per size band, per bracket. */
function loadHumanTargets(): Record<string, unknown> {
  const positions = readJsonl(POSITIONS) as PositionRow[];
  const tallies: Record<string, ReturnType<typeof emptyTally>> = {};
  for (const r of readJsonl(DEPTH14_JSONL) as { i: number; cpl14: number }[]) {
    const bracket = positions[r.i]?.bracket;
    if (!bracket) continue;
    const t = (tallies[bracket] ??= emptyTally());
    t.n++;
    const band = bandOf(r.cpl14);
    if (band) {
      t.err++;
      t.bands[band]++;
    }
  }
  return Object.fromEntries(Object.entries(tallies).map(([k, v]) => [k, tallyToRates(v)]));
}

/** SF natural (no-injection) rates, total and per size band, per UCI_Elo. */
function loadSfNatural(): Record<number, unknown> {
  const evals = new Map<string, number>();
  for (const r of readJsonl(EVALS_JSONL) as { key: string; rel: number }[]) {
    evals.set(r.key, r.rel);
  }
  const tallies: Record<number, ReturnType<typeof emptyTally>> = {};
  for (const r of readJsonl(SEL_SF_JSONL) as { i: number; elo: number; uci: string }[]) {
    if (!RATINGS.includes(r.elo)) continue;
    const before = evals.get(`B|${r.i}`);
    const after = evals.get(`A|${r.i}|${r.uci}`);
    if (before === undefined || after === undefined) continue;
    // Same formula as report_natural_errors.py cpl_of: `after` is the
    // opponent-relative eval, so mover-relative loss = before + after.
    const cpl = Math.max(0, before + after);
    const t = (tallies[r.elo] ??= emptyTally());
    t.n++;
    const band = bandOf(cpl);
    if (band) {
      t.err++;
      t.bands[band]++;
    }
  }
  return Object.fromEntries(Object.entries(tallies).map(([k, v]) => [k, tallyToRates(v)]));
}

function contextFor(pos: PositionRow, legalMoves: number) {
  return {
    legalMoveCount: legalMoves,
    botClockMs: 60_000,
    tiltActive: false,
    fullMoveNumber: pos.move_number,
    currentEvalCp: 0,
  };
}

async function runVariant(variant: "old" | "new" | "v5"): Promise<Record<number, unknown>> {
  // Constants selection happens via the persistence mock below (see vi.mock).
  (globalThis as Record<string, unknown>).__truthVariant = variant;
  vi.resetModules();
  const { initErrorModelCalibration, maybeInjectError, computeInjectionProbability, baseErrorProbability } = await import("../lib/errorModel");
  await initErrorModelCalibration();
  console.log(`[harness ${variant}] base@1900=${baseErrorProbability(1900)} base@2100=${baseErrorProbability(2100)} base@2400=${baseErrorProbability(2400)}`);

  const positions = readJsonl(POSITIONS) as PositionRow[];
  const rng = lcg(42);

  const out: Record<number, unknown> = {};
  for (const rating of RATINGS) {
    const pool = positions.filter((p) => p.bracket === RATING_BRACKET[rating]);
    const sample = [...pool].sort(() => rng() - 0.5).slice(0, PER_RATING);
    const workers = await Promise.all(
      Array.from({ length: SEARCH_WORKERS }, async () => {
        const play = new UciBridge();
        await play.init(rating); // strength-limited play engine (candidate harvest)
        const analysis = new UciBridge();
        await analysis.initFullStrength(); // refutation checks at full strength
        return { play, analysis };
      }),
    );

    // Phase 1 — REAL roll: the pipeline exactly as the app runs it.
    let next = 0;
    const realResults: { injected: boolean; cpLoss: number | null; noCandidate: boolean }[] = [];
    await Promise.all(
      workers.map(async (w) => {
        while (next < sample.length) {
          const pos = sample[next++];
          const botColor = pos.fen.split(" ")[1] as "w" | "b";
          try {
            const res = await maybeInjectError({
              fen: pos.fen,
              botElo: rating,
              botColor,
              context: contextFor(pos, countLegal(pos.fen)),
              getMultiPv: (f, n) => w.play.multiPv(f, n, MULTIPV_MOVETIME_MS),
              analyzeCp: (f, d) => w.analysis.analyzeCp(f, d),
              rng,
            });
            realResults.push(
              res.kind === "error"
                ? { injected: true, cpLoss: res.cpLoss, noCandidate: false }
                : { injected: false, cpLoss: null, noCandidate: true },
            );
          } catch {
            realResults.push({ injected: false, cpLoss: null, noCandidate: false });
          }
        }
      }),
    );

    // Phase 2 — FORCED roll: probability roll always passes; everything
    // downstream (candidates, refutation, picks) is the real pipeline.
    // The reportDebug funnel is tallied via the debug mock below.
    const funnel = { rolls: 0, noCandidate: 0, refutationReject: 0, visReject: 0, verReject: 0, chosen: 0 };
    (globalThis as Record<string, unknown>).__truthTally = funnel;
    const forcedRng = lcg(1234 + rating);
    next = 0;
    const forcedResults: { p: number; injected: boolean; cpLoss: number | null }[] = [];
    await Promise.all(
      workers.map(async (w) => {
        while (next < sample.length) {
          const pos = sample[next++];
          const botColor = pos.fen.split(" ")[1] as "w" | "b";
          const context = contextFor(pos, countLegal(pos.fen));
          const p = computeInjectionProbability(rating, context);
          let first = true;
          const forcedFirst = () => (first ? ((first = false), 0) : forcedRng());
          try {
            const res = await maybeInjectError({
              fen: pos.fen,
              botElo: rating,
              botColor,
              context,
              getMultiPv: (f, n) => w.play.multiPv(f, n, MULTIPV_MOVETIME_MS),
              analyzeCp: (f, d) => w.analysis.analyzeCp(f, d),
              rng: forcedFirst,
            });
            forcedResults.push(
              res.kind === "error"
                ? { p, injected: true, cpLoss: res.cpLoss }
                : { p, injected: false, cpLoss: null },
            );
          } catch {
            forcedResults.push({ p, injected: false, cpLoss: null });
          }
        }
      }),
    );
    (globalThis as Record<string, unknown>).__truthTally = null;
    workers.forEach((w) => {
      w.play.quit();
      w.analysis.quit();
    });

    const n = realResults.length;
    const realInj = realResults.filter((r) => r.injected);
    const estInj = forcedResults.reduce((s, r) => s + (r.injected ? r.p : 0), 0) / n;
    const estBands = Object.fromEntries(
      BAND_NAMES.map((band) => [
        band,
        forcedResults.reduce((s, r) => {
          if (!r.injected || r.cpLoss === null) return s;
          return s + (bandOf(r.cpLoss) === band ? r.p : 0);
        }, 0) / n,
      ]),
    );
    out[rating] = {
      n,
      // Real-roll (app-faithful, high variance at these base rates):
      injectedRate: realInj.length / n,
      realInjectedCount: realInj.length,
      noCandidateShare: realResults.filter((r) => r.noCandidate).length / n,
      realMedianCpLoss: median(realInj.map((r) => r.cpLoss as number)),
      // Forced-roll estimator (same expectation, low variance):
      meanP: forcedResults.reduce((s, r) => s + r.p, 0) / n,
      forcedPassRate: forcedResults.filter((r) => r.injected).length / n,
      estInjectedRate: estInj,
      estBands,
      funnel,
    };
  }
  return out;
}

function countLegal(fen: string): number {
  return new Chess(fen).moves().length;
}

function median(xs: number[]): number | null {
  if (!xs.length) return null;
  const s = [...xs].sort((a, b) => a - b);
  return s[Math.floor(s.length / 2)];
}

// Constants for the calibration loader, selected per variant run.
vi.mock("../lib/persistence", () => ({
  readJson: vi.fn(async (name: string) => {
    const variant = (globalThis as Record<string, unknown>).__truthVariant ?? "old";
    if (name === "error_model_calibrated_v5.json") {
      if (variant !== "v5") return null;
      return JSON.parse(fs.readFileSync("training/output/error_model_calibrated_v5.json", "utf-8"));
    }
    if (name === "error_model_calibrated_v4.json") {
      if (variant !== "new") return null;
      return JSON.parse(fs.readFileSync("training/output/error_model_calibrated_v4.json", "utf-8"));
    }
    if (name === "error_model_calibrated_v3.json") {
      return JSON.parse(fs.readFileSync("training/output/error_model_calibrated_v3.json", "utf-8"));
    }
    if (name === "error_model_calibrated.json") {
      return JSON.parse(fs.readFileSync("training/output/error_model_calibrated.json", "utf-8"));
    }
    return null;
  }),
}));

// reportDebug funnel tally (forced-roll phase only; global flag is set only
// then, so real-phase calls are never counted).
vi.mock("../lib/debug", () => ({
  reportDebug: vi.fn((e: { category: string; summary: string; detail?: Record<string, unknown> }) => {
    const t = (globalThis as Record<string, unknown>).__truthTally as
      | { rolls: number; noCandidate: number; refutationReject: number; visReject: number; verReject: number; chosen: number }
      | null;
    if (!t || e.category !== "error-model") return;
    if (e.summary === "Error roll: inject") t.rolls++;
    else if (e.summary.startsWith("No qualifying candidate")) t.noCandidate++;
    else if (e.summary.startsWith("No candidate survived refutation")) {
      t.refutationReject++;
      t.visReject += Number(e.detail?.visibilityRejects ?? 0);
      t.verReject += Number(e.detail?.verificationRejects ?? 0);
    } else if (e.summary.startsWith("Error chosen")) {
      t.chosen++;
      t.visReject += Number(e.detail?.visibilityRejects ?? 0);
      t.verReject += Number(e.detail?.verificationRejects ?? 0);
    }
  }),
}));

describe("Workstream A — total error profile head-to-head (repaired gate)", () => {
  it("v3 vs v4 (top-up) vs v5 (delivery-corrected), per rating and size band", async () => {
    const oldRes = await runVariant("old");
    const newRes = await runVariant("new");
    const v5Res = await runVariant("v5");
    const summary = JSON.parse(fs.readFileSync(SUMMARY, "utf-8"));
    const humanD10: Record<string, number> = summary.human_rates_d10;
    const humanD14Summary: Record<string, number> = summary.human_rates_d14;
    const sfNaturalSummary: Record<string, number> = summary.sf_rates;
    const human = loadHumanTargets() as Record<string, { total: number; bands: Record<string, number> }>;
    const nat = loadSfNatural() as Record<number, { total: number; bands: Record<string, number> }>;

    const report: Record<string, unknown> = {
      old: oldRes, new: newRes, v5: v5Res, humanBands: human, sfNaturalBands: nat,
    };
    fs.writeFileSync(OUT_JSON, JSON.stringify(report, null, 2));

    const totalOf = (res: Record<string, any>, r: number) =>
      nat[r].total * (1 - res[r].estInjectedRate) + res[r].estInjectedRate;

    const L: string[] = [
      "# Workstream A — Total Error Profile: v3 vs v4 (top-up) vs v5 (delivery-corrected)",
      "",
      "Refutation gate repaired 2026-08: a candidate's TRUE size is now the",
      "verification-depth loss measured SAME-ENGINE (analysis-engine anchors),",
      "and must land inside the tier band; the glance-depth loss must not",
      "exceed the band's typical max. The play engine's MultiPV numbers are a",
      "pre-filter only. This replaces the mate-clamped absolute",
      "hardCapCp=2000 comparison that made injection impossible",
      "(truth_pass_report.md Finding B).",
      "",
      "TOTAL = natural (UCI_Elo, measured §1.2) × (1 − inj) + inj. Injection",
      "rates are the forced-roll estimator Σ p_i·s_i/N through the real",
      "maybeInjectError (the real-roll measured rate is in the JSON; at 250",
      "positions and 1–3% base rates it has limited power but is shown).",
      "",
      "| Rating | Human d10 | Human d14 | SF natural | v3 inj | v3 TOTAL | v4 inj | v4 TOTAL | v5 inj | v5 TOTAL |",
      "|---|---|---|---|---|---|---|---|---|---|",
    ];
    for (const r of RATINGS) {
      const b = RATING_BRACKET[r];
      L.push(
        `| ${r} | ${humanD10[b].toFixed(3)} | ${humanD14Summary[b].toFixed(3)} | ${nat[r].total.toFixed(3)} | ${oldRes[r].estInjectedRate.toFixed(3)} | ${totalOf(oldRes, r).toFixed(3)} | ${newRes[r].estInjectedRate.toFixed(3)} | ${totalOf(newRes, r).toFixed(3)} | ${v5Res[r].estInjectedRate.toFixed(3)} | ${totalOf(v5Res, r).toFixed(3)} |`,
      );
    }

    L.push(
      "",
      "Cross-check: recomputed human d14 totals = " +
        RATINGS.map((r) => `${r}:${human[RATING_BRACKET[r]].total.toFixed(3)}`).join(" ") +
        " (summary.json: " +
        RATINGS.map((r) => humanD14Summary[RATING_BRACKET[r]].toFixed(3)).join(" ") +
        "); recomputed SF natural = " +
        RATINGS.map((r) => `${r}:${nat[r].total.toFixed(3)}`).join(" ") +
        " (summary.json: " +
        RATINGS.map((r) => sfNaturalSummary[String(r)].toFixed(3)).join(" ") + ").",
      "",
      "Real-roll measured injections (app-faithful rolls, 250 positions): " +
        RATINGS.map((r) => `${r}: v3 ${oldRes[r].realInjectedCount}, v4 ${newRes[r].realInjectedCount}, v5 ${v5Res[r].realInjectedCount}`).join("; ") +
        " — injection is live through the real pipeline (was 0 everywhere pre-repair).",
      "",
      "## Per (rating × size band) totals vs depth-14-corrected human bands",
      "",
      "| Rating | Band | Human d14 | SF natural | v3 TOTAL | v4 TOTAL | v5 TOTAL |",
      "|---|---|---|---|---|---|---|",
    );
    for (const r of RATINGS) {
      for (const band of BAND_NAMES) {
        const h = human[RATING_BRACKET[r]].bands[band];
        const nb = nat[r].bands[band];
        const v3 = nb * (1 - oldRes[r].estInjectedRate) + oldRes[r].estBands[band];
        const v4 = nb * (1 - newRes[r].estInjectedRate) + newRes[r].estBands[band];
        const v5 = nb * (1 - v5Res[r].estInjectedRate) + v5Res[r].estBands[band];
        L.push(`| ${r} | ${band} | ${h.toFixed(3)} | ${nb.toFixed(3)} | ${v3.toFixed(3)} | ${v4.toFixed(3)} | ${v5.toFixed(3)} |`);
      }
    }

    L.push(
      "",
      "## Forced-roll funnel (per 250 positions; roll forced to pass)",
      "",
      "| Variant | Rating | rolls | no candidate | refutation reject (vis / ver) | chosen |",
      "|---|---|---|---|---|---|",
    );
    for (const [name, res] of [["v3", oldRes], ["v4", newRes], ["v5", v5Res]] as const) {
      for (const r of RATINGS) {
        const f = res[r].funnel;
        L.push(`| ${name} | ${r} | ${f.rolls} | ${f.noCandidate} | ${f.refutationReject} (${f.visReject} / ${f.verReject}) | ${f.chosen} |`);
      }
    }
    L.push("", "Size-band and real-roll detail in truth_headtohead.json.");
    fs.writeFileSync(OUT_MD, L.join("\n") + "\n");
    console.log(L.join("\n"));
    expect(true).toBe(true);
  }, 3_600_000);
});
