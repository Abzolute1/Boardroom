import { Chess, type Color, type Square } from "chess.js";
import { useEffect, useMemo, useRef } from "react";
import { Link, useNavigate } from "react-router-dom";
import { ArrowLeft, Loader2, Sparkles } from "lucide-react";
import Board from "../components/Board";
import MoveList from "../components/MoveList";
import { BOARD_THEMES } from "../constants";
import { estimateEloFromPgn, isBothSides } from "../lib/eloEstimate";
import { analyzeGame } from "../lib/gameAnalysis";
import type { MoveClassification } from "../lib/analysisLogic";
import { useAnalysisStore } from "../store/analysisStore";
import { useSettingsStore } from "../store/settingsStore";

const CLASS_COLOR: Record<MoveClassification, string> = {
  Best: "#81b64c",
  Excellent: "#81b64c",
  Good: "#96bc4b",
  Inaccuracy: "#f7c631",
  Mistake: "#e6912c",
  Blunder: "#ca3431",
};

export default function AnalysisScreen() {
  const navigate = useNavigate();
  const settings = useSettingsStore((s) => s.settings);
  const pending = useAnalysisStore((s) => s.pending);
  const report = useAnalysisStore((s) => s.report);
  const elo = useAnalysisStore((s) => s.elo);
  const eloError = useAnalysisStore((s) => s.eloError);
  const analyzing = useAnalysisStore((s) => s.analyzing);
  const estimatingElo = useAnalysisStore((s) => s.estimatingElo);
  const progress = useAnalysisStore((s) => s.progress);
  const viewPly = useAnalysisStore((s) => s.viewPly);
  const setReport = useAnalysisStore((s) => s.setReport);
  const setElo = useAnalysisStore((s) => s.setElo);
  const setAnalyzing = useAnalysisStore((s) => s.setAnalyzing);
  const setEstimatingElo = useAnalysisStore((s) => s.setEstimatingElo);
  const setProgress = useAnalysisStore((s) => s.setProgress);
  const setViewPly = useAnalysisStore((s) => s.setViewPly);

  const abortRef = useRef({ aborted: false });
  const theme = BOARD_THEMES.find((t) => t.id === settings.boardTheme) ?? BOARD_THEMES[0];

  useEffect(() => {
    if (!pending) {
      navigate("/play", { replace: true });
      return;
    }

    abortRef.current = { aborted: false };
    let cancelled = false;

    (async () => {
      setAnalyzing(true);
      setEstimatingElo(true);
      setReport(null);
      setElo(null, null);
      setProgress({ done: 0, total: pending.moves.length });

      // Elo can run in parallel with Stockfish analysis
      const eloPromise = estimateEloFromPgn(pending.pgn, "both").then((res) => {
        if (cancelled) return;
        if (res.ok && res.result) setElo(res.result, null);
        else setElo(null, res.error ?? "Elo estimate failed");
        setEstimatingElo(false);
      });

      try {
        const result = await analyzeGame(pending.moves, {
          depth: 14,
          signal: abortRef.current,
          onProgress: (p) => {
            if (!cancelled) setProgress(p);
          },
        });
        if (!cancelled) setReport(result);
      } catch (e) {
        if (!cancelled) {
          setReport(null);
          console.error(e);
        }
      } finally {
        if (!cancelled) {
          setAnalyzing(false);
          setProgress(null);
        }
      }

      await eloPromise;
    })();

    return () => {
      cancelled = true;
      abortRef.current.aborted = true;
    };
    // Only re-run when a new pending game is staged
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [pending?.pgn]);

  const posList = useMemo(() => {
    if (!pending) return [new Chess().fen()];
    return [new Chess().fen(), ...pending.moves.map((m) => m.fen)];
  }, [pending]);

  // viewPly is 1-based (matches MoveList); posList[0] = start, posList[k] = after ply k.
  const displayedFen =
    viewPly == null
      ? posList[posList.length - 1]
      : posList[Math.min(Math.max(viewPly, 0), posList.length - 1)];

  const orientation: Color = pending?.userColor ?? "w";
  const selected = report && viewPly != null && viewPly > 0 ? report.moves[viewPly - 1] : null;

  if (!pending) {
    return (
      <div className="flex h-full items-center justify-center text-[var(--text-dim)]">
        No game to analyze.
      </div>
    );
  }

  const userIsWhite = pending.userColor === "w";
  const whiteLabel = userIsWhite ? "You" : `${pending.bot.name}`;
  const blackLabel = userIsWhite ? `${pending.bot.name}` : "You";

  let whiteElo: number | null = null;
  let blackElo: number | null = null;
  if (elo && isBothSides(elo)) {
    whiteElo = elo.white.estimated_rating;
    blackElo = elo.black.estimated_rating;
  }

  return (
    <div className="flex h-full flex-col gap-3 p-4 lg:flex-row">
      <div className="flex min-w-0 flex-1 flex-col gap-3">
        <div className="flex items-center gap-3">
          <Link
            to="/play"
            className="flex items-center gap-1 rounded-lg px-2 py-1 text-sm text-[var(--text-dim)] hover:bg-[var(--panel-2)] hover:text-[var(--text)]"
          >
            <ArrowLeft size={16} /> Back to game
          </Link>
          <h1 className="flex items-center gap-2 text-lg font-semibold">
            <Sparkles size={18} style={{ color: "var(--accent)" }} />
            Game analysis
          </h1>
          <span className="text-sm text-[var(--text-dim)]">
            vs {pending.bot.name} ({pending.bot.elo}) · {pending.timeControlLabel}
          </span>
        </div>

        <div className="mx-auto w-full max-w-[min(100%,720px)]">
          <Board
            fen={displayedFen}
            orientation={orientation}
            canMove={false}
            canPremove={false}
            interactive={false}
            userColor={pending.userColor}
            live={false}
            premove={null}
            lastMoveUci={
              viewPly != null && viewPly > 0
                ? (pending.moves[viewPly - 1]?.uci ?? null)
                : (pending.moves.at(-1)?.uci ?? null)
            }
            theme={theme}
            pieceSet={settings.pieceSet}
            showLegalDots={false}
            showLastMove
            showCheck
            showCoords={settings.behavior.coordinates}
            animate={false}
            onMove={(_from: Square, _to: Square) => false}
            onPremove={() => {}}
          />
        </div>

        {selected && (
          <div
            className="rounded-xl p-3 text-sm"
            style={{ background: "var(--panel)", border: "1px solid var(--border-strong)" }}
          >
            <div className="flex flex-wrap items-center gap-2">
              <span
                className="rounded px-2 py-0.5 text-xs font-bold text-black"
                style={{ background: CLASS_COLOR[selected.evaluation.classification] }}
              >
                {selected.evaluation.classification}
              </span>
              <span className="font-semibold">
                {selected.ply}. {selected.san}
              </span>
              <span className="text-[var(--text-dim)]">
                Win% loss {selected.evaluation.winPercentageLoss} · cp loss{" "}
                {selected.evaluation.scoreLoss}
              </span>
            </div>
            {selected.bestMoveSan && selected.bestMoveUci !== selected.uci && (
              <div className="mt-1 text-[var(--text-dim)]">
                Best was <span className="text-[var(--text)]">{selected.bestMoveSan}</span>
              </div>
            )}
          </div>
        )}
      </div>

      <aside
        className="flex w-full shrink-0 flex-col gap-3 lg:w-80"
        style={{ minHeight: 0 }}
      >
        <div
          className="rounded-xl p-4"
          style={{ background: "var(--panel)", border: "1px solid var(--border-strong)" }}
        >
          <div className="mb-2 text-xs font-semibold uppercase tracking-wide text-[var(--text-dim)]">
            Accuracy
          </div>
          {analyzing ? (
            <div className="flex items-center gap-2 text-sm text-[var(--text-dim)]">
              <Loader2 size={16} className="animate-spin" />
              Analyzing
              {progress
                ? ` ${progress.done}/${progress.total}`
                : "…"}
              {progress?.currentSan ? ` (${progress.currentSan})` : ""}
            </div>
          ) : report ? (
            <div className="grid grid-cols-2 gap-3 text-center">
              <div>
                <div className="text-2xl font-bold" style={{ color: "var(--accent)" }}>
                  {report.whiteAccuracy}%
                </div>
                <div className="text-xs text-[var(--text-dim)]">{whiteLabel}</div>
              </div>
              <div>
                <div className="text-2xl font-bold" style={{ color: "var(--accent)" }}>
                  {report.blackAccuracy}%
                </div>
                <div className="text-xs text-[var(--text-dim)]">{blackLabel}</div>
              </div>
            </div>
          ) : (
            <div className="text-sm text-[var(--text-dim)]">No analysis yet.</div>
          )}
        </div>

        <div
          className="rounded-xl p-4"
          style={{ background: "var(--panel)", border: "1px solid var(--border-strong)" }}
        >
          <div className="mb-2 text-xs font-semibold uppercase tracking-wide text-[var(--text-dim)]">
            Elo estimate (606k)
          </div>
          {estimatingElo ? (
            <div className="flex items-center gap-2 text-sm text-[var(--text-dim)]">
              <Loader2 size={16} className="animate-spin" />
              Running neural net…
            </div>
          ) : eloError ? (
            <div className="text-sm text-[var(--danger)]">{eloError}</div>
          ) : whiteElo != null && blackElo != null ? (
            <div className="grid grid-cols-2 gap-3 text-center">
              <div>
                <div className="text-2xl font-bold">{whiteElo}</div>
                <div className="text-xs text-[var(--text-dim)]">{whiteLabel}</div>
              </div>
              <div>
                <div className="text-2xl font-bold">{blackElo}</div>
                <div className="text-xs text-[var(--text-dim)]">{blackLabel}</div>
              </div>
            </div>
          ) : (
            <div className="text-sm text-[var(--text-dim)]">Unavailable</div>
          )}
          <p className="mt-2 text-[11px] leading-snug text-[var(--text-dim)]">
            Lichess-style rating from moves (accepted 606k model). Not a real-world rating.
            Best with clock headers in the PGN.
          </p>
        </div>

        {report && (
          <div
            className="rounded-xl p-3 text-xs"
            style={{ background: "var(--panel)", border: "1px solid var(--border-strong)" }}
          >
            <div className="mb-1 font-semibold text-[var(--text-dim)]">Move quality</div>
            {(["Blunder", "Mistake", "Inaccuracy"] as MoveClassification[]).map((c) => (
              <div key={c} className="flex justify-between py-0.5">
                <span style={{ color: CLASS_COLOR[c] }}>{c}s</span>
                <span>
                  W {report.summary.white[c]} · B {report.summary.black[c]}
                </span>
              </div>
            ))}
          </div>
        )}

        <div className="min-h-0 flex-1 overflow-auto">
          <MoveList
            moves={pending.moves}
            viewPly={viewPly}
            onSelect={(ply) => setViewPly(ply)}
          />
          {report && (
            <div className="mt-2 flex flex-wrap gap-1">
              {report.moves.map((m) => (
                <button
                  key={m.ply}
                  type="button"
                  title={`${m.san}: ${m.evaluation.classification}`}
                  className="h-2 w-2 rounded-sm"
                  style={{ background: CLASS_COLOR[m.evaluation.classification] }}
                  onClick={() => setViewPly(m.ply)}
                />
              ))}
            </div>
          )}
        </div>
      </aside>
    </div>
  );
}
