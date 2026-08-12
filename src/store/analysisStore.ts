import { create } from "zustand";
import type { GameAnalysisReport } from "../lib/gameAnalysis";
import type { EloEstimateResult } from "../lib/eloEstimate";
import type { BotProfile, GameResult, MoveRecord } from "../types";
import type { Color } from "chess.js";

export interface PendingReviewGame {
  moves: MoveRecord[];
  pgn: string;
  bot: BotProfile;
  userColor: Color;
  result: GameResult;
  timeControlLabel: string;
}

interface AnalysisStore {
  pending: PendingReviewGame | null;
  report: GameAnalysisReport | null;
  elo: EloEstimateResult | null;
  eloError: string | null;
  analyzing: boolean;
  estimatingElo: boolean;
  progress: { done: number; total: number; currentSan?: string } | null;
  viewPly: number | null;
  setPending: (g: PendingReviewGame | null) => void;
  setReport: (r: GameAnalysisReport | null) => void;
  setElo: (e: EloEstimateResult | null, error?: string | null) => void;
  setAnalyzing: (v: boolean) => void;
  setEstimatingElo: (v: boolean) => void;
  setProgress: (p: { done: number; total: number; currentSan?: string } | null) => void;
  setViewPly: (ply: number | null) => void;
  reset: () => void;
}

export const useAnalysisStore = create<AnalysisStore>((set) => ({
  pending: null,
  report: null,
  elo: null,
  eloError: null,
  analyzing: false,
  estimatingElo: false,
  progress: null,
  viewPly: null,
  setPending: (pending) => set({ pending }),
  setReport: (report) => set({ report }),
  setElo: (elo, eloError = null) => set({ elo, eloError }),
  setAnalyzing: (analyzing) => set({ analyzing }),
  setEstimatingElo: (estimatingElo) => set({ estimatingElo }),
  setProgress: (progress) => set({ progress }),
  setViewPly: (viewPly) => set({ viewPly }),
  reset: () =>
    set({
      pending: null,
      report: null,
      elo: null,
      eloError: null,
      analyzing: false,
      estimatingElo: false,
      progress: null,
      viewPly: null,
    }),
}));
