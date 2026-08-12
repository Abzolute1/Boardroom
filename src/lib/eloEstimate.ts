/**
 * Bridge to the 606k Elo estimator (Python CLI under tools/elo_estimator).
 */

import { invoke } from "@tauri-apps/api/core";

export interface EloSideEstimate {
  estimated_rating: number;
  raw_estimated_rating: number;
  calibrated: boolean;
  model_version: string;
  warnings: string[];
  input_summary?: {
    plies_used: number;
    total_plies: number;
    clock_data_available: boolean;
    time_control: string;
  };
}

export type EloEstimateResult =
  | EloSideEstimate
  | { white: EloSideEstimate; black: EloSideEstimate };

export interface EloEstimateResponse {
  ok: boolean;
  result?: EloEstimateResult;
  error?: string;
}

/** Run the 606k network on a finished game's PGN (both sides by default). */
export async function estimateEloFromPgn(
  pgn: string,
  color: "white" | "black" | "both" = "both",
): Promise<EloEstimateResponse> {
  try {
    return await invoke<EloEstimateResponse>("estimate_elo", { pgn, color });
  } catch (e) {
    return { ok: false, error: e instanceof Error ? e.message : String(e) };
  }
}

export function isBothSides(
  r: EloEstimateResult,
): r is { white: EloSideEstimate; black: EloSideEstimate } {
  return typeof r === "object" && r !== null && "white" in r && "black" in r;
}
