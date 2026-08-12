import { invoke } from "@tauri-apps/api/core";
import { listen, type UnlistenFn } from "@tauri-apps/api/event";
import { MAIA_ELO_MAX, MAIA_ELO_MIN } from "../constants";
import { getUserEstimate } from "./userRating";
import type { MaiaDeviceSetting } from "../types";

/**
 * Typed wrapper over the Rust Maia 2 module (src-tauri/src/maia.rs), §2.5.
 * Maia predicts the move a human of a given rating would play; it has NO
 * position evaluation — eval always comes from the analysis Stockfish (§6).
 */

export interface MaiaStatus {
  modelPresent: boolean;
  modelSizeBytes: number | null;
  /** Active execution provider once ready: "cuda" | "cpu". */
  device: "cuda" | "cpu" | null;
  deviceSetting: MaiaDeviceSetting;
  fallbackReason: string | null;
  loadState: "absent" | "unloaded" | "loading" | "ready" | "error";
  error: string | null;
}

export interface MaiaDownloadProgress {
  downloaded: number;
  total: number;
  fraction: number;
  stage: "downloading" | "verifying" | "done" | "error";
  error: string | null;
}

export const MAIA_DOWNLOAD_EVENT = "maia://download-progress";

/**
 * §2.3 opponent-Elo input: the user's estimated strength (Glicko-1 over
 * results vs anchor bots, see lib/userRating.ts), clamped to Maia's rating
 * conditioning range and rounded. Before any games are recorded this is the
 * 1200 seed. The botElo argument is kept for signature stability.
 */
export function maiaOpponentElo(botElo: number): number {
  void botElo;
  return Math.round(Math.min(MAIA_ELO_MAX, Math.max(MAIA_ELO_MIN, getUserEstimate())));
}

export function maiaStatus(): Promise<MaiaStatus> {
  return invoke<MaiaStatus>("maia_status");
}

/** Resolves immediately; progress arrives via MAIA_DOWNLOAD_EVENT. */
export function maiaDownload(): Promise<void> {
  return invoke<void>("maia_download");
}

export function maiaCancelDownload(): Promise<void> {
  return invoke<void>("maia_cancel_download");
}

export function maiaDeleteModel(): Promise<void> {
  return invoke<void>("maia_delete_model");
}

export function maiaSetDevice(device: MaiaDeviceSetting): Promise<MaiaStatus> {
  return invoke<MaiaStatus>("maia_set_device", { device });
}

/** Full encode → infer → decode → legal-select pipeline. Returns a UCI move. */
export function maiaMove(
  fen: string,
  playerElo: number,
  opponentElo: number,
  temperature: number,
): Promise<string> {
  return invoke<string>("maia_move", {
    fen,
    playerElo,
    opponentElo,
    temperature,
  });
}

export function onMaiaDownloadProgress(
  handler: (p: MaiaDownloadProgress) => void,
): Promise<UnlistenFn> {
  return listen<MaiaDownloadProgress>(MAIA_DOWNLOAD_EVENT, (e) => handler(e.payload));
}
