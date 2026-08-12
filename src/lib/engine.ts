import { invoke } from "@tauri-apps/api/core";
import { listen } from "@tauri-apps/api/event";
import type { BestMoveEvent, EngineVerifyResult, GoLimits, InfoEvent } from "../types";

/**
 * Typed wrapper over the Rust UCI engine bridge (§3).
 *
 * Kept engine-agnostic on purpose (§11): `proposeMove` is the interface a
 * future Maia/ONNX backend will implement; the UCI transport lives here only.
 */

export type EngineRole = "play" | "analysis";

export async function engineSpawn(role: EngineRole): Promise<string> {
  return invoke<string>("engine_spawn", { role });
}

export async function engineSetOption(engineId: string, name: string, value: string): Promise<void> {
  return invoke("engine_set_option", { engineId, name, value });
}

export async function engineNewGame(engineId: string): Promise<void> {
  return invoke("engine_new_game", { engineId });
}

export async function engineGo(engineId: string, fen: string, limits: GoLimits): Promise<BestMoveEvent> {
  return invoke<BestMoveEvent>("engine_go", { engineId, fen, limits });
}

/** One principal-variation line from a MultiPV search (scores White-relative). */
export interface PvLine {
  multipv: number;
  uci: string;
  scoreCp: number | null;
  mate: number | null;
  depth: number;
}

export interface MultiPvResult {
  lines: PvLine[];
}

export async function engineGoMultiPv(
  engineId: string,
  fen: string,
  limits: GoLimits,
  numPv: number,
): Promise<MultiPvResult> {
  return invoke<MultiPvResult>("engine_go_multipv", { engineId, fen, limits, numPv });
}

export async function engineStop(engineId: string): Promise<void> {
  return invoke("engine_stop", { engineId });
}

export async function engineQuit(engineId: string): Promise<void> {
  return invoke("engine_quit", { engineId });
}

export async function engineVerify(): Promise<EngineVerifyResult> {
  return invoke<EngineVerifyResult>("engine_verify");
}

/** Subscribe to normalized info events (White-relative scores). */
export function onEngineInfo(handler: (ev: InfoEvent) => void): Promise<() => void> {
  return listen<InfoEvent>("engine://info", (e) => handler(e.payload));
}

export function onEngineBestMove(handler: (ev: BestMoveEvent) => void): Promise<() => void> {
  return listen<BestMoveEvent>("engine://bestmove", (e) => handler(e.payload));
}

/** Engine-agnostic move proposal interface (§11 forward-compat seam). */
export interface MoveProposer {
  proposeMove(fen: string, limits: GoLimits): Promise<BestMoveEvent>;
  setStrength(elo: number): Promise<void>;
  newGame(): Promise<void>;
  stop?(): Promise<void>;
  dispose(): Promise<void>;
}

/** UCI-backed proposer: the Phase 1 Stockfish bot. */
export class UciMoveProposer implements MoveProposer {
  private constructor(private engineId: string) {}

  static async create(): Promise<UciMoveProposer> {
    const engineId = await engineSpawn("play");
    return new UciMoveProposer(engineId);
  }

  async setStrength(elo: number): Promise<void> {
    await engineSetOption(this.engineId, "UCI_LimitStrength", "true");
    await engineSetOption(this.engineId, "UCI_Elo", String(elo));
  }

  async newGame(): Promise<void> {
    await engineNewGame(this.engineId);
  }

  async proposeMove(fen: string, limits: GoLimits): Promise<BestMoveEvent> {
    return engineGo(this.engineId, fen, limits);
  }

  async stop(): Promise<void> {
    await engineStop(this.engineId);
  }

  async dispose(): Promise<void> {
    await engineQuit(this.engineId);
  }
}
