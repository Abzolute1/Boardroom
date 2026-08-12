import moveUrl from "../assets/sounds/standard/Move.mp3";
import captureUrl from "../assets/sounds/standard/Capture.mp3";
import checkUrl from "../assets/sounds/standard/Check.mp3";
import castleUrl from "../assets/sounds/standard/Castle.mp3";
import checkmateUrl from "../assets/sounds/standard/Checkmate.mp3";
import victoryUrl from "../assets/sounds/standard/Victory.mp3";
import defeatUrl from "../assets/sounds/standard/Defeat.mp3";
import drawUrl from "../assets/sounds/standard/Draw.mp3";
import lowTimeUrl from "../assets/sounds/standard/LowTime.mp3";
import notifyUrl from "../assets/sounds/standard/GenericNotify.mp3";

/**
 * Plain HTMLAudioElement wrapper (§1). All sounds are preloaded at startup
 * and played via clone-free reset-to-start for zero playback latency (§13:
 * within ~30ms of the visual move).
 *
 * Note: the lila standard set ships no dedicated castling sound; Castle.mp3
 * is a copy of the standard move sound so the castle toggle stays meaningful.
 */

export type SoundKind =
  | "move"
  | "capture"
  | "check"
  | "castle"
  | "checkmate"
  | "gameEndWin"
  | "gameEndLoss"
  | "gameEndDraw"
  | "lowTime"
  | "notify";

const URLS: Record<SoundKind, string> = {
  move: moveUrl,
  capture: captureUrl,
  check: checkUrl,
  castle: castleUrl,
  checkmate: checkmateUrl,
  gameEndWin: victoryUrl,
  gameEndLoss: defeatUrl,
  gameEndDraw: drawUrl,
  lowTime: lowTimeUrl,
  notify: notifyUrl,
};

const buffers = new Map<SoundKind, HTMLAudioElement>();

let volume = 0.8;
let muted = false;

export function initSounds(): void {
  for (const [kind, url] of Object.entries(URLS) as [SoundKind, string][]) {
    const audio = new Audio(url);
    audio.preload = "auto";
    audio.load();
    buffers.set(kind, audio);
  }
}

export function configureSounds(v: number, m: boolean): void {
  volume = v;
  muted = m;
}

export function playSound(kind: SoundKind): void {
  if (muted) return;
  const base = buffers.get(kind);
  if (!base) return;
  // Reset to start so rapid consecutive moves never queue or drop.
  base.currentTime = 0;
  base.volume = volume;
  void base.play().catch(() => {
    // WebView autoplay policy can reject before first user gesture; ignore.
  });
}
