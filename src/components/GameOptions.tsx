import {
  CUSTOM_CLOCK_ID,
  NO_CLOCK,
  TIME_CONTROL_GROUPS,
} from "../constants";
import type { ColorChoice, TimeControl } from "../types";

/**
 * Time-control preset groups + custom clock + color choice (§6).
 * Extracted verbatim from the Phase 1 SetupScreen so every Play tab offers
 * the identical options with identical behavior and styling.
 */

export function resolveTimeControl(
  tcId: string,
  customMin: number,
  customInc: number,
): TimeControl {
  if (tcId === NO_CLOCK.id) return NO_CLOCK;
  if (tcId === CUSTOM_CLOCK_ID) {
    return {
      id: CUSTOM_CLOCK_ID,
      label: `${customMin}+${customInc}`,
      baseMs: Math.max(1, customMin) * 60_000,
      incMs: Math.max(0, customInc) * 1_000,
    };
  }
  for (const grp of TIME_CONTROL_GROUPS) {
    const hit = grp.presets.find((p) => p.id === tcId);
    if (hit) return hit;
  }
  return TIME_CONTROL_GROUPS[1].presets[3]; // 5+3 fallback
}

export default function GameOptions({
  tcId,
  customMin,
  customInc,
  color,
  onTcId,
  onCustomMin,
  onCustomInc,
  onColor,
}: {
  tcId: string;
  customMin: number;
  customInc: number;
  color: ColorChoice;
  onTcId: (id: string) => void;
  onCustomMin: (min: number) => void;
  onCustomInc: (inc: number) => void;
  onColor: (c: ColorChoice) => void;
}) {
  return (
    <>
      {/* Time control */}
      <section>
        <label className="mb-2 block text-sm font-semibold">Time control</label>
        <div className="flex flex-col gap-2">
          {TIME_CONTROL_GROUPS.map((grp) => (
            <div key={grp.label} className="flex items-center gap-2">
              <span className="w-20 text-xs text-[var(--text-dim)]">{grp.label}</span>
              <div className="flex flex-wrap gap-1.5">
                {grp.presets.map((p) => (
                  <TcButton key={p.id} active={tcId === p.id} onClick={() => onTcId(p.id)}>
                    {p.label}
                  </TcButton>
                ))}
              </div>
            </div>
          ))}
          <div className="flex items-center gap-2">
            <span className="w-20 text-xs text-[var(--text-dim)]">Other</span>
            <div className="flex flex-wrap items-center gap-1.5">
              <TcButton active={tcId === CUSTOM_CLOCK_ID} onClick={() => onTcId(CUSTOM_CLOCK_ID)}>
                Custom
              </TcButton>
              <TcButton active={tcId === NO_CLOCK.id} onClick={() => onTcId(NO_CLOCK.id)}>
                No clock
              </TcButton>
              {tcId === CUSTOM_CLOCK_ID && (
                <span className="ml-2 flex items-center gap-1 text-sm text-[var(--text-dim)]">
                  <input
                    type="number"
                    min={1}
                    max={180}
                    value={customMin}
                    onChange={(e) => onCustomMin(Number(e.target.value))}
                    className="w-16 rounded-md bg-[var(--panel-2)] px-2 py-1 text-[var(--text)] outline-none"
                  />
                  min +
                  <input
                    type="number"
                    min={0}
                    max={60}
                    value={customInc}
                    onChange={(e) => onCustomInc(Number(e.target.value))}
                    className="w-16 rounded-md bg-[var(--panel-2)] px-2 py-1 text-[var(--text)] outline-none"
                  />
                  sec
                </span>
              )}
            </div>
          </div>
        </div>
      </section>

      {/* Color */}
      <section>
        <label className="mb-2 block text-sm font-semibold">Play as</label>
        <div className="flex gap-1.5">
          {(["white", "random", "black"] as ColorChoice[]).map((c) => (
            <TcButton key={c} active={color === c} onClick={() => onColor(c)} capitalize>
              {c}
            </TcButton>
          ))}
        </div>
      </section>
    </>
  );
}

function TcButton({
  active,
  onClick,
  children,
  capitalize,
}: {
  active: boolean;
  onClick: () => void;
  children: React.ReactNode;
  capitalize?: boolean;
}) {
  return (
    <button
      onClick={onClick}
      className={`cursor-pointer rounded-lg px-3 py-1.5 text-sm transition-colors ${capitalize ? "capitalize" : ""}`}
      style={{
        background: active ? "var(--accent)" : "var(--panel-2)",
        color: active ? "#161512" : "var(--text)",
        fontWeight: active ? 700 : 400,
      }}
    >
      {children}
    </button>
  );
}
