import { LOW_TIME_WARNING_MS } from "../constants";
import { formatClock } from "../lib/chess-utils";

/** Digital clock, monospace, subtle pulse under 10 seconds (§6). */
export default function Clock({
  ms,
  active,
  enabled,
}: {
  ms: number;
  active: boolean;
  enabled: boolean;
}) {
  if (!enabled) return <div className="clock text-2xl text-[var(--text-dim)]">∞</div>;
  const low = ms <= LOW_TIME_WARNING_MS;
  return (
    <div
      className={`clock rounded-lg px-3 py-1 text-2xl font-semibold tabular-nums ${
        low ? "clock-low" : ""
      }`}
      style={{
        background: active ? "var(--panel-2)" : "transparent",
        transition: "background 200ms ease",
      }}
    >
      {formatClock(ms)}
    </div>
  );
}
