/* ────────────────────────────────────────────────────────────────────────
 * Boardroom — dev tuning drawer
 *
 * A floating panel for iterating on config values LIVE: drag a slider and
 * the app reshapes without an edit-save cycle. Values mutate the config
 * objects in place and broadcast on the tuning bus; moving a slider also
 * persists an override to localStorage so your session survives reloads.
 *
 *   Export — copies the current values as JSON to paste back into the
 *            config files when something feels right.
 *   Reset  — clears every override and restores the file defaults.
 *
 * DEV ONLY: renders nothing in production builds (import.meta.env.DEV),
 * and stored overrides are only applied in dev (see tuningConfig.ts).
 * ──────────────────────────────────────────────────────────────────────── */
import { useState } from "react";
import { RotateCcw, SlidersHorizontal, X } from "lucide-react";
import { TUNING_KNOBS, type TuningKnob } from "../../config/tuningConfig";
import { clearOverrides, emitTuning, saveOverride } from "../../lib/tuning";

export default function TuningDrawer() {
  const [open, setOpen] = useState(false);
  const [copied, setCopied] = useState(false);
  // Re-render the drawer itself whenever a knob moves.
  const [, force] = useState(0);
  const bump = () => force((x) => x + 1);

  if (!import.meta.env.DEV) return null;

  const sections: { name: string; knobs: TuningKnob[] }[] = [];
  for (const knob of TUNING_KNOBS) {
    const s = sections.find((x) => x.name === knob.section);
    if (s) s.knobs.push(knob);
    else sections.push({ name: knob.section, knobs: [knob] });
  }

  const onSlide = (knob: TuningKnob, raw: string) => {
    const v = Number(raw);
    knob.set(v);
    saveOverride(knob.id, v);
    emitTuning();
    bump();
  };

  const onResetOne = (knob: TuningKnob) => {
    knob.set(knob.def);
    saveOverride(knob.id, knob.nullable ? null : knob.def);
    emitTuning();
    bump();
  };

  const onResetAll = () => {
    clearOverrides();
    for (const knob of TUNING_KNOBS) {
      try {
        knob.set(knob.def);
      } catch {
        /* ignore */
      }
    }
    emitTuning();
    bump();
  };

  const onExport = () => {
    const out: Record<string, number | null> = {};
    for (const knob of TUNING_KNOBS) out[knob.id] = knob.get();
    void navigator.clipboard.writeText(JSON.stringify(out, null, 2)).then(() => {
      setCopied(true);
      setTimeout(() => setCopied(false), 1500);
    });
  };

  if (!open) {
    return (
      <button
        onClick={() => setOpen(true)}
        title="Tuning drawer (dev only)"
        className="fixed right-4 bottom-4 z-50 flex h-10 w-10 cursor-pointer items-center justify-center rounded-full shadow-lg transition-transform hover:scale-105"
        style={{ background: "var(--accent)", color: "#161512" }}
      >
        <SlidersHorizontal size={18} />
      </button>
    );
  }

  return (
    <div
      className="fixed right-4 bottom-4 z-50 flex max-h-[75vh] w-80 flex-col rounded-xl shadow-2xl"
      style={{
        background: "var(--panel)",
        border: "1px solid var(--border-strong)",
      }}
    >
      {/* Header */}
      <div
        className="flex items-center justify-between px-3 py-2"
        style={{ borderBottom: "1px solid var(--border)" }}
      >
        <div className="flex items-center gap-2 text-sm font-semibold">
          <SlidersHorizontal size={14} style={{ color: "var(--accent)" }} />
          Tuning
          <span className="rounded px-1.5 py-0.5 text-[10px] font-semibold tracking-wide uppercase"
            style={{ background: "var(--panel-3)", color: "var(--text-dim)" }}>
            dev
          </span>
        </div>
        <div className="flex items-center gap-1">
          <button
            onClick={onExport}
            className="cursor-pointer rounded px-2 py-1 text-[11px] transition-colors hover:bg-[var(--panel-2)]"
            style={{ color: "var(--accent)" }}
          >
            {copied ? "Copied!" : "Export"}
          </button>
          <button
            onClick={onResetAll}
            title="Reset all knobs to file defaults"
            className="cursor-pointer rounded p-1.5 transition-colors hover:bg-[var(--panel-2)]"
            style={{ color: "var(--text-dim)" }}
          >
            <RotateCcw size={13} />
          </button>
          <button
            onClick={() => setOpen(false)}
            className="cursor-pointer rounded p-1.5 transition-colors hover:bg-[var(--panel-2)]"
            style={{ color: "var(--text-dim)" }}
          >
            <X size={14} />
          </button>
        </div>
      </div>

      {/* Knobs */}
      <div className="min-h-0 flex-1 overflow-y-auto px-3 py-2">
        {sections.map((section) => (
          <div key={section.name} className="mb-3">
            <div
              className="mt-1 mb-1.5 text-[10px] font-semibold tracking-wider uppercase"
              style={{
                color: section.name.includes("uncalibrated")
                  ? "var(--danger)"
                  : "var(--text-dim)",
              }}
            >
              {section.name}
            </div>
            {section.knobs.map((knob) => {
              const value = knob.get();
              const isDefault = value === null;
              const shown = value ?? knob.def ?? (knob.min + knob.max) / 2;
              return (
                <div key={knob.id} className="mb-2">
                  <div className="flex items-baseline justify-between gap-2">
                    <span className="flex items-center gap-1.5 text-xs">
                      {knob.label}
                      {knob.experimental && (
                        <span
                          className="rounded px-1 py-px text-[9px] font-semibold tracking-wide uppercase"
                          style={{ background: "var(--panel-3)", color: "var(--danger)" }}
                          title="Breaks the research calibration — for tuning sessions only"
                        >
                          uncalibrated
                        </span>
                      )}
                    </span>
                    <span className="flex items-center gap-1.5 font-mono text-[11px] tabular-nums" style={{ color: "var(--text-dim)" }}>
                      {isDefault ? (
                        <span className="rounded px-1 py-px text-[9px] uppercase" style={{ background: "var(--panel-3)" }}>
                          default
                        </span>
                      ) : (
                        <>
                          {Number.isInteger(knob.step) ? shown : shown.toFixed(2)}
                          {knob.unit ?? ""}
                        </>
                      )}
                      {(value !== knob.def || isDefault) && value !== null && (
                        <button
                          onClick={() => onResetOne(knob)}
                          title="Back to file default"
                          className="cursor-pointer rounded p-0.5 hover:bg-[var(--panel-2)]"
                        >
                          <RotateCcw size={10} />
                        </button>
                      )}
                    </span>
                  </div>
                  <input
                    type="range"
                    min={knob.min}
                    max={knob.max}
                    step={knob.step}
                    value={shown}
                    onChange={(e) => onSlide(knob, e.target.value)}
                    className="w-full cursor-pointer"
                    style={{ accentColor: "var(--accent)", opacity: isDefault ? 0.45 : 1 }}
                  />
                </div>
              );
            })}
          </div>
        ))}
        <div className="pb-1 text-[10px] leading-relaxed" style={{ color: "var(--text-dim)" }}>
          Sliders persist in localStorage (dev only). Export pastes current values back into
          src/config/*.ts to make them permanent.
        </div>
      </div>
    </div>
  );
}
