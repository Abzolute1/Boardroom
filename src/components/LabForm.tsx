import { useRef, useState } from "react";
import { FlaskConical, Save, Trash2 } from "lucide-react";
import { ELO_MAX, ELO_MIN, MAIA_ELO_MAX, MAIA_ELO_MIN } from "../constants";
import {
  deleteCustomBot,
  saveCustomBot,
  updateCustomBot,
} from "../lib/customBots";
import { useGameStore } from "../store/gameStore";
import type { CustomBot, LabRecipe } from "../types";
import Toggle from "./Toggle";

/**
 * The Lab (§5): build a custom bot from every knob the engine layer exposes.
 * All explanation copy is verbatim from the spec — do not paraphrase.
 */

const DEFAULT_RECIPE: LabRecipe = {
  engine: "maia",
  strength: 1500,
  errorFrequencyPct: 5,
  errorSizeCp: 150,
  onlyHardToSee: false,
  contempt: 0,
  variety: 0.3,
  speedsUpWhenWinning: true,
  tilts: false,
  openingVariety: true,
};

export default function LabForm({
  editing,
  busy,
  onTest,
  onSaved,
}: {
  /** The bot being edited; null = building a new one. */
  editing: CustomBot | null;
  busy: boolean;
  onTest: (recipe: LabRecipe) => void;
  /** Called after a successful save / update / delete so the parent refreshes. */
  onSaved: () => void;
}) {
  const showToast = useGameStore((s) => s.showToast);
  const [recipe, setRecipe] = useState<LabRecipe>(editing?.recipe ?? DEFAULT_RECIPE);
  const [name, setName] = useState(editing?.name ?? "");
  const [error, setError] = useState<string | null>(null);
  const [confirmDelete, setConfirmDelete] = useState(false);
  /** Once the user touches the hard-to-see toggle, stop auto-defaulting it. */
  const hardTouched = useRef(false);

  const set = <K extends keyof LabRecipe>(key: K, value: LabRecipe[K]) =>
    setRecipe((r) => ({ ...r, [key]: value }));

  const isMaia = recipe.engine === "maia";
  const strengthMin = isMaia ? MAIA_ELO_MIN : ELO_MIN;
  const strengthMax = isMaia ? MAIA_ELO_MAX : ELO_MAX;

  const setEngine = (engine: LabRecipe["engine"]) =>
    setRecipe((r) => ({
      ...r,
      engine,
      strength: Math.min(
        Math.max(r.strength, engine === "maia" ? MAIA_ELO_MIN : ELO_MIN),
        engine === "maia" ? MAIA_ELO_MAX : ELO_MAX,
      ),
    }));

  const setStrength = (v: number) =>
    setRecipe((r) => {
      // Default "only hard-to-see errors" from strength: on above 1600.
      // Re-default when the slider crosses 1600 unless the user overrode it.
      const crossed = r.strength > 1600 !== v > 1600;
      return {
        ...r,
        strength: v,
        onlyHardToSee: !hardTouched.current && crossed ? v > 1600 : r.onlyHardToSee,
      };
    });

  const save = async () => {
    setError(null);
    const trimmed = name.trim();
    if (!trimmed) {
      setError("Give your bot a name first.");
      return;
    }
    try {
      if (editing) {
        await updateCustomBot(editing.id, trimmed, recipe);
        showToast(`Updated ${trimmed}`);
      } else {
        await saveCustomBot(trimmed, recipe); // throws at the 20-bot cap
        showToast(`Saved ${trimmed}`);
        setName("");
      }
      onSaved();
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    }
  };

  const remove = async () => {
    if (!editing) return;
    setError(null);
    try {
      await deleteCustomBot(editing.id);
      showToast(`Deleted ${editing.name}`);
      onSaved();
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    }
  };

  return (
    <div className="flex flex-col gap-5">
      {/* Engine */}
      <div>
        <label className="mb-2 block text-sm font-semibold">Engine</label>
        <div className="flex gap-1.5">
          {(["maia", "stockfish"] as const).map((eng) => (
            <button
              key={eng}
              onClick={() => setEngine(eng)}
              className="cursor-pointer rounded-lg px-3 py-1.5 text-sm capitalize transition-colors"
              style={{
                background: recipe.engine === eng ? "var(--accent)" : "var(--panel-2)",
                color: recipe.engine === eng ? "#161512" : "var(--text)",
                fontWeight: recipe.engine === eng ? 700 : 400,
              }}
            >
              {eng === "maia" ? "Maia" : "Stockfish"}
            </button>
          ))}
        </div>
        <p className="mt-1 text-xs text-[var(--text-dim)]">
          Maia plays like a real human at its rating, mistakes included. Stockfish is a
          calculation engine we deliberately hold back.
        </p>
      </div>

      {/* Strength */}
      <KnobSlider
        id="lab-strength"
        label="Strength"
        desc="The bot's playing strength. For Maia, this also changes its personality — lower ratings genuinely blunder like beginners do."
        min={strengthMin}
        max={strengthMax}
        step={10}
        value={recipe.strength}
        format={(v) => `${v}`}
        onChange={setStrength}
      />

      {/* Stockfish-only knobs */}
      <div
        className="flex flex-col gap-5 rounded-xl p-4"
        style={{ background: "var(--panel-2)", opacity: isMaia ? 0.5 : 1 }}
      >
        <p className="text-xs text-[var(--text-dim)]">
          Maia makes its own human mistakes — these knobs only apply to Stockfish bots.
        </p>
        <fieldset disabled={isMaia} className="flex flex-col gap-5">
          <KnobSlider
            id="lab-error-freq"
            label="Error frequency"
            desc="How often the bot overlooks something it clearly sees. At 10%, expect a real mistake roughly once per ten moves. Humans at 1200 live around 20%; at 1800, around 4%."
            min={0}
            max={25}
            step={1}
            value={recipe.errorFrequencyPct}
            format={(v) => `${v}%`}
            onChange={(v) => set("errorFrequencyPct", v)}
          />
          <KnobSlider
            id="lab-error-size"
            label="Error size"
            desc="How costly the bot's mistakes are. Small = subtle inaccuracies you'll need sharp eyes to punish. Large = hung pieces."
            min={30}
            max={600}
            step={10}
            value={recipe.errorSizeCp}
            format={(v) => `${v}cp`}
            onChange={(v) => set("errorSizeCp", v)}
          />
          <KnobToggle
            label="Only hard-to-see errors"
            desc="The bot only makes mistakes whose punishment takes several moves to see — the way strong humans actually err. Off = it can fall for simple one-move tactics."
            on={recipe.onlyHardToSee}
            onChange={(v) => {
              hardTouched.current = true;
              set("onlyHardToSee", v);
            }}
          />
          <KnobSlider
            id="lab-contempt"
            label="Fighting spirit / Contempt"
            desc="How much the bot avoids simplification and keeps tension. High = plays for a win even at risk. This is Stockfish's built-in Contempt setting."
            min={0}
            max={100}
            step={1}
            value={recipe.contempt}
            format={(v) => `${v}`}
            onChange={(v) => set("contempt", v)}
          />
        </fieldset>
      </div>

      {/* Behavior (both engines) */}
      <div className="flex flex-col gap-5">
        <KnobSlider
          id="lab-variety"
          label="Move variety"
          desc="How predictable the bot is. At 0, it plays its single favorite move every time — study it once, beat it forever. At 1, it regularly tries its second- and third-favorite moves."
          min={0}
          max={1}
          step={0.05}
          value={recipe.variety}
          format={(v) => v.toFixed(2)}
          onChange={(v) => set("variety", v)}
        />
        <KnobToggle
          label="Speeds up when winning"
          desc="When clearly better, the bot moves quickly and confidently — like a human pressing an advantage."
          on={recipe.speedsUpWhenWinning}
          onChange={(v) => set("speedsUpWhenWinning", v)}
        />
        <KnobToggle
          label="Tilts"
          desc="After losing material, the bot's mistake chance rises for a few moves — like a human rattled by a blunder."
          on={recipe.tilts}
          onChange={(v) => set("tilts", v)}
        />
        <KnobToggle
          label="Opening variety"
          desc="For the first 10 moves, the bot varies its play more than usual, so you can't prepare one line against it."
          on={recipe.openingVariety}
          onChange={(v) => set("openingVariety", v)}
        />
      </div>

      {/* Actions */}
      <div className="flex flex-col gap-3">
        <div className="flex flex-wrap items-center gap-2">
          <input
            value={name}
            onChange={(e) => setName(e.target.value)}
            placeholder="Bot name"
            aria-label="Bot name"
            className="w-48 rounded-lg bg-[var(--panel-2)] px-3 py-2 text-sm outline-none placeholder:text-[var(--text-dim)] focus:ring-1 focus:ring-[var(--accent)]"
          />
          <button
            onClick={save}
            disabled={busy}
            className="flex cursor-pointer items-center gap-1.5 rounded-lg px-4 py-2 text-sm font-semibold text-[#161512] disabled:cursor-not-allowed disabled:opacity-50"
            style={{ background: "var(--accent)" }}
          >
            <Save size={14} />
            {editing ? "Update bot" : "Save bot"}
          </button>
          <button
            onClick={() => onTest(recipe)}
            disabled={busy}
            className="flex cursor-pointer items-center gap-1.5 rounded-lg px-4 py-2 text-sm font-semibold transition-colors hover:brightness-125 disabled:cursor-not-allowed disabled:opacity-50"
            style={{ background: "var(--panel-2)" }}
          >
            <FlaskConical size={14} />
            {busy ? "Starting…" : "Test this bot"}
          </button>
          {editing && !confirmDelete && (
            <button
              onClick={() => setConfirmDelete(true)}
              disabled={busy}
              className="flex cursor-pointer items-center gap-1.5 rounded-lg px-4 py-2 text-sm transition-colors hover:bg-[var(--panel-2)] disabled:cursor-not-allowed disabled:opacity-50"
              style={{ color: "var(--danger)" }}
            >
              <Trash2 size={14} />
              Delete
            </button>
          )}
        </div>
        {editing && confirmDelete && (
          <div className="flex items-center gap-2 text-sm">
            <span className="text-[var(--text-dim)]">Delete {editing.name} for good?</span>
            <button
              onClick={remove}
              className="cursor-pointer rounded-lg px-3 py-1.5 text-sm font-semibold text-white"
              style={{ background: "var(--danger)" }}
            >
              Delete
            </button>
            <button
              onClick={() => setConfirmDelete(false)}
              className="cursor-pointer rounded-lg px-3 py-1.5 text-sm transition-colors hover:bg-[var(--panel-2)]"
            >
              Cancel
            </button>
          </div>
        )}
        {error && (
          <div className="text-xs" style={{ color: "var(--danger)" }}>
            {error}
          </div>
        )}
      </div>
    </div>
  );
}

function KnobSlider({
  id,
  label,
  desc,
  min,
  max,
  step,
  value,
  format,
  onChange,
}: {
  id: string;
  label: string;
  desc: string;
  min: number;
  max: number;
  step: number;
  value: number;
  format: (v: number) => string;
  onChange: (v: number) => void;
}) {
  return (
    <div>
      <div className="mb-1 flex items-baseline justify-between">
        <label htmlFor={id} className="text-sm font-semibold">
          {label}
        </label>
        <span className="text-sm font-semibold" style={{ color: "var(--accent)" }}>
          {format(value)}
        </span>
      </div>
      <input
        id={id}
        type="range"
        min={min}
        max={max}
        step={step}
        value={value}
        onChange={(e) => onChange(Number(e.target.value))}
        aria-describedby={`${id}-desc`}
        className="w-full accent-[var(--accent)]"
      />
      <p id={`${id}-desc`} className="mt-1 text-xs text-[var(--text-dim)]">
        {desc}
      </p>
    </div>
  );
}

function KnobToggle({
  label,
  desc,
  on,
  onChange,
}: {
  label: string;
  desc: string;
  on: boolean;
  onChange: (v: boolean) => void;
}) {
  return (
    <div className="flex items-center justify-between gap-4">
      <div className="min-w-0">
        <div className="text-sm font-semibold">{label}</div>
        <p className="mt-0.5 text-xs text-[var(--text-dim)]">{desc}</p>
      </div>
      <Toggle on={on} onChange={onChange} label={label} />
    </div>
  );
}
