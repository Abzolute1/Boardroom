/** Shared on/off switch (dark premium style, matches Settings §8). */
export default function Toggle({
  on,
  onChange,
  disabled,
  label,
}: {
  on: boolean;
  onChange: (v: boolean) => void;
  disabled?: boolean;
  label?: string;
}) {
  return (
    <button
      onClick={() => !disabled && onChange(!on)}
      disabled={disabled}
      className="relative h-6 w-11 shrink-0 cursor-pointer rounded-full transition-colors disabled:cursor-not-allowed disabled:opacity-40"
      style={{ background: on ? "var(--accent)" : "var(--panel-2)" }}
      role="switch"
      aria-checked={on}
      aria-label={label}
    >
      <span
        className="absolute top-0.5 h-5 w-5 rounded-full bg-white transition-all"
        style={{ left: on ? "22px" : "2px" }}
      />
    </button>
  );
}
