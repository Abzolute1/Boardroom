import { Info, Pencil, Trash2 } from "lucide-react";
import MonogramTile from "./MonogramTile";

/**
 * A selectable bot card on the Play → Characters tab (§6).
 * Used for roster characters and saved custom bots alike.
 */
export default function CharacterCard({
  name,
  rating,
  engine,
  monogram,
  color,
  personality,
  custom,
  record,
  openings,
  selected,
  onSelect,
  onInfo,
  onEdit,
  onDelete,
}: {
  name: string;
  rating: number;
  engine: "maia" | "stockfish";
  monogram: string;
  color: string;
  personality: string;
  custom?: boolean;
  /** "3–1–2" (W–D–L) from formatRecord; omitted/empty hides the line. */
  record?: string;
  /** Comma-separated repertoire opening names; omitted hides the line. */
  openings?: string;
  selected: boolean;
  onSelect: () => void;
  onInfo: () => void;
  onEdit?: () => void;
  onDelete?: () => void;
}) {
  return (
    <div
      onClick={onSelect}
      role="button"
      tabIndex={0}
      onKeyDown={(e) => {
        if (e.key === "Enter" || e.key === " ") {
          e.preventDefault();
          onSelect();
        }
      }}
      className="cursor-pointer rounded-xl p-3 transition-transform hover:scale-[1.01]"
      style={{
        background: "var(--panel)",
        outline: selected ? "2px solid var(--accent)" : "1px solid rgba(255,255,255,0.06)",
      }}
    >
      <div className="flex items-start gap-3">
        <MonogramTile monogram={monogram} color={color} size={40} />
        <div className="min-w-0 flex-1">
          <div className="flex items-baseline gap-2">
            <span className="truncate text-sm font-semibold">{name}</span>
            <span className="shrink-0 text-xs text-[var(--text-dim)]">{rating}</span>
          </div>
          <div className="mt-1 flex flex-wrap gap-1">
            <Badge>{engine === "maia" ? "Human-trained" : "Engine"}</Badge>
            {custom && <Badge accent>Custom</Badge>}
          </div>
        </div>
        <div className="flex shrink-0 gap-1">
          {onEdit && (
            <IconButton title="Edit bot" onClick={onEdit}>
              <Pencil size={13} />
            </IconButton>
          )}
          {onDelete && (
            <IconButton title="Delete bot" onClick={onDelete}>
              <Trash2 size={13} />
            </IconButton>
          )}
          <IconButton title="Full recipe" onClick={onInfo}>
            <Info size={13} />
          </IconButton>
        </div>
      </div>
      <p className="mt-2 text-xs text-[var(--text-dim)]">{personality}</p>
      {openings && <div className="mt-1 text-[11px] text-[var(--text-dim)]">Plays: {openings}</div>}
      {record && <div className="mt-1 text-[11px] text-[var(--text-dim)]">You: {record}</div>}
    </div>
  );
}

function Badge({ children, accent }: { children: React.ReactNode; accent?: boolean }) {
  return (
    <span
      className="rounded px-1.5 py-0.5 text-[10px] font-semibold"
      style={
        accent
          ? { background: "var(--accent)", color: "#161512" }
          : { background: "var(--panel-2)", color: "var(--text-dim)" }
      }
    >
      {children}
    </span>
  );
}

function IconButton({
  children,
  title,
  onClick,
}: {
  children: React.ReactNode;
  title: string;
  onClick: () => void;
}) {
  return (
    <button
      title={title}
      onClick={(e) => {
        e.stopPropagation();
        onClick();
      }}
      className="cursor-pointer rounded-md p-1.5 text-[var(--text-dim)] transition-colors hover:bg-[var(--panel-2)] hover:text-[var(--text)]"
    >
      {children}
    </button>
  );
}

/**
 * Honesty-rule modal (§4.1): shows the bot's full recipe — nothing hidden.
 * `rows` are label/value pairs prepared by the caller.
 */
export function RecipeModal({
  title,
  rows,
  onClose,
}: {
  title: string;
  rows: [string, string][];
  onClose: () => void;
}) {
  return (
    <div
      className="fixed inset-0 z-40 flex items-center justify-center bg-black/60"
      onClick={onClose}
    >
      <div
        className="w-96 p-6"
        style={{ background: "var(--panel)", borderRadius: "var(--radius)" }}
        onClick={(e) => e.stopPropagation()}
      >
        <h2 className="mb-3 text-lg font-bold">{title}</h2>
        <div className="flex flex-col">
          {rows.map(([label, value]) => (
            <div
              key={label}
              className="flex items-center justify-between gap-4 py-1 text-sm"
              style={{ borderBottom: "1px solid rgba(255,255,255,0.04)" }}
            >
              <span className="text-[var(--text-dim)]">{label}</span>
              <span className="text-right font-medium">{value}</span>
            </div>
          ))}
        </div>
        <div className="mt-4 flex justify-end">
          <button
            onClick={onClose}
            className="cursor-pointer rounded-lg px-4 py-2 text-sm font-semibold text-[#161512]"
            style={{ background: "var(--accent)" }}
          >
            Close
          </button>
        </div>
      </div>
    </div>
  );
}
