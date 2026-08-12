import { useEffect, useRef, useState } from "react";
import { Download, RotateCcw } from "lucide-react";
import {
  maiaCancelDownload,
  maiaDownload,
  onMaiaDownloadProgress,
  type MaiaDownloadProgress,
} from "../lib/maia";

/**
 * Maia 2 one-time download UI (§2.1). Auto-starts the download on mount,
 * shows honest progress (bytes + percent + bar, verifying/error stages).
 * Used by the Play screen download gate and Settings → Engine → Maia model.
 * Interrupted downloads resume automatically (handled in Rust).
 */
export default function MaiaDownload({
  onDone,
  onCancel,
}: {
  onDone: () => void;
  onCancel?: () => void;
}) {
  const [p, setP] = useState<MaiaDownloadProgress | null>(null);
  const doneRef = useRef(onDone);
  doneRef.current = onDone;

  const start = () => {
    setP(null);
    maiaDownload().catch((e) => {
      setP({ downloaded: 0, total: 0, fraction: 0, stage: "error", error: String(e) });
    });
  };

  useEffect(() => {
    let unlisten: (() => void) | undefined;
    let disposed = false;
    void onMaiaDownloadProgress((prog) => {
      setP(prog);
      if (prog.stage === "done") doneRef.current();
    }).then((u) => {
      if (disposed) u();
      else unlisten = u;
    });
    start();
    return () => {
      disposed = true;
      unlisten?.();
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  const mb = (bytes: number) => (bytes / 1_000_000).toFixed(1);
  const stage = p?.stage ?? "downloading";
  const pct = Math.round((p?.fraction ?? 0) * 100);

  return (
    <div className="flex w-full flex-col gap-3">
      <div className="flex items-center gap-2 text-sm font-semibold">
        <Download size={16} style={{ color: "var(--accent)" }} />
        Downloading Maia 2
      </div>
      <p className="text-xs text-[var(--text-dim)]">
        One-time download, about 89 MB. If it is interrupted, it resumes where it left off.
      </p>

      {stage === "error" ? (
        <>
          <div className="text-xs" style={{ color: "var(--danger)" }}>
            Download failed{p?.error ? `: ${p.error}` : "."}
          </div>
          <div className="flex gap-2">
            <button
              onClick={start}
              className="flex cursor-pointer items-center gap-1.5 rounded-lg px-4 py-2 text-sm font-semibold text-[#161512]"
              style={{ background: "var(--accent)" }}
            >
              <RotateCcw size={14} />
              Retry
            </button>
            {onCancel && (
              <button
                onClick={() => {
                  void maiaCancelDownload();
                  onCancel();
                }}
                className="cursor-pointer rounded-lg px-4 py-2 text-sm transition-colors hover:bg-[var(--panel-2)]"
              >
                Cancel
              </button>
            )}
          </div>
        </>
      ) : (
        <>
          <div
            className="h-2 w-full overflow-hidden rounded-full"
            style={{ background: "var(--panel-2)" }}
            role="progressbar"
            aria-valuenow={pct}
            aria-valuemin={0}
            aria-valuemax={100}
          >
            <div
              className="h-full rounded-full transition-all"
              style={{ width: `${pct}%`, background: "var(--accent)" }}
            />
          </div>
          <div className="flex items-center justify-between text-xs text-[var(--text-dim)]">
            <span>
              {stage === "verifying"
                ? "Verifying download…"
                : `${mb(p?.downloaded ?? 0)} / ${p && p.total > 0 ? mb(p.total) : "89.0"} MB`}
            </span>
            <span>{pct}%</span>
          </div>
          {onCancel && (
            <div>
              <button
                onClick={() => {
                  void maiaCancelDownload();
                  onCancel();
                }}
                className="cursor-pointer rounded-lg px-4 py-2 text-sm transition-colors hover:bg-[var(--panel-2)]"
              >
                Cancel
              </button>
            </div>
          )}
        </>
      )}
    </div>
  );
}
